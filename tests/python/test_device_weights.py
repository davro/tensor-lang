"""TENSORLANG_DEVICE_WEIGHTS: optimizer results stay on the device; the host copy is a placeholder fetched on first use.

No GPU: the device is a NumPy stand-in that counts downloads.

    python3 -m unittest discover -s tests/python -v
"""
import contextlib
import importlib.util
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tensorlang import device_weights, gpu_backward, operand_check  # noqa: E402
from tensorlang.autograd import ComputationGraph  # noqa: E402
from tensorlang.device_weights import DeviceResident  # noqa: E402
from test_loop_load import executor_module, make_harness  # noqa: E402
from test_operand_reuse import Buffer, Device  # noqa: E402


def _load_tool(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


compare_reuse = _load_tool("compare_reuse")
poison_host = _load_tool("poison_host")


class Alloc:
    """A device buffer: raw bytes, as cuda.mem_alloc gives."""
    registry = {}

    def __init__(self, nbytes):
        self.raw = np.zeros(nbytes, np.uint8)
        Alloc.registry[id(self)] = self

    def __int__(self):
        return id(self)

    def view(self, dtype, shape):
        n = int(np.prod(shape)) * np.dtype(dtype).itemsize
        return self.raw[:n].view(dtype).reshape(shape)

    def free(self):
        pass


class Cuda:
    def __init__(self):
        self.downloads = []

    def mem_alloc(self, nbytes):
        return Alloc(int(nbytes))

    def memcpy_htod(self, alloc, arr):
        arr = np.ascontiguousarray(arr)
        alloc.raw[:arr.nbytes] = arr.reshape(-1).view(np.uint8)

    def memcpy_dtoh(self, out, alloc):
        self.downloads.append(alloc)
        out.reshape(-1).view(np.uint8)[:] = alloc.raw[:out.nbytes]

    def memset_d8(self, alloc, value, nbytes):
        alloc.raw[:nbytes] = value


W = np.arange(12, dtype=np.float32).reshape(3, 4) - 5
X = np.arange(6, dtype=np.float32).reshape(2, 3)
G = np.ones((2, 4), np.float32)


def resident(arr=W, name="w"):
    """(placeholder, cuda, the device buffer holding arr)"""
    cuda = Cuda()
    alloc = cuda.mem_alloc(arr.nbytes)
    cuda.memcpy_htod(alloc, arr)
    return DeviceResident(name, arr.shape, arr.dtype, alloc, cuda), cuda, alloc


class Clean(unittest.TestCase):
    def setUp(self):
        device_weights.reset()
        operand_check.reset()
        self.addCleanup(device_weights.reset)
        self.addCleanup(operand_check.reset)
        for target, attr in ((device_weights, "_registered"), (operand_check, "_registered"),
                             (operand_check, "_reuse_registered")):
            p = mock.patch.object(target, attr, True)         # no report at interpreter exit
            p.start()
            self.addCleanup(p.stop)


class PlaceholderTests(Clean):
    def test_shape_and_dtype_need_no_download(self):
        p, cuda, _ = resident()
        self.assertEqual((p.shape, p.dtype, p.ndim, p.size, p.nbytes), (W.shape, W.dtype, 2, 12, 48))
        self.assertEqual(np.shape(p), W.shape)
        self.assertEqual(cuda.downloads, [])

    def test_values_are_downloaded_once_and_kept(self):
        p, cuda, _ = resident()
        np.testing.assert_array_equal(np.asarray(p), W)
        np.testing.assert_array_equal(p + 1, W + 1)
        self.assertEqual(len(cuda.downloads), 1)
        self.assertEqual(device_weights.STATS["fetched"], {"w": 1})

    def test_numpy_operations_see_the_device_values(self):
        p, _, _ = resident()
        cases = [
            (G[:, :3] @ p, G[:, :3] @ W), (p * W, W * W), (W * p, W * W), (-p, -W), (abs(p), abs(W)),
            (p > 0, W > 0), (0 < p, 0 < W), (p.swapaxes(-2, -1), W.T), (p.T, W.T), (p[1], W[1]),
            (p.astype(np.float64), W.astype(np.float64)), (np.isfinite(p), np.isfinite(W)), (p.reshape(-1), W.reshape(-1)),
            (np.asarray(p, dtype=np.float64), W.astype(np.float64)), (p - W, W - W), (W / (p + 10), W / (W + 10)),
        ]
        for got, want in cases:
            np.testing.assert_array_equal(got, want)
        self.assertEqual(repr(p), repr(W))
        self.assertEqual(f"{p}", f"{W}")
        self.assertEqual(len(p), 3)

    def test_copy_is_independent_and_np_save_writes_the_values(self):
        p, _, _ = resident()
        c = p.copy()
        c[0, 0] = 99
        self.assertEqual(float(np.asarray(p)[0, 0]), float(W[0, 0]))
        with tempfile.TemporaryDirectory() as tmp:
            np.save(Path(tmp) / "w.npy", p)
            np.testing.assert_array_equal(np.load(Path(tmp) / "w.npy"), W)

    def test_zeros_for_gives_zeros_like_without_a_download(self):
        p, cuda, _ = resident()
        z = device_weights.zeros_for(p)
        self.assertEqual((z.shape, z.dtype, z.any()), (W.shape, W.dtype, False))
        self.assertEqual(device_weights.zeros_for(p, dtype=np.float64).dtype, np.float64)
        self.assertEqual(cuda.downloads, [])
        f16 = W.astype(np.float16)
        self.assertEqual(device_weights.zeros_for(f16).dtype, np.zeros_like(f16).dtype)

    def test_resolve_all_puts_arrays_in_place_and_writes_deferred_cache_files(self):
        p, _, _ = resident()
        tensors = {"w": p, "x": X}
        with tempfile.TemporaryDirectory() as tmp:
            device_weights.resolve_all(tensors, Path(tmp), {"w"})
            self.assertIs(type(tensors["w"]), np.ndarray)
            np.testing.assert_array_equal(np.load(Path(tmp) / "w.npy"), W)
            self.assertFalse((Path(tmp) / "x.npy").exists())
        self.assertIs(tensors["x"], X)

    def test_the_summary_names_what_was_downloaded(self):
        DeviceResident.keep("w", W.shape, W.dtype, None, None)
        p, _, _ = resident()
        np.asarray(p)
        text = device_weights.report()
        self.assertIn("1 optimizer results kept on the device; 1 downloaded later, for 1 parameters", text)
        self.assertIn("downloaded: 'w' (1 times)", text)


class AutogradTests(Clean):
    def graph(self, p):
        graph = ComputationGraph()
        graph.add_operation("matmul", "y", ["x", "w"], {})
        graph.register_tensor("x", X, requires_grad=True)
        graph.register_tensor("w", p, requires_grad=True)
        graph.register_tensor("y", X @ W)
        return graph

    def test_registering_a_parameter_downloads_nothing(self):
        p, cuda, _ = resident()
        graph = self.graph(p)
        self.assertEqual((cuda.downloads, graph.gradients["w"].shape), ([], W.shape))

    def test_a_backward_with_reuse_reads_the_weight_from_the_device(self):
        p, cuda, alloc = resident()
        graph = self.graph(p)
        dev = Device()
        graph.operand_buffer = lambda op, name, host: Buffer(W) if name == "w" else None
        environ = {gpu_backward.ENV: "1", "TENSORLANG_DEVICE_GRADIENTS": "0"}     # host gradients are compared below
        with mock.patch.dict(os.environ, environ), \
                mock.patch.object(gpu_backward, "_get_device", lambda: dev), contextlib.redirect_stdout(io.StringIO()):
            graph.backward("y", scale=1.0)        # (it warns that y is not a scalar loss)
        self.assertEqual(cuda.downloads, [])
        np.testing.assert_array_equal(graph.gradients["w"], X.T @ G)
        np.testing.assert_array_equal(graph.gradients["x"], G @ W.T)

    def test_the_numpy_backward_downloads_once_and_gives_the_same_gradients(self):
        p, cuda, _ = resident()
        graph = self.graph(p)
        with mock.patch.dict(os.environ, {gpu_backward.ENV: "0"}), contextlib.redirect_stdout(io.StringIO()):
            graph.backward("y", scale=1.0)
        self.assertEqual(len(cuda.downloads), 1)
        np.testing.assert_array_equal(graph.gradients["x"], G @ W.T)
        np.testing.assert_array_equal(graph.gradients["w"], X.T @ G)


class GpuBackwardTests(Clean):
    def test_a_resident_operand_is_not_downloaded(self):
        p, cuda, _ = resident()
        dev = Device()
        ga, gb = gpu_backward.matmul_backward(X, p, G, device=dev, resident=(lambda: None, lambda: Buffer(W)))
        np.testing.assert_array_equal(ga, G @ W.T)
        np.testing.assert_array_equal(gb, X.T @ G)
        self.assertEqual((cuda.downloads, len(dev.uploads)), ([], 2))        # x and the incoming gradient

    def test_without_a_buffer_the_placeholder_is_downloaded_and_uploaded(self):
        p, cuda, _ = resident()
        dev = Device()
        ga, _ = gpu_backward.matmul_backward(X, p, G, device=dev, resident=(lambda: None, lambda: None))
        np.testing.assert_array_equal(ga, G @ W.T)
        self.assertEqual(len(cuda.downloads), 1)
        self.assertTrue(any(u.shape == W.shape and np.array_equal(u, W) for u in dev.uploads))

    def test_gelu(self):
        p, cuda, _ = resident()
        dev = Device()
        out = gpu_backward.gelu_backward(p, np.ones_like(W), device=dev, resident=(lambda: Buffer(W),))
        np.testing.assert_array_equal(out, W)
        self.assertEqual(cuda.downloads, [])

    def test_an_f16_placeholder_is_declined_without_a_download(self):
        p, cuda, _ = resident(W.astype(np.float16))
        self.assertIsNone(gpu_backward.matmul_backward(X, p, G, device=Device()))
        self.assertEqual(cuda.downloads, [])


class OperandCheckTests(Clean):
    def test_a_placeholder_is_not_compared_with_its_own_buffer(self):
        p, cuda, alloc = resident()
        env = {"w": {"shape": W.shape}}
        f32 = lambda e, n: np.dtype(np.float32)        # noqa: E731
        self.assertEqual(operand_check.compare("w", p, env, {"w": alloc}, f32, cuda), "no host copy")
        with mock.patch.dict(os.environ, {operand_check.ENV: "1", operand_check.REUSE_ENV: "1", gpu_backward.ENV: "1"}):
            operand_check.arm(env, {"w": alloc}, f32, cuda)("matmul", "w", p)
            found = operand_check.arm_reuse(env, {"w": alloc}, f32, cuda)("matmul", "w", p)
        self.assertIs(found, alloc)
        self.assertEqual(cuda.downloads, [])
        self.assertIn("1 operands had no host copy to compare", operand_check.report())
        self.assertIn("0 match", operand_check.report())


class Lib:
    """The optimizer launchers: each subtracts 1 from the parameter's buffer."""

    def __getattr__(self, name):
        def launch(param, *rest):
            buf = Alloc.registry[param.value]
            arr = buf.view(np.float32, (buf.raw.size // 4,))
            arr -= 1
        return launch


class ExecutorTests(Clean):
    def run_update(self, environ, **harness_attrs):
        with executor_module() as execution:
            h = make_harness(execution)
            h._kernel_name_map = {}
            h.optimizer_state = {}
            h._eval_scalar = lambda arg, env, tensors, default=None: default if arg is None else float(arg)
            for k, v in harness_attrs.items():
                setattr(h, k, v)
            cuda = Cuda()
            env = {"w": {"shape": W.shape, "dtype": "f32"}, "w_grad": {"shape": W.shape, "dtype": "f32"}}
            tensors = {"w": W.copy(), "w_grad": np.ones_like(W)}
            gpu_allocs = {}
            for name in ("w", "w_grad"):
                h._ensure_gpu_alloc(name, env, tensors, gpu_allocs, cuda)
            info = ("adam_update", "k0", "w", "w_grad", W.size, None, 0.1, 0.9, 0.999, 1e-8)
            with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, environ):
                h._execute_single_kernel(info, Lib(), gpu_allocs, env, tensors, Path(tmp), cuda)
                files = sorted(p.name for p in Path(tmp).iterdir())
            return h, tensors, cuda, files

    def test_off_the_update_is_downloaded(self):
        _, tensors, cuda, _ = self.run_update({device_weights.ENV: "0"})
        self.assertIs(type(tensors["w"]), np.ndarray)
        np.testing.assert_array_equal(tensors["w"], W - 1)
        self.assertEqual(len(cuda.downloads), 1)

    def test_on_the_update_stays_on_the_device_until_read(self):
        _, tensors, cuda, _ = self.run_update({device_weights.ENV: "1"})
        self.assertTrue(device_weights.is_resident(tensors["w"]))
        self.assertEqual(cuda.downloads, [])
        np.testing.assert_array_equal(np.asarray(tensors["w"]), W - 1)
        self.assertEqual(device_weights.STATS["kept"], 1)

    def test_cache_layers_defers_the_file_to_the_end(self):
        h, tensors, _, files = self.run_update({device_weights.ENV: "1"}, cache_layers=True)
        self.assertEqual((files, h._device_weight_cache), ([], {"w"}))
        with tempfile.TemporaryDirectory() as tmp:
            device_weights.resolve_all(tensors, Path(tmp), h._device_weight_cache)
            np.testing.assert_array_equal(np.load(Path(tmp) / "w.npy"), W - 1)

    def test_debug_mode_downloads_as_before(self):
        _, tensors, cuda, _ = self.run_update({device_weights.ENV: "1"}, debug_mode=True)
        self.assertIs(type(tensors["w"]), np.ndarray)


class ToolTests(unittest.TestCase):
    def run_tool(self, contents, kept=5, inherited=None):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "p.tl").write_text("")
            calls = []

            def run(cmd, cwd=None, env=None, capture_output=None, text=None):
                out = Path(tmp) / "cache" / "p.tl"
                out.mkdir(parents=True, exist_ok=True)
                (out / "w.npy").write_bytes(contents[len(calls)])
                calls.append((env.get(device_weights.ENV), env.get(operand_check.REUSE_ENV)))
                line = f"[DEVICE WEIGHTS] {kept} optimizer results kept on the device; 0 downloaded later, for 0 parameters\n"
                return subprocess.CompletedProcess(cmd, 0, stdout=line if calls[-1][0] else "", stderr="")

            out = io.StringIO()
            with contextlib.redirect_stdout(out), mock.patch.dict(os.environ, inherited or {}):
                code = compare_reuse.main(["--switch", "device-weights", "p.tl"], run=run, root=Path(tmp))
            return code, out.getvalue(), calls

    def test_identical_results_pass_and_only_the_switch_differs(self):
        code, out, calls = self.run_tool([b"1", b"1", b"1"], inherited={device_weights.ENV: "1"})
        self.assertEqual((code, calls), (0, [(None, "1"), (None, "1"), ("1", "1")]), out)
        self.assertIn("PASS", out)

    def test_a_difference_fails(self):
        code, out, _ = self.run_tool([b"1", b"1", b"2"])
        self.assertEqual(code, 1)
        self.assertIn("differ with device weights on: w.npy", out)

    def test_a_run_that_kept_nothing_does_not_pass(self):
        self.assertEqual(self.run_tool([b"1", b"1", b"1"], kept=0)[0], 1)

    def test_poison_host_clears_the_switch(self):
        self.assertIn(device_weights.ENV, poison_host.CLEARED)


if __name__ == "__main__":
    unittest.main()
