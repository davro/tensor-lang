"""TENSORLANG_GPU_BACKWARD_REUSE: the GPU backward reads forward operands from their device buffers; tools/compare_reuse.py.

No GPU: the device of gpu_backward is a NumPy stand-in that records uploads and frees.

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

from tensorlang import gpu_backward, operand_check  # noqa: E402
from tensorlang.autograd import ComputationGraph  # noqa: E402

_spec = importlib.util.spec_from_file_location("compare_reuse", ROOT / "tools" / "compare_reuse.py")
compare_reuse = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare_reuse)


class Buffer:
    def __init__(self, arr=None):
        self.arr, self.freed = arr, False


class Device:
    """2-D matmul and gelu only; the gelu "derivative" is x itself, enough to show which x was read."""

    def __init__(self):
        self.uploads = []

    def upload(self, arr):
        self.uploads.append(np.array(arr))
        return Buffer(np.array(arr))

    def alloc(self, nbytes):
        return Buffer()

    def download(self, ptr, shape):
        return ptr.arr.reshape(shape).astype(np.float32)

    def free(self, *ptrs):
        for p in ptrs:
            p.freed = True

    def gemm(self, a, b, c, M, N, K, lda, ldb, ldc, ta, tb, sa, sb, sc, batch):
        A = a.arr.reshape(-1, lda)
        B = b.arr.reshape(-1, ldb)
        c.arr = (A.T if ta else A) @ (B.T if tb else B)

    def gelu_backward(self, x, dy, dx, n):
        dx.arr = x.arr * dy.arr


A = np.arange(6, dtype=np.float32).reshape(2, 3)
B = np.arange(12, dtype=np.float32).reshape(3, 4)
G = np.ones((2, 4), np.float32)


class ResidentOperandTests(unittest.TestCase):
    def test_matmul_uploads_only_the_gradient_and_leaves_the_operand_buffers_alone(self):
        dev, pa, pb = Device(), Buffer(A), Buffer(B)
        ga, gb = gpu_backward.matmul_backward(A, B, G, device=dev, resident=(lambda: pa, lambda: pb))
        np.testing.assert_array_equal(ga, G @ B.T)
        np.testing.assert_array_equal(gb, A.T @ G)
        self.assertEqual(len(dev.uploads), 1)
        self.assertEqual((pa.freed, pb.freed), (False, False))

    def test_an_operand_without_a_buffer_is_uploaded(self):
        dev, pb = Device(), Buffer(B)
        ga, _ = gpu_backward.matmul_backward(A, B, G, device=dev, resident=(lambda: None, lambda: pb))
        np.testing.assert_array_equal(ga, G @ B.T)
        self.assertEqual(len(dev.uploads), 2)

    def test_gelu(self):
        dev, px = Device(), Buffer(A)
        out = gpu_backward.gelu_backward(A, np.ones_like(A), device=dev, resident=(lambda: px,))
        np.testing.assert_array_equal(out, A)
        self.assertEqual((len(dev.uploads), px.freed), (1, False))

    def test_a_case_the_gpu_declines_looks_nothing_up(self):
        find = mock.Mock()
        self.assertIsNone(gpu_backward.matmul_backward(A.astype(np.float16), B, G, device=Device(), resident=(find, find)))
        find.assert_not_called()


class FindTests(unittest.TestCase):
    def setUp(self):
        operand_check.reset()
        self.addCleanup(operand_check.reset)
        p = mock.patch.object(operand_check, "_reuse_registered", True)      # no report at interpreter exit
        p.start()
        self.addCleanup(p.stop)

    def find(self, environ, device=A, shape=(2, 3), host=A):
        cuda = mock.MagicMock()
        cuda.memcpy_dtoh.side_effect = lambda arr, ptr: np.copyto(arr, device)
        base = {operand_check.ENV: "0", operand_check.REUSE_ENV: "1", gpu_backward.ENV: "1"}
        with mock.patch.dict(os.environ, {**base, **environ}):
            hook = operand_check.arm_reuse({"a": {"shape": shape}}, {"a": "ptr"}, lambda e, n: np.dtype(np.float32), cuda)
            return (hook("matmul", "a", host) if hook else None), cuda

    def test_off_by_default_and_without_the_gpu_backward(self):
        self.assertIsNone(self.find({operand_check.REUSE_ENV: "0"})[0])
        self.assertIsNone(self.find({gpu_backward.ENV: "0"})[0])

    def test_a_buffer_of_the_same_layout_is_used_without_a_download(self):
        ptr, cuda = self.find({})
        self.assertEqual(ptr, "ptr")
        cuda.memcpy_dtoh.assert_not_called()
        self.assertIn("1 operands read from the device, 0 uploaded", operand_check.reuse_report())

    def test_another_shape_or_dtype_is_uploaded(self):
        self.assertIsNone(self.find({}, shape=(3, 2))[0])
        self.assertIsNone(self.find({}, host=A.astype(np.float64))[0])
        self.assertIn("uploaded: matmul operand 'a' (2 times)", operand_check.reuse_report())

    def test_with_the_check_on_a_stale_buffer_is_uploaded(self):
        self.assertIsNone(self.find({operand_check.ENV: "1"}, device=A + 1)[0])
        self.assertEqual(self.find({operand_check.ENV: "1"})[0], "ptr")

    def test_autograd_hands_the_named_buffers_to_the_gpu_backward(self):
        dev, asked = Device(), []
        buffers = {"a": Buffer(A), "b": Buffer(B)}
        graph = ComputationGraph()
        graph.requires_grad = {"a", "b"}
        graph.add_operation("matmul", "c", ["a", "b"], {})
        graph.tensors.update({"a": A, "b": B, "c": A @ B})
        graph.gradients = {}
        graph.operand_buffer = lambda op, name, host: asked.append(name) or buffers[name]
        node = graph.nodes[0]
        environ = {gpu_backward.ENV: "1", "TENSORLANG_DEVICE_GRADIENTS": "0"}     # an exported switch must not reach the mock
        with mock.patch.dict(os.environ, environ), mock.patch.object(gpu_backward, "_get_device", lambda: dev):
            graph._backward_matmul(node, G)
        self.assertEqual((asked, len(dev.uploads)), (["a", "b"], 1))
        np.testing.assert_array_equal(graph.gradients["a"], G @ B.T)


class CompareToolTests(unittest.TestCase):
    def run_tool(self, contents, reused=5):
        """`contents`: the bytes the one .npy file holds after each of the three runs."""
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "p.tl").write_text("")
            calls = []

            def run(cmd, cwd=None, env=None, capture_output=None, text=None):
                out = Path(tmp) / "cache" / "p.tl"
                out.mkdir(parents=True, exist_ok=True)
                (out / "w.npy").write_bytes(contents[len(calls)])
                calls.append(env.get(operand_check.REUSE_ENV))
                line = f"[OPERAND REUSE] {reused} operands read from the device, 0 uploaded\n"
                return subprocess.CompletedProcess(cmd, 0, stdout=line if calls[-1] else "", stderr="")

            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = compare_reuse.main(["p.tl"], run=run, root=Path(tmp))
            return code, out.getvalue(), calls

    def test_identical_results_pass(self):
        code, out, calls = self.run_tool([b"1", b"1", b"1"])
        self.assertEqual((code, calls), (0, [None, None, "1"]), out)

    def test_a_difference_with_reuse_on_fails_and_names_the_file(self):
        code, out, _ = self.run_tool([b"1", b"1", b"2"])
        self.assertEqual(code, 1)
        self.assertIn("w.npy", out)

    def test_runs_that_differ_without_reuse_are_not_compared(self):
        code, out, _ = self.run_tool([b"1", b"2", b"1"])
        self.assertEqual(code, 1)
        self.assertIn("reuse off differ", out)

    def test_a_run_that_reused_nothing_does_not_pass(self):
        code, out, _ = self.run_tool([b"1", b"1", b"1"], reused=0)
        self.assertEqual(code, 1, out)


if __name__ == "__main__":
    unittest.main()
