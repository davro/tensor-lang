"""TENSORLANG_DEVICE_GRADIENTS (v0.5.14): the `add`, `matmul`, `gelu` and `layer_norm` gradients and its bookkeeping stay on the device.

The device is a NumPy stand-in that counts the gradient downloads; the autograd and both backward sites of the executor are
the real ones. Results must be byte for byte those of the host path. No GPU is used. The layer_norm kernel's source is also compiled for the host (g++) and compared with NumPy byte for byte;
tools/compare_reuse.py --switch device-gradients checks all the kernels on a GPU.

    python3 -m unittest discover -s tests/python -v
"""
import ctypes
import math
import os
import shutil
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

from tensorlang import device_gradients as dg, device_weights, gpu_backward  # noqa: E402
from tensorlang.autograd import ComputationGraph  # noqa: E402
from test_loop_load import executor_module, make_harness  # noqa: E402

F32 = np.float32


class Buffer:
    def __init__(self, nbytes):
        self.data = np.full(nbytes // 4, np.nan, F32)


class Cuda:
    def __init__(self):
        self.downloads = []

    def memcpy_dtoh(self, host, buf):
        self.downloads.append(host.size)
        host[...] = buf.data[:host.size].reshape(host.shape)


class Device:
    def __init__(self):
        self.cuda, self.writes, self.flags, self.uploads = Cuda(), [], 0, []

    def alloc(self, nbytes):
        return Buffer(nbytes)

    def upload(self, arr):
        self.uploads.append(arr.copy())
        buf = Buffer(arr.nbytes)
        buf.data[:] = arr.reshape(-1)
        return buf

    def download(self, buf, shape):
        out = np.empty(shape, F32)
        self.cuda.memcpy_dtoh(out, buf)
        return out

    def free(self, *bufs):
        for buf in bufs:
            buf.data[:] = np.nan                # anything still reading this buffer would show

    def gemm(self, a, b, c, M, N, K, lda, ldb, ldc, ta, tb, sa, sb, sc, batch):
        for z in range(batch):
            A = a.data[z * sa:][:(K if ta else M) * lda].reshape(-1, lda)
            B = b.data[z * sb:][:(N if tb else K) * ldb].reshape(-1, ldb)
            c.data[z * sc:z * sc + M * N] = ((A.T if ta else A)[:M, :K] @ (B.T if tb else B)[:K, :N] + F32(0)).reshape(-1)

    def gelu_backward(self, x, dy, dx, n):
        v = x.data[:n].astype(np.float64)
        cdf = 0.5 * (1 + np.vectorize(math.erf)(v / math.sqrt(2)))
        pdf = np.exp(-0.5 * v * v) / math.sqrt(2 * math.pi)
        dx.data[:n] = (dy.data[:n] * (cdf + v * pdf) + F32(0)).astype(F32)

    def layer_norm_backward(self, x, dy, mean, sd, pw, scratch, dx, rows, n):
        a, g = x.data[:rows * n].reshape(rows, n), dy.data[:rows * n].reshape(rows, n)
        m, s, p = [b.data[:rows].reshape(rows, 1) for b in (mean, sd, pw)]
        gv = np.sum(g * (a - m) * F32(-0.5) * p, axis=-1, keepdims=True)
        gm = np.sum(g * -1 / s, axis=-1, keepdims=True) + gv * np.sum(-2 * (a - m), axis=-1, keepdims=True) / n
        dx.data[:rows * n] = (g / s + gv * 2 * (a - m) / n + gm / n + F32(0)).reshape(-1)

    def column_sum(self, a, out, rows, cols):
        total = a.data[:rows * cols].reshape(rows, cols)[0].copy()
        for i in range(1, rows):
            total = total + a.data[:rows * cols].reshape(rows, cols)[i]
        self._write(out, total + F32(0))

    def _write(self, out, values):
        self.writes.append(out)
        out.data[:] = values

    def grad_plus_zero(self, a, out, n):
        self._write(out, a.data[:n] + F32(0))

    def grad_add(self, a, b, out, n):
        self._write(out, a.data[:n] + b.data[:n])

    def grad_nonzero(self):
        pass

    def grad_not_finite(self):
        pass

    def grad_flag(self, kernel, buffers):
        self.flags += 1
        test = (lambda x: x != 0) if kernel == self.grad_nonzero else (lambda x: ~np.isfinite(x))
        return any(bool(test(b.data[:n]).any()) for b, n in buffers)


def switches(on):
    return mock.patch.dict(os.environ, {"TENSORLANG_GPU_BACKWARD": "1", dg.ENV: "1" if on else "0",
                                        "TENSORLANG_GPU_BACKWARD_REUSE": "0"})


def run_graph(on, nodes, values, leaves, scale=1.0, loss="loss"):
    """backward() over `nodes` [(op, out, inputs)] on `values`. Returns (graph, device)."""
    device = Device()
    with switches(on), mock.patch("tensorlang.gpu_backward._get_device", return_value=device):
        graph = ComputationGraph()
        graph.grad_device = device
        for op, out, inputs in nodes:
            graph.add_operation(op, out, list(inputs), {})
        for name, value in values.items():
            graph.register_tensor(name, value, name in leaves)
        with np.errstate(all="ignore"):
            graph.backward(loss, scale=scale)
    return graph, device


def chain(a, b, c):
    """s = a + b, t = s + c, loss = mse(t, 0): two add nodes, the second one feeding the first."""
    s = a + b
    t = s + c
    values = {"a": a, "b": b, "c": c, "s": s, "t": t, "zero": np.zeros_like(t), "loss": np.asarray(np.mean(t ** 2), F32)}
    return [("add", "s", ("a", "b")), ("add", "t", ("s", "c")), ("mse_loss", "loss", ("t", "zero"))], values


def bytes_of(gradients):
    return {n: np.asarray(g).tobytes() for n, g in gradients.items()}


class AutogradTests(unittest.TestCase):
    def setUp(self):
        dg.reset()
        rng = np.random.default_rng(0)
        self.abc = [rng.standard_normal((3, 4)).astype(F32) for _ in range(3)]

    def test_a_chain_of_adds_stays_on_the_device_and_matches_the_host_byte_for_byte(self):
        nodes, values = chain(*self.abc)
        host, _ = run_graph(False, nodes, values, {"a", "b", "c"})
        graph, device = run_graph(True, nodes, values, {"a", "b", "c"})
        self.assertEqual(device.cuda.downloads, [])                 # nothing read a gradient
        self.assertEqual([n for n in "abcs" if dg.is_gradient(graph.gradients[n])], list("abcs"))
        self.assertEqual(bytes_of(graph.gradients), bytes_of(host.gradients))
        self.assertFalse(graph.overflow_detected)
        self.assertEqual(dg.STATS["add"], 2)

    def test_the_two_inputs_of_an_add_share_one_buffer(self):
        nodes, values = chain(*self.abc)
        graph, device = run_graph(True, nodes, values, {"a", "b", "c"})
        self.assertIs(graph.gradients["a"].device_buffer, graph.gradients["b"].device_buffer)
        self.assertEqual(len(device.writes), 2)

    def test_two_device_contributions_are_summed_into_a_new_buffer(self):
        a, b, _ = self.abc
        s, t = a + b, a + b
        u = s + t
        values = {"a": a, "b": b, "s": s, "t": t, "u": u, "zero": np.zeros_like(u),
                  "loss": np.asarray(np.mean(u ** 2), F32)}
        nodes = [("add", "s", ("a", "b")), ("add", "t", ("a", "b")), ("add", "u", ("s", "t")),
                 ("mse_loss", "loss", ("u", "zero"))]
        host, _ = run_graph(False, nodes, values, {"a", "b"})
        graph, device = run_graph(True, nodes, values, {"a", "b"})
        self.assertEqual(device.cuda.downloads, [])
        self.assertEqual(bytes_of(graph.gradients), bytes_of(host.gradients))
        self.assertEqual(len({id(w) for w in device.writes}), len(device.writes))   # no buffer written twice

    def test_negative_zero_becomes_positive_zero_as_in_a_zero_filled_gradient(self):
        out = dg.contribution(Device(), "s", np.array([-0.0, 1.0], F32))
        self.assertEqual(np.signbit(np.asarray(out)).tolist(), [False, False])

    def broadcast(self, on, shape, bias_shape):
        rng = np.random.default_rng(4)
        x, bias = rng.standard_normal(shape).astype(F32), rng.standard_normal(bias_shape).astype(F32)
        s = x + bias
        values = {"a": x, "bias": bias, "s": s, "zero": np.zeros_like(s), "loss": np.asarray(np.mean(s ** 2), F32)}
        nodes = [("add", "s", ("a", "bias")), ("mse_loss", "loss", ("s", "zero"))]
        return run_graph(on, nodes, values, {"a", "bias"})

    def test_the_bias_of_an_add_is_summed_over_the_rows_on_the_device(self):
        dg.reset()
        host, _ = self.broadcast(False, (64, 16), (16,))
        graph, device = self.broadcast(True, (64, 16), (16,))
        self.assertEqual(device.cuda.downloads, [])
        self.assertTrue(dg.is_gradient(graph.gradients["bias"]))
        self.assertEqual(dg.STATS["column_sum"], 1)
        self.assertEqual(bytes_of(graph.gradients), bytes_of(host.gradients))

    def test_other_broadcasts_take_the_host_path(self):
        for shape, bias_shape in (((64, 1), (1,)), ((3, 4, 5), (5,)), ((6, 5), (1, 5)), ((6, 5), ())):
            with self.subTest(shape=shape, bias=bias_shape):
                dg.reset()
                host, _ = self.broadcast(False, shape, bias_shape)
                graph, device = self.broadcast(True, shape, bias_shape)
                self.assertEqual(dg.STATS["column_sum"], 0)
                self.assertFalse(dg.is_gradient(graph.gradients["bias"]))
                self.assertEqual(bytes_of(graph.gradients), bytes_of(host.gradients))

    def test_the_zero_skip_test_of_a_device_gradient_is_a_flag_with_numpys_answer(self):
        device = Device()
        for values in ([0.0, 0.0], [-0.0, 0.0], [0.0, 1e-45], [0.0, np.nan], [np.inf, 0.0]):
            with self.subTest(values=values):
                array = np.array(values, F32)
                grad = dg.contribution(device, "g", array)
                self.assertEqual(dg.any_nonzero(device, grad), bool(array.any()))
        self.assertEqual(device.cuda.downloads, [])

    def test_backward_asks_the_device_before_running_a_node_with_a_device_gradient(self):
        nodes, values = chain(*self.abc)
        _, device = run_graph(True, nodes, values, {"a", "b", "c"})
        self.assertEqual(device.flags, 2)               # the zero-skip test of s, then one flag for the whole overflow scan

    def test_an_overflow_in_a_device_gradient_is_seen(self):
        for bad in (np.inf, np.nan):
            with self.subTest(bad=bad):
                a, b, c = [x.copy() for x in self.abc]
                c[0, 0] = bad
                nodes, values = chain(a, b, c)
                graph, _ = run_graph(True, nodes, values, {"a", "b", "c"})
                self.assertTrue(graph.overflow_detected)

    def test_a_contribution_through_an_alias_is_not_replaced_by_a_later_device_gradient(self):
        a, b, _ = self.abc
        s = a + b
        u = s + a                                   # a reaches the loss through s, through u, and through the alias
        v = u + a
        values = {"a": a, "b": b, "s": s, "alias": a, "u": u, "v": v, "zero": np.zeros_like(a),
                  "loss": np.asarray(np.mean(v ** 2), F32)}
        nodes = [("add", "s", ("a", "b")), ("identity", "alias", ("a",)), ("add", "u", ("s", "alias")),
                 ("mse_loss", "loss", ("u", "zero"))]
        host, _ = run_graph(False, nodes, values, {"a", "b"})
        graph, _ = run_graph(True, nodes, values, {"a", "b"})
        self.assertEqual(bytes_of(graph.gradients), bytes_of(host.gradients))

    def test_without_the_gpu_backward_the_switch_does_nothing(self):
        nodes, values = chain(*self.abc)
        with mock.patch.dict(os.environ, {dg.ENV: "1", "TENSORLANG_GPU_BACKWARD": "0"}):
            graph = ComputationGraph()
            graph.grad_device = Device()
            self.assertIsNone(graph._gradient_device())


class MatmulGeluTests(unittest.TestCase):
    """h = x @ w1, g = gelu(h), y = g @ w2, z = y + g: g gets a device gradient from `add` and one from `matmul`."""

    def graph(self, on, batch=()):
        rng = np.random.default_rng(1)
        x, w1, w2 = [rng.standard_normal(batch + shape).astype(F32) for shape in ((3, 5), (5, 4), (4, 4))]
        h = x @ w1
        g = h * (h > 0)
        y = g @ w2
        z = y + g
        values = {"x": x, "w1": w1, "w2": w2, "h": h, "g": g, "y": y, "z": z, "zero": np.zeros_like(z),
                  "loss": np.asarray(np.mean(z ** 2), F32)}
        nodes = [("matmul", "h", ("x", "w1")), ("gelu", "g", ("h",)), ("matmul", "y", ("g", "w2")),
                 ("add", "z", ("y", "g")), ("mse_loss", "loss", ("z", "zero"))]
        return run_graph(on, nodes, values, {"w1", "w2"})

    def test_a_connected_chain_copies_up_only_what_the_host_made_and_downloads_nothing(self):
        for batch in ((), (2,)):
            with self.subTest(batch=batch):
                dg.reset()
                host, _ = self.graph(False, batch)
                graph, device = self.graph(True, batch)
                self.assertEqual(device.cuda.downloads, [])
                self.assertEqual({n: dg.is_gradient(graph.gradients[n]) for n in ("y", "g", "h", "w1", "w2")},
                                 dict.fromkeys(("y", "g", "h", "w1", "w2"), True))
                z = graph.gradients["z"]                # made by the host (mse_loss): the one gradient that goes up
                self.assertEqual(sum(np.array_equal(u, z) for u in device.uploads), 1)
                self.assertEqual(len(device.uploads), 6)        # it, two operands per matmul, gelu's one
                self.assertEqual(bytes_of(graph.gradients), bytes_of(host.gradients))
                self.assertEqual((dg.STATS["add"], dg.STATS["matmul"], dg.STATS["gelu"]), (1, 2, 1))

    def test_with_the_switch_off_the_gpu_backward_downloads_its_results_as_before(self):
        dg.reset()
        graph, device = self.graph(False)
        self.assertEqual(len(device.cuda.downloads), 5)         # two per matmul, one for gelu
        self.assertFalse(any(dg.is_gradient(g) for g in graph.gradients.values()))


class LayerNormTests(unittest.TestCase):
    def graph(self, on, shape, eps=1e-5):
        rng = np.random.default_rng(2)
        x = rng.standard_normal(shape).astype(F32)
        y = x + x
        z = y
        values = {"x": x, "y": y, "n": z, "zero": np.zeros_like(x), "loss": np.asarray(np.mean(z ** 2), F32)}
        nodes = [("add", "y", ("x", "x")), ("layer_norm", "n", ("y",)), ("mse_loss", "loss", ("n", "zero"))]
        return run_graph(on, nodes, values, {"x"})

    def test_it_feeds_the_add_before_it_without_a_download(self):
        dg.reset()
        host, _ = self.graph(False, (3, 16))
        graph, device = self.graph(True, (3, 16))
        self.assertEqual(device.cuda.downloads, [])
        self.assertTrue(dg.is_gradient(graph.gradients["x"]))
        self.assertEqual((dg.STATS["layer_norm"], dg.STATS["add"]), (1, 1))
        self.assertEqual(bytes_of(graph.gradients), bytes_of(host.gradients))

    def test_the_per_row_values_sent_to_the_kernel_are_numpys_expressions_bit_for_bit(self):
        graph, device = self.graph(True, (64, 256))
        y = graph.tensors["y"]
        var = y.var(axis=-1, keepdims=True)
        for name, expected in (("mean", y.mean(axis=-1, keepdims=True)), ("sd", np.sqrt(var + 1e-5)),
                               ("pw", (var + 1e-5) ** -1.5)):
            with self.subTest(name):
                self.assertEqual(sum(u.tobytes() == expected.tobytes() for u in device.uploads), 1)

    def test_another_axis_stays_on_the_host(self):
        dg.reset()
        values = {"x": np.ones((3, 4), F32), "n": np.ones((3, 4), F32), "zero": np.zeros((3, 4), F32),
                  "loss": np.asarray(1.0, F32)}
        device = Device()
        with switches(True), mock.patch("tensorlang.gpu_backward._get_device", return_value=device):
            graph = ComputationGraph()
            graph.grad_device = device
            graph.add_operation("layer_norm", "n", ["x"], {"axis": 0})
            graph.add_operation("mse_loss", "loss", ["n", "zero"], {})
            for name, value in values.items():
                graph.register_tensor(name, value, name == "x")
            graph.backward("loss")
        self.assertEqual(dg.STATS["layer_norm"], 0)
        self.assertFalse(dg.is_gradient(graph.gradients["x"]))


@unittest.skipUnless(shutil.which("g++"), "needs g++")
class KernelTests(unittest.TestCase):
    """The CUDA source itself, run on the host one thread at a time, against NumPy."""

    @classmethod
    def setUpClass(cls):
        source = gpu_backward.SOURCE
        start = source.index("// TENSORLANG_DEVICE_GRADIENTS: layer_norm")
        kernel = source[start:source.index("// end layer_norm")]
        columns = source[source.index("// TENSORLANG_DEVICE_GRADIENTS: a.sum(axis=0)"):source.index("// end column_sum")]
        shim = """#include <stddef.h>
#define __global__
#define __device__
static inline float __fadd_rn(float a, float b) { return a + b; }
static inline float __fsub_rn(float a, float b) { return a - b; }
static inline float __fmul_rn(float a, float b) { return a * b; }
static inline float __fdiv_rn(float a, float b) { return a / b; }
struct Index { int x; } blockIdx, blockDim, threadIdx;
extern "C" {            // as pycuda wraps a SourceModule
""" + kernel + columns + """
void column_sums(const float* a, float* out, int rows, int cols) {
    for (int j = 0; j < cols; ++j) {
        blockIdx.x = j; blockDim.x = 1; threadIdx.x = 0;
        column_sum(a, out, rows, cols);
    }
}
void run(const float* x, const float* dy, const float* mean, const float* sd, const float* pw, float* scratch, float* dx,
         int rows, int n) {
    for (int r = 0; r < rows; ++r) {
        blockIdx.x = r; blockDim.x = 1; threadIdx.x = 0;
        layer_norm_backward(x, dy, mean, sd, pw, scratch, dx, rows, n);
    }
}
}
"""
        cls.tmp = tempfile.TemporaryDirectory()
        cpp, so = Path(cls.tmp.name) / "k.cpp", Path(cls.tmp.name) / "k.so"
        cpp.write_text(shim)
        subprocess.run(["g++", "-O2", "-ffp-contract=off", "-shared", "-fPIC", str(cpp), "-o", str(so)], check=True)
        cls.lib = ctypes.CDLL(str(so))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_column_sum_matches_numpy_byte_for_byte(self):
        rng = np.random.default_rng(5)
        for rows, cols in ((1, 5), (2, 3), (7, 16), (64, 256), (129, 7), (1000, 33), (4096, 8), (64, 2)):
            with self.subTest(rows=rows, cols=cols):
                a = (rng.standard_normal((rows, cols)) * 10.0 ** rng.integers(-3, 4, (rows, cols))).astype(F32)
                a[0, 0] = -0.0
                out = np.empty(cols, F32)
                self.lib.column_sums(a.ctypes.data_as(ctypes.c_void_p), out.ctypes.data_as(ctypes.c_void_p), rows, cols)
                self.assertEqual(out.tobytes(), (np.zeros(cols, F32) + a.sum(axis=0)).tobytes())

    def test_layer_norm_matches_numpy_byte_for_byte(self):
        rng = np.random.default_rng(3)
        pointer = lambda a: a.ctypes.data_as(ctypes.c_void_p)
        for n in (1, 7, 8, 9, 64, 128, 129, 256, 257, 1000, 4096):
            with self.subTest(n=n):
                x = (rng.standard_normal((5, n)) * 10.0 ** rng.integers(-2, 3, (5, n))).astype(F32)
                og = (rng.standard_normal((5, n)) * 10.0 ** rng.integers(-4, 2, (5, n))).astype(F32)
                graph = ComputationGraph()
                graph.add_operation("layer_norm", "y", ["x"], {})
                graph.tensors["x"], graph.gradients["x"] = x, np.zeros_like(x)
                with switches(False):
                    graph._backward_layer_norm(graph.nodes[0], og)
                var = x.var(axis=-1, keepdims=True)
                rows = [np.ascontiguousarray(a, F32) for a in
                        (x.mean(axis=-1, keepdims=True), np.sqrt(var + 1e-5), (var + 1e-5) ** -1.5)]
                scratch, out = np.empty_like(x), np.empty_like(x)
                self.lib.run(pointer(x), pointer(og), *[pointer(a) for a in rows], pointer(scratch), pointer(out), 5, n)
                self.assertEqual(out.tobytes(), graph.gradients["x"].tobytes())


class ExecutorTests(unittest.TestCase):
    """w_grad of loss = mse(x @ w + bias, 0) with a full-sized bias: written from an add node's device gradient."""

    def run_site(self, site, on, x_value=1.0):
        device = Device()
        gpu = {"bias_grad": np.zeros((2, 1), F32)}
        cuda = mock.MagicMock()
        cuda.memcpy_htod.side_effect = lambda name, arr: gpu.__setitem__(name, np.array(arr))
        cuda.memcpy_dtod.side_effect = lambda name, buf, nbytes: gpu.__setitem__(
            name, buf.data[:nbytes // 4].reshape(2, 1).copy())
        with switches(on), mock.patch("tensorlang.gpu_backward._get_device", return_value=device), \
                executor_module() as execution:
            h = make_harness(execution)
            graph = h.comp_graph = ComputationGraph()
            graph.grad_device = device
            graph.add_operation("matmul", "y", ["x", "w"], {})
            graph.add_operation("add", "z", ["y", "bias"], {})
            graph.add_operation("mse_loss", "loss", ["z", "target"], {})
            h.requires_grad_tensors = {"bias"}
            h._current_scale, h.dynamic_loss_scale = 1.0, False
            x, w, bias = np.full((2, 2), x_value, F32), np.ones((2, 1), F32), np.ones((2, 1), F32)
            with np.errstate(all="ignore"):
                z = x @ w + bias
                tensors = {"x": x, "w": w, "bias": bias, "y": x @ w, "z": z, "target": np.zeros((2, 1), F32),
                           "loss": np.asarray(np.mean(z ** 2), F32)}
                backward = {"type": "backward", "loss_tensor": "loss"}
                node = {"iterations": 1, "body": [backward], "_kernels": [], "_flat_items": [(None, backward)]}
                if site == "loop":
                    h._execute_for_loop(node, [], {}, None, {"bias_grad": "bias_grad"}, {}, tensors, Path("."), cuda)
                else:
                    h._execute_backward_pass("loss", tensors, {"bias_grad": "bias_grad"}, {}, Path("."), cuda)
        return tensors["bias_grad"], gpu["bias_grad"], device, cuda

    def test_the_gradient_buffer_is_filled_on_the_device(self):
        for site in ("loop", "top"):
            with self.subTest(site=site):
                host_value, host_gpu, _, _ = self.run_site(site, False)
                value, gpu, device, cuda = self.run_site(site, True)
                self.assertTrue(dg.is_gradient(value))
                self.assertEqual(cuda.memcpy_dtod.call_count, 1)
                self.assertEqual(cuda.memcpy_htod.call_count, 0)
                self.assertEqual(device.cuda.downloads, [])       # matmul reads y's gradient where it is
                self.assertEqual(gpu.tobytes(), host_gpu.tobytes())
                self.assertEqual(np.asarray(value).tobytes(), np.asarray(host_value).tobytes())

    def test_an_overflow_writes_zeros_without_a_download(self):
        for site in ("loop", "top"):
            with self.subTest(site=site):
                value, gpu, device, cuda = self.run_site(site, True, x_value=np.inf)
                np.testing.assert_array_equal(value, np.zeros((2, 1)))
                np.testing.assert_array_equal(gpu, np.zeros((2, 1)))
                self.assertEqual(cuda.memcpy_dtod.call_count, 0)
                self.assertEqual(device.cuda.downloads, [])       # matmul reads y's gradient where it is

    def test_writing_zeros_over_a_gradient_nothing_has_read_downloads_nothing(self):
        device = Device()
        with executor_module() as execution:
            h = make_harness(execution)
            graph = h.comp_graph = ComputationGraph()
            graph.requires_grad = {"w"}
            graph.gradients = {"w": dg.contribution(device, "w", np.ones(2, F32))}
            tensors = {}
            h._write_gradients({"w"}, 1.0, True, tensors, {}, {}, mock.MagicMock())
        np.testing.assert_array_equal(tensors["w_grad"], [0.0, 0.0])
        self.assertEqual(device.cuda.downloads, [])

    def test_release_and_resolve_leave_plain_arrays(self):
        value, _, device, _ = self.run_site("top", True)
        tensors, gradients = {"bias_grad": value}, {"bias": value}
        device_weights.resolve_all(tensors)
        dg.release(gradients)
        self.assertIs(type(tensors["bias_grad"]), np.ndarray)
        self.assertIs(type(gradients["bias"]), np.ndarray)


if __name__ == "__main__":
    unittest.main()
