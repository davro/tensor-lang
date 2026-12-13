"""TENSORLANG_GPU_BACKWARD_CHECK (tensorlang/operand_check.py): device operands against the host arrays the backward used.

No GPU: the "device" is a dict, pycuda is mocked, and gpu_backward.matmul_backward is replaced by the same formulas in NumPy.
The end-to-end tests drive the real executor's loop-body backward site and the real autograd.

    python3 -m unittest discover -s tests/python -v
"""
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tensorlang import gpu_backward, operand_check  # noqa: E402
from tensorlang.autograd import ComputationGraph  # noqa: E402
from test_loop_load import executor_module, make_harness  # noqa: E402

# the backward functions are mocked here, without the arguments that an exported TENSORLANG_DEVICE_GRADIENTS adds
ON = {operand_check.ENV: "1", gpu_backward.ENV: "1", "TENSORLANG_DEVICE_GRADIENTS": "0"}


def np_dtype(env, name):
    return np.dtype(np.float32)


def fake_cuda(device):
    cuda = mock.MagicMock()
    cuda.memcpy_dtoh.side_effect = lambda arr, name: np.copyto(arr, device[name].reshape(arr.shape))
    return cuda


class CompareTests(unittest.TestCase):
    def outcome(self, host, device, shape=(2, 2), cuda=None):
        env = {"a": {"shape": shape}}
        allocs = {"a": "a"} if device is not None else {}
        return operand_check.compare("a", host, env, allocs, np_dtype, cuda or fake_cuda({"a": device}))

    def test_each_outcome(self):
        a = np.arange(4, dtype=np.float32).reshape(2, 2)
        self.assertEqual(self.outcome(a, a.copy()), "match")
        self.assertEqual(self.outcome(a, a + 1), "differ")
        self.assertEqual(self.outcome(a, None), "no device buffer")
        self.assertEqual(self.outcome(a.astype(np.float64), a), "other layout")
        broken = mock.MagicMock()
        broken.memcpy_dtoh.side_effect = RuntimeError("bad pointer")
        self.assertEqual(self.outcome(a, a, cuda=broken), "read failed")

    def test_it_compares_bytes_in_row_major_order(self):
        a = np.arange(4, dtype=np.float32).reshape(2, 2)
        self.assertEqual(self.outcome(a.T, a.T.copy()), "match")       # a non-contiguous host view
        self.assertEqual(self.outcome(a.T, a), "differ")
        nan = np.full((2, 2), np.nan, np.float32)
        self.assertEqual(self.outcome(nan, nan.copy()), "match")
        self.assertEqual(self.outcome(np.zeros((2, 2), np.float32), -np.zeros((2, 2), np.float32)), "differ")

    def test_a_buffer_of_another_size_is_not_downloaded(self):
        cuda = mock.MagicMock()
        self.assertEqual(self.outcome(np.zeros((2, 2), np.float32), np.zeros(1), shape=(1,), cuda=cuda), "other layout")
        cuda.memcpy_dtoh.assert_not_called()


class ExecutorTests(unittest.TestCase):
    def setUp(self):
        operand_check.reset()
        self.addCleanup(operand_check.reset)
        for p in (mock.patch.object(operand_check, "_registered", True),          # no report at interpreter exit
                  mock.patch.object(gpu_backward, "matmul_backward",
                                    lambda a, b, og: (og @ b.swapaxes(-2, -1), a.swapaxes(-2, -1) @ og))):
            p.start()
            self.addCleanup(p.stop)

    def run_backward(self, environ, stale=()):
        """One loop-body backward of y = x @ w. Returns (w gradient, cuda). `stale`: names whose device copy differs."""
        with mock.patch.dict(os.environ, environ), executor_module() as execution:
            # switches exported in the shell are not part of the case (the matmul stand-in takes no `resident`)
            for key in (operand_check.ENV, gpu_backward.ENV, operand_check.REUSE_ENV, "TENSORLANG_DEVICE_WEIGHTS",
                        "TENSORLANG_DEVICE_GRADIENTS"):
                if key not in environ:
                    os.environ.pop(key, None)
            h = make_harness(execution)
            graph = h.comp_graph = ComputationGraph()
            graph.add_operation("matmul", "y", ["x", "w"], {})
            graph.add_operation("mse_loss", "loss", ["y", "target"], {})
            h.requires_grad_tensors, h._current_scale = {"w"}, 1.0
            x, w = np.full((2, 2), 2.0, np.float32), np.ones((2, 1), np.float32)
            y = x @ w
            tensors = {"x": x, "w": w, "y": y, "target": np.zeros((2, 1), np.float32),
                       "loss": np.asarray(np.mean(y ** 2), np.float32)}
            device = {n: v + 1 if n in stale else v.copy() for n, v in (("x", x), ("w", w))}
            env = {n: {"dtype": "f32", "shape": v.shape} for n, v in device.items()}
            cuda = fake_cuda(device)
            backward = {"type": "backward", "loss_tensor": "loss"}
            node = {"iterations": 1, "body": [backward], "_kernels": [], "_flat_items": [(None, backward)]}
            h._execute_for_loop(node, [], {}, None, {n: n for n in device}, env, tensors, Path("."), cuda)
            return tensors["w_grad"], cuda

    def test_current_buffers_are_reported_as_matching(self):
        self.run_backward(ON)
        self.assertEqual(operand_check.COUNTS, {("match", "matmul", "x"): 1, ("match", "matmul", "w"): 1})
        self.assertIn("2 operands checked: 2 match, 0 differ", operand_check.report())

    def test_a_stale_buffer_is_named_and_does_not_change_the_gradient(self):
        clean, _ = self.run_backward(ON)
        operand_check.reset()
        grad, _ = self.run_backward(ON, stale={"w"})
        np.testing.assert_array_equal(grad, clean)
        self.assertIn("differ: matmul operand 'w' (1 times)", operand_check.report())

    def test_the_gelu_operand_is_checked(self):
        seen = []
        graph = ComputationGraph()
        x = np.ones((2, 1), np.float32)
        graph.add_operation("gelu", "y", ["x"], {})
        graph.add_operation("mse_loss", "loss", ["y", "target"], {})
        graph.tensors.update({"x": x, "y": x.copy(), "target": np.zeros_like(x), "loss": np.asarray(1.0, np.float32)})
        graph.operand_check = lambda op, name, host: seen.append((op, name))
        with mock.patch.dict(os.environ, ON), mock.patch.object(gpu_backward, "gelu_backward", lambda x, og: og):
            graph.backward("loss")
        self.assertEqual(seen, [("gelu", "x")])

    def test_off_by_default_nothing_is_downloaded(self):
        _, cuda = self.run_backward({gpu_backward.ENV: "1"})
        cuda.memcpy_dtoh.assert_not_called()
        self.assertEqual(operand_check.COUNTS, {})

    def test_without_the_gpu_backward_the_report_says_so(self):
        with mock.patch.dict(os.environ, {operand_check.ENV: "1", gpu_backward.ENV: "0"}):
            self.assertIsNone(operand_check.arm({}, {}, np_dtype, mock.MagicMock()))
            self.assertIn("the GPU backward is off", operand_check.report())


if __name__ == "__main__":
    unittest.main()
