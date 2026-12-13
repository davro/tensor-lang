"""The zero-filled gradients of a training step (v0.5.14).

The executor registered every tensor with autograd, which zero-filled a gradient for each `with grad` tensor, and then
emptied `gradients` before backward(), which fills its own. And tools/profile_backward_ops.py did not see the fills that
backward() makes through device_weights.zeros_for, for tensors whose host copy is a placeholder. No GPU is used.

    python3 -m unittest discover -s tests/python -v
"""
import re
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tensorlang import autograd, device_weights  # noqa: E402
from tensorlang.autograd import ComputationGraph  # noqa: E402
from test_loop_load import executor_module, make_harness  # noqa: E402
import test_profile_backward_ops as profile_tests  # noqa: E402


class ExecutorZeroFillTests(unittest.TestCase):
    def test_neither_backward_site_fills_a_gradient_it_then_throws_away(self):
        for site in ("loop", "top"):
            with self.subTest(site=site), executor_module() as execution:
                h = make_harness(execution)
                graph = h.comp_graph = ComputationGraph()
                graph.add_operation("matmul", "y", ["x", "w"], {})
                graph.add_operation("mse_loss", "loss", ["y", "target"], {})
                h.requires_grad_tensors = {"w"}
                x, w = np.ones((2, 2), np.float32), np.ones((2, 1), np.float32)
                tensors = {"x": x, "w": w, "y": x @ w, "target": np.zeros((2, 1), np.float32),
                           "loss": np.asarray(4.0, np.float32)}
                backward = {"type": "backward", "loss_tensor": "loss"}
                node = {"iterations": 1, "body": [backward], "_kernels": [], "_flat_items": [(None, backward)]}
                # every tensor here is a contiguous ndarray, so backward() itself never needs zeros_for
                with mock.patch.object(autograd, "zeros_for", wraps=autograd.zeros_for) as zeros:
                    if site == "loop":
                        h._execute_for_loop(node, [], {}, None, {}, {}, tensors, Path("."), mock.MagicMock())
                    else:
                        h._execute_backward_pass("loss", tensors, {}, {}, Path("."), mock.MagicMock())
                self.assertEqual(zeros.call_count, 0)
                self.assertIn("w", graph.requires_grad)
                np.testing.assert_allclose(tensors["w_grad"], [[4.0], [4.0]])

    def test_register_tensor_still_gives_a_zero_gradient_by_default(self):
        graph = ComputationGraph()
        graph.register_tensor("w", np.ones(3, np.float32), requires_grad=True)
        np.testing.assert_array_equal(graph.gradients["w"], np.zeros(3))


class ProfilerZeroFillTests(unittest.TestCase):
    run_tool = profile_tests.PhaseSplitTests.run_tool

    def test_the_fill_for_a_placeholder_is_counted(self):
        real = ComputationGraph.register_tensor

        def register(graph, name, value, *args, **kwargs):
            if name == "a":         # its values are not read: add needs only the shape
                value = device_weights.DeviceResident(name, value.shape, value.dtype, None, None)
            real(graph, name, value, *args, **kwargs)

        with mock.patch.object(ComputationGraph, "register_tensor", register):
            text = self.run_tool(scale=1.0)
        calls = int(re.search(r"\(np\.zeros\)\s+(\d+)", text).group(1))
        self.assertEqual(calls, 3 * 4)          # three timed passes, a gradient for each of a, b, c, d
        self.assertIs(device_weights.np, np)    # the patch is removed again


if __name__ == "__main__":
    unittest.main()
