"""On an overflow every gradient that would have been written is written as zeros (v0.5.12).

Before, nothing was written, so a hand-written update `w = minus(w, mult(lr, w_grad))` ran on the previous iteration's
gradient. Both backward sites of the real executor are driven here, with the real autograd and pycuda mocked; the "GPU" is a
dict that records what is copied to it. No GPU is used.

    python3 -m unittest discover -s tests/python -v
"""
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tensorlang.autograd import ComputationGraph  # noqa: E402
from test_loop_load import executor_module, make_harness  # noqa: E402

SCALE = 64.0


class OverflowGradientTests(unittest.TestCase):
    def run_passes(self, site, inputs, dtype=np.float32):
        """One backward pass per entry of `inputs` (the value of x) on y = x @ w, mse against zero.

        Returns for each pass (w_grad on the "GPU", harness)."""
        results = []
        with executor_module() as execution:
            h = make_harness(execution)
            graph = h.comp_graph = ComputationGraph()
            graph.add_operation("matmul", "y", ["x", "w"], {})
            graph.add_operation("mse_loss", "loss", ["y", "target"], {})
            h.requires_grad_tensors = {"w"}
            h._current_scale, h.dynamic_loss_scale, h.loss_scale_patience = SCALE, True, 1000

            gpu = {"w_grad": np.zeros((2, 1), dtype)}                 # zero-filled at compile time
            cuda = mock.MagicMock()
            cuda.memcpy_htod.side_effect = lambda name, arr: gpu.__setitem__(name, np.array(arr))
            cuda.memcpy_dtoh.side_effect = lambda arr, name: np.copyto(arr, gpu[name])
            gpu_allocs, env, tensors = {"w_grad": "w_grad"}, {}, {}
            backward = {"type": "backward", "loss_tensor": "loss"}
            node = {"iterations": 1, "body": [backward], "_kernels": [], "_flat_items": [(None, backward)]}

            for value in inputs:
                x = np.full((2, 2), value, dtype)
                w = np.ones((2, 1), dtype)
                with np.errstate(all="ignore"):
                    y = x @ w
                    loss = np.asarray(np.mean(y ** 2), dtype)
                tensors.update({"x": x, "w": w, "y": y, "target": np.zeros((2, 1), dtype), "loss": loss})
                with np.errstate(all="ignore"):
                    if site == "loop":
                        h._execute_for_loop(node, [], {}, None, gpu_allocs, env, tensors, Path("."), cuda)
                    else:
                        h._execute_backward_pass("loss", tensors, gpu_allocs, env, Path("."), cuda)
                np.testing.assert_array_equal(tensors["w_grad"], gpu["w_grad"])      # host and device agree
                results.append((gpu["w_grad"].copy(), h._skip_optimizer, h._current_scale, dict(env["w_grad"])))
        return results

    def test_a_good_pass_writes_the_unscaled_gradient(self):
        for site in ("loop", "top"):
            with self.subTest(site=site):
                (grad, skip, scale, _), = self.run_passes(site, [1.0])
                np.testing.assert_allclose(grad, [[4.0], [4.0]])    # mean of (x @ w)^2 over 2 rows, x = 1
                self.assertEqual((skip, scale), (False, SCALE))

    def test_an_overflow_replaces_the_previous_gradient_with_zeros(self):
        for site in ("loop", "top"):
            for dtype, name in ((np.float32, "f32"), (np.float16, "f16")):
                with self.subTest(site=site, dtype=name):
                    good, bad = self.run_passes(site, [1.0, np.inf], dtype)
                    self.assertTrue(good[0].any())
                    np.testing.assert_array_equal(bad[0], np.zeros((2, 1)))
                    self.assertEqual(bad[0].dtype, dtype)
                    self.assertEqual(bad[3], {"dtype": name, "shape": (2, 1)})
                    self.assertEqual((bad[1], bad[2]), (True, SCALE / 2))

    def test_a_first_pass_that_overflows_writes_zeros_and_the_next_one_recovers(self):
        for site in ("loop", "top"):
            with self.subTest(site=site):
                bad, good = self.run_passes(site, [np.inf, 1.0])
                np.testing.assert_array_equal(bad[0], np.zeros((2, 1)))
                np.testing.assert_allclose(good[0], [[4.0], [4.0]])
                self.assertEqual((good[1], good[2]), (False, SCALE / 2))

    def test_a_gradient_the_pass_does_not_reach_survives_an_overflow(self):
        with executor_module() as execution:
            h = make_harness(execution)
            graph = h.comp_graph = ComputationGraph()
            graph.requires_grad = {"w", "v"}
            graph.gradients = {"w": np.array([np.inf], np.float32), "v": np.zeros(1, np.float32)}
            graph.grads_written = {"v"}
            tensors = {"v_grad": np.array([3.0], np.float32)}
            h._write_gradients({"w"}, SCALE, True, tensors, {}, {}, mock.MagicMock())
            np.testing.assert_array_equal(tensors["v_grad"], [3.0])
            np.testing.assert_array_equal(tensors["w_grad"], [0.0])
            self.assertEqual(graph.grads_written, {"w", "v"})


if __name__ == "__main__":
    unittest.main()
