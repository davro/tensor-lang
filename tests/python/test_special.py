"""Tests for tensorlang/special.py (the normal CDF used by the CPU gelu backward) and for the backward that uses it.

No GPU is used. The reference is `math.erf` / `math.erfc`, the functions the NumPy backward used before v0.5.11.

    python3 -m unittest discover -s tests/python -v
"""
import math
import os
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tensorlang import special  # noqa: E402
from tensorlang.autograd import ComputationGraph  # noqa: E402

SQRT2 = math.sqrt(2.0)
_erf = np.vectorize(math.erf)


def reference_cdf(x):
    """Phi(x) from erfc on the tail the value is in, so the reference itself has no cancellation. float64."""
    return np.array([0.5 * math.erfc(-float(v) / SQRT2) for v in np.ravel(x)]).reshape(np.shape(x))


def legacy_gelu_gradient(x):
    """The CPU backward as it was before v0.5.11: np.vectorize(math.erf) for the CDF, float32 pdf, float32 result."""
    cdf = (0.5 * (1.0 + _erf(x / np.sqrt(2.0)))).astype(np.float32)
    pdf = (np.exp(-0.5 * x * x) / np.sqrt(2.0 * np.pi)).astype(np.float32)
    return cdf + x * pdf


def gelu_gradient_through_the_graph(x, output_grad=None):
    """d sum(gelu(x)) / dx by the real ComputationGraph, with the GPU backward switched off."""
    x = np.asarray(x, dtype=np.float32)
    g = ComputationGraph()
    g.register_tensor("x", x.copy(), requires_grad=True)
    y = np.zeros_like(x)
    g.tensors.update({"y": y, "loss": np.asarray(0.0, dtype=np.float32)})
    g.add_operation("gelu", "y", ["x"], {})
    g.add_operation("sum", "loss", ["y"], {})
    env = {k: v for k, v in os.environ.items() if k != "TENSORLANG_GPU_BACKWARD"}
    with mock.patch.dict(os.environ, env, clear=True):
        g.backward("loss", scale=1.0)
    return g.gradients["x"]


class NormalCdfAccuracyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(0)
        cls.x = np.concatenate([np.linspace(-12.0, 12.0, 60001), rng.normal(0, 3, 20000)]).astype(np.float32)
        cls.got = special.normal_cdf(cls.x)
        cls.ref = reference_cdf(cls.x)

    def test_absolute_error_is_far_below_float32_resolution(self):
        self.assertLess(np.max(np.abs(self.got - self.ref)), 5e-15)

    def test_the_lower_tail_keeps_its_relative_accuracy(self):
        m = (self.x < 0) & (self.x > -8.4)                  # where Phi is still far above the underflow range
        self.assertLess(np.max(np.abs(self.got[m] - self.ref[m]) / self.ref[m]), 1e-13)

    def test_far_in_the_tails_the_error_is_negligible_and_the_value_is_exact_where_it_underflows(self):
        far = self.x < -8.4
        self.assertLess(np.max(np.abs(self.got[far] - self.ref[far])), 1e-18)
        self.assertEqual(float(special.normal_cdf(np.float32(-40.0))), 0.0)
        self.assertEqual(float(special.normal_cdf(np.float32(40.0))), 1.0)

    def test_phi_of_x_plus_phi_of_minus_x_is_one(self):
        self.assertLess(np.max(np.abs(special.normal_cdf(self.x) + special.normal_cdf(-self.x) - 1.0)), 2e-15)

    def test_it_is_monotonic_non_decreasing(self):
        grid = np.linspace(-10.0, 10.0, 200001)
        self.assertGreaterEqual(np.min(np.diff(special.normal_cdf(grid))), -1e-15)

    def test_it_agrees_with_the_erf_form_where_that_form_is_accurate(self):
        x = np.linspace(-5.0, 5.0, 20001).astype(np.float32)
        old = 0.5 * (1.0 + _erf(x / np.sqrt(2.0)))
        self.assertLess(np.max(np.abs(special.normal_cdf(x) - old)), 3e-15)


class NormalCdfEdgeCaseTests(unittest.TestCase):
    def test_special_values(self):
        x = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 1e30, -3e38], dtype=np.float32)
        with np.errstate(all="raise"):                       # no overflow, invalid or divide warnings anywhere
            got = special.normal_cdf(x)
        for v in got[:2]:                                    # Phi(0) is 0.5 to 1e-15, and exactly 0.5 as float32
            self.assertAlmostEqual(v, 0.5, delta=1e-15)
            self.assertEqual(np.float32(v), np.float32(0.5))
        self.assertEqual(got[2], 1.0)
        self.assertEqual(got[3], 0.0)
        self.assertTrue(np.isnan(got[4]))
        self.assertEqual(got[5], 1.0)
        self.assertEqual(got[6], 0.0)

    def test_float64_input_that_would_overflow_when_squared(self):
        with np.errstate(all="raise"):
            got = special.normal_cdf(np.array([1e200, -1e200]))
        self.assertEqual(list(got), [1.0, 0.0])

    def test_shapes_and_dtypes_are_accepted(self):
        for value in (0.5, [0.5, -1.0], np.ones((3, 4), np.float16), np.ones((2, 3, 4), np.float32), np.ones((0, 3))):
            with self.subTest(shape=np.shape(value)):
                got = special.normal_cdf(value)
                self.assertEqual(got.shape, np.shape(value))
                self.assertEqual(got.dtype, np.float64)

    def test_a_non_contiguous_view_gives_the_same_values(self):
        base = np.random.default_rng(1).normal(0, 2, (8, 9)).astype(np.float32)
        view = base[::2, 1::3]
        np.testing.assert_array_equal(special.normal_cdf(view), special.normal_cdf(np.ascontiguousarray(view)))

    def test_the_input_is_not_modified(self):
        x = np.random.default_rng(2).normal(0, 2, 1000)
        before = x.copy()
        special.normal_cdf(x)
        np.testing.assert_array_equal(x, before)

    def test_float16_input_is_widened_exactly(self):
        x = np.random.default_rng(3).normal(0, 2, 500).astype(np.float16)
        np.testing.assert_array_equal(special.normal_cdf(x), special.normal_cdf(x.astype(np.float64)))


class CoefficientTests(unittest.TestCase):
    def test_the_polynomial_reproduces_h_at_interior_points(self):
        a = special._coefficients()
        self.assertEqual(len(a), special._DEGREE + 1)
        for z in (0.0, 0.3, 1.0, 2.5, 4.0, 5.9, 6.0):
            t = 2.0 / (2.0 + z)
            u = (2.0 * t - (1.0 + special._T0)) / (1.0 - special._T0)
            h = 0.0
            for ai in a:
                h = h * u + ai
            self.assertAlmostEqual(h * t * math.exp(-z * z) / math.erfc(z), 1.0, delta=1e-13, msg=f"z={z}")

    def test_they_are_computed_once_and_deterministically(self):
        self.assertIs(special._coefficients(), special._coefficients())
        special._coefficients.cache_clear()
        again = special._coefficients()
        special._coefficients.cache_clear()
        self.assertEqual(again, special._coefficients())


class GeluBackwardTests(unittest.TestCase):
    def test_the_gradient_matches_the_pre_0_5_11_code_to_float32_rounding_or_better(self):
        x = np.random.default_rng(4).normal(0, 2, (64, 33)).astype(np.float32)
        new = gelu_gradient_through_the_graph(x)
        old = legacy_gelu_gradient(x)
        central = np.abs(x) < 5.0                            # where erf had no cancellation noise to lose
        np.testing.assert_array_equal(new[central], old[central])
        self.assertLess(np.max(np.abs(new - old)), 1e-14)

    def test_the_gradient_matches_a_float64_reference(self):
        x = np.random.default_rng(5).normal(0, 3, 5000).astype(np.float32)
        x64 = x.astype(np.float64)
        exact = reference_cdf(x) + x64 * np.exp(-0.5 * x64 * x64) / math.sqrt(2.0 * math.pi)
        got = gelu_gradient_through_the_graph(x).astype(np.float64)
        np.testing.assert_allclose(got, exact, rtol=2e-6, atol=1e-7)

    def test_the_output_gradient_is_applied(self):
        x = np.random.default_rng(6).normal(0, 1, (4, 5)).astype(np.float32)
        g = ComputationGraph()
        g.register_tensor("x", x.copy(), requires_grad=True)
        g.tensors.update({"y": x.copy(), "loss": np.asarray(0.0, dtype=np.float32)})
        g.add_operation("gelu", "y", ["x"], {})
        g.add_operation("mean", "loss", ["y"], {})
        with mock.patch.dict(os.environ, {"TENSORLANG_GPU_BACKWARD": "0"}):
            g.backward("loss", scale=1.0)
        np.testing.assert_allclose(g.gradients["x"] * x.size, gelu_gradient_through_the_graph(x), rtol=1e-6, atol=1e-9)

    def test_it_is_faster_than_the_per_element_erf_it_replaced(self):
        x = np.random.default_rng(7).normal(0, 2, 32768).astype(np.float32)

        def best(fn, repeats=7):
            fn()
            times = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                fn()
                times.append(time.perf_counter() - t0)
            return min(times)

        new = best(lambda: special.normal_cdf(x))
        old = best(lambda: 0.5 * (1.0 + _erf(x / np.sqrt(2.0))))
        self.assertLess(new, 0.7 * old, f"normal_cdf {new * 1e3:.2f} ms, np.vectorize(math.erf) {old * 1e3:.2f} ms")


if __name__ == "__main__":
    unittest.main()
