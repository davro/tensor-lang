"""Special functions in pure NumPy (no SciPy), accurate to about 1e-15 in float64. Standard library and NumPy only.

The CPU backward of `gelu` needs the normal CDF of every element. It used `np.vectorize(math.erf)`, which calls Python
once per element (13 ms for 32K elements). `normal_cdf` does the same job with a few dozen NumPy passes over the array.

Method. For z >= 0, erfc(z) = t * h(t) * exp(-z*z) with t = 2 / (2 + z), and h(t) = erfc(z) * exp(z*z) / t is a smooth
function of t on (0, 1], so a Chebyshev interpolant of h is accurate with few terms: degree 17 on t in [1/4, 1], which is
z in [0, 6]. Above z = 6, erfc(z) is 2e-17 and erf(z) is exactly 1.0 in double precision, so the fit stops there.
The interpolant's coefficients are computed the first time they are needed, from `math.erfc` at 18 Chebyshev nodes, so
there is no table of constants to trust or to keep in step with anything.

The CDF itself is computed from erfc on the side of the tail the input is on (0.5 * erfc(-z) below zero, 1 - 0.5 * erfc(z)
above), so there is no `1 + erf(x)` cancellation: a negative tail keeps its relative accuracy, where the erf form lost it
to the 1e-16 rounding of erf. Measured against `math.erfc` (tests/python/test_special.py): relative error of the lower tail
under 1e-13 up to x = -8.4, absolute error under 5e-15 everywhere.
"""
import functools
import math

import numpy as np

_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_ZMAX = 6.0                                   # the fit covers z in [0, 6]; see normal_cdf for what happens beyond
_T0 = 2.0 / (2.0 + _ZMAX)                     # t at z = _ZMAX: the fit covers t in [_T0, 1]
_DEGREE = 17


@functools.lru_cache(maxsize=None)
def _coefficients():
    """Coefficients of h(t) as a polynomial in u = (2t - 1 - _T0) / (1 - _T0), highest power first (for Horner).

    h is interpolated at 18 Chebyshev nodes, then converted to powers of u (the conversion is exact algebra, and
    harmless here: the largest coefficient is 0.6, so Horner is as accurate as the Chebyshev form)."""
    n = _DEGREE + 1
    theta = (np.arange(n) + 0.5) * np.pi / n                     # Chebyshev nodes cos(theta) on [-1, 1]
    t = 0.5 * (np.cos(theta) * (1.0 - _T0) + (1.0 + _T0))
    z = 2.0 / t - 2.0
    h = np.array([math.erfc(zi) * math.exp(zi * zi) / ti for zi, ti in zip(z, t)])
    cheb = np.array([(2.0 / n) * float(np.sum(h * np.cos(j * theta))) for j in range(n)])
    cheb[0] *= 0.5                                               # f = c0/2 + sum c_j T_j
    return tuple(float(a) for a in np.polynomial.chebyshev.cheb2poly(cheb)[::-1])


def normal_cdf(x):
    """Phi(x) = 0.5 * (1 + erf(x / sqrt(2))) as a float64 array with the shape of x (any float dtype, or lists).

    NaN stays NaN; -inf gives 0 and +inf gives 1. For |x| beyond 8.5 (z > 6) the polynomial is held at its z = 6 value
    and multiplied by the true exp(-z*z), which decays to 0: the error there is under 1e-20, and exp underflows to an
    exact 0 from |x| of about 38."""
    x = np.asarray(x, dtype=np.float64)
    shape = x.shape
    x = x.reshape(-1)                                            # a flat copy: contiguous whatever the input's strides
    a = _coefficients()

    z = np.abs(x)
    z *= _INV_SQRT2
    np.minimum(z, _ZMAX, out=z)                                  # keeps the fit in its domain; NaN stays NaN
    z += 2.0
    t = np.divide(2.0, z, out=z)                                 # t = 2 / (2 + z), in [_T0, 1]
    u = t * (2.0 / (1.0 - _T0))
    u -= (1.0 + _T0) / (1.0 - _T0)                               # u in [-1, 1]

    h = np.full_like(u, a[0])                                    # Horner, two passes per term
    for ai in a[1:]:
        h *= u
        h += ai

    with np.errstate(over="ignore", under="ignore"):             # exp underflowing to 0 is the intended tail
        e = x * x                                                # exact for float32 input
        e *= -0.5
        np.exp(e, out=e)                                         # exp(-z*z)
        e *= h
        e *= t                                                   # erfc(|x| / sqrt(2))

    upper = (x >= 0).astype(np.float64)                          # 1 on the upper side, 0 below
    # upper side: 1 - erfc/2; lower side: erfc/2. Each tail is computed from erfc, so neither cancels.
    cdf = 0.5 - upper
    cdf *= e
    cdf += upper
    return cdf.reshape(shape)
