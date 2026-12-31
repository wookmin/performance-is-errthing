"""Student t quantiles without scipy: the regularized incomplete beta by continued fraction, inverted by bisection."""

from __future__ import annotations

import math

CONTINUED_FRACTION_TERMS = 300
CONTINUED_FRACTION_TOLERANCE = 1e-15
BISECTION_STEPS = 200
FIRST_UPPER_BOUND = 8.0


def _continued_fraction(a: float, b: float, x: float) -> float:
    total, previous = a + b, a - 1
    c, d = 1.0, 1 / (1 - total * x / (a + 1))
    h = d
    for m in range(1, CONTINUED_FRACTION_TERMS):
        step = 2 * m
        for numerator in (m * (b - m) * x / ((previous + step) * (a + step)),
                          -(a + m) * (total + m) * x / ((a + step) * (a + 1 + step))):
            d = 1 / (1 + numerator * d)
            c = 1 + numerator / c
            h *= d * c
        if abs(d * c - 1) < CONTINUED_FRACTION_TOLERANCE:
            break
    return h


def _incomplete_beta(a: float, b: float, x: float) -> float:
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x))
    if x < (a + 1) / (a + b + 2):
        return front * _continued_fraction(a, b, x) / a
    return 1 - front * _continued_fraction(b, a, 1 - x) / b


def _cdf(t: float, dof: int) -> float:
    tail = 0.5 * _incomplete_beta(dof / 2, 0.5, dof / (dof + t * t))
    return 1 - tail if t >= 0 else tail


def t_quantile(probability: float, dof: int) -> float:
    """The t quantile for probability in (0.5, 1) with dof >= 1 degrees of freedom."""
    low, high = 0.0, FIRST_UPPER_BOUND
    while _cdf(high, dof) < probability:
        low, high = high, 2 * high
    for _ in range(BISECTION_STEPS):
        middle = (low + high) / 2
        low, high = (middle, high) if _cdf(middle, dof) < probability else (low, middle)
    return (low + high) / 2
