"""How far apart two single runs can be from the seed alone, given how much one run varies between seeds."""

from __future__ import annotations

import math
from functools import cache
from typing import Any, NamedTuple

from common import exact_decimal, within
from student_t import t_quantile

EXACT_MULTIPLIER = 2.0  # about 95% of normal noise when the standard deviation is known
LEVEL = 0.95


def largest_ratio_sd(runs: int | None) -> float:
    """The largest sample standard deviation that many values in [0, 1] can have: half of them at 0 and half at 1. Two
    runs, √½, when the number is not stated."""
    count = runs or 2
    half = count // 2
    return math.sqrt(half * (count - half) / (count * (count - 1)))


def ratio_sd_problem(sd: float, runs: int | None) -> str | None:
    """Why a standard deviation of values in [0, 1] is impossible, or None."""
    largest = largest_ratio_sd(runs)
    if exact_decimal(sd) <= exact_decimal(largest):
        return None
    return (f"above {largest:.4f} ({100 * largest:.2f} in percent), the largest that "
            f"{f'{runs} runs' if runs else 'any number of runs'} of a ratio in [0, 1] can give")


class SeedSd(NamedTuple):
    """A standard deviation between seeds and the number of runs it was estimated from, when that is stated."""

    sd: float
    runs: int | None = None


def stated_runs(entry: dict[str, Any]) -> int | None:
    """The seed_sd_runs of a baseline or setting. JSON lets a whole number be written as 3.0."""
    return int(entry["seed_sd_runs"]) if "seed_sd_runs" in entry else None


@cache
def seed_multiplier(runs: int | None) -> float:
    """How many standard deviations of a difference the limit spans. An estimate from a few runs is itself uncertain,
    which the t quantile covers (real-cases.md, section 26); without a stated number the estimate is taken as exact."""
    if runs is None:
        return EXACT_MULTIPLIER
    return max(EXACT_MULTIPLIER, t_quantile((1 + LEVEL) / 2, runs - 1))


def pair_seed_limit(a: SeedSd, b: SeedSd) -> float:
    """The limit for single runs of two setups: their difference varies with √(sd_a² + sd_b²). The smaller number of
    runs sets the multiplier: pooling the degrees of freedom lets too much noise through when the counts differ."""
    runs = min((seed.runs for seed in (a, b) if seed.runs is not None), default=None)
    return seed_multiplier(runs) * math.hypot(a.sd, b.sd)


def seed_spread(first: float, second: float, seed: SeedSd) -> tuple[float, bool]:
    """The limit for two single runs of one setup, and whether two values lie within it of each other."""
    limit = pair_seed_limit(seed, seed)
    return limit, within(first, second, limit)


def seed_basis(runs: int | None) -> str:
    """What a limit rests on, for the report."""
    return "seed_sd taken as exact, seed_sd_runs not stated" if runs is None else f"seed_sd from {runs} runs"
