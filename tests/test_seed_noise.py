"""The limit for a difference the seed alone can explain, with and without the number of runs behind seed_sd."""

from __future__ import annotations

import math

import pytest
from seed_noise import SeedSd, pair_seed_limit, seed_basis, seed_spread


@pytest.mark.parametrize(("runs", "t"), [(2, 12.7062), (3, 4.3027), (4, 3.1824), (5, 2.7764), (10, 2.2622), (30, 2.0452)])
def test_the_limit_widens_with_the_t_quantile_of_the_runs_behind_seed_sd(runs: int, t: float) -> None:
    limit, _ = seed_spread(0.5, 0.5, SeedSd(0.01, runs))
    assert limit == pytest.approx(math.sqrt(2) * t * 0.01, rel=1e-4)


@pytest.mark.parametrize("runs", [None, 62, 1000])
def test_the_limit_is_never_below_twice_the_spread_of_a_difference(runs: int | None) -> None:
    # t falls below 2 from 62 runs on; many runs give the limit used when the number is not stated
    assert seed_spread(0.5, 0.5, SeedSd(0.01, runs))[0] == pytest.approx(2 * math.sqrt(2) * 0.01, rel=1e-12)


def test_a_difference_can_be_within_the_limit_only_because_the_runs_were_few() -> None:
    assert seed_spread(0.55, 0.50, SeedSd(0.01))[1] is False
    assert seed_spread(0.55, 0.50, SeedSd(0.01, 3))[1] is True


@pytest.mark.parametrize(("runs_a", "runs_b", "t"), [
    (None, None, 2.0), (3, None, 4.3027), (None, 3, 4.3027), (3, 10, 4.3027), (10, 3, 4.3027), (10, 10, 2.2622)])
def test_a_pair_takes_the_smaller_number_of_runs(runs_a: int | None, runs_b: int | None, t: float) -> None:
    # pooling the degrees of freedom instead lets 11.8% of normal noise through with 10 and 2 runs
    assert pair_seed_limit(SeedSd(0.03, runs_a), SeedSd(0.04, runs_b)) == pytest.approx(t * 0.05, rel=1e-4)


def test_the_basis_names_the_runs_or_the_assumption() -> None:
    assert seed_basis(3) == "seed_sd from 3 runs"
    assert seed_basis(None) == "seed_sd taken as exact, seed_sd_runs not stated"
