from __future__ import annotations

import math

import pytest
from scaling_fit import ScalingRun, d_star_value, measured_d_star
from student_t import t_quantile


def _run(images: int, seed: int, value: float) -> ScalingRun:
    return ScalingRun(results=f"runs/n{images}_s{seed}/results.csv", images=images, subset=f"n{images}", seed=seed,
                      value=value, best_epoch=10, last_epoch=30, split_hash="sha256:x", evaluator=None, missing=(),
                      conditions={})


def _runs(values: dict[int, list[float]]) -> list[ScalingRun]:
    return [_run(images, seed, value) for images, series in values.items() for seed, value in enumerate(series)]


class TestTQuantile:
    @pytest.mark.parametrize(("dof", "table"), [(1, 6.313752), (2, 2.919986), (3, 2.353363), (5, 2.015048),
                                                (18, 1.734064), (30, 1.697261)])
    def test_matches_the_table(self, dof: int, table: float) -> None:
        assert t_quantile(0.95, dof) == pytest.approx(table, abs=1e-6)


class TestMeasuredDStar:
    def test_a_doubling_that_still_gains_more_than_epsilon_puts_d_star_above_its_start(self) -> None:
        value, reason, gain = measured_d_star(_runs({256: [0.65, 0.66], 513: [0.70, 0.71], 1027: [0.75, 0.76]}), 0.01)
        assert value == {"greater_than": 513}
        assert gain is not None
        assert (gain["from_images"], gain["to_images"], gain["runs"]) == (513, 1027, {"from": 2, "to": 2})
        doublings = math.log2(1027 / 513)
        assert gain["value_pp"] == pytest.approx(5 / doublings, abs=1e-4)
        half = 100 * 2.919986 * math.sqrt(0.00005) / doublings
        assert gain["interval"] == pytest.approx({"level": 0.9, "lower": 5 / doublings - half,
                                                  "upper": 5 / doublings + half}, abs=1e-4)
        assert reason is not None and "above 513 images" in reason

    def test_a_doubling_that_gains_less_than_epsilon_puts_d_star_below_its_end(self) -> None:
        value, reason, _ = measured_d_star(_runs({500: [0.700, 0.701], 1000: [0.702, 0.703]}), 0.01)
        assert value == {"less_than": 1000}
        assert reason is not None and "below 1000 images" in reason

    def test_an_interval_that_contains_epsilon_leaves_d_star_undetermined(self) -> None:
        value, reason, gain = measured_d_star(_runs({500: [0.70, 0.72], 1000: [0.71, 0.73]}), 0.01)
        assert value is None
        assert gain is not None and gain["value_pp"] == pytest.approx(1.0)
        assert reason is not None and reason.startswith("undetermined_d_star: ")
        assert "1.00pp" in reason

    def test_one_run_at_the_largest_scale_gives_no_statement(self) -> None:
        value, reason, gain = measured_d_star(_runs({500: [0.70, 0.71], 1000: [0.80]}), 0.01)
        assert (value, gain) == (None, None)
        assert reason is not None and reason.startswith("undetermined_d_star: ") and "at least 2 runs" in reason

    def test_no_scale_at_most_half_the_largest_gives_no_statement(self) -> None:
        value, reason, gain = measured_d_star(_runs({800: [0.70, 0.71], 1000: [0.80, 0.81]}), 0.01)
        assert (value, gain) == (None, None)
        assert reason is not None and "at most half" in reason

    def test_the_start_is_the_largest_scale_at_most_half_the_largest(self) -> None:
        runs = _runs({256: [0.60, 0.61], 514: [0.70, 0.71], 1027: [0.75, 0.76]})
        _, _, gain = measured_d_star(runs, 0.01)
        assert gain is not None and gain["from_images"] == 256

    def test_unequal_run_counts_pool_the_spread(self) -> None:
        _, _, gain = measured_d_star(_runs({500: [0.70, 0.71, 0.72], 1000: [0.80, 0.81]}), 0.01)
        pooled = (2 * 0.0001 + 1 * 0.00005) / 3
        half = 100 * 2.353363 * math.sqrt(pooled * (1 / 3 + 1 / 2))
        assert gain is not None
        assert gain["value_pp"] == pytest.approx(9.5, abs=1e-4)
        assert gain["interval"]["lower"] == pytest.approx(9.5 - half, abs=1e-4)

    def test_identical_repeats_give_a_point_interval(self) -> None:
        value, _, gain = measured_d_star(_runs({500: [0.70, 0.70], 1000: [0.75, 0.75]}), 0.01)
        assert value == {"greater_than": 500}
        assert gain is not None and gain["interval"]["lower"] == gain["interval"]["upper"] == pytest.approx(5.0)


class TestFittedDStarRange:
    """The fitted D* is no longer shown, but the saturation-point ranking still leaves out a curve whose D* is
    outside the supported range."""

    def test_beyond_the_range_is_a_lower_bound(self) -> None:
        value, reason = d_star_value(1000.0, 40, 200, 4)
        assert value == {"greater_than": 800} and reason is not None

    def test_below_the_smallest_scale_is_an_upper_bound(self) -> None:
        value, reason = d_star_value(30.0, 40, 200, 4)
        assert value == {"less_than": 40} and reason is not None and "smallest" in reason

    def test_inside_the_range_is_a_count(self) -> None:
        assert d_star_value(137.4, 40, 200, 4) == (137, None)
