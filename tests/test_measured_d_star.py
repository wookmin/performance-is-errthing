from __future__ import annotations

import math
from typing import ClassVar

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
        value, reason, gain = measured_d_star(_runs({513: [0.70, 0.71], 1027: [0.75, 0.76]}), 0.01)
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
        assert reason is not None and "below 1000 images, if the gain per doubling does not grow again" in reason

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

    def test_the_spread_is_pooled_over_every_repeated_scale(self) -> None:
        _, _, gain = measured_d_star(_runs({250: [0.60, 0.62, 0.64], 500: [0.70, 0.71], 1000: [0.80, 0.81]}), 0.01)
        pooled = (2 * 0.0004 + 1 * 0.00005 + 1 * 0.00005) / 4
        half = 100 * 2.131847 * math.sqrt(pooled * (1 / 2 + 1 / 2))
        assert gain is not None and gain["runs"] == {"from": 2, "to": 2}
        assert gain["interval"] == pytest.approx({"level": 0.9, "lower": 10 - half, "upper": 10 + half}, abs=1e-4)

    def test_a_scale_with_one_run_adds_nothing_to_the_spread(self) -> None:
        repeated = {500: [0.70, 0.71], 1000: [0.80, 0.81]}
        assert measured_d_star(_runs({250: [0.60], **repeated}), 0.01) == measured_d_star(_runs(repeated), 0.01)

    def test_a_spread_small_by_chance_at_the_two_scales_does_not_settle_d_star(self) -> None:
        top = {256: [0.7201, 0.7206], 513: [0.7243, 0.7249]}
        assert measured_d_star(_runs(top), 0.01)[0] == {"less_than": 513}
        value, reason, _ = measured_d_star(_runs({64: [0.66, 0.68], 128: [0.69, 0.70], **top}), 0.01)
        assert value is None and "contains epsilon" in reason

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


class TestShrinkingGains:
    """Rule M assumes the gain per doubling shrinks as data grows; measured scale pairs that contradict each other under
    that assumption leave D* undetermined rather than letting the largest doubling override them."""

    REVIEW: ClassVar[dict[int, float]] = {40: 0.485, 60: 0.4975, 80: 0.500, 120: 0.5085, 160: 0.509, 200: 0.514}

    def _runs(self, means: dict[int, float], spread: float = 0.0001) -> list[ScalingRun]:
        return _runs({images: [mean - spread / 2, mean + spread / 2] for images, mean in means.items()})

    def test_an_exact_doubling_below_epsilon_vetoes_a_wider_one_above_it(self) -> None:
        value, reason, gain = measured_d_star(self._runs(self.REVIEW), 0.01)
        assert value is None
        assert reason.startswith("undetermined_d_star: ")
        assert "doubling from 160 to 200 images gained 1.55pp" in reason and "do not shrink" in reason
        assert "while doubling from 60 to 80 images gained 0.60pp" in reason
        assert gain is not None and (gain["from_images"], gain["to_images"]) == (80, 200)

    def test_without_the_contradicting_scales_the_statement_stands(self) -> None:
        means = {k: v for k, v in self.REVIEW.items() if k in (40, 80, 200)}
        assert measured_d_star(self._runs(means), 0.01)[0] == {"greater_than": 80}

    def test_shrinking_gains_at_every_scale_keep_the_statement(self) -> None:
        means = {images: 0.6 - 2 * images ** -0.5 for images in (40, 80, 120, 160, 200)}
        assert measured_d_star(self._runs(means), 0.01)[0] == {"greater_than": 80}

    def test_a_single_run_scale_takes_no_part(self) -> None:
        runs = self._runs({k: v for k, v in self.REVIEW.items() if k in (40, 80, 200)}) + [_run(160, 0, 0.509)]
        assert measured_d_star(runs, 0.01)[0] == {"greater_than": 80}

    @pytest.mark.parametrize(("means", "spreads", "start"), [
        ({25: 0.500, 50: 0.501, 100: 0.502, 200: 0.520}, (0.0001, 0.0001, 0.0001, 0.005), 100),
        ({40: 0.470, 80: 0.500, 160: 0.504, 200: 0.524}, (0.00005, 0.00005, 0.00005, 0.006), 80)])
    def test_the_statement_itself_takes_part(self, means: dict[int, float], spreads: tuple[float, ...],
                                             start: int) -> None:
        """The largest doubling lies above epsilon with the pooled spread but not with that of its own two scales, so
        only the statement contradicts the smaller scales."""
        runs = _runs({images: [mean - spread, mean + spread] for (images, mean), spread in zip(means.items(), spreads)})
        value, reason, gain = measured_d_star(runs, 0.01)
        assert gain is not None and gain["from_images"] == start and gain["interval"]["lower"] > 1
        assert value is None and f"doubling from {start} to 200 images" in reason and "do not shrink" in reason


class TestEpsilonBoundary:
    @pytest.mark.parametrize(("means", "epsilon"), [((0.500, 0.509), 0.009), ((0.500, 0.535), 0.035),
                                                    ((0.500, 0.510), 0.01)])
    def test_a_gain_equal_to_epsilon_is_undetermined(self, means: tuple[float, float], epsilon: float) -> None:
        runs = _runs({100: [means[0], means[0]], 200: [means[1], means[1]]})
        value, reason, _ = measured_d_star(runs, epsilon)
        assert value is None and "contains epsilon" in reason
