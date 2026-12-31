"""A number shown next to the limit it was judged by never reads as the opposite verdict: rounding +0.6420pp to +0.6pp
beside a limit of ±0.64pp said that the smaller number was beyond the larger one."""

from __future__ import annotations

import math
import random
import re
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from common import agreeing, exact_decimal, significant
from generate_report import _target_row, render_markdown
from scaling_rules import saturation_observations, scaling_observations
from test_diagnostic_evidence import _report as _diagnose
from test_diagnostic_evidence import _with
from test_environment_best import DEVICE, _accuracy, _setting, _write
from test_environment_best import _report as _deploy
from test_evaluations import _baseline, _inspect, _record
from test_evaluations import _write as _write_evaluations


class TestAgreeing:
    def test_digits_are_added_only_when_the_text_would_contradict_the_verdict(self) -> None:
        def beyond(value: Any, limit: Any) -> bool:
            return value > limit

        assert agreeing(beyond, (1.6, 1.98), (1, 2)) == ["1.6", "1.98"]
        assert agreeing(beyond, (0.642, 0.6392), (1, 2)) == ["0.642", "0.639"]
        assert agreeing(beyond, (0.5, 0.5), (1, 1)) == ["0.5", "0.5"]

    @pytest.mark.parametrize("show", [None, significant])
    def test_random_pairs_never_contradict(self, show: Any) -> None:
        rng = random.Random(0)
        for _ in range(3000):
            limit = rng.choice([1e-6, 0.01, 1.0, 300.0]) * rng.random()
            value = limit * (1 + rng.choice([0, 1e-7, 1e-4, 1e-2]) * rng.uniform(-1, 1))
            texts = agreeing(lambda v, x: v > x, (value, limit), (1, 2), *([show] if show else []))
            assert (Decimal(texts[0]) > Decimal(texts[1])) == (exact_decimal(value) > exact_decimal(limit)), (value, limit)


def _numbers(text: str, pattern: str) -> tuple[float, ...]:
    found = re.search(pattern, text)
    assert found, text
    return tuple(float(number) for number in found.groups())


@pytest.mark.parametrize("gap", [0.0058, 0.0064, 0.0066, 0.00636, 0.0072])
@pytest.mark.parametrize("sd", [0.00226, 0.00227, 0.00225])
def test_a_gap_and_its_seed_spread(tmp_path: Path, gap: float, sd: float) -> None:
    record = _record(metrics=[{"metric_id": "top1_accuracy", "raw_value": 0.5 + gap}])
    text = render_markdown(_inspect(_write_evaluations(tmp_path, [record], [_baseline(raw_value=0.5, seed_sd=sd)])))
    shown, limit = _numbers(text, r"gap \+([\d.]+)pp.*?seed spread \(±([\d.]+)pp")
    assert (shown > limit) == (gap > 2 * math.sqrt(2) * sd) == ("beyond the seed spread" in text)


@pytest.mark.parametrize("gap", [0.0064, 0.0065, 0.0066])
def test_a_ranked_setting_and_its_seed_spread(tmp_path: Path, gap: float) -> None:
    records = [_accuracy("a", 0.5), _accuracy("b", 0.5 - gap)]
    settings = [_setting("a", "a") | {"seed_sd": 0.0023}, _setting("b", "b") | {"seed_sd": 0.0023}]
    text = render_markdown(_deploy(_write(tmp_path, records, settings, constraints=[])))
    if gap <= 2 * math.hypot(0.0023, 0.0023):
        shown, limit = _numbers(text, r"\(−([\d.]+)pp, within the seed spread of the best \(±([\d.]+)pp")
        assert shown <= limit


@pytest.mark.parametrize(("value", "limit", "shown"), [
    (0.4032, 0.4034, "| 40.3% fail |"), (0.40336, 0.4034, "| 40.3% fail |"),
    (0.40344, 0.4034, "| 40.34% pass |"), (0.40299, 0.403, "| 40.299% fail |"), (0.403, 0.403, "| 40.3% pass |"),
    (0.41, 0.4034, "| 41.0% pass |")])
def test_a_constraint_shows_its_limit_as_declared_and_a_value_on_the_right_side(tmp_path: Path, value: float,
                                                                                limit: float, shown: str) -> None:
    record = _accuracy("a", value)
    record["conditions"]["device"] = DEVICE
    text = render_markdown(_deploy(_write(tmp_path, [record], [_setting("a", "a", "a")],
                                          constraints=[{"metric_id": "box_map50_95", "limit": limit}])))
    assert shown in text and f"box_map50_95 ≥ {100 * limit:.4g}%" in text


def test_a_latency_just_over_its_limit(tmp_path: Path) -> None:
    record = _accuracy("a", 0.4)
    record["metrics"].append({"metric_id": "latency_p95", "raw_value": 50.0000004})
    record["conditions"] |= {"device": DEVICE, "batch_size": 1, "includes_pre_post": True}
    text = render_markdown(_deploy(_write(tmp_path, [record], [_setting("a", "a", "a")],
                                          constraints=[{"metric_id": "latency_p95", "limit": 50}])))
    assert "| 50.0000004 ms fail |" in text


@pytest.mark.parametrize(("last", "tolerance"), [(0.4946, 0.005), (0.4954, 0.005), (0.495, 0.005), (0.4946, 0.0054)])
def test_a_degradation_and_its_tolerance(tmp_path: Path, last: float, tolerance: float) -> None:
    def record(name: str, step: int, value: float) -> dict[str, Any]:
        return _record(evaluation_id=name, metrics=[{"metric_id": "top1_accuracy", "raw_value": value}],
                       training_run="run", step={"value": step, "unit": "epoch"})

    root = _write_evaluations(tmp_path, [record("a", 1, 0.5), record("b", 2, last)],
                              diagnostics=[{"metric_id": "top1_accuracy", "degradation_tolerance": tolerance}])
    [result] = [d for d in _inspect(root)["evaluations"]["diagnostics"]
                if d["rule"] == "performance_degradation"]
    drop, limit = _numbers(result["fact"], r"([\d.]+)pp worse than .*tolerance ([\d.]+)pp")
    assert (result["status"] == "observed") == (drop > limit)


@pytest.mark.parametrize(("verdict", "drop", "limit"), [("decline", 0.6421, 0.6409), ("within_spread", 0.6419, 0.6421),
                                                        ("not_judged", 0.5004, 0.5)])
def test_a_drop_between_scales_and_its_limit(verdict: str, drop: float, limit: float) -> None:
    [found] = scaling_observations({"metric_id": "box_map50_95", "points": [], "decline": {
        "images": 200, "reference_images": 100, "drop_pp": drop, "tolerance_pp": limit, "verdict": verdict}})
    shown, beside = _numbers(found["fact"], r"is ([\d.]+)pp below.*?([\d.]+)pp")
    assert (shown > beside) == (drop > limit)


@pytest.mark.parametrize(("target", "relation"), [(0.60041, "above_asymptote_interval"), (0.5999, "within_asymptote_interval"),
                                                  (0.49996, "below_asymptote_interval")])
def test_a_target_and_the_interval_of_the_asymptote(target: float, relation: str) -> None:
    interval = {"level": 0.9, "lower": 0.5, "upper": 0.6}
    text = _target_row({"value": target, "relation": relation, "asymptote_interval": interval, "reached": None})
    shown = _numbers(text, r"Target ([\d.]+)%")[0]
    side = "above" if shown > 60 else "below" if shown < 50 else "within"
    assert relation.startswith(side)


def test_a_run_below_the_curves_interval() -> None:
    bar = {"below_scaling_curve": True, "metric_id": "box_map50_95", "observed": {"value": 0.44996, "images": 100},
           "curve_at_observed": {"value": 0.46, "interval": {"level": 0.9, "lower": 0.45, "upper": 0.47}}}
    [found] = saturation_observations({"saturation": bar})
    shown, lower = _numbers(found["fact"], r"\(([\d.]+)%\).*: ([\d.]+)–")
    assert shown < lower


@pytest.mark.parametrize("offset", [1e-3, 0.1, 1.0])
def test_a_gap_between_nearly_equal_errors_is_not_shown_as_zero(tmp_path: Path, offset: float) -> None:
    """RMSE − MAE of errors 1e6 and 1e6 + d is d² / 8e6, far below the last digit of the RMSE itself."""
    errors = [1e6, 1e6 + offset]
    rmse, mae, gap = math.sqrt(sum(e * e for e in errors) / 2), sum(errors) / 2, offset ** 2 / 8e6
    quantiles = {"p50": errors[0], "p90": errors[1], "p99": errors[1], "max": errors[1]}
    largest = [{"sample": f"s{i}", "abs_error": e} for i, e in enumerate(errors[::-1])]
    record = _with({"evaluation_id": "r", "model": {"id": "m"}, "task": "regression", "split": "val",
                    "dataset": {"id": "d", "split_hash": "sha256:" + "a" * 64},
                    "evaluator": {"package": "p", "version": "1.0.0"}, "source": {"kind": "USER_DECLARED"},
                    "metrics": [{"metric_id": "rmse", "raw_value": rmse}, {"metric_id": "mae", "raw_value": mae}]},
                   {"abs_error": {"count": 2, "quantiles": quantiles, "largest": largest}})
    report = _diagnose(tmp_path, [record], [{"metric_id": "mae", "relation_gap": gap / 2}])
    [result] = [d for d in report["evaluations"]["diagnostics"] if d["rule"] == "metric_relation"]
    assert result["status"] == "observed"
    from_errors = _numbers(result["fact"], r"from the error sums.*RMSE − MAE = ([\d.e+-]+)")[0]
    in_evidence = _numbers(result["evidence"], r"RMSE − MAE ([\d.e+-]+)")[0]
    assert from_errors == pytest.approx(gap, rel=1e-3) and in_evidence == pytest.approx(gap, rel=1e-2)
