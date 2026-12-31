"""Diagnostic evidence on evaluation records: per-class F1 and sample counts, a confusion matrix, AP at each IoU
threshold, and the absolute-error distribution. With evidence that agrees with the recorded metrics, metric_relation
gives a cause; without it, or with evidence that disagrees, it gives none."""

from __future__ import annotations

import json
import math
import random
import re
import statistics
import struct
from fractions import Fraction
from pathlib import Path
from typing import Any, ClassVar

import pytest
from common import ConfigError
from generate_report import render_markdown
from regression_evidence import error_cause as _error_cause
from regression_evidence import near_level as _near_level
from regression_evidence import normal_p as _normal_p
from regression_evidence import relation
from test_evaluation_rules import _levels, _observation, _one, _rec, _report

F1_GAP = [{"metric_id": "macro_f1", "relation_gap": 0.05}]
MAP_GAP = [{"metric_id": "box_map50_95", "relation_gap": 0.1}]
ERROR_GAP = [{"metric_id": "mae", "relation_gap": 1.0}]
IOUS = [round(0.5 + 0.05 * i, 2) for i in range(10)]
AP = [0.70, 0.66, 0.62, 0.57, 0.51, 0.45, 0.37, 0.28, 0.20, 0.14]
QUANTILES = {"p50": 0.8, "p90": 1.9, "p99": 9.5, "max": 40.0}


def _with(record: dict[str, Any], evidence: dict[str, Any]) -> dict[str, Any]:
    return {**record, "evidence": evidence}


def _classes(*rows: tuple[str, int, float], scale: str | None = None) -> dict[str, Any]:
    per_class: dict[str, Any] = {"classes": [{"name": n, "support": s, "f1": f} for n, s, f in rows]}
    return {"per_class": per_class | ({"raw_scale": scale} if scale else {})}


IMBALANCED = _classes(("rose", 500, 0.95), ("tulip", 400, 0.93), ("orchid", 20, 0.52))


def _classification(evidence: dict[str, Any] | None, top1: float = 0.91, macro: float = 0.80) -> dict[str, Any]:
    record = _rec("a", {"top1_accuracy": top1, "macro_f1": macro})
    return _with(record, evidence) if evidence else record


def _detection(evidence: dict[str, Any], map50: float = 0.70, map50_95: float = 0.45) -> dict[str, Any]:
    return _with(_rec("d", {"box_map50": map50, "box_map50_95": map50_95}, task="detection"), evidence)


def _regression(evidence: dict[str, Any], rmse: float = 3.2, mae: float = 1.1) -> dict[str, Any]:
    return _with(_rec("r", {"rmse": rmse, "mae": mae}, task="regression", conditions={}), evidence)


def _ap(values: list[float] = AP, ious: list[float] = IOUS) -> dict[str, Any]:
    return {"ap_by_iou": {"values": [{"iou": i, "ap": v} for i, v in zip(ious, values)]}}


def _errors(**extra: Any) -> dict[str, Any]:
    return {"abs_error": {"count": 1000, "quantiles": dict(QUANTILES), **extra}}


def _metric(report: dict, metric_id: str) -> dict:
    return next(m for r in report["evaluations"]["records"] for m in r["metrics"] if m["metric_id"] == metric_id)


class TestClassification:
    def test_low_f1_in_small_classes_is_the_cause(self, tmp_path: Path) -> None:
        report = _report(tmp_path, [_classification(IMBALANCED)], F1_GAP)
        result = _one(report, "metric_relation")
        assert result["status"] == "observed"
        assert "orchid 52.0% (20 samples)" in result["evidence"]
        assert "support-weighted F1" in result["evidence"]
        assert "few samples" in result["cause"]
        assert _observation(report, "metric_relation")["possible_causes"] == [result["cause"]]
        assert _metric(report, "macro_f1")["support_level"] == "diagnose"

    def test_confusion_matrix_names_the_classes_that_absorb_others(self, tmp_path: Path) -> None:
        matrix = {"labels": ["cat", "dog", "fox"], "counts": [[60, 0, 40], [0, 100, 0], [0, 0, 100]]}
        record = _classification({"confusion_matrix": matrix}, top1=0.8667, macro=0.8611)
        result = _one(_report(tmp_path, [record], [{"metric_id": "macro_f1", "relation_gap": 0.002}]),
                      "metric_relation")
        assert result["status"] == "observed"
        assert "cat → fox 40" in result["evidence"]
        assert "predicted for samples of other classes" in result["cause"] and "fox" in result["cause"]

    def test_confusion_matrix_is_preferred_over_per_class(self, tmp_path: Path) -> None:
        matrix = {"labels": ["cat", "dog", "fox"], "counts": [[60, 0, 40], [0, 100, 0], [0, 0, 100]]}
        evidence = {"confusion_matrix": matrix, **_classes(("cat", 1, 0.1), ("dog", 1, 0.1))}
        record = _classification(evidence, top1=0.8667, macro=0.8611)
        result = _one(_report(tmp_path, [record], [{"metric_id": "macro_f1", "relation_gap": 0.002}]),
                      "metric_relation")
        assert "confusion matrix" in result["evidence"] and result["cause"]

    def test_percent_scale_is_applied(self, tmp_path: Path) -> None:
        evidence = _classes(("rose", 500, 95.0), ("tulip", 400, 93.0), ("orchid", 20, 52.0), scale="percent")
        assert _one(_report(tmp_path, [_classification(evidence)], F1_GAP), "metric_relation")["cause"]

    def test_macro_f1_counting_an_empty_class_as_zero_agrees(self, tmp_path: Path) -> None:
        matrix = {"labels": ["cat", "dog", "fox", "emu"],
                  "counts": [[60, 0, 40, 0], [0, 100, 0, 0], [0, 0, 100, 0], [0, 0, 0, 0]]}
        record = _classification({"confusion_matrix": matrix}, top1=0.8667, macro=0.6458)
        result = _one(_report(tmp_path, [record], F1_GAP), "metric_relation")
        assert "does not match" not in result["evidence"] and result["cause"]

    def test_macro_f1_leaving_out_a_class_without_samples_agrees(self, tmp_path: Path) -> None:
        evidence = _classes(("rose", 500, 0.95), ("tulip", 400, 0.93), ("orchid", 20, 0.52), ("lily", 0, 0.0))
        result = _one(_report(tmp_path, [_classification(evidence)], F1_GAP), "metric_relation")
        assert "does not match" not in result["evidence"] and "few samples" in result["cause"]

    def test_evidence_that_disagrees_gives_no_cause(self, tmp_path: Path) -> None:
        evidence = _classes(("rose", 500, 0.75), ("tulip", 400, 0.73), ("orchid", 20, 0.62))
        report = _report(tmp_path, [_classification(evidence)], F1_GAP)
        result = _one(report, "metric_relation")
        assert result["cause"] is None and "does not match" in result["evidence"]
        assert _observation(report, "metric_relation")["possible_causes"] == []
        assert "diagnose" not in _levels(report)

    def test_without_evidence_the_input_is_named(self, tmp_path: Path) -> None:
        report = _report(tmp_path, [_classification(None)], F1_GAP)
        result = _one(report, "metric_relation")
        assert result["evidence"] is None and result["cause"] is None
        assert any("per_class" in n for n in _metric(report, "macro_f1")["next_level_inputs"])

    def test_gap_within_the_threshold_gives_no_cause(self, tmp_path: Path) -> None:
        evidence = _classes(("rose", 500, 0.92), ("tulip", 400, 0.90), ("orchid", 20, 0.88))
        result = _one(_report(tmp_path, [_classification(evidence, top1=0.91, macro=0.90)], F1_GAP),
                      "metric_relation")
        assert result["status"] == "not_observed" and result["cause"] is None and result["evidence"]


class TestDetection:
    def test_largest_fall_between_thresholds_is_named(self, tmp_path: Path) -> None:
        report = _report(tmp_path, [_detection(_ap())], MAP_GAP)
        result = _one(report, "metric_relation")
        assert result["status"] == "observed"
        assert "IoU 0.80 and 0.85" in result["evidence"] and "mean of 10 thresholds 45.0%" in result["evidence"]
        assert "not tightly" in result["cause"]
        assert _metric(report, "box_map50_95")["support_level"] == "diagnose"

    def test_a_fall_spread_over_many_thresholds_is_not_placed_in_one(self, tmp_path: Path) -> None:
        result = _one(_report(tmp_path, [_detection(_ap())], MAP_GAP), "metric_relation")
        assert "most between" not in result["cause"]
        assert "largest fall between adjacent thresholds is 9.0pp" in result["cause"]

    def test_a_fall_mostly_in_one_interval_is_placed_there(self, tmp_path: Path) -> None:
        record = _detection(_ap([0.70, 0.69, 0.68, 0.20], [0.5, 0.55, 0.6, 0.65]))
        result = _one(_report(tmp_path, [record], MAP_GAP), "metric_relation")
        assert "most of it between 0.60 and 0.65" in result["cause"]

    def test_flat_ap_gives_no_cause(self, tmp_path: Path) -> None:
        result = _one(_report(tmp_path, [_detection(_ap([0.70, 0.70], [0.5, 0.55]), map50_95=0.45)], MAP_GAP),
                      "metric_relation")
        assert result["cause"] is None and "does not fall" in result["evidence"]

    def test_fall_across_missing_thresholds_is_not_placed_between_them(self, tmp_path: Path) -> None:
        result = _one(_report(tmp_path, [_detection(_ap([0.70, 0.45, 0.10], [0.5, 0.75, 0.95]))], MAP_GAP),
                      "metric_relation")
        assert "no AP is given between them" in result["evidence"] and "most between" not in result["cause"]

    def test_partial_thresholds_check_only_ap50(self, tmp_path: Path) -> None:
        result = _one(_report(tmp_path, [_detection(_ap([0.70, 0.45, 0.10], [0.5, 0.75, 0.95]))], MAP_GAP),
                      "metric_relation")
        assert result["cause"] and "mean of" not in result["evidence"]

    def test_ap50_that_disagrees_gives_no_cause(self, tmp_path: Path) -> None:
        result = _one(_report(tmp_path, [_detection(_ap(), map50=0.80)], MAP_GAP), "metric_relation")
        assert result["cause"] is None and "does not match" in result["evidence"]


class TestRegression:
    def test_largest_errors_that_halve_the_gap_early_are_the_cause(self, tmp_path: Path) -> None:
        largest = [{"sample": f"s{i}", "abs_error": e} for i, e in enumerate([42.0, 41.0, 40.0, 39.0, 38.0])]
        evidence = {"abs_error": {"count": 1000, "quantiles": {**QUANTILES, "max": 42.0}, "largest": largest}}
        report = _report(tmp_path, [_regression(evidence, rmse=3.2001, mae=1.1001)], ERROR_GAP)
        result = _one(report, "metric_relation")
        assert "variance" in result["evidence"] and "p99 9.5" in result["evidence"] and "s0" in result["evidence"]
        assert "without the k largest: 1: 1.85, 2: 1.59, 3: 1.3, 4: 0.979, 5: 0.592–0.593" in result["evidence"]
        assert "removing the 4 largest first halves the gap" in result["evidence"]
        assert "4 largest errors (0.4% of samples)" in result["cause"]
        assert "0.979" in result["cause"] and "64.1%" in result["cause"]
        assert result["cause_status"] == "supported"
        assert _metric(report, "mae")["support_level"] == "diagnose"

    def test_listed_errors_that_never_halve_the_gap_are_insufficient(self, tmp_path: Path) -> None:
        largest = [{"sample": f"s{i}", "abs_error": e} for i, e in enumerate([40.0, 35.0, 30.0, 25.0, 20.0])]
        report = _report(tmp_path, [_regression(_errors(largest=largest))], ERROR_GAP)
        result = _one(report, "metric_relation")
        assert result["cause"] is None and result["cause_status"] == "insufficient_evidence"
        assert "removing all 5 listed errors does not halve the gap" in result["evidence"]
        assert "diagnose" not in _levels(report)

    def test_quantiles_alone_give_no_cause(self, tmp_path: Path) -> None:
        report = _report(tmp_path, [_regression(_errors())], ERROR_GAP)
        result = _one(report, "metric_relation")
        assert result["cause"] is None and "p99 9.5" in result["evidence"]
        assert any("largest" in n for n in _metric(report, "mae")["next_level_inputs"])

    def test_share_above_all_of_the_squared_error_disagrees(self, tmp_path: Path) -> None:
        largest = [{"sample": "s0", "abs_error": 40.0}]
        evidence = {"abs_error": {"count": 10, "quantiles": dict(QUANTILES), "largest": largest}}
        result = _one(_report(tmp_path, [_regression(evidence)], ERROR_GAP), "metric_relation")
        assert result["cause"] is None and "does not match" in result["evidence"]

    def test_largest_errors_above_the_absolute_total_disagree(self, tmp_path: Path) -> None:
        largest = [{"sample": f"s{i}", "abs_error": 40.0} for i in range(5)]
        evidence = {"abs_error": {"count": 1000, "quantiles": dict(QUANTILES), "largest": largest}}
        result = _one(_report(tmp_path, [_regression(evidence, rmse=3.2, mae=0.1)], ERROR_GAP), "metric_relation")
        assert result["cause"] is None and "does not match" in result["evidence"]


    @pytest.mark.parametrize("unit", [1.0, 1000.0])
    def test_a_small_gap_that_is_left_is_not_shown_as_none(self, unit: float) -> None:
        """Without the far error, 18 errors one unit around a million of them still have a gap: 5e-13 of the whole one."""
        rest = [(1e6 + sign) * unit for sign in (-1, 1) for _ in range(9)]
        mean, mean_square = sum(map(Fraction, rest)) / 18, sum(Fraction(e) ** 2 for e in rest) / 18
        found = re.search(r"without the k largest: 1: ([\d.e+-]+)", self._text([1e7 * unit, *rest]))
        assert found and float(found.group(1)) == pytest.approx(float((mean_square - mean ** 2) / (2 * mean)), rel=0.01)

    @staticmethod
    def _text(errors: list[float]) -> str:
        ranked = sorted(errors, reverse=True)
        exact = [Fraction(e) for e in errors]
        rmse = math.sqrt(sum(e * e for e in exact) / len(exact))
        quantiles = {"p50": statistics.median(errors), "p90": ranked[1], "p99": ranked[0], "max": ranked[0]}
        evidence = {"abs_error": {"count": len(errors), "quantiles": quantiles, "largest": [
            {"sample": f"s{i}", "abs_error": e} for i, e in enumerate(ranked)]}}
        return _error_cause(evidence, rmse, float(sum(exact) / len(exact)))[0]

    def test_normal_p_counts_ties(self) -> None:
        assert _normal_p(10, 1) > 0.05
        assert 1 / 1001 <= _normal_p(47, 1) < _normal_p(47, 5) < _normal_p(47, 20) <= 1

    def test_normal_p_is_reproducible(self) -> None:
        assert _normal_p(47, 10) == _normal_p(47, 10)

    @staticmethod
    def _cause(errors: list[float], listed: int = 10) -> str | None:
        count = len(errors)
        ranked = sorted(errors, reverse=True)
        rmse, mae = math.sqrt(statistics.fmean(e * e for e in errors)), statistics.fmean(errors)
        quantiles = {"p50": statistics.median(errors), "p90": ranked[count // 10], "p99": ranked[0], "max": ranked[0]}
        evidence = {"abs_error": {"count": count, "quantiles": quantiles,
                                  "largest": [{"sample": f"s{i}", "abs_error": e} for i, e in enumerate(ranked[:listed])]}}
        return _error_cause(evidence, rmse, mae)[1]

    def test_small_samples_of_normal_errors_rarely_get_the_cause(self) -> None:
        rng = random.Random(7)
        causes = sum(self._cause([abs(rng.gauss(0, 10)) for _ in range(47)]) is not None for _ in range(200))
        assert causes <= 20

    def test_one_far_error_in_a_small_sample_gets_the_cause(self) -> None:
        rng = random.Random(7)
        assert self._cause([abs(rng.gauss(0, 1)) for _ in range(46)] + [30.0]) is not None

    def test_two_samples_give_no_cause(self, tmp_path: Path) -> None:
        largest = [{"sample": "a", "abs_error": 1.0}, {"sample": "b", "abs_error": 3.0}]
        evidence = {"abs_error": {"count": 2, "quantiles": {"p50": 2.0, "p90": 2.8, "p99": 2.98, "max": 3.0},
                                  "largest": largest}}
        result = _one(_report(tmp_path, [_regression(evidence, rmse=5 ** 0.5, mae=2.0)],
                              [{"metric_id": "mae", "relation_gap": 0.1}]), "metric_relation")
        assert result["cause"] is None and result["cause_status"] == "not_supported"

    @staticmethod
    def _one_far(tmp_path: Path, listed: int) -> dict[str, Any]:
        errors = [1.0] * 19 + [50.0]
        rmse, mae = math.sqrt(statistics.fmean(e * e for e in errors)), statistics.fmean(errors)
        largest = [{"sample": f"s{i}", "abs_error": e} for i, e in enumerate(sorted(errors, reverse=True)[:listed])]
        quantiles = {"p50": 1.0, "p90": 1.0, "p99": 46.08, "max": 50.0}
        evidence = {"abs_error": {"count": 20, "quantiles": quantiles, "largest": largest}}
        return _one(_report(tmp_path, [_regression(evidence, rmse=rmse, mae=mae)], ERROR_GAP), "metric_relation")

    @pytest.mark.parametrize("listed", [1, 5, 9, 10, 19])
    def test_listing_more_errors_does_not_reverse_the_cause(self, tmp_path: Path, listed: int) -> None:
        result = self._one_far(tmp_path, listed)
        assert result["status"] == "observed" and result["cause"] is not None
        assert "do not explain" not in result["evidence"]

    @pytest.mark.parametrize("listed", [1, 5, 10])
    def test_the_verdict_does_not_depend_on_how_many_errors_are_listed(self, tmp_path: Path, listed: int) -> None:
        record = self._record([3.0] + [1.0] * 7 + [0.0] * 2, listed)
        record["evidence"]["abs_error"].update(sum_abs_error=10.0, sum_squared_error=16.0)
        result = _one(_report(tmp_path, [record], ERROR_GAP), "metric_relation")
        assert "removing the 1 largest first halves the gap" in result["evidence"]
        assert result["cause_status"] == "not_supported"

    def test_metrics_rounded_to_their_last_digit_are_not_called_inconsistent(self, tmp_path: Path) -> None:
        largest = [{"sample": "far", "abs_error": 10.0}]
        quantiles = {"p50": 1.0, "p90": 1.0, "p99": 1.09, "max": 10.0}
        evidence = {"abs_error": {"count": 100, "quantiles": quantiles, "largest": largest}}
        result = _one(_report(tmp_path, [_regression(evidence, rmse=1.41, mae=1.09)], ERROR_GAP), "metric_relation")
        assert result["cause_status"] != "inconsistent_evidence"
        assert "-0.00" not in result["evidence"]

    @staticmethod
    def _record(errors: list[float], listed: int, rmse: float | None = None, mae: float | None = None,
                order: str = "descending") -> dict[str, Any]:
        ranked = sorted(errors, reverse=True)[:listed]
        if order == "ascending":
            ranked = ranked[::-1]
        count = len(errors)
        exact_rmse, exact_mae = math.sqrt(statistics.fmean(e * e for e in errors)), statistics.fmean(errors)
        ordered = sorted(errors)
        quantiles = {"p50": statistics.median(errors), "p90": ordered[min(count - 1, int(0.9 * count))],
                     "p99": ordered[-1], "max": ordered[-1]}
        evidence = {"abs_error": {"count": count, "quantiles": quantiles,
                                  "largest": [{"sample": f"s{i}", "abs_error": e} for i, e in enumerate(ranked)]}}
        return _regression(evidence, rmse=exact_rmse if rmse is None else rmse, mae=exact_mae if mae is None else mae)

    def test_rounded_metrics_with_every_error_listed_do_not_stop_the_report(self, tmp_path: Path) -> None:
        record = self._record([50.0] + [1.0] * 19, 20, rmse=11.22, mae=3.45)
        result = _one(_report(tmp_path, [record], ERROR_GAP), "metric_relation")
        assert result["status"] == "observed"

    def test_the_order_of_the_largest_errors_does_not_matter(self, tmp_path: Path) -> None:
        errors = [50.0] + [1.0] * 19
        for order in ("descending", "ascending"):
            (tmp_path / order).mkdir()
        results = [_one(_report(tmp_path / order, [self._record(errors, 20, order=order)], ERROR_GAP),
                        "metric_relation") for order in ("descending", "ascending")]
        assert results[0]["cause"] == results[1]["cause"] and results[0]["cause"] is not None

    def test_floating_point_error_is_not_called_coarse_input(self, tmp_path: Path) -> None:
        record = self._record([11.0] + [1.0] * 9, 4, rmse=math.sqrt(13), mae=2.0)
        result = _one(_report(tmp_path, [record], ERROR_GAP), "metric_relation")
        assert result["cause_status"] != "inconsistent_evidence"
        assert "without the k largest: 1: 0," in result["evidence"]

    @staticmethod
    def _sixteen(unit: Fraction, gap: Fraction) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Errors 22 and 12 × 15 in the given unit, whose RMSE − MAE (0.22996 units) is just below 0.23 units."""
        x, y = 22 * unit, 12 * unit
        evidence = {"abs_error": {"count": 16, "quantiles": {"p50": float(y), "p90": float(y),
                                                             "p99": float(x - (x - y) * Fraction(15, 100)),
                                                             "max": float(x)},
                                  "largest": [{"sample": "x", "abs_error": float(x)}],
                                  "sum_abs_error": float(x + 15 * y), "sum_squared_error": float(x * x + 15 * y * y)}}
        record = _regression(evidence, rmse=float(Fraction(129, 10) * unit), mae=float(Fraction(126, 10) * unit))
        return record, [{"metric_id": "mae", "relation_gap": float(gap * unit)}]

    @pytest.mark.parametrize("unit", [Fraction(1), Fraction(1, 10), Fraction(1, 1000), Fraction(1000)])
    def test_a_change_of_units_does_not_change_the_verdict(self, tmp_path: Path, unit: Fraction) -> None:
        record, diagnostics = self._sixteen(unit, Fraction(23, 100))
        result = _one(_report(tmp_path, [record], diagnostics), "metric_relation")
        assert (result["status"], result["cause"]) == ("not_observed", None)

    def test_sums_on_both_sides_of_the_gap_hold_the_verdict(self, tmp_path: Path) -> None:
        exact = Fraction(2644, 16) ** 0.5 - Fraction(202, 16)
        record, diagnostics = self._sixteen(Fraction(1), Fraction(exact))
        result = _one(_report(tmp_path, [record], diagnostics), "metric_relation")
        assert result["status"] == "not_applied" and result["cause"] is None
        assert "on both sides of relation_gap" in result["reason"]

    @pytest.mark.parametrize("errors, rmse, mae", [([10.0] + [0.0] * 19, 2.24, 0.5), ([50.0] + [1.0] * 19, 11.22, 3.45)])
    def test_shares_come_from_the_listed_errors_when_all_are_listed(self, tmp_path: Path, errors: list[float],
                                                                     rmse: float, mae: float) -> None:
        result = _one(_report(tmp_path, [self._record(errors, len(errors), rmse=rmse, mae=mae)], ERROR_GAP),
                      "metric_relation")
        assert result["cause_status"] == "supported"
        share = float(re.search(r"make up ([0-9.]+)% of the squared error", result["cause"]).group(1))
        assert share <= 100.0

    def test_a_rest_that_cannot_exist_is_inconsistent(self, tmp_path: Path) -> None:
        result = _one(_report(tmp_path, [self._record([11.0] + [0.0] * 9, 1, rmse=3.6, mae=1.1)], ERROR_GAP),
                      "metric_relation")
        assert result["cause_status"] == "inconsistent_evidence" and result["cause"] is None

    def test_a_top_list_that_leaves_the_rest_too_large_is_inconsistent(self, tmp_path: Path) -> None:
        errors = [40.0, 12.0] + [1.0] * 38
        record = self._record(errors, 2, rmse=6.67, mae=2.25)
        record["evidence"]["abs_error"]["largest"] = [{"sample": "s0", "abs_error": 40.0},
                                                      {"sample": "s1", "abs_error": 1.0}]
        result = _one(_report(tmp_path, [record], ERROR_GAP), "metric_relation")
        assert result["cause_status"] == "inconsistent_evidence" and result["cause"] is None

    def test_rounding_rmse_with_every_error_listed_does_not_change_the_verdict(self, tmp_path: Path) -> None:
        errors = [18.0, 8.0, 8.0, 6.0]
        verdicts = []
        for index, rmse in enumerate((math.sqrt(122), 11.05)):
            (tmp_path / str(index)).mkdir()
            verdicts.append(_one(_report(tmp_path / str(index), [self._record(errors, 4, rmse=rmse)],
                                         [{"metric_id": "mae", "relation_gap": 0.1}]), "metric_relation"))
        tails = [v["evidence"].split("; RMSE − MAE ")[1] for v in verdicts]
        assert tails[0] == tails[1]
        assert verdicts[0]["cause_status"] == verdicts[1]["cause_status"]

    @pytest.mark.parametrize("count", [60, 80])
    def test_normally_distributed_errors_give_no_cause(self, tmp_path: Path, count: int) -> None:
        normal = statistics.NormalDist()
        errors = [10 * normal.inv_cdf(0.5 + 0.5 * (i + 0.5) / count) for i in range(count)]
        rmse, mae = math.sqrt(statistics.fmean(e * e for e in errors)), statistics.fmean(errors)
        largest = [{"sample": f"s{i}", "abs_error": e} for i, e in enumerate(sorted(errors, reverse=True)[:20])]
        quantiles = {"p50": errors[count // 2], "p90": errors[int(0.9 * count)], "p99": errors[-2], "max": errors[-1]}
        evidence = {"abs_error": {"count": count, "quantiles": quantiles, "largest": largest}}
        result = _one(_report(tmp_path, [_regression(evidence, rmse=rmse, mae=mae)], ERROR_GAP), "metric_relation")
        assert result["status"] == "observed" and result["cause"] is None
        assert result["cause_status"] in {"not_supported", "insufficient_evidence"}

    def test_every_sample_listed_with_a_different_rmse_disagrees(self, tmp_path: Path) -> None:
        largest = [{"sample": "a", "abs_error": 1.0}, {"sample": "b", "abs_error": 3.0}]
        evidence = {"abs_error": {"count": 2, "quantiles": {"p50": 2.0, "p90": 2.8, "p99": 2.98, "max": 3.0},
                                  "largest": largest}}
        result = _one(_report(tmp_path, [_regression(evidence, rmse=2.5, mae=2.0)],
                              [{"metric_id": "mae", "relation_gap": 0.1}]), "metric_relation")
        assert result["cause"] is None and "does not match" in result["evidence"]
        assert result["cause_status"] == "inconsistent_evidence"

    def test_mae_above_the_largest_error_disagrees(self, tmp_path: Path) -> None:
        result = _one(_report(tmp_path, [_regression(_errors(), rmse=50.0, mae=45.0)], ERROR_GAP), "metric_relation")
        assert result["cause"] is None and "does not match" in result["evidence"]


    def test_zero_error_does_not_stop_the_report(self, tmp_path: Path) -> None:
        evidence = {"abs_error": {"count": 10, "quantiles": {"p50": 0.0, "p90": 0.0, "p99": 0.0, "max": 0.0},
                                  "largest": [{"sample": "a", "abs_error": 0.0}]}}
        result = _one(_report(tmp_path, [_regression(evidence, rmse=0.0, mae=0.0)], ERROR_GAP), "metric_relation")
        assert result["status"] == "not_observed" and result["cause"] is None

    @pytest.mark.parametrize("rmse, mae", [(1.2, 1.1), (3.0, 3.1), (3.2, 0.5), (39.0, 30.0)])
    def test_metrics_the_quantiles_rule_out_disagree(self, tmp_path: Path, rmse: float, mae: float) -> None:
        result = _one(_report(tmp_path, [_regression(_errors(), rmse=rmse, mae=mae)],
                              [{"metric_id": "mae", "relation_gap": 0.0}]), "metric_relation")
        assert result["cause"] is None and "does not match" in result["evidence"]


class TestRefusals:
    @pytest.mark.parametrize("record, fragment", [
        (_regression(IMBALANCED), "classification"),
        (_classification(_ap()), "detection"),
        (_classification({"confusion_matrix": {"labels": ["a", "b"], "counts": [[1, 2]]}}), "square"),
        (_classification({"confusion_matrix": {"labels": ["a", "b"], "counts": [[0, 0], [0, 0]]}}), "no samples"),
        (_classification(_classes(("a", 1, 0.5), ("a", 2, 0.5))), "duplicate"),
        (_classification(_classes(("a", 1, 50.0), ("b", 2, 0.5))), "[0, 1]"),
        (_detection(_ap([0.4, 0.3], [0.75, 0.9])), "IoU 0.50"),
        (_detection(_ap([0.7, 0.6], [0.5, 0.5])), "repeats"),
        (_regression({"abs_error": {"count": 10, "quantiles": {**QUANTILES, "p90": 0.1}}}), "nondecreasing"),
        (_regression(_errors(largest=[{"sample": "s", "abs_error": 46.0}])), "max"),
        (_regression(_errors(largest=[{"sample": "s", "abs_error": 34.0}])), "is not its max"),
        (_regression({"abs_error": {"count": 10, "quantiles": QUANTILES, "sum_abs_error": 20.0}}), "sum_abs_error requires sum_squared_error"),
        (_classification(_classes(("a", 0, 0.5), ("b", 0, 0.5))), "no samples"),
        (_classification({"confusion_matrix": {"labels": ["a", "a"], "counts": [[1, 0], [0, 1]]}}), "duplicate"),
        (_detection(_ap([70.0, 45.0], [0.5, 0.75])), "[0, 1]"),
        (_regression({"abs_error": {"count": 1, "quantiles": QUANTILES,
                                    "largest": [{"sample": "a", "abs_error": 1.0}, {"sample": "b", "abs_error": 2.0}]}}),
         "count"),
    ])
    def test_invalid_evidence_is_refused(self, tmp_path: Path, record: dict, fragment: str) -> None:
        with pytest.raises(ConfigError, match=fragment.replace("[", r"\[").replace("]", r"\]")):
            _report(tmp_path, [record], F1_GAP)

    def test_errors_never_echo_values(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError) as error:
            _report(tmp_path, [_classification(_classes(("secret-class", 1, 0.5), ("secret-class", 2, 0.5)))])
        assert "secret-class" not in str(error.value)

    def test_empty_evidence_fails_the_schema(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="invalid"):
            _report(tmp_path, [_classification({"unknown": {}})])


class TestReport:
    def test_record_lists_its_evidence(self, tmp_path: Path) -> None:
        report = _report(tmp_path, [_classification(IMBALANCED)], F1_GAP)
        assert report["evaluations"]["records"][0]["evidence"] == ["per_class"]
        markdown = render_markdown(report)
        assert "Evidence: per_class" in markdown
        assert "Possible cause:" in markdown

    def test_other_rules_carry_no_cause(self, tmp_path: Path) -> None:
        records = [_rec("e5", {"top1_accuracy": 0.8}, 5), _rec("e10", {"top1_accuracy": 0.7}, 10)]
        report = _report(tmp_path, records, [{"metric_id": "top1_accuracy", "degradation_tolerance": 0.01}])
        result = _one(report, "performance_degradation")
        assert result["evidence"] is None and result["cause"] is None

    def test_record_without_evidence_lists_none(self, tmp_path: Path) -> None:
        report = _report(tmp_path, [_classification(None)])
        assert report["evaluations"]["records"][0]["evidence"] == []
        assert json.dumps(report)


def _abs_error(errors: list[float], listed: list[float], scale: float = 1.0, sums: bool = False) -> dict[str, Any]:
    ordered = sorted(errors)
    count = len(errors)
    quantiles = {"p50": statistics.median(errors) * scale, "p90": ordered[min(count - 1, int(0.9 * count))] * scale,
                 "p99": ordered[-1] * scale, "max": ordered[-1] * scale}
    item = {"count": count, "quantiles": quantiles,
            "largest": [{"sample": f"s{i}", "abs_error": e * scale} for i, e in enumerate(listed)]}
    if sums:
        item.update(sum_abs_error=sum(errors) * scale, sum_squared_error=sum(e * e for e in errors) * scale ** 2)
    return {"abs_error": item}


def _exact(errors: list[float]) -> tuple[float, float]:
    return math.sqrt(statistics.fmean(e * e for e in errors)), statistics.fmean(errors)


class TestRegressionProperties:
    """Properties every regression verdict keeps: order, units, more evidence from the same totals, and telling
    missing, contradictory and unsupported evidence apart."""

    SPREAD = [37.0, 14.0, 14.0] + [0.0] * 17

    def test_rounded_totals_that_leave_the_count_open_hold_the_verdict(self) -> None:
        for listed in (1, 2):
            _, cause, status, _ = _error_cause(_abs_error(self.SPREAD, self.SPREAD[:listed]), 9.38, 3.25)
            assert status == "insufficient_evidence" and cause is None
        text, _, status, _ = _error_cause(_abs_error(self.SPREAD, self.SPREAD), 9.38, 3.25)
        assert status == "not_supported" and "removing the 2 largest first halves the gap" in text

    @pytest.mark.parametrize("listed", [2, 3, 10, 20])
    def test_more_errors_from_the_same_totals_keep_the_count(self, listed: int) -> None:
        text, _, status, _ = _error_cause(_abs_error(self.SPREAD, self.SPREAD[:listed], sums=True), 9.38, 3.25)
        assert "removing the 2 largest first halves the gap" in text and status == "not_supported"

    def test_rmse_and_mae_rounded_at_different_digits_are_rounded_separately(self) -> None:
        errors = [8.0, 4.0, 1.0] + [0.0] * 16
        _, _, held, need = _error_cause(_abs_error(errors, errors[:2]), 2.06, 0.684)
        assert held == "insufficient_evidence" and need and "sum_abs_error" in need
        for listed, sums in ((errors, False), (errors[:2], True)):
            text, _, status, _ = _error_cause(_abs_error(errors, listed, sums=sums), 2.06, 0.684)
            assert status == "not_supported" and "removing the 2 largest first halves the gap" in text

    @pytest.mark.parametrize("scale", [1000.0, 0.1, 1e-6])
    def test_float_noise_from_a_change_of_units_is_not_taken_as_precision(self, scale: float) -> None:
        listed = self.SPREAD[:2]
        base = _error_cause(_abs_error(self.SPREAD, listed), 9.38, 3.25)
        scaled = _error_cause(_abs_error(self.SPREAD, listed, scale), 9.38 * scale, 3.25 * scale)
        assert base[2] == scaled[2] == "insufficient_evidence"

    def test_rmse_rounded_with_every_error_listed_is_not_inconsistent(self) -> None:
        errors = [1.0] + [0.0] * 19
        assert _error_cause(_abs_error(errors, errors), 0.22, 0.05)[2] == "supported"

    def test_a_top_list_whose_rest_cannot_reach_the_squared_sum_is_inconsistent(self) -> None:
        errors = [40.0, 9.0, 8.0, 3.0] + [0.0] * 16
        rmse, mae = _exact(errors)
        for listed, inconsistent in (([40.0, 8.0], True), ([40.0, 9.0], False)):
            item = _abs_error(errors, listed, sums=True)
            assert (_error_cause(item, rmse, mae)[2] == "inconsistent_evidence") is inconsistent

    def test_sums_that_disagree_with_rmse_and_mae_are_inconsistent(self) -> None:
        item = _abs_error(self.SPREAD, self.SPREAD[:2], sums=True)
        item["abs_error"]["sum_squared_error"] = 2000.0
        assert _error_cause(item, 9.38, 3.25)[2] == "inconsistent_evidence"

    @pytest.mark.parametrize("errors, listed, rmse, mae", [
        ([10.0] + [0.0] * 39, 1, 1.58, 0.25),
        ([50.0] + [1.0] * 19, 3, 11.22, 3.45),
        ([11.0] + [0.0] * 9, 1, 3.6, 1.1),
        ([37.0, 14.0, 14.0] + [0.0] * 17, 1, 9.38, 3.25),
    ])
    def test_changing_units_does_not_change_the_verdict(self, errors: list[float], listed: int, rmse: float,
                                                        mae: float) -> None:
        ranked = sorted(errors, reverse=True)[:listed]
        base = _error_cause(_abs_error(errors, ranked), rmse, mae)
        scaled = _error_cause(_abs_error(errors, ranked, 1e-6), rmse * 1e-6, mae * 1e-6)
        assert base[2] == scaled[2]
        assert (base[1] is None) == (scaled[1] is None)
        if base[1]:
            share = re.search(r"make up ([0-9.]+)%", base[1])
            assert share and share.group(0) in str(scaled[1]) and float(share.group(1)) <= 100.0

    def test_the_four_states_are_told_apart(self) -> None:
        far = [50.0] + [1.0] * 19
        statuses = {
            "supported": _error_cause(_abs_error(far, far), *_exact(far))[2],
            "not_supported": _error_cause(_abs_error(self.SPREAD, self.SPREAD), *_exact(self.SPREAD))[2],
            "insufficient_evidence": _error_cause(_abs_error(self.SPREAD, self.SPREAD[:1]), *_exact(self.SPREAD))[2],
            "inconsistent_evidence": _error_cause(_abs_error([40.0, 12.0] + [1.0] * 38, [40.0, 1.0]), 6.67, 2.25)[2],
        }
        assert all(expected == status for expected, status in statuses.items())

    def test_a_p_value_near_the_level_says_so(self) -> None:
        assert _near_level(0.057) and not _near_level(0.027) and not _near_level(0.001)


class TestRegressionExactness:
    """The same errors give the same verdict however precisely the metrics are recorded and in whatever unit."""

    FAR = [12.0] + [0.0] * 19
    EDGE = [1309.0] + [1005.0] * 5 + [789.0] * 10

    def test_exact_sums_decide_whether_the_gap_is_observed(self, tmp_path: Path) -> None:
        statuses = []
        for index, rmse in enumerate((2.7, math.sqrt(144 / 20))):
            (tmp_path / str(index)).mkdir()
            record = _regression(_abs_error(self.FAR, self.FAR[:1], sums=True), rmse=rmse, mae=0.6)
            result = _one(_report(tmp_path / str(index), [record], [{"metric_id": "mae", "relation_gap": 2.09}]),
                          "metric_relation")
            statuses.append(result["status"])
            assert "from the error sums" in result["fact"]
        assert statuses == ["not_observed", "not_observed"]

    def test_variance_comes_from_the_exact_sums(self) -> None:
        errors = [2.0] + [1.0] * 19
        text = _error_cause(_abs_error(errors, errors[:1], sums=True), 1.0, 1.05)[0]
        assert "RMSE² − MAE² = 0.0475 is their variance;" in text

    @pytest.mark.parametrize("listed, sums, verdict", [(16, False, ("supported", "1")),
                                                       (3, True, ("insufficient_evidence", None))])
    def test_a_gap_halved_exactly_gives_the_same_verdict_in_any_unit(self, listed: int, sums: bool,
                                                                     verdict: tuple[str, str | None]) -> None:
        verdicts = []
        for scale in (1.0, 0.1, 1e-3):
            scaled = [e * scale for e in self.EDGE]
            text, _, status, _ = _error_cause(_abs_error(self.EDGE, self.EDGE[:listed], scale, sums), *_exact(scaled))
            found = re.search(r"removing the (\d+) largest first", text)
            verdicts.append((status, found.group(1) if found else None))
        assert verdicts == [verdict] * 3

    def test_shown_ranges_hold_the_true_values_when_pieces_are_sampled(self) -> None:
        errors = sorted([11.0] * 19 + [4.49] * 497 + [0.51] * 485 + [0.0] * 999)
        quantiles = {"p50": 1, "p90": 4, "p99": 4, "max": 11}
        item = {"abs_error": {"count": len(errors), "quantiles": quantiles,
                              "largest": [{"sample": "0", "abs_error": 11.0}]}}
        rmse, mae = math.sqrt(statistics.mean(e * e for e in errors)), statistics.mean(errors)
        text = _error_cause(item, round(rmse), round(mae))[0]
        low, high = (float(v) for v in re.search(r"RMSE² − MAE² = ([0-9.]+)–([0-9.]+) is", text).groups())
        assert low <= statistics.pvariance(errors) <= high
        low, high = (float(v) for v in re.search(r"RMSE − MAE ([0-9.]+)–([0-9.]+),", text).groups())
        assert low <= rmse - mae <= high

    def test_one_sample_left_has_no_gap(self) -> None:
        text = _error_cause(_abs_error([3.0, 1.0], [3.0]), 2.24, 2.0)[0]
        assert "without the k largest: 1: 0;" in text

    def test_quantiles_the_listed_errors_and_sums_rule_out_are_inconsistent(self) -> None:
        item = {"abs_error": {"count": 40, "quantiles": {"p50": 0.1, "p90": 0.1, "p99": 40.0, "max": 40.0},
                              "largest": [{"sample": "a", "abs_error": 40.0}], "sum_abs_error": 40.0,
                              "sum_squared_error": 1600.0}}
        assert _error_cause(item, math.sqrt(40), 1.0)[2] == "inconsistent_evidence"

    def test_a_listed_error_above_what_the_quantiles_allow_is_inconsistent(self) -> None:
        errors = [2.0] * 11 + [0.0] * 9
        item = _abs_error(errors, errors[:11])
        assert _error_cause(item, *_exact(errors))[2] != "inconsistent_evidence"
        item["abs_error"]["quantiles"]["p50"] = 1.0
        assert _error_cause(item, *_exact(errors))[2] == "inconsistent_evidence"

    def test_a_gap_that_barely_shrinks_is_not_called_halved(self) -> None:
        errors = [10001.0] * 10 + [10000.0] * 10
        text, _, status, _ = _error_cause(_abs_error(errors, errors), *_exact(errors))
        assert status == "not_supported" and "removing the 9 largest first halves" in text

    def test_sums_no_errors_can_have_are_inconsistent_and_judge_the_gap_as_recorded(self, tmp_path: Path) -> None:
        evidence = {"abs_error": {"count": 20, "quantiles": {"p50": 0.0, "p90": 1.0, "p99": 12.0, "max": 12.0},
                                  "sum_abs_error": 13.0, "sum_squared_error": 182.0}}
        report = _report(tmp_path, [_regression(evidence, rmse=3.0, mae=0.65)],
                         [{"metric_id": "mae", "relation_gap": 2.36}])
        result = _one(report, "metric_relation")
        assert result["status"] == "not_observed" and result["cause_status"] == "inconsistent_evidence"

    def test_one_error_left_settles_the_count(self) -> None:
        assert _error_cause(_abs_error([4.0, 3.0], [4.0]), 3.54, 3.5)[0].count("removing the 1 largest first") == 1

    def test_a_median_the_rest_cannot_have_is_inconsistent(self) -> None:
        errors = [12.0] + [1.0] * 19
        evidence = _abs_error(errors, errors[:1], sums=True)
        evidence["abs_error"]["quantiles"]["p50"] = 0.0
        assert _error_cause(evidence, *_exact(errors))[2] == "inconsistent_evidence"

    def test_a_gap_left_that_the_quantiles_allow_is_shown_as_a_range_holding_it(self) -> None:
        errors = [47.0] + [1.5] * 6 + [0.0] * 13
        text = _error_cause(_abs_error(errors, errors[:1]), 10.5, 2.8)[0]
        low, high = map(float, re.search(r"without the k largest: 1: ([\d.]+)–([\d.]+)", text).groups())
        rest = _exact(errors[1:])
        assert low <= rest[0] - rest[1] <= high and low > 0

    def test_sums_added_up_in_floats_agree_with_every_error(self) -> None:
        errors = [1.2345678 * (i + 1) for i in range(20)]
        evidence = _abs_error(errors, errors, sums=True)
        assert evidence["abs_error"]["sum_squared_error"] != sum(Fraction(str(e)) ** 2 for e in errors)
        assert _error_cause(evidence, *_exact(errors))[2] != "inconsistent_evidence"
        partial = _abs_error(errors, sorted(errors, reverse=True)[:3], sums=True)
        assert _error_cause(partial, *_exact(errors))[2] != "inconsistent_evidence"

    def test_metrics_computed_in_float32_are_not_called_inconsistent(self) -> None:
        def single(value: float) -> float:
            return struct.unpack("f", struct.pack("f", value))[0]
        errors = [7.3] + [0.1 * (i % 7) + 0.013 * i for i in range(1, 99)]
        absolute = squared = 0.0
        for error in errors:
            absolute, squared = single(absolute + single(error)), single(squared + single(error) * single(error))
        rmse, mae = single(math.sqrt(squared / len(errors))), single(absolute / len(errors))
        assert abs(rmse / _exact(errors)[0] - 1) > 1e-9
        evidence = _abs_error(errors, sorted(errors, reverse=True)[:5], sums=True)
        assert _error_cause(evidence, rmse, mae)[2] != "inconsistent_evidence"

    def test_float32_sums_that_end_in_a_whole_number_are_not_inconsistent(self) -> None:
        def single(value: float) -> float:
            return struct.unpack("f", struct.pack("f", value))[0]
        errors = [5000.0] + [1.0] * 19
        evidence = _abs_error(errors, errors)
        evidence["abs_error"].update(sum_abs_error=5019.0, sum_squared_error=25000016.0)
        rmse, mae = single(math.sqrt(25000016.0 / 20)), single(5019.0 / 20)
        assert _error_cause(_abs_error(errors, errors), rmse, mae)[2] == "supported"
        assert _error_cause(evidence, rmse, mae)[2] == "supported"

    def test_whole_numbers_read_from_json_do_not_stop_the_report(self, tmp_path: Path) -> None:
        evidence = {"abs_error": {"count": 20, "quantiles": {"p50": 1, "p90": 1, "p99": 50, "max": 50},
                                  "largest": [{"sample": "a", "abs_error": 50}], "sum_abs_error": 69,
                                  "sum_squared_error": 2519}}
        report = _report(tmp_path, [_regression(evidence, rmse=11, mae=3)], ERROR_GAP)
        assert _one(report, "metric_relation")["cause_status"] in {"supported", "not_supported"}

    @pytest.mark.parametrize(("errors", "shown"), [([1e8] + [1.0] * 19, "1: 0,"), ([1e8, 1.0] + [0.0] * 18, "1: 0.177,")])
    def test_the_gap_left_is_shown_without_float_cancellation(self, errors: list[float], shown: str) -> None:
        text = _error_cause(_abs_error(errors, errors), *_exact(errors))[0]
        assert f"without the k largest: {shown}" in text

    def test_a_record_with_no_error_is_not_inconsistent(self) -> None:
        evidence = {"abs_error": {"count": 20, "quantiles": {"p50": 0.0, "p90": 0.0, "p99": 0.0, "max": 0.0}}}
        assert _error_cause(evidence, 0.0, 0.0)[2] != "inconsistent_evidence"

    def test_errors_of_any_size_are_shown(self) -> None:
        text = _error_cause(_abs_error([4e-7, 2e-7], [4e-7]), 3.16e-7, 3e-7)[0]
        assert "max 4e-07" in text and "largest: s0 4e-07" in text

    def test_a_metric_rounded_to_zero_is_not_taken_as_exact(self) -> None:
        errors = [0.5] * 4 + [0.0]
        evidence = _abs_error(errors, errors[:4])
        assert _error_cause(evidence, 0.0, 0.0)[2] != "inconsistent_evidence"
        assert _error_cause(_abs_error([1.0] + [0.5] * 3 + [0.0], [1.0, 0.5]), 1.0, 0.0)[2] != "inconsistent_evidence"

    def test_huge_errors_do_not_stop_the_report(self) -> None:
        errors = [5e300, 2e300] + [1e299] * 18
        text, _, status, _ = _error_cause(_abs_error(errors, errors[:2]), 1.2e300, 3.95e299)
        assert status != "inconsistent_evidence" and "e+300" in text

    def test_a_largest_error_within_the_rounding_of_max_is_accepted(self, tmp_path: Path) -> None:
        evidence = {"abs_error": {"count": 20, "quantiles": {"p50": 0.41, "p90": 1.02, "p99": 3.23, "max": 3.23},
                                  "largest": [{"sample": "a", "abs_error": 3.2345}]}}
        report = _report(tmp_path, [_regression(evidence, rmse=1.1, mae=0.6)], ERROR_GAP)
        assert _one(report, "metric_relation")["cause_status"] != "inconsistent_evidence"

    def test_a_count_written_as_a_float_does_not_stop_the_report(self, tmp_path: Path) -> None:
        errors = [50.0] + [1.0] * 19
        evidence = _abs_error(errors, errors[:1])
        evidence["abs_error"]["count"] = 20.0
        report = _report(tmp_path, [_regression(evidence, *_exact(errors))], ERROR_GAP)
        assert _one(report, "metric_relation")["cause_status"] == "supported"


class TestRegressionGuidance:
    SPREAD = TestRegressionProperties.SPREAD

    def _report_for(self, tmp_path: Path, errors: list[float], listed: list[float], rmse: float, mae: float) -> dict:
        record = _regression(_abs_error(errors, listed), rmse=rmse, mae=mae)
        return _report(tmp_path, [record], [{"metric_id": "mae", "relation_gap": 0.01}])

    def test_unsupported_evidence_asks_for_nothing_more(self, tmp_path: Path) -> None:
        report = self._report_for(tmp_path, self.SPREAD, self.SPREAD, *_exact(self.SPREAD))
        assert _one(report, "metric_relation")["cause_status"] == "not_supported"
        metric = _metric(report, "mae")
        assert metric["support_level"] == "diagnose" and metric["next_level_inputs"] == []
        verify = _observation(report, "metric_relation")["verification"]
        assert "does not point to a few samples" in verify and "abs_error" not in verify

    def test_rounding_that_leaves_the_count_open_asks_for_exact_sums(self, tmp_path: Path) -> None:
        report = self._report_for(tmp_path, self.SPREAD, self.SPREAD[:1], 9.38, 3.25)
        assert "sum_abs_error and sum_squared_error" in _metric(report, "mae")["next_level_inputs"][-1]
        assert "sum_abs_error" in _observation(report, "metric_relation")["verification"]

    def test_too_few_listed_errors_ask_for_more_up_to_the_limit(self, tmp_path: Path) -> None:
        errors = [5.0] * 6 + [1.0] * 30
        report = self._report_for(tmp_path, errors, errors[:3], *_exact(errors))
        assert _one(report, "metric_relation")["cause_status"] == "insufficient_evidence"
        assert _metric(report, "mae")["next_level_inputs"][-1].endswith("(up to 20)")

    def test_twenty_listed_errors_that_do_not_settle_it_ask_for_nothing_impossible(self, tmp_path: Path) -> None:
        errors = [5.0] * 25 + [1.0] * 30
        report = self._report_for(tmp_path, errors, errors[:20], *_exact(errors))
        result = _one(report, "metric_relation")
        assert result["cause_status"] == "insufficient_evidence" and result["needs"] is None
        assert not any("largest" in n for n in _metric(report, "mae")["next_level_inputs"])
        assert "cannot list more than 20" in _observation(report, "metric_relation")["verification"]

    def test_a_settled_verdict_has_the_same_level_whether_or_not_the_gap_is_observed(self, tmp_path: Path) -> None:
        far = [50.0] + [1.0] * 19
        levels = []
        for index, errors in enumerate((far, self.SPREAD)):
            (tmp_path / str(index)).mkdir()
            record = _regression(_abs_error(errors, errors), *_exact(errors))
            report = _report(tmp_path / str(index), [record], [{"metric_id": "mae", "relation_gap": 100.0}])
            assert _one(report, "metric_relation")["status"] == "not_observed"
            levels.append(_metric(report, "mae")["support_level"])
        assert levels == ["diagnose", "diagnose"]

    def test_inconsistent_evidence_asks_to_check_the_source(self, tmp_path: Path) -> None:
        report = self._report_for(tmp_path, [40.0, 12.0] + [1.0] * 38, [40.0, 1.0], 6.67, 2.25)
        assert _metric(report, "mae")["next_level_inputs"][-1] == "RMSE, MAE and abs_error taken from the same evaluation"
        verify = _observation(report, "metric_relation")["verification"]
        assert "does not agree with the recorded metrics" in verify and "were taken from the same evaluation" in verify
        assert "every error" not in verify


class TestSumsOfUnknownPrecision:
    """Sums accumulated in float32 fit a float64 reading too; a gap verdict that float32 error could change is held."""

    VALUE = 1_010_000

    @staticmethod
    def _float32(number: float) -> float:
        return struct.unpack("f", struct.pack("f", number))[0]

    def _item(self, squared: float, listed: int = 0) -> dict[str, Any]:
        item: dict[str, Any] = {"count": 20, "quantiles": dict.fromkeys(["p50", "p90", "p99", "max"], self.VALUE),
                                "sum_abs_error": 20 * self.VALUE, "sum_squared_error": squared}
        if listed:
            item["largest"] = [{"sample": str(i), "abs_error": self.VALUE} for i in range(listed)]
        return item

    def _above(self, item: dict[str, Any]) -> bool | None:
        found = relation({"evidence": {"abs_error": item}}, self.VALUE, self.VALUE, 0.01)
        assert found is not None
        return found.above

    def test_a_float32_sum_of_squares_is_not_read_as_a_gap(self) -> None:
        squared = 0.0
        for _ in range(20):
            squared = self._float32(squared + self._float32(self.VALUE * self.VALUE))
        assert squared != 20 * self.VALUE ** 2
        assert self._above(self._item(squared)) is None

    @pytest.mark.parametrize(("count", "value"), [(5000, 10_000), (20_000, 1000), (10_000, 1500)])
    def test_equal_errors_added_up_in_float32_over_many_samples_show_no_gap(self, count: int, value: int) -> None:
        total = squared = 0.0
        for _ in range(count):
            total, squared = self._float32(total + value), self._float32(squared + self._float32(value * value))
        assert squared / (count * value ** 2) - 1 > 1e-5
        item = {"count": count, "quantiles": dict.fromkeys(["p50", "p90", "p99", "max"], value), "sum_abs_error": total,
                "sum_squared_error": squared}
        found = relation({"evidence": {"abs_error": item}}, value, value, 0.01)
        assert found is not None and found.above is None and found.gap[0] == pytest.approx(0, abs=1e-9)
        declared = relation({"evidence": {"abs_error": {**item, "sum_precision": "float64"}}}, value, value, 0.01)
        assert declared is not None and declared.above is True

    def test_the_cause_shows_what_float32_sums_leave_open(self) -> None:
        total = squared = 0.0
        for error in [1.0] * 19 + [5000.0]:
            total, squared = self._float32(total + error), self._float32(squared + self._float32(error * error))
        item = {"count": 20, "quantiles": {"p50": 1, "p90": 1, "p99": 4050.19, "max": 5000}, "sum_abs_error": total,
                "sum_squared_error": squared, "largest": [{"sample": "a", "abs_error": 5000}]}
        _, cause, status, _ = _error_cause({"abs_error": item}, 1118.03, 250.95)
        assert status == "supported" and cause is not None and "without them RMSE − MAE is 0–" in cause
        exact = {**item, "sum_squared_error": 25_000_019, "sum_precision": "float64"}
        declared = _error_cause({"abs_error": exact}, 1118.03, 250.95)[1]
        assert declared is not None and "without them RMSE − MAE is 0–0.000" in declared

    def test_a_held_verdict_asks_for_the_precision_of_the_sums(self, tmp_path: Path) -> None:
        item = {"count": 5000, "quantiles": dict.fromkeys(["p50", "p90", "p99", "max"], 10_000),
                "sum_abs_error": 50_000_000.0, "sum_squared_error": 500_028_440_576.0}
        result = _one(_report(tmp_path, [_regression({"abs_error": item}, rmse=10_000, mae=10_000)],
                              [{"metric_id": "mae", "relation_gap": 0.01}]), "metric_relation")
        assert result["status"] == "not_applied" and "sum_precision: float64" in result["needs"]

    def test_exact_sums_and_every_error_still_decide(self) -> None:
        assert self._above(self._item(20 * self.VALUE ** 2, listed=20)) is False


class TestEvidenceThatDisagreesWithTheRecord:
    """The RMSE of 5,000 equal errors of 10,000, added up one by one in float32, is 0.28 above their MAE. Float64 sums
    or a list of every error show that the gap is 0, and the recorded value alone must not decide against them."""

    FLOAT32_RMSE = math.sqrt(500_028_440_576 / 5000)
    SUMS: ClassVar[dict[str, Any]] = {
        "count": 5000, "quantiles": dict.fromkeys(["p50", "p90", "p99", "max"], 10_000), "sum_abs_error": 5e7,
        "sum_squared_error": 5e11, "sum_precision": "float64"}

    def _status(self, tmp_path: Path, item: dict[str, Any], gap: float, rmse: float = FLOAT32_RMSE,
                mae: float = 10_000) -> dict:
        return _one(_report(tmp_path, [_regression({"abs_error": item}, rmse=rmse, mae=mae)],
                            [{"metric_id": "mae", "relation_gap": gap}]), "metric_relation")

    def test_sums_that_give_another_answer_hold_the_verdict(self, tmp_path: Path) -> None:
        result = self._status(tmp_path, self.SUMS, 0.01)
        assert result["status"] == "not_applied" and result["cause"] is None
        assert "do not agree with the recorded values" in result["reason"]
        assert "taken from the same evaluation" in result["needs"] and "float64" in result["needs"]

    def test_every_error_listed_that_gives_another_answer_holds_the_verdict(self, tmp_path: Path) -> None:
        item = {"count": 3, "quantiles": dict.fromkeys(["p50", "p90", "p99", "max"], 10_000),
                "largest": [{"sample": str(i), "abs_error": 10_000} for i in range(3)]}
        result = self._status(tmp_path, item, 0.01)
        assert result["status"] == "not_applied" and "do not agree with the recorded values" in result["reason"]

    def test_sums_that_give_the_same_answer_leave_the_verdict(self, tmp_path: Path) -> None:
        result = self._status(tmp_path, self.SUMS, 0.5)
        assert result["status"] == "not_observed" and result["cause_status"] == "inconsistent_evidence"


def test_a_variance_range_never_goes_below_zero(tmp_path: Path) -> None:
    item = {"count": 20, "quantiles": dict.fromkeys(["p50", "p90", "p99", "max"], 1),
            "largest": [{"sample": "0", "abs_error": 1}]}
    result = _one(_report(tmp_path, [_regression({"abs_error": item}, rmse=1, mae=1)],
                          [{"metric_id": "mae", "relation_gap": 0.01}]), "metric_relation")
    assert "RMSE² − MAE² = 0–0.25 is their variance" in result["evidence"]
