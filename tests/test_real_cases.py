"""PRD §12.6: the diagnostic rules on real training logs. The tool's verdicts must match an independent
implementation of the rules, and the documented results of checking each verdict against later evaluations must hold
(docs/validation/real-cases.md)."""

from __future__ import annotations

import csv
import functools
import itertools
import json
import math
import random
import shutil
import statistics
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, ClassVar

import pytest
from analyze_scaling import DEFAULTS as SCALING_DEFAULTS
from analyze_training import CONVERGENCE_DEFAULTS, convergence_metric, is_converged, read_results_csv
from common import early_best_note, schema_errors
from conftest import FakeRunner
from detection_rules import _training_observations
from real_cases import (
    CASES,
    DELTA,
    OVERFIT_GROUPS,
    OVERFIT_VALIDATION,
    OVERFIT_WINDOW,
    Series,
    against_later,
    csv_rows,
    degraded,
    diag_series,
    dips,
    disagreements,
    final_ap,
    overfitting_candidate,
    overfitting_firings,
    recovery_episodes,
    still_improving,
    voc_series,
    yolo_converged,
    zoo_series,
)
from regression_evidence import error_cause as _error_cause
from regression_evidence import normal_p as _normal_p
from run_inspection import inspect_project
from saturation import saturation_progress
from scaling_fit import (
    ScalingRun,
    ScalingUnavailable,
    _base_details,
    _contradiction,
    _decline,
    _doubling_gain,
    _estimate,
    _holdout,
    measured_d_star,
    peaked_early,
    percentile_interval,
)
from scaling_fit import _gain as _gain_between
from seed_noise import SeedSd, seed_spread
from student_t import t_quantile

NOW = datetime(2026, 12, 8, tzinfo=timezone.utc)
TOLERANCE = 0.005
ZOO = {s.name: s for s in zoo_series()}
VOC = voc_series()
DIAG = {s.name: s for s in diag_series()}


def _project(tmp_path: Path, series: Series) -> Path:
    root = tmp_path / series.name
    target = root / ("output/metrics.json" if series.unit == "iteration"
                     else "work_dirs/run/20220101_000000/vis_data/scalars.json")
    target.parent.mkdir(parents=True)
    shutil.copy(CASES / "zoo" / f"{series.name}.json", target)
    diagnostics = [{"metric_id": "box_map50_95", "degradation_tolerance": TOLERANCE,
                    "convergence": {"window": series.window, "unit": series.unit, "delta": DELTA}}]
    (root / "evaluations.json").write_text(json.dumps({"version": 1, "evaluations": [], "diagnostics": diagnostics}))
    return root


def _status(expected: bool | None) -> str:
    return "not_applied" if expected is None else "observed" if expected else "not_observed"


class TestToolMatchesTheRules:
    @pytest.mark.parametrize("name", sorted(ZOO))
    def test_log_verdicts_match_an_independent_implementation(self, tmp_path: Path, name: str) -> None:
        series = ZOO[name]
        report = inspect_project(_project(tmp_path, series), runner=FakeRunner({}), reader=lambda _: None,
                                 now=lambda: NOW, sleep=lambda _: None, system="Linux")
        assert schema_errors("report.schema.json", report) == []
        results = {d["rule"]: d["status"] for d in report["evaluations"]["diagnostics"]
                   if d["metric_id"] == "box_map50_95"}
        assert results["performance_degradation"] == _status(degraded(series.points, TOLERANCE))
        assert results["still_improving"] == _status(still_improving(series.points, series.window))
        final = next(m for m in report["metrics"] if m["metric_id"] == "box_map50_95")
        assert final["value"] == pytest.approx(series.points[-1][1])

    @pytest.mark.parametrize("series", VOC, ids=[s.name for s in VOC])
    def test_yolo_convergence_matches_an_independent_implementation(self, series: Series) -> None:
        rows = read_results_csv(CASES / "voc" / f"{series.name.removeprefix('voc_')}.csv")
        assert is_converged(rows, "box_map50_95") == yolo_converged([v for _, v in series.points])


class TestAgainstLaterEvaluations:
    @pytest.mark.parametrize("series", [*ZOO.values(), *VOC], ids=lambda s: s.name)
    def test_product_and_independent_verdicts_agree_at_every_cut(self, series: Series) -> None:
        assert disagreements(series) == []

    def test_still_improving_never_caught_a_stalled_window(self) -> None:
        results = [against_later(s) for s in [*ZOO.values(), *VOC]]
        totals = [sum(getattr(r, f) for r in results)
                  for f in ("true_positive", "false_positive", "false_negative", "true_negative")]
        assert totals == [309, 8, 2, 0]
        assert totals[0] + totals[2] == 311, "always answering 'still improving' is right at 311 of 319 cuts"

    def test_its_misses_come_before_a_learning_rate_step(self) -> None:
        assert against_later(ZOO["d2_retina_r50_3x"]).missed_at == (204999, 209999)

    @pytest.mark.parametrize("tolerance, flagged, recovered", [(0.002, 276, 267), (0.005, 226, 224), (0.01, 181, 181)])
    def test_drops_before_the_end_of_training_mostly_recover(self, tolerance: float, flagged: int,
                                                             recovered: int) -> None:
        counts = [dips(s, tolerance) for s in [*ZOO.values(), *VOC]]
        assert (sum(c[0] for c in counts), sum(c[1] for c in counts)) == (flagged, recovered)

    def test_no_real_run_ends_degraded_beyond_half_a_point(self) -> None:
        assert not any(degraded(s.points, 0.005) for s in [*ZOO.values(), *VOC])


class TestScalingRuns:
    def test_every_voc_run_is_unconverged_by_the_convergence_window(self) -> None:
        verdicts = [is_converged(read_results_csv(p), "box_map50_95") for p in sorted((CASES / "voc").glob("*.csv"))]
        assert verdicts == [False] * 10


class TestPartialIouEvidence:
    def _record(self, series: Series, ap50_evidence: float) -> dict:
        ap = final_ap(series)
        return {
            "evaluation_id": series.name.replace("_", "-"), "model": {"id": series.name}, "task": "detection",
            "split": "val", "dataset": {"id": "coco2017", "split_hash": None}, "evaluator": {"package": "pycocotools",
            "version": None}, "metrics": [{"metric_id": "box_map50", "raw_value": ap["ap50"]},
                                          {"metric_id": "box_map50_95", "raw_value": ap["ap"]}],
            "source": {"kind": "USER_DECLARED"},
            "evidence": {"ap_by_iou": {"values": [{"iou": 0.5, "ap": ap50_evidence}, {"iou": 0.75, "ap": ap["ap75"]}]}},
        }

    def _relation(self, tmp_path: Path, record: dict) -> dict:
        content = {"version": 1, "evaluations": [record], "diagnostics": [{"metric_id": "box_map50_95",
                                                                             "relation_gap": 0.1}]}
        (tmp_path / "evaluations.json").write_text(json.dumps(content))
        report = inspect_project(tmp_path, runner=FakeRunner({}), reader=lambda _: None, now=lambda: NOW,
                                 sleep=lambda _: None, system="Linux")
        assert schema_errors("report.schema.json", report) == []
        return next(d for d in report["evaluations"]["diagnostics"] if d["rule"] == "metric_relation")

    @pytest.mark.parametrize("name", sorted(ZOO))
    def test_ap50_and_ap75_from_the_log_support_a_cause(self, tmp_path: Path, name: str) -> None:
        series = ZOO[name]
        result = self._relation(tmp_path, self._record(series, final_ap(series)["ap50"]))
        assert result["status"] == "observed" and result["cause"]
        assert "no AP is given between them" in result["evidence"] and "most between" not in result["cause"]

    def test_ap50_from_another_run_gives_no_cause(self, tmp_path: Path) -> None:
        series, other = ZOO["mm_rtmdet_s"], ZOO["mm_rtmdet_l"]
        result = self._relation(tmp_path, self._record(series, final_ap(other)["ap50"]))
        assert result["cause"] is None and "does not match" in result["evidence"]


class TestRunsEndingBelowTheirBest:
    """Four 200-image VOC runs (docs/validation/real-cases.md, section 4): the best epoch is among the first three,
    and the metric then stays flat or falls for the rest of 100 epochs."""

    def _observations(self, series: Series) -> dict[str, dict]:
        convergence = convergence_metric(read_results_csv(series.path), "box_map50_95", CONVERGENCE_DEFAULTS, "")
        return {o["id"]: o for o in _training_observations({"training_convergence": convergence})}

    @pytest.mark.parametrize("name", sorted(DIAG))
    def test_product_and_independent_verdicts_agree_at_every_cut(self, name: str) -> None:
        assert disagreements(DIAG[name]) == []

    def test_still_improving_on_a_stalled_run(self) -> None:
        results = [against_later(s) for s in DIAG.values()]
        totals = [sum(getattr(r, f) for r in results)
                  for f in ("true_positive", "false_positive", "false_negative", "true_negative")]
        assert totals == [0, 120, 0, 200]

    @pytest.mark.parametrize("name", sorted(DIAG))
    def test_every_run_ends_far_below_its_best(self, name: str) -> None:
        points = DIAG[name].points
        assert max(range(len(points)), key=lambda i: points[i][1]) < 3
        assert degraded(points, 0.05)

    @pytest.mark.parametrize("name", sorted(DIAG))
    def test_the_report_warns_that_the_run_ended_below_its_best(self, name: str) -> None:
        observations = self._observations(DIAG[name])
        assert "below_best_epoch" in observations
        causes = observations["below_best_epoch"]["possible_causes"]
        assert causes[0].startswith("the training schedule (learning rate, warmup) lowered accuracy after epoch")

    @pytest.mark.parametrize("name", ["diag_n200_noaug_s0", "diag_n200_noaug_s1"])
    def test_a_rise_below_the_earlier_best_is_named_before_too_few_epochs(self, name: str) -> None:
        causes = self._observations(DIAG[name])["not_converged"]["possible_causes"]
        assert causes[0].startswith("the metric is rising again after falling below its best")

    @pytest.mark.parametrize("name", sorted(DIAG))
    def test_rising_validation_loss_is_not_flagged_as_overfitting(self, name: str) -> None:
        rows = read_results_csv(DIAG[name].path)
        losses = [sum(r[k] for k in ("val/box_loss", "val/cls_loss", "val/dfl_loss")) for r in rows]
        assert losses[-1] > 1.25 * min(losses)
        assert "overfitting_suspected" not in self._observations(DIAG[name])


@pytest.fixture(scope="module")
def diagnostics(tmp_path_factory: pytest.TempPathFactory) -> list[dict]:
    """The diagnostics of the report on the diag evaluations, built once for TestTrainAndClassBreakdowns."""
    root = tmp_path_factory.mktemp("diag")
    content = json.loads((CASES / "diag" / "evaluations.json").read_text())
    for record in content["evaluations"]:
        source = root / record["source"]["path"]
        source.parent.mkdir(parents=True, exist_ok=True)
        source.touch()
    (root / "evaluations.json").write_text(json.dumps(content))
    report = inspect_project(root, runner=FakeRunner({}), reader=lambda _: None, now=lambda: NOW,
                             sleep=lambda _: None, system="Linux")
    assert schema_errors("report.schema.json", report) == []
    return report["evaluations"]["diagnostics"]


class TestTrainAndClassBreakdowns:
    """Every saved checkpoint of the four 200-image runs and the VOC crop classifier, evaluated on its train and val
    splits (docs/validation/real-cases.md, section 4)."""

    def _results(self, diagnostics: list[dict], rule: str, metric_id: str) -> list[dict]:
        return [d for d in diagnostics if d["rule"] == rule and d["metric_id"] == metric_id]

    def test_each_checkpoint_gives_one_train_val_result(self, diagnostics: list[dict]) -> None:
        results = self._results(diagnostics, "train_val_gap", "box_map50_95")
        assert len(results) == 44
        assert all(r["evaluation_ids"][0].removesuffix("-train") == r["evaluation_ids"][1].removesuffix("-val")
                   for r in results)
        assert {r["status"] for r in results} == {"observed"}

    @pytest.mark.parametrize("run, first, last", [("n200-noaug-s0", "12.9pp", "83.2pp"),
                                                  ("n200-default-s1", "8.1pp", "64.2pp")])
    def test_the_detection_gap_widens_from_the_first_epoch_to_the_last(self, diagnostics: list[dict], run: str,
                                                                       first: str, last: str) -> None:
        facts = {r["evaluation_ids"][0]: r["fact"] for r in self._results(diagnostics, "train_val_gap", "box_map50_95")}
        assert f"better by {first}" in facts[f"{run}-epoch0-train"]
        assert f"better by {last}" in facts[f"{run}-last-train"]

    def test_the_classifier_gap_appears_only_after_training(self, diagnostics: list[dict]) -> None:
        results = {r["evaluation_ids"][0]: r for r in self._results(diagnostics, "train_val_gap", "top1_accuracy")}
        assert results["voc-cls-s0-epoch0-train"]["status"] == "not_observed"
        assert results["voc-cls-s0-last-train"]["status"] == "observed"
        assert "better by 19.4pp" in results["voc-cls-s0-last-train"]["fact"]

    def test_class_imbalance_explains_the_top1_macro_f1_gap(self, diagnostics: list[dict]) -> None:
        result = next(r for r in self._results(diagnostics, "metric_relation", "macro_f1")
                      if r["evaluation_ids"] == ["voc-cls-s0-last-val"])
        assert result["status"] == "observed" and "9.2pp" in result["fact"]
        assert "weighted by class size, F1 is 74.1% instead of 65.4%" in result["cause"]
        assert "recorded macro_f1 65.4%" in result["evidence"] and "recorded top1_accuracy 74.6%" in result["evidence"]

    def test_iou_breakdown_agrees_with_the_recorded_map(self, diagnostics: list[dict]) -> None:
        results = self._results(diagnostics, "metric_relation", "box_map50_95")
        assert len(results) == 8 and all("does not match" not in r["evidence"] for r in results)
        assert sorted(r["evaluation_ids"][0] for r in results if r["status"] == "observed") == [
            "n200-default-s0-last-val", "n200-default-s1-last-val"]

    def test_the_val_series_end_degraded_and_the_train_series_do_not(self, diagnostics: list[dict]) -> None:
        results = {r["evaluation_ids"][0]: r["status"]
                   for r in self._results(diagnostics, "performance_degradation", "box_map50_95")}
        assert all(results[f"n200-{run}-epoch0-val"] == "observed"
                   for run in ("noaug-s0", "noaug-s1", "default-s0", "default-s1"))
        assert [results[f"n200-{run}-epoch0-train"] for run in ("noaug-s0", "default-s0", "default-s1")] == [
            "not_observed"] * 3


class TestRegressionEvidence:
    """A linear regression on UCI Auto MPG (docs/validation/real-cases.md, section 5)."""

    def _errors(self) -> list[float]:
        rows = csv_rows(CASES / "regression" / "holdout.csv")
        return [abs(float(r["mpg"]) - float(r["prediction"])) for r in rows]

    def _relation(self, tmp_path: Path, evidence: dict | None = None, gap: float = 0.5) -> dict:
        content = json.loads((CASES / "regression" / "evaluations.json").read_text())
        if evidence is not None:
            content["evaluations"][0]["evidence"] = {"abs_error": evidence}
        content["diagnostics"] = [{"metric_id": "mae", "relation_gap": gap}]
        (tmp_path / "holdout.csv").touch()
        (tmp_path / "evaluations.json").write_text(json.dumps(content))
        report = inspect_project(tmp_path, runner=FakeRunner({}), reader=lambda _: None, now=lambda: NOW,
                                 sleep=lambda _: None, system="Linux")
        assert schema_errors("report.schema.json", report) == []
        return next(d for d in report["evaluations"]["diagnostics"] if d["rule"] == "metric_relation")

    def _evidence(self) -> dict:
        return json.loads((CASES / "regression" / "evaluations.json").read_text())["evaluations"][0]["evidence"][
            "abs_error"]

    def test_recorded_metrics_match_the_holdout_rows(self) -> None:
        errors = self._errors()
        metrics = {m["metric_id"]: m["raw_value"] for m in
                   json.loads((CASES / "regression" / "evaluations.json").read_text())["evaluations"][0]["metrics"]}
        assert len(errors) == 80
        assert math.sqrt(statistics.fmean(e * e for e in errors)) == pytest.approx(metrics["rmse"])
        assert statistics.fmean(errors) == pytest.approx(metrics["mae"])

    def test_the_largest_errors_explain_the_rmse_mae_gap(self, tmp_path: Path) -> None:
        rest = sorted(self._errors(), reverse=True)[9:]
        without = math.sqrt(statistics.fmean(e * e for e in rest)) - statistics.fmean(rest)
        result = self._relation(tmp_path)
        assert result["status"] == "observed" and "RMSE − MAE = 0.928787" in result["fact"]
        assert result["cause_status"] == "supported"
        assert "removing the 9 largest first halves the gap" in result["evidence"]
        assert "the 9 largest errors (11.2% of samples)" in result["cause"]
        assert f"without them RMSE − MAE is {without:.3g} instead of 0.929" in result["cause"]

    def test_quantiles_alone_give_no_cause(self, tmp_path: Path) -> None:
        evidence = {k: v for k, v in self._evidence().items() if k != "largest"}
        result = self._relation(tmp_path, evidence)
        assert result["status"] == "observed" and result["cause"] is None

    def test_the_single_largest_error_gives_no_cause(self, tmp_path: Path) -> None:
        evidence = self._evidence()
        result = self._relation(tmp_path, {**evidence, "largest": evidence["largest"][:1]})
        assert result["status"] == "observed" and result["cause"] is None

    def test_a_gap_below_the_threshold_is_not_observed(self, tmp_path: Path) -> None:
        assert self._relation(tmp_path, gap=1.0)["status"] == "not_observed"


    def test_listing_twenty_errors_gives_the_same_halving_count(self, tmp_path: Path) -> None:
        largest = [{"sample": str(i), "abs_error": e} for i, e in enumerate(sorted(self._errors(), reverse=True)[:20])]
        result = self._relation(tmp_path, {**self._evidence(), "largest": largest})
        assert result["cause_status"] == "supported" and "the 9 largest errors" in result["cause"]


class _RegressionCase:
    CASE: Path
    TARGET = "target"

    def _errors(self) -> list[tuple[str, float]]:
        rows = csv_rows(self.CASE / "holdout.csv")
        return sorted(((r["row_id"], abs(float(r[self.TARGET]) - float(r["prediction"]))) for r in rows),
                      key=lambda item: -item[1])

    def _metrics(self) -> dict[str, float]:
        return {m["metric_id"]: m["raw_value"]
                for m in json.loads((self.CASE / "evaluations.json").read_text())["evaluations"][0]["metrics"]}

    def _relation(self, tmp_path: Path, listed: int | None = None) -> dict:
        content = json.loads((self.CASE / "evaluations.json").read_text())
        if listed is not None:
            content["evaluations"][0]["evidence"]["abs_error"]["largest"] = [
                {"sample": s, "abs_error": e} for s, e in self._errors()[:listed]]
        (tmp_path / "holdout.csv").touch()
        (tmp_path / "evaluations.json").write_text(json.dumps(content))
        report = inspect_project(tmp_path, runner=FakeRunner({}), reader=lambda _: None, now=lambda: NOW,
                                 sleep=lambda _: None, system="Linux")
        assert schema_errors("report.schema.json", report) == []
        return next(d for d in report["evaluations"]["diagnostics"] if d["rule"] == "metric_relation")


class TestRegressionWithSpreadErrors(_RegressionCase):
    """A linear regression on scikit-learn's diabetes data, whose errors are no heavier-tailed than normal
    (docs/validation/real-cases.md, section 5)."""

    CASE = CASES / "regression_diabetes"

    def test_recorded_metrics_match_the_holdout_rows(self) -> None:
        errors = [e for _, e in self._errors()]
        metrics = self._metrics()
        assert len(errors) == 88
        assert math.sqrt(statistics.fmean(e * e for e in errors)) == pytest.approx(metrics["rmse"])
        assert statistics.fmean(errors) == pytest.approx(metrics["mae"])

    def test_ten_listed_errors_do_not_halve_the_gap(self, tmp_path: Path) -> None:
        result = self._relation(tmp_path)
        assert result["status"] == "observed" and result["cause"] is None
        assert result["cause_status"] == "insufficient_evidence"
        assert "removing all 10 listed errors does not halve the gap" in result["evidence"]

    @pytest.mark.parametrize("listed", [19, 20])
    def test_nineteen_errors_halve_the_gap_as_normal_errors_do(self, tmp_path: Path, listed: int) -> None:
        result = self._relation(tmp_path, listed)
        assert result["status"] == "observed" and result["cause"] is None
        assert result["cause_status"] == "not_supported"
        assert "removing the 19 largest first halves the gap" in result["evidence"]


class TestRegressionWithAMildTail(_RegressionCase):
    """A linear regression on the Engel food expenditure data, whose 47 holdout residuals do not reject normality at
    0.01 (Shapiro–Wilk p 0.017) and that lie within the normal sampling spread (docs/validation/real-cases.md,
    section 5)."""

    CASE = CASES / "regression_engel"
    TARGET = "foodexp"

    def test_recorded_metrics_match_the_holdout_rows(self) -> None:
        errors = [e for _, e in self._errors()]
        metrics = self._metrics()
        assert len(errors) == 47
        assert math.sqrt(statistics.fmean(e * e for e in errors)) == pytest.approx(metrics["rmse"])
        assert statistics.fmean(errors) == pytest.approx(metrics["mae"])

    def test_errors_within_the_normal_sampling_spread_give_no_cause(self, tmp_path: Path) -> None:
        result = self._relation(tmp_path)
        assert result["status"] == "observed" and result["cause"] is None
        assert result["cause_status"] == "not_supported"
        assert "removing the 10 largest first halves the gap" in result["evidence"]
        assert _normal_p(47, 10) > 0.05


def _quantile(ordered: list[float], q: float) -> float:
    position = q * (len(ordered) - 1)
    low = math.floor(position)
    return ordered[low] + (ordered[min(low + 1, len(ordered) - 1)] - ordered[low]) * (position - low)


def _halving(path: Path, listed: int) -> tuple[int, str | None, str | None]:
    """k* from the holdout rows alone, and the report's text and status for a record listing `listed` errors."""
    rows = csv_rows(path)
    errors = sorted((abs(float(r["target"]) - float(r["prediction"])) for r in rows), reverse=True)
    rmse, mae = math.sqrt(statistics.fmean(e * e for e in errors)), statistics.fmean(errors)
    gap = rmse - mae
    k_star = next(k for k in range(1, len(errors))
                  if math.sqrt(statistics.fmean(e * e for e in errors[k:])) - statistics.fmean(errors[k:]) <= gap / 2)
    ordered = errors[::-1]
    quantiles = {"p50": _quantile(ordered, 0.5), "p90": _quantile(ordered, 0.9), "p99": _quantile(ordered, 0.99),
                 "max": ordered[-1]}
    largest = [{"sample": str(i), "abs_error": e} for i, e in enumerate(errors[:listed])]
    text, _, status, _ = _error_cause({"abs_error": {"count": len(errors), "quantiles": quantiles, "largest": largest}},
                                   rmse, mae)
    return k_star, text, status


class TestRegressionCauseOnDesignData:
    """The halving-count rule on the four statsmodels datasets that were used, with Auto MPG, diabetes, and Engel, to
    design it (docs/validation/real-cases.md, section 5). Recorded, not evidence."""

    @pytest.mark.parametrize("name, listed, k_star, status", [
        ("grunfeld", 10, 2, "supported"), ("statecrime", 2, 1, "not_supported"),
        ("macrodata", 10, 7, "not_supported"), ("randhie", 20, 28, "insufficient_evidence")])
    def test_status(self, name: str, listed: int, k_star: int, status: str) -> None:
        found, text, given = _halving(CASES / "regression_statsmodels" / f"{name}.csv", listed)
        assert found == k_star and given == status
        if k_star <= listed:
            assert f"removing the {k_star} largest first halves the gap" in text


class TestRegressionCauseOnNewData:
    """The halving-count rule judged on six statsmodels datasets with expectations fixed before fitting
    (docs/validation/real-cases.md, section 5): 4 agree with a heavy-tail reference and anes96 is held; ccard,
    heavy-tailed with one large error among 14, gets p 0.057, which the report marks as near the level."""

    @pytest.mark.parametrize("name, k_star, status", [
        ("anes96", 73, "insufficient_evidence"), ("star98", 15, "not_supported"), ("cancer", 4, "supported"),
        ("ccard", 1, "not_supported"), ("heart", 13, "not_supported"), ("fair", 9, "supported")])
    def test_status(self, name: str, k_star: int, status: str) -> None:
        path = CASES / "regression_kstar" / f"{name}.csv"
        listed = min(20, len(csv_rows(path)))
        found, text, given = _halving(path, listed)
        assert found == k_star and given == status
        assert ("within the simulation's error" in str(text)) == (name == "ccard")


class TestCocoAnnotations:
    """40 images of the official COCO 2017 val annotations, and the two train2017 images with zero-height boxes
    (docs/validation/real-cases.md, section 6)."""

    SAMPLE = CASES / "coco" / "instances_val2017_sample.json"
    TRAIN_PAIR = CASES / "coco" / "instances_train2017_zero_height.json"

    def _project(self, tmp_path: Path, content: dict, skip_image: str | None = None,
                 train: dict | None = None) -> dict:
        splits = {"val": content} if train is None else {"train": train, "val": content}
        (tmp_path / "annotations").mkdir()
        lines = []
        for name, split in splits.items():
            (tmp_path / "annotations" / f"{name}.json").write_text(json.dumps(split))
            images = tmp_path / "images" / name
            images.mkdir(parents=True)
            for image in split["images"]:
                if image["file_name"] != skip_image:
                    (images / image["file_name"]).touch()
            lines.append(f"  {name}: {{annotations: annotations/{name}.json, images: images/{name}}}\n")
        (tmp_path / "inspector.yaml").write_text("version: 1\ncoco:\n" + "".join(lines))
        shutil.copytree(CASES.parent / "frameworks" / "detectron2", tmp_path, dirs_exist_ok=True)
        report = inspect_project(tmp_path, runner=FakeRunner({}), reader=lambda _: None, now=lambda: NOW,
                                 sleep=lambda _: None, system="Linux")
        assert schema_errors("report.schema.json", report) == []
        return report["data_profile"]

    def test_zero_height_train_boxes_are_invalid(self, tmp_path: Path) -> None:
        train, val = json.loads(self.TRAIN_PAIR.read_text()), json.loads(self.SAMPLE.read_text())
        profile = self._project(tmp_path, val, train=train)
        names = {c["id"]: c["name"] for c in train["categories"]}
        valid = [a for a in train["annotations"] if a["bbox"][2] > 0 and a["bbox"][3] > 0]
        in_val = {names[a["category_id"]] for a in val["annotations"]}
        absent = sorted({f"{names[a['category_id']]}: val" for a in valid if names[a["category_id"]] not in in_val})
        checks = {c["check"]: c for c in profile["checks"]}
        assert checks["invalid_box"]["examples"] == ["train annotation 918", "train annotation 2206849"]
        assert profile["splits"]["train"]["instances"] == len(valid) == len(train["annotations"]) - 2
        assert set(checks["class_absent"]["examples"]) <= set(absent)
        assert checks["class_absent"]["count"] == len(absent) > 0
        assert set(checks) == {"invalid_box", "class_absent"}

    def test_a_renamed_val_category_is_a_mismatch(self, tmp_path: Path) -> None:
        train, val = json.loads(self.TRAIN_PAIR.read_text()), json.loads(self.SAMPLE.read_text())
        val["categories"] = [{**c, "name": "renamed"} if c["name"] == "toaster" else c for c in val["categories"]]
        checks = {c["check"]: c for c in self._project(tmp_path, val, train=train)["checks"]}
        assert (checks["category_mismatch"]["count"], checks["category_mismatch"]["examples"]) == (1, ["val"])

    def test_counts_match_an_independent_count(self, tmp_path: Path) -> None:
        content = json.loads(self.SAMPLE.read_text())
        profile = self._project(tmp_path, content)
        annotations = content["annotations"]
        names = {c["id"]: c["name"] for c in content["categories"]}
        annotated = {a["image_id"] for a in annotations}
        assert profile["splits"]["val"] == {
            "images": 40, "annotations_provided": True, "annotated_images": len(annotated),
            "background_images": 40 - len(annotated), "instances": len(annotations),
            "crowd_instances": sum(a["iscrowd"] for a in annotations),
        }
        counts = Counter(names[a["category_id"]] for a in annotations)
        assert profile["class_counts"] == {name: counts.get(name, 0) for name in names.values()}
        assert profile["checks"] == []

    def test_a_missing_image_is_reported(self, tmp_path: Path) -> None:
        content = json.loads(self.SAMPLE.read_text())
        profile = self._project(tmp_path, content, skip_image=content["images"][0]["file_name"])
        assert [(c["check"], c["count"]) for c in profile["checks"]] == [("missing_image_file", 1)]

    def test_an_annotation_of_an_unlisted_image_is_reported(self, tmp_path: Path) -> None:
        content = json.loads(self.SAMPLE.read_text())
        content["annotations"][0]["image_id"] = max(i["id"] for i in content["images"]) + 1
        profile = self._project(tmp_path, content)
        assert [(c["check"], c["count"]) for c in profile["checks"]] == [("orphan_annotation", 1)]
        assert profile["splits"]["val"]["instances"] == len(content["annotations"]) - 1


VOC_SCALE_IMAGES = {20: 1002, 40: 2004, 60: 3007, 80: 4009, 100: 5011}
KITTI_SCALE_IMAGES = {20: 1197, 40: 2394, 60: 3591, 80: 4788, 100: 5985}


RunFile = Callable[[int, int], str]


def _scaling_runs(folder: str, seeds: tuple[int, ...], scales: dict[int, int],
                  file: RunFile | None = None) -> list[ScalingRun]:
    """The scaling runs in `folder` (or where `file` puts each scale and seed), with each run's best epoch as
    analyze_scaling reads it and the image counts of the nested subsets (PRD §12.2)."""
    runs = []
    for seed in seeds:
        for scale, images in scales.items():
            name = file(scale, seed) if file else f"{folder}/p{scale}_s{seed}"
            rows = read_results_csv(CASES / f"{name}.csv")
            values = [r["metrics/mAP50-95(B)"] for r in rows]
            best = max(range(len(values)), key=lambda i: (values[i], -i))
            runs.append(ScalingRun(results=name, images=images, subset=f"p{scale}", seed=seed, value=values[best],
                                   best_epoch=best + 1, last_epoch=len(rows), split_hash=f"sha256:{folder}",
                                   evaluator=("ultralytics", "8.4.226"), missing=(), conditions={},
                                   converged=is_converged(rows, "box_map50_95"),
                                   early_peak=peaked_early(best + 1, len(rows), CONVERGENCE_DEFAULTS["window"])))
    return runs


def _scaling(folder: str, seeds: tuple[int, ...], scales: dict[int, int] = VOC_SCALE_IMAGES,
             file: RunFile | None = None) -> dict:
    """The saturation estimate on the scaling runs in `folder`."""
    runs = _scaling_runs(folder, seeds, scales, file)
    config = {**SCALING_DEFAULTS, "metric_id": "box_map50_95", "source": "scaling_runs.yaml"}
    try:
        return _estimate(config, runs).details
    except ScalingUnavailable as unavailable:
        return {**_base_details(config, runs), **unavailable.details, "reason_code": unavailable.code}


class TestSaturationOnTwoModels:
    """The holdout of PRD §12.2 on yolo11n, and the same runs with yolo11s (docs/validation/real-cases.md, section 8)."""

    def test_yolo11n_predicts_the_held_out_scale(self) -> None:
        holdout = _scaling("voc", (0, 1))["holdout"]
        assert (holdout["predicted"], holdout["actual"], holdout["error_pp"]) == (0.527147, 0.523615, 0.3532)
        assert holdout["coverage"] == 1.0

    def test_yolo11s_peaks_at_the_first_epoch_on_the_smallest_scale(self) -> None:
        details = _scaling("voc_11s", (0, 1))
        assert [(p["images"], p["best_epoch"]) for p in details["points"] if p["best_epoch"] <= 10] == [(1002, 1),
                                                                                                         (1002, 1)]
        assert details["early_peak_runs"] == ["voc_11s/p20_s0", "voc_11s/p20_s1"]
        assert _scaling("voc", (0, 1))["early_peak_runs"] == []

    def test_yolo11s_gives_no_curve_but_a_measured_d_star(self) -> None:
        details = _scaling("voc_11s", (0, 1))
        assert details["reason_code"] is None and details["fit_unavailable"].startswith("unstable_fit: ")
        assert _gain(details) == (2004, 5011, 3.2718, 1.9324, 4.6112)  # D* > 2,004
        seed0 = _scaling("voc_11s", (0,))
        assert seed0["reason_code"] == "undetermined_d_star" and seed0["fit_unavailable"].startswith("unjudged_drop: ")
        assert seed0["decline"] == {"images": 2004, "reference_images": 1002, "drop_pp": 1.7, "tolerance_pp": 0.5,
                                    "verdict": "not_judged"}


class TestSaturationWithYolov8n:
    """yolov8n on the VOC scaling files, with expectations fixed before training (docs/validation/real-cases.md,
    section 8)."""

    def test_no_curve_with_both_seeds_or_either_alone(self) -> None:
        for seeds in ((0, 1), (0,), (1,)):
            details = _scaling("voc_v8n", seeds)
            assert details["fit_unavailable"].startswith("unstable_fit: ") and details["holdout"] is None
            assert details["reason_code"] == (None if len(seeds) == 2 else "undetermined_d_star")
            assert len(details["unconverged_runs"]) == 5 * len(seeds)
        assert _scaling("voc_v8n", (0, 1))["early_peak_runs"] == ["voc_v8n/p20_s1"]
        assert _gain(_scaling("voc_v8n", (0, 1))) == (2004, 5011, 2.8774, 1.59, 4.1648)  # D* > 2,004

    def test_the_gain_per_doubling_does_not_shrink(self) -> None:
        points = _scaling("voc_v8n", (0, 1))["points"]
        mean = {images: sum(p["value"] for p in points if p["images"] == images) / 2 for images in VOC_SCALE_IMAGES.values()}
        assert [round(mean[i] * 100, 2) for i in VOC_SCALE_IMAGES.values()] == [47.11, 49.31, 51.44, 51.86, 53.12]
        assert round((mean[2004] - mean[1002]) * 100, 2) == 2.2
        assert round((mean[4009] - mean[2004]) * 100, 2) == 2.55

    def test_the_seed_0_fit_without_the_largest_scale_misses_it(self) -> None:
        """The report stops at the full fit; the four-scale fit of seed 0 alone succeeds, with an interval a tenth as
        wide as yolo11n's, and the measured value falls outside it."""
        holdout, _ = _holdout(_scaling_runs("voc_v8n", (0,), VOC_SCALE_IMAGES), SCALING_DEFAULTS["min_sizes"])
        assert holdout is not None
        assert (holdout["predicted"], holdout["actual"], holdout["error_pp"]) == (0.526995, 0.53142, -0.4425)
        assert (holdout["interval"]["lower"], holdout["interval"]["upper"], holdout["coverage"]) == (0.525719, 0.52826, 0.0)
        for seeds in ((0, 1), (1,)):
            assert _holdout(_scaling_runs("voc_v8n", seeds, VOC_SCALE_IMAGES), SCALING_DEFAULTS["min_sizes"])[0] is None


def _calib_file(scale: int, seed: int) -> str:
    """The VOC yolo11n runs on CUDA: 1,002 images from the run-to-run noise check, the larger scales from section 14."""
    return f"noise/voc_p20_cuda_s{seed}" if scale == 20 else f"calib/p{scale}_s{seed}"


class TestPredictionIntervalCalibration:
    """yolo11n on the five VOC scales with ten seeds on CUDA, trained to validate a corrected prediction interval
    fixed before training (docs/validation/real-cases.md, section 14). The corrected rule was not adopted."""

    SEEDS = tuple(range(10))

    def _runs(self, seeds: tuple[int, ...]) -> list[ScalingRun]:
        return _scaling_runs("calib", seeds, VOC_SCALE_IMAGES, _calib_file)

    def _holdout(self, seeds: tuple[int, ...]) -> dict | None:
        return _holdout(self._runs(seeds), SCALING_DEFAULTS["min_sizes"])[0]

    def test_the_mean_and_seed_spread_at_each_scale(self) -> None:
        by_scale: dict[int, list[float]] = {}
        for run in self._runs(self.SEEDS):
            by_scale.setdefault(run.images, []).append(100 * run.value)
        assert [round(statistics.fmean(v), 2) for v in by_scale.values()] == [46.47, 49.63, 50.99, 52.18, 52.84]
        assert [round(statistics.stdev(v), 2) for v in by_scale.values()] == [0.67, 0.61, 0.44, 0.34, 0.48]

    def test_one_seed_rarely_fits_and_misses_when_it_does(self) -> None:
        fitted = {seed: self._holdout((seed,)) for seed in self.SEEDS}
        assert [seed for seed, holdout in fitted.items() if holdout] == [0]
        holdout = fitted[0]
        assert holdout is not None
        assert (holdout["error_pp"], holdout["coverage"]) == (-1.3061, 0.0)
        assert round(100 * (holdout["interval"]["upper"] - holdout["interval"]["lower"]), 2) == 1.54

    def test_one_of_the_five_disjoint_pairs_fits(self) -> None:
        pairs = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
        assert [pair for pair in pairs if self._holdout(pair)] == [(0, 1)]

    def test_the_order_of_the_runs_does_not_change_the_estimate(self) -> None:
        config = {**SCALING_DEFAULTS, "metric_id": "box_map50_95", "source": "scaling_runs.yaml"}
        runs = self._runs(self.SEEDS)
        orders = [runs, runs[::-1], sorted(runs, key=lambda r: r.images)]
        details = [_estimate(config, ordered).details for ordered in orders]
        assert details[0] == details[1] == details[2]

    def test_the_ten_seeds_give_an_estimate_far_above_the_first_pair(self) -> None:
        details = _scaling("calib", self.SEEDS, VOC_SCALE_IMAGES, _calib_file)
        assert details["reason_code"] is None and _gain(details) == (2004, 5011, 2.424, 2.1012, 2.7469)
        assert details["fit"]["a_inf"] == 0.645897
        assert details["fit"]["a_inf_interval"] == {"level": 0.9, "lower": 0.574729, "upper": 0.841953}
        # with the runs drawn in file order (section 14) the holdout was not run: 82 of 400 refits failed
        holdout = details["holdout"]
        assert (holdout["error_pp"], holdout["coverage"]) == (0.0106, 0.9)
        assert details["early_peak_runs"] == ["noise/voc_p20_cuda_s6", "noise/voc_p20_cuda_s8"]
        # the two MPS seeds of PRD §12.2 put A_inf at 54.8% with an interval that ends below the ten seeds' value
        mps = _scaling("voc", (0, 1))["fit"]["a_inf_interval"]
        assert mps["upper"] < details["fit"]["a_inf"]

    def test_a_curve_for_three_of_the_ten_single_seeds(self) -> None:
        details = [_scaling("calib", (seed,), VOC_SCALE_IMAGES, _calib_file) for seed in self.SEEDS]
        assert sum(d["fit"] is not None for d in details) == 3
        assert {d["reason_code"] for d in details} == {"undetermined_d_star"}  # one run per scale gives no D*


def _gain(details: dict) -> tuple[int, int, float, float, float]:
    """The measured gain per doubling behind D*: from and to which scale, its value and 90% interval in pp."""
    gain = details["doubling_gain"]
    return gain["from_images"], gain["to_images"], gain["value_pp"], gain["interval"]["lower"], gain["interval"]["upper"]


def _d_star(folder: str, seeds: tuple[int, ...], file: RunFile | None = None) -> tuple[Any, float, float, float]:
    """The D* the report shows, and the fitted D* with its 90% bootstrap interval (capped at 10^9), which the report
    showed before D* was read from the runs (docs/validation/real-cases.md, sections 15 and 16)."""
    config = {**SCALING_DEFAULTS, "metric_id": "box_map50_95", "source": "scaling_runs.yaml"}
    analysis = _estimate(config, _scaling_runs(folder, seeds, VOC_SCALE_IMAGES, file))
    assert analysis.curve is not None
    epsilon = config["epsilon"]
    interval = percentile_interval([min(f.d_star(epsilon), 1e9) for f in analysis.curve.fits])
    return analysis.metric["value"], analysis.curve.fit.d_star(epsilon), interval["lower"], interval["upper"]


class TestDStarAcrossSeeds:
    """yolo11n on the five VOC scales with seeds 10-19 on CUDA, trained to validate showing D* only where its
    interval lies in the supported range, a rule fixed before training and not adopted (section 15)."""

    SUPPORTED = (1002, 4 * 5011)

    def test_two_sets_of_ten_seeds_disagree_on_d_star(self) -> None:
        shown_a, point_a, low_a, high_a = _d_star("calib", tuple(range(10)), _calib_file)
        shown_b, point_b, low_b, high_b = _d_star("dstar", tuple(range(10, 20)))
        assert (round(point_a), round(low_a)) == (65713, 10318)
        assert (round(point_b), round(low_b), round(high_b)) == (11751, 4946, 110790)
        assert low_a <= point_b <= high_a and low_b <= point_a <= high_b
        assert high_b > self.SUPPORTED[1]  # the report showed 11,751 without its interval
        assert shown_a == shown_b == {"greater_than": 2004}  # what both sets measure (section 16)

    @pytest.mark.parametrize(("seeds", "measured", "point", "low", "high"), [
        ((17, 18), None, 2416, 1932, 3610), ((18, 19), None, 3338, 2326, 6158)])
    def test_an_interval_inside_the_range_can_exclude_both_references(self, seeds: tuple[int, int],
                                                                      measured: dict | None, point: int, low: int,
                                                                      high: int) -> None:
        shown, fitted, lower, upper = _d_star("dstar", seeds)
        assert (round(fitted), round(lower), round(upper)) == (point, low, high)
        assert shown == measured  # read from the pair's measured gain per doubling (sections 16 and 18)
        assert self.SUPPORTED[0] <= lower and upper <= self.SUPPORTED[1]
        assert upper < 11751  # below both ten-seed points, 11,751 and 65,713


WILDLIFE_SCALE_IMAGES = {64: 64, 128: 128, 256: 256, 513: 513, 1027: 1027}


def _wildlife_file(scale: int, seed: int) -> str:
    return f"wildlife/n{scale}_s{seed}"


def _voc_twenty_file(scale: int, seed: int) -> str:
    return _calib_file(scale, seed) if seed < 10 else f"dstar/p{scale}_s{seed}"


class TestMeasuredDStar:
    """D* read from the measured gain over the largest doubling, a rule chosen on the VOC seeds 0-19 and fixed before
    50 african-wildlife runs validated it (docs/validation/real-cases.md, section 16). Since section 18 the interval is
    the wider of two: with the spread pooled over every repeated scale and with that of the two scales alone."""

    SEEDS = tuple(range(10))

    def _runs(self, seeds: tuple[int, ...]) -> list[ScalingRun]:
        return _scaling_runs("wildlife", seeds, WILDLIFE_SCALE_IMAGES, _wildlife_file)

    def test_the_mean_and_seed_spread_at_each_scale(self) -> None:
        by_scale: dict[int, list[float]] = {}
        for run in self._runs(self.SEEDS):
            by_scale.setdefault(run.images, []).append(100 * run.value)
        assert [round(statistics.fmean(v), 2) for v in by_scale.values()] == [51.04, 59.7, 66.16, 71.08, 75.39]
        assert [round(statistics.stdev(v), 2) for v in by_scale.values()] == [2.7, 0.98, 0.81, 0.57, 0.6]

    def test_ten_seeds_put_d_star_above_513_images(self) -> None:
        value, _, gain = measured_d_star(self._runs(self.SEEDS), SCALING_DEFAULTS["epsilon"])
        assert value == {"greater_than": 513}
        assert gain is not None and (gain["value_pp"], gain["interval"]["lower"], gain["interval"]["upper"]) == (
            4.3024, 3.2638, 5.3409)

    def test_no_seed_pair_disagrees_with_the_ten_seeds(self) -> None:
        results = [measured_d_star(self._runs(pair), SCALING_DEFAULTS["epsilon"])
                   for pair in itertools.combinations(self.SEEDS, 2)]
        values = [value for value, _, _ in results]
        assert (values.count({"greater_than": 513}), values.count(None), len(values)) == (36, 9, 45)

    @pytest.mark.parametrize(("pair", "fitted"), [((2, 6), 4059), ((6, 7), 2943), ((6, 9), 3810)])
    def test_the_fitted_d_star_shown_before_lay_below_the_ten_seed_interval(self, pair: tuple[int, int],
                                                                          fitted: int) -> None:
        config = {**SCALING_DEFAULTS, "metric_id": "box_map50_95", "source": "scaling_runs.yaml"}
        ten = _estimate(config, self._runs(self.SEEDS)).curve
        curve = _estimate(config, self._runs(pair)).curve
        assert ten is not None and curve is not None
        epsilon = config["epsilon"]
        interval = percentile_interval([min(f.d_star(epsilon), 1e9) for f in ten.fits])
        assert (ten.fit.d_star(epsilon), interval["lower"], interval["upper"]) == pytest.approx((23003, 7230, 84338),
                                                                                                abs=1)
        assert round(curve.fit.d_star(epsilon)) == fitted < interval["lower"]

    def test_on_the_voc_development_seeds_no_pair_says_d_star_is_below_the_largest_scale(self) -> None:
        def statement(seeds: tuple[int, ...]) -> Any:
            runs = _scaling_runs("dstar", seeds, VOC_SCALE_IMAGES, _voc_twenty_file)
            return measured_d_star(runs, SCALING_DEFAULTS["epsilon"])[0]

        assert statement(tuple(range(20))) == {"greater_than": 2004}
        pairs = [statement(pair) for pair in itertools.combinations(range(20), 2)]
        assert (pairs.count({"greater_than": 2004}), pairs.count(None), len(pairs)) == (115, 75, 190)


def _gain_of(result: tuple[Any, str, dict | None]) -> tuple[float, float, float]:
    gain = result[2]
    assert gain is not None
    return gain["value_pp"], gain["interval"]["lower"], gain["interval"]["upper"]


class TestDStarBelowTheData:
    """The "< Dmax" side of the measured D*, on african-wildlife with only the Detect head trained (freeze=23), seeds
    10-19, with epsilon values fixed from a pilot before training (docs/validation/real-cases.md, section 17)."""

    SEEDS = tuple(range(10, 20))
    STATEMENT_SCALES = (64, 128, 256, 513)

    def _runs(self, seeds: tuple[int, ...], scales: tuple[int, ...]) -> list[ScalingRun]:
        return [run for run in _scaling_runs("wildlife_f23", seeds, WILDLIFE_SCALE_IMAGES,
                                             lambda scale, seed: f"wildlife_f23/n{scale}_s{seed}")
                if run.images in scales]

    def _statements(self, epsilon: float) -> list[Any]:
        return [measured_d_star(self._runs(pair, self.STATEMENT_SCALES), epsilon)[0]
                for pair in itertools.combinations(self.SEEDS, 2)]

    @pytest.mark.parametrize(("freeze", "means", "gain"), [
        (10, [61.24, 64.72, 68.9, 73.09, 76.34], 4.18), (22, [64.77, 70.41, 72.46, 74.52, 75.95], 2.06),
        (23, [65.92, 69.5, 71.14, 72.93, 74.52], 1.79)])
    def test_the_pilot_gained_too_much_for_the_default_epsilon(self, freeze: int, means: list[float],
                                                               gain: float) -> None:
        runs = _scaling_runs("wildlife_pilot", (0, 1), WILDLIFE_SCALE_IMAGES,
                             lambda scale, seed: f"wildlife_pilot/f{freeze}_n{scale}_s{seed}")
        mean = {s: 100 * statistics.fmean(r.value for r in runs if r.images == s) for s in WILDLIFE_SCALE_IMAGES}
        assert [round(v, 2) for v in mean.values()] == means
        assert round((mean[513] - mean[256]) / math.log2(513 / 256), 2) == gain > 0.5

    def test_the_mean_and_seed_spread_at_each_scale(self) -> None:
        by_scale: dict[int, list[float]] = {}
        for run in self._runs(self.SEEDS, tuple(WILDLIFE_SCALE_IMAGES)):
            by_scale.setdefault(run.images, []).append(100 * run.value)
        assert [round(statistics.fmean(v), 2) for v in by_scale.values()] == [66.53, 69.26, 71.53, 72.91, 74.51]
        assert [round(statistics.stdev(v), 2) for v in by_scale.values()] == [1.13, 0.78, 0.52, 0.47, 0.53]

    @pytest.mark.parametrize(("epsilon", "below", "none"), [(0.03, 20, 25), (0.02, 4, 41)])
    def test_d_star_below_513_holds_when_epsilon_is_above_the_gain(self, epsilon: float, below: int,
                                                                   none: int) -> None:
        ten = measured_d_star(self._runs(self.SEEDS, self.STATEMENT_SCALES), epsilon)
        assert ten[0] == {"less_than": 513} and _gain_of(ten) == (1.3711, 0.7908, 1.9515)
        statements = self._statements(epsilon)
        assert (statements.count({"less_than": 513}), statements.count(None)) == (below, none)
        holdout = measured_d_star(self._runs(self.SEEDS, (513, 1027)), epsilon)
        assert _gain_of(holdout) == (1.6037, 1.2164, 1.9911) and holdout[2]["interval"]["lower"] <= 100 * epsilon

    def test_at_the_default_epsilon_no_pair_says_below_513(self) -> None:
        epsilon = SCALING_DEFAULTS["epsilon"]
        assert measured_d_star(self._runs(self.SEEDS, self.STATEMENT_SCALES), epsilon)[0] is None
        statements = self._statements(epsilon)
        assert (statements.count({"greater_than": 256}), statements.count({"less_than": 513}),
                statements.count(None)) == (0, 0, 45)
        pair = measured_d_star(self._runs((11, 12), self.STATEMENT_SCALES), epsilon)
        assert pair[0] is None and _gain_of(pair) == (0.4253, -1.3415, 2.1921)
        next_doubling = measured_d_star(self._runs((11, 12), (513, 1027)), epsilon)
        assert next_doubling[0] == {"greater_than": 513} and _gain_of(next_doubling) == (1.9617, 1.4191, 2.5044)
        ten_next = measured_d_star(self._runs(self.SEEDS, (513, 1027)), epsilon)
        assert ten_next[0] == {"greater_than": 513}


class TestPooledSpread:
    """100 frozen-layer african-wildlife runs, trained to validate a spread pooled over every repeated scale and read
    here with the wider of that and the two scales' own (docs/validation/real-cases.md, section 18)."""

    ARMS: ClassVar[dict[int, tuple[int, ...]]] = {22: tuple(range(10, 20)), 23: tuple(range(20, 30))}

    def _runs(self, freeze: int, seeds: tuple[int, ...], scales: tuple[int, ...]) -> list[ScalingRun]:
        return [run for run in _scaling_runs("wildlife_pooled", seeds, WILDLIFE_SCALE_IMAGES,
                                             lambda scale, seed: f"wildlife_pooled/f{freeze}_n{scale}_s{seed}")
                if run.images in scales]

    @pytest.mark.parametrize(("freeze", "scales", "gain"), [
        (22, (256, 513), (1.7534, 1.3996, 2.1072)), (22, (513, 1027), (1.5262, 1.1322, 1.9201)),
        (23, (256, 513), (1.1479, 0.7798, 1.5159)), (23, (513, 1027), (1.9054, 1.5868, 2.2241))])
    def test_the_ten_seed_gain_over_each_doubling(self, freeze: int, scales: tuple[int, ...],
                                                  gain: tuple[float, float, float]) -> None:
        assert _gain_of(measured_d_star(self._runs(freeze, self.ARMS[freeze], scales), 0.01)) == gain

    def test_the_wrong_statements_at_epsilon_1_5_come_from_a_gain_that_grows(self) -> None:
        """The held-out doubling gains more than 1.5pp, so every "< 513" at that epsilon is wrong."""
        below = [subset for size in (2, 3) for subset in itertools.combinations(self.ARMS[23], size)
                 if measured_d_star(self._runs(23, subset, (64, 128, 256, 513)), 0.015)[0] == {"less_than": 513}]
        assert below == [(22, 23, 25), (22, 23, 29), (22, 25, 29)]

    def test_over_twenty_seeds_the_second_doubling_gains_more(self) -> None:
        def gain(scales: tuple[int, ...]) -> tuple[float, float, float]:
            earlier = [run for run in _scaling_runs("wildlife_f23", tuple(range(10, 20)), WILDLIFE_SCALE_IMAGES,
                                                    lambda scale, seed: f"wildlife_f23/n{scale}_s{seed}")
                       if run.images in scales]
            return _gain_of(measured_d_star(earlier + self._runs(23, self.ARMS[23], scales), 0.01))

        assert gain((256, 513)) == (1.2595, 1.0061, 1.5129)
        assert gain((513, 1027)) == (1.7546, 1.5128, 1.9964)


def _mean_interval(values: list[float]) -> tuple[float, float, float]:
    """The mean and its 90% t interval."""
    mean = statistics.fmean(values)
    half = t_quantile(0.95, len(values) - 1) * statistics.stdev(values) / math.sqrt(len(values))
    return round(mean, 2), round(mean - half, 2), round(mean + half, 2)


class TestImageDraws:
    """freeze=23 on african-wildlife, seeds 100-159, on the 256 and 513 images every earlier seed shared (fixed) and on
    a new draw per seed (own), fixed before training (docs/validation/real-cases.md, section 19)."""

    SEEDS = tuple(range(100, 160))

    def _runs(self, draws: str) -> list[ScalingRun]:
        """Both draws share the runs on all 1,027 images."""
        return _scaling_runs("wildlife_draws", self.SEEDS, {256: 256, 513: 513, 1027: 1027},
                             lambda scale, seed: f"wildlife_draws/{'full' if scale == 1027 else draws}_n{scale}_s{seed}")

    def _values(self, draws: str, images: int) -> list[float]:
        return [100 * run.value for run in self._runs(draws) if run.images == images]

    def _growth(self, draws: str) -> list[float]:
        """Per seed, the gain per doubling from 513 to 1,027 images less the one from 256 to 513."""
        small, middle, full = (self._values(draws, images) for images in (256, 513, 1027))
        return [(c - b) / math.log2(1027 / 513) - (b - a) / math.log2(513 / 256)
                for a, b, c in zip(small, middle, full, strict=True)]

    def test_the_gain_grows_on_the_shared_draw_and_not_over_new_draws(self) -> None:
        fixed, own = self._growth("fixed"), self._growth("own")
        assert _mean_interval(fixed) == (0.48, 0.27, 0.70)
        assert _mean_interval(own) == (-0.26, -0.50, -0.01)
        assert _mean_interval([a - b for a, b in zip(fixed, own, strict=True)]) == (0.74, 0.43, 1.05)

    @pytest.mark.parametrize(("images", "difference", "variance_ratio"), [(256, (0.81, 0.64, 0.99), 2.38),
                                                                          (513, (0.04, -0.11, 0.18), 1.16)])
    def test_the_shared_256_images_score_above_new_draws_and_the_513_do_not(
            self, images: int, difference: tuple[float, float, float], variance_ratio: float) -> None:
        fixed, own = self._values("fixed", images), self._values("own", images)
        assert _mean_interval([a - b for a, b in zip(fixed, own, strict=True)]) == difference
        assert round(statistics.variance(own) / statistics.variance(fixed), 2) == variance_ratio

    def test_sixty_seeds_on_one_draw_still_state_a_wrong_bound(self) -> None:
        """At epsilon 1.5pp the shared draw says "< 513", and the next doubling gains more than 1.5pp."""
        def statement(draws: str, scales: tuple[int, ...]) -> Any:
            return measured_d_star([run for run in self._runs(draws) if run.images in scales], 0.015)[0]

        assert statement("fixed", (256, 513)) == {"less_than": 513}
        assert statement("fixed", (513, 1027)) == {"greater_than": 513}
        assert statement("own", (256, 513)) == {"greater_than": 256}


class TestSaturationOnASecondDataset:
    """yolo11n on nested KITTI subsets, with expectations fixed before training (docs/validation/real-cases.md,
    section 12)."""

    def test_no_curve_with_both_seeds_or_either_alone(self) -> None:
        for seeds in ((0, 1), (0,), (1,)):
            details = _scaling("kitti", seeds, KITTI_SCALE_IMAGES)
            assert details["fit_unavailable"].startswith("unstable_fit: ")
            assert (details["holdout"], details["early_peak_runs"]) == (None, [])
            assert details["reason_code"] == (None if len(seeds) == 2 else "undetermined_d_star")
            assert len(details["unconverged_runs"]) == 5 * len(seeds)
        assert _gain(_scaling("kitti", (0, 1), KITTI_SCALE_IMAGES)) == (2394, 5985, 7.7841, 6.7394, 8.8288)

    def test_the_fit_without_the_largest_scale_fails_too(self) -> None:
        """The report stops at the full fit, so the holdout's own fit is checked directly."""
        for seeds in ((0, 1), (0,), (1,)):
            runs = _scaling_runs("kitti", seeds, KITTI_SCALE_IMAGES)
            assert _holdout(runs, SCALING_DEFAULTS["min_sizes"]) == (None, "the fit without the largest data scale failed")

    def test_the_gain_per_doubling_does_not_shrink(self) -> None:
        points = _scaling("kitti", (0, 1), KITTI_SCALE_IMAGES)["points"]
        mean = {images: sum(p["value"] for p in points if p["images"] == images) / 2 for images in KITTI_SCALE_IMAGES.values()}
        assert [round(mean[i] * 100, 2) for i in KITTI_SCALE_IMAGES.values()] == [40.6, 47.34, 51.59, 55.12, 57.63]
        assert round((mean[2394] - mean[1197]) * 100, 2) == 6.74
        assert round((mean[4788] - mean[2394]) * 100, 2) == 7.77


def _best_pp(path: Path) -> float:
    return max(r["metrics/mAP50-95(B)"] for r in read_results_csv(path)) * 100


def _seed_bests(dataset: str) -> list[float]:
    return [_best_pp(CASES / dataset / f"p20_s{s}.csv") for s in (0, 1)] + [
        _best_pp(CASES / "noise" / f"{dataset}_p20_s{s}.csv") for s in range(2, 10)]


class TestRunToRunNoise:
    """Ten seeds and three runs of one seed of one setup, on VOC (MPS) and KITTI (CUDA), with expectations fixed
    before training (docs/validation/real-cases.md, section 13)."""

    @pytest.mark.parametrize(("dataset", "sd", "spread", "over_half"), [("voc", 0.732, 2.607, 28),
                                                                         ("kitti", 0.356, 1.102, 19)])
    def test_the_spread_over_ten_seeds(self, dataset: str, sd: float, spread: float, over_half: int) -> None:
        bests = _seed_bests(dataset)
        assert round(statistics.stdev(bests), 3) == sd
        assert round(max(bests) - min(bests), 3) == spread
        assert sum(abs(a - b) > 0.5 for a, b in itertools.combinations(bests, 2)) == over_half

    def test_the_same_setup_on_another_device(self) -> None:
        """The VOC setup again on CUDA (RTX 5060 Ti) with seeds 0-9, only the device changed (section 13)."""
        mps = _seed_bests("voc")
        cuda = [_best_pp(CASES / "noise" / f"voc_p20_cuda_s{s}.csv") for s in range(10)]
        sd_mps, sd_cuda = statistics.stdev(mps), statistics.stdev(cuda)
        assert round(statistics.mean(cuda), 3) == 46.466 and round(sd_cuda, 3) == 0.665
        shift = statistics.mean(cuda) - statistics.mean(mps)
        assert round(shift, 3) == 0.277 and abs(shift) <= 2 * math.sqrt(sd_mps ** 2 / 10 + sd_cuda ** 2 / 10)
        limit = 2 * math.hypot(sd_mps, sd_cuda)
        assert sum(abs(a - b) > limit for a in mps for b in cuda) == 4
        assert not any(a == b for a, b in zip(mps, cuda))
        assert round(statistics.correlation(mps, cuda), 3) == 0.763

    @pytest.mark.parametrize("dataset", ["voc", "kitti"])
    def test_one_seed_repeats_exactly(self, dataset: str) -> None:
        def without_time(path: Path) -> list[list[str]]:
            with path.open(newline="") as handle:
                return [[cell.strip() for i, cell in enumerate(row) if i != 1] for row in csv.reader(handle)]
        first = without_time(CASES / dataset / "p20_s0.csv")
        for repeat in (1, 2):
            assert without_time(CASES / "noise" / f"{dataset}_p20_s0_r{repeat}.csv") == first


class TestOverfittingAfterAMidTrainingPeak:
    """Two runs that peak at epoch 36 and 33 and then overfit, and the frozen candidate rule, which the report's
    overfitting_suspected now implements, on 18 runs (docs/validation/real-cases.md, section 7)."""

    POSITIVE = OVERFIT_GROUPS["mid-training peak"]

    def _report(self, name: str) -> tuple[int, ...]:
        rows = read_results_csv(CASES / f"{name}.csv")
        cuts = range(OVERFIT_WINDOW + 1, len(rows) + 1)
        return tuple(n for n in cuts if convergence_metric(rows[:n], "box_map50_95", CONVERGENCE_DEFAULTS, "")
                     ["provenance"]["conditions"]["overfitting_suspected"])

    @pytest.mark.parametrize("name, best, loss_min", [("diag/n200_lowlr3e4_s0", 36, 18),
                                                      ("diag/n200_lowlr3e4_s1", 33, 11)])
    def test_below_best_epoch_names_overfitting_first(self, name: str, best: int, loss_min: int) -> None:
        convergence = convergence_metric(read_results_csv(CASES / f"{name}.csv"), "box_map50_95",
                                         CONVERGENCE_DEFAULTS, "")
        observations = {o["id"]: o for o in _training_observations({"training_convergence": convergence})}
        observation = observations["below_best_epoch"]
        assert f"at epoch {best}" in observation["fact"] and f"lowest at epoch {loss_min}" in observation["fact"]
        assert observation["possible_causes"][0] == "the model kept training past its best point and started to overfit"
        assert observations["overfitting_suspected"]["fact"].startswith(
            f"Over epochs 91–100, the median box_map50_95 was {'47.9' if best == 36 else '47.3'}%")
        assert f"around the best epoch {best}" in observations["overfitting_suspected"]["fact"]

    @pytest.mark.parametrize("window", [10, 99, 100, 200])
    def test_overfitting_is_reported_whatever_the_convergence_window(self, window: int) -> None:
        params = {**CONVERGENCE_DEFAULTS, "window": window}
        convergence = convergence_metric(read_results_csv(CASES / "diag/n200_lowlr3e4_11s_s1.csv"), "box_map50_95",
                                         params, "")
        observations = {o["id"] for o in _training_observations({"training_convergence": convergence})}
        assert "overfitting_suspected" in observations

    @pytest.mark.parametrize("name", [n for names in OVERFIT_GROUPS.values() for n in names])
    def test_the_report_rule_matches_the_frozen_candidate_on_every_cut(self, name: str) -> None:
        assert self._report(name) == overfitting_firings(name, overfitting_candidate).fired_at

    @pytest.mark.parametrize("gate, expected", [
        (False, {"mid-training peak": (105, 0, 2), "early peak": (439, 0, 5), "dip and recovery": (3, 3, 0),
                 "did not learn": (0, 0, 0)}),
        (True, {"mid-training peak": (105, 0, 2), "early peak": (0, 0, 0), "dip and recovery": (0, 0, 0),
                "did not learn": (0, 0, 0)}),
    ])
    def test_candidate_firings_by_group(self, gate: bool, expected: dict[str, tuple[int, int, int]]) -> None:
        def rule(rows: list[dict[str, str]]) -> bool:
            return overfitting_candidate(rows, gate)

        results = {group: [overfitting_firings(n, rule) for n in names] for group, names in OVERFIT_GROUPS.items()}
        assert sum(f.cuts for runs in results.values() for f in runs) == 920
        assert {group: (sum(len(f.fired_at) for f in runs), sum(len(f.false_alarms) for f in runs),
                        sum(f.at_end for f in runs)) for group, runs in results.items()} == expected

    @pytest.mark.parametrize("name, first, at_end", [
        ("diag/n200_lowlr3e4_aug_s0", None, False), ("diag/n200_lowlr3e4_aug_s1", 57, True),
        ("diag/p20_lowlr3e4_noaug_s0", 22, True), ("diag/p20_lowlr3e4_noaug_s1", None, False),
        ("diag/p20_lowlr3e4_aug_s0", 83, True), ("diag/p20_lowlr3e4_aug_s1", 50, True),
    ])
    def test_validation_runs_raise_no_false_alarm(self, name: str, first: int | None, at_end: bool) -> None:
        firings = overfitting_firings(name, overfitting_candidate)
        assert self._report(name) == firings.fired_at
        assert (firings.fired_at[0] if firings.fired_at else None, firings.at_end, firings.false_alarms) == (
            first, at_end, ())

    def test_validation_runs_hold_four_recovery_episodes(self) -> None:
        assert [len(recovery_episodes(n)) for n in OVERFIT_VALIDATION] == [2, 0, 0, 0, 1, 1]

    @pytest.mark.parametrize("name, best, last, first, episodes", [
        ("diag/n200_lowlr3e4_11s_s0", 16, "ended at 58.5%", 34, []),
        ("diag/n200_lowlr3e4_11s_s1", 20, "ended at 58.4%", 30, []),
        ("diag/n200_lowlr3e4_aug_11s_s0", 32, "ended at 56.5%", 51, []),
        ("diag/n200_lowlr3e4_aug_11s_s1", 52, "ended at 57.2%", 62, [(30, 43)]),
    ])
    def test_a_larger_model_is_flagged_from_its_first_firing_to_the_end(
            self, name: str, best: int, last: str, first: int, episodes: list[tuple[int, int]]) -> None:
        rows = read_results_csv(CASES / f"{name}.csv")
        firings = overfitting_firings(name, overfitting_candidate)
        assert self._report(name) == firings.fired_at == tuple(range(first, len(rows) + 1))
        assert firings.false_alarms == () and recovery_episodes(name) == episodes
        convergence = convergence_metric(rows, "box_map50_95", CONVERGENCE_DEFAULTS, "")
        observations = {o["id"]: o for o in _training_observations({"training_convergence": convergence})}
        assert f"at epoch {best}" in observations["below_best_epoch"]["fact"]
        assert last in observations["below_best_epoch"]["fact"]
        assert observations["below_best_epoch"]["possible_causes"][0] == (
            "the model kept training past its best point and started to overfit")
        assert f"around the best epoch {best}" in observations["overfitting_suspected"]["fact"]

    @pytest.mark.parametrize("name, best, first", [
        ("diag/n200_lowlr3e4_aug_11s_s2", 31, 55), ("diag/n200_lowlr3e4_aug_11s_s3", 34, 50),
        ("diag/p20_lowlr3e4_aug_11s_s0", 17, 34), ("diag/p20_lowlr3e4_aug_11s_s1", 18, 46),
    ])
    def test_a_search_for_yolo11s_recovery_episodes_found_lasting_declines(self, name: str, best: int,
                                                                            first: int) -> None:
        firings = overfitting_firings(name, overfitting_candidate)
        assert self._report(name) == firings.fired_at
        assert (firings.fired_at[0], firings.at_end, firings.false_alarms) == (first, True, ())
        assert recovery_episodes(name) == []
        convergence = convergence_metric(read_results_csv(CASES / f"{name}.csv"), "box_map50_95",
                                         CONVERGENCE_DEFAULTS, "")
        observations = {o["id"]: o for o in _training_observations({"training_convergence": convergence})}
        assert f"at epoch {best}" in observations["below_best_epoch"]["fact"]
        assert f"around the best epoch {best}" in observations["overfitting_suspected"]["fact"]

    def test_the_yolo11s_scaling_runs_never_fire(self) -> None:
        names = [f"voc_11s/p{scale}_s{seed}" for scale in (20, 40, 60, 80, 100) for seed in (0, 1)]
        assert all(self._report(n) == () and recovery_episodes(n) == [] for n in names)

    def test_the_candidate_first_fires_ten_epochs_after_the_peak(self) -> None:
        assert [overfitting_firings(n, overfitting_candidate).fired_at[0] for n in self.POSITIVE] == [46, 44]


class TestStallAndSlowImprovement:
    """The convergence verdict cut after every epoch of the VOC runs, against the median of the 10 epochs ending
    20 epochs later (docs/validation/real-cases.md, section 9)."""

    DELTA = 0.002
    # The yolo11s recovery search of section 7, trained after this section's runs.
    LATER_RUNS: ClassVar[set[str]] = {"n200_lowlr3e4_aug_11s_s2", "n200_lowlr3e4_aug_11s_s3", "p20_lowlr3e4_aug_11s_s0",
                                      "p20_lowlr3e4_aug_11s_s1"}

    @classmethod
    def _cuts(cls, stems: list[str]) -> list[tuple[dict, float]]:
        cuts = []
        for stem in stems:
            rows = read_results_csv(CASES / "diag" / f"{stem}.csv")
            values = [r["metrics/mAP50-95(B)"] for r in rows]
            end = len(values) - (10 if "aug" in stem.replace("noaug", "") else 0) - 20
            for t in range(20, end + 1):
                verdict = convergence_metric(rows[:t], "box_map50_95", CONVERGENCE_DEFAULTS, "")
                later = statistics.median(values[t + 10:t + 20]) - statistics.median(values[t - 10:t])
                cuts.append((verdict, later))
        return cuts

    def test_first_runs_by_verdict(self) -> None:
        stems = sorted(p.stem for p in (CASES / "diag").glob("*.csv")
                       if not p.stem.startswith("n200b_") and p.stem not in self.LATER_RUNS)
        cuts = self._cuts(stems)
        met = [later for verdict, later in cuts if verdict["value"] == "MET"]
        not_met = [later for verdict, later in cuts if verdict["value"] == "NOT_MET"]
        assert (len(stems), len(met), len(not_met)) == (18, 723, 315)
        assert sum(later > self.DELTA for later in met) == 90
        assert sum(later <= self.DELTA for later in not_met) == 152

    def test_early_best_note_on_new_runs(self) -> None:
        stems = [f"n200b_{c}_s{s}" for c in ("default", "noaug", "lowlr3e4") for s in (0, 1)]
        met = [(verdict, later) for verdict, later in self._cuts(stems) if verdict["value"] == "MET"]
        noted = [later for verdict, later in met if early_best_note(verdict["provenance"]["conditions"])]
        other = [later for verdict, later in met if not early_best_note(verdict["provenance"]["conditions"])]
        assert (len(noted), sum(later > self.DELTA for later in noted)) == (151, 49)
        assert (len(other), sum(later > self.DELTA for later in other)) == (72, 0)


class TestLongerSchedules:
    """yolo11n trained for 30, 60, 120 and 240 epochs on african-wildlife (aw) and 1,002 VOC images, seeds 200-211,
    with criteria fixed before training (docs/validation/real-cases.md, section 20)."""

    SEEDS = tuple(range(200, 212))

    def _verdicts(self, data: str, epochs: int, **params: int) -> list[dict]:
        return [convergence_metric(read_results_csv(CASES / f"epochs/{data}_e{epochs}_s{seed}.csv"), "box_map50_95",
                                   {**CONVERGENCE_DEFAULTS, **params}, "") for seed in self.SEEDS]

    @pytest.mark.parametrize(("data", "epochs", "gain", "not_met"), [
        ("aw", 30, (1.11, 0.71, 1.50), 12), ("aw", 60, (0.73, 0.42, 1.03), 12), ("aw", 120, (-0.02, -0.39, 0.35), 8),
        ("voc", 30, (-2.24, -2.70, -1.77), 12), ("voc", 60, (-0.65, -1.06, -0.25), 12),
        ("voc", 120, (-0.10, -0.35, 0.16), 12)])
    def test_not_met_is_as_common_where_twice_the_epochs_gain_nothing(
            self, data: str, epochs: int, gain: tuple[float, float, float], not_met: int) -> None:
        def best(length: int, seed: int) -> float:
            return _best_pp(CASES / f"epochs/{data}_e{length}_s{seed}.csv")

        assert _mean_interval([best(2 * epochs, s) - best(epochs, s) for s in self.SEEDS]) == pytest.approx(gain, abs=0.011)
        assert [m["value"] for m in self._verdicts(data, epochs)].count("NOT_MET") == not_met

    @pytest.mark.parametrize(("data", "epochs", "new_best", "rise_only"), [
        ("aw", 30, 12, 0), ("aw", 60, 9, 3), ("aw", 120, 0, 8), ("aw", 240, 0, 10),
        ("voc", 30, 11, 1), ("voc", 60, 2, 10), ("voc", 120, 0, 12), ("voc", 240, 0, 12)])
    def test_in_long_schedules_the_rise_within_the_window_alone_gives_not_met(self, data: str, epochs: int,
                                                                              new_best: int, rise_only: int) -> None:
        conditions = [m["provenance"]["conditions"] for m in self._verdicts(data, epochs) if m["value"] == "NOT_MET"]
        improved = [c["max_improvement"] > c["delta"] for c in conditions]
        assert (improved.count(True), improved.count(False)) == (new_best, rise_only)

    @pytest.mark.parametrize(("data", "epochs", "not_met", "rise_only"), [
        ("aw", 60, 9, 1), ("aw", 120, 6, 6), ("aw", 240, 4, 4),
        ("voc", 60, 9, 7), ("voc", 120, 8, 8), ("voc", 240, 4, 4)])
    def test_a_window_that_starts_after_mosaic_stopped_still_holds_the_recovery(self, data: str, epochs: int,
                                                                                not_met: int, rise_only: int) -> None:
        conditions = [m["provenance"]["conditions"] for m in self._verdicts(data, epochs, window=5)
                      if m["value"] == "NOT_MET"]
        assert (len(conditions), sum(c["max_improvement"] <= c["delta"] for c in conditions)) == (not_met, rise_only)

    def test_the_report_does_not_advise_more_epochs(self) -> None:
        for epochs in (30, 240):
            for convergence in self._verdicts("voc", epochs):
                observations = {o["id"]: o for o in _training_observations({"training_convergence": convergence})}
                text = json.dumps(observations)
                assert "increase epochs" not in text and "more training may recover" not in text
                assert "does not say that more epochs help" in observations["not_converged"]["verification"]


def _convergence_state(path: Path) -> str:
    """The convergence verdict of a run; "noted" for a MET that carries the note on an early best."""
    verdict = convergence_metric(read_results_csv(path), "box_map50_95", CONVERGENCE_DEFAULTS, "")
    noted = verdict["value"] == "MET" and early_best_note(verdict["provenance"]["conditions"])
    return "noted" if noted else verdict["value"]


class TestMetAndLongerSchedules:
    """yolo11n with SGD at lr0 0.0001 (lr1), 0.0003 (lr3) and 0.001 (lr10) and mosaic kept to the end, for 50, 100 and 200
    epochs, seeds 1000-1002: a search, fixed before training, for a setup judged MET although twice the epochs gain more
    than 1pp (docs/validation/real-cases.md, section 31)."""

    SEEDS = (1000, 1001, 1002)
    STEPS = tuple(itertools.product(("aw", "voc"), (1, 3, 10), (50, 100)))

    @staticmethod
    def _path(data: str, rate: int, epochs: int, seed: int) -> Path:
        return CASES / f"met/{data}_lr{rate}_e{epochs}_s{seed}.csv"

    def _gains(self, data: str, rate: int, epochs: int) -> list[float]:
        return [_best_pp(self._path(data, rate, 2 * epochs, s)) - _best_pp(self._path(data, rate, epochs, s))
                for s in self.SEEDS]

    def _states(self, data: str, rate: int, epochs: int) -> list[str]:
        return [_convergence_state(self._path(data, rate, epochs, s)) for s in self.SEEDS]

    @pytest.mark.parametrize(("data", "rate", "epochs", "gain", "met", "noted"), [
        ("aw", 1, 50, 1.22, 0, 0), ("aw", 1, 100, 1.08, 3, 0), ("aw", 3, 50, 0.45, 2, 0), ("aw", 3, 100, 0.28, 2, 0),
        ("aw", 10, 50, 0.32, 0, 0), ("aw", 10, 100, -0.14, 2, 0), ("voc", 1, 50, 1.05, 3, 0), ("voc", 1, 100, -0.17, 3, 0),
        ("voc", 3, 50, -0.30, 3, 0), ("voc", 3, 100, -0.14, 3, 0), ("voc", 10, 50, -0.93, 1, 0),
        ("voc", 10, 100, -0.68, 1, 2)])
    def test_no_step_reaches_the_gain_the_search_asked_for(self, data: str, rate: int, epochs: int, gain: float, met: int,
                                                           noted: int) -> None:
        mean = statistics.fmean(self._gains(data, rate, epochs))
        states = self._states(data, rate, epochs)
        assert mean == pytest.approx(gain, abs=0.006)
        assert mean < 1.5
        assert (states.count("MET"), states.count("noted")) == (met, noted)

    @pytest.mark.parametrize(("data", "rate", "epochs", "interval"), [
        ("aw", 1, 100, (1.08, 0.95, 1.21)), ("voc", 1, 50, (1.05, 0.47, 1.64))])
    def test_two_steps_gain_about_1pp_after_met(self, data: str, rate: int, epochs: int,
                                                interval: tuple[float, float, float]) -> None:
        assert self._states(data, rate, epochs) == ["MET"] * 3
        assert _mean_interval(self._gains(data, rate, epochs)) == pytest.approx(interval, abs=0.006)

    def test_what_twice_the_epochs_gain_after_met(self) -> None:
        gains = [(gain, rate) for data, rate, epochs in self.STEPS
                 for gain, state in zip(self._gains(data, rate, epochs), self._states(data, rate, epochs), strict=True)
                 if state == "MET"]
        assert (len(gains), sum(g <= 0 for g, _ in gains), sum(g > 0.2 for g, _ in gains)) == (23, 13, 10)
        assert [rate for g, rate in gains if g > 1] == [1] * 5

    def test_met_is_more_common_in_longer_schedules(self) -> None:
        met = {epochs: sum(state != "NOT_MET" for data in ("aw", "voc") for rate in (1, 3, 10)
                           for state in self._states(data, rate, epochs)) for epochs in (50, 100, 200)}
        assert met == {50: 9, 100: 16, 200: 17}


class TestMetRunsThatGainFromTwiceTheEpochs:
    """The two setups of section 31 that gained about 1pp after MET, trained again on 24 new seeds with criteria fixed
    before training (docs/validation/real-cases.md, section 33)."""

    SEEDS = tuple(range(1010, 1034))
    LIMIT = 0.5

    def _runs(self, data: str, epochs: int) -> list[tuple[str, float]]:
        """The verdict on each shorter run and what twice the epochs gain, in pp."""
        def path(length: int, seed: int) -> Path:
            return CASES / f"met/main_{data}_e{length}_s{seed}.csv"

        return [(_convergence_state(path(epochs, s)), _best_pp(path(2 * epochs, s)) - _best_pp(path(epochs, s)))
                for s in self.SEEDS]

    @pytest.mark.parametrize(("data", "epochs", "met", "interval"), [
        ("aw", 100, 24, (0.73, 0.62, 0.84)), ("voc", 50, 13, (1.14, 0.85, 1.43))])
    def test_met_does_not_rule_out_a_gain(self, data: str, epochs: int, met: int,
                                          interval: tuple[float, float, float]) -> None:
        gains = [gain for state, gain in self._runs(data, epochs) if state == "MET"]
        mean = statistics.fmean(gains)
        half = t_quantile(0.975, len(gains) - 1) * statistics.stdev(gains) / math.sqrt(len(gains))
        assert len(gains) == met
        assert (mean, mean - half, mean + half) == pytest.approx(interval, abs=0.006)
        assert mean - half > self.LIMIT

    def test_every_met_run_gains_more_than_the_delta_of_the_verdict(self) -> None:
        gains = [gain for data, epochs in (("aw", 100), ("voc", 50))
                 for state, gain in self._runs(data, epochs) if state == "MET"]
        assert min(gains) > 100 * CONVERGENCE_DEFAULTS["delta"]
        assert (len(gains), sum(g > 0.5 for g in gains), sum(g > 1 for g in gains)) == (37, 32, 9)

    def test_runs_that_are_not_met_gain_too(self) -> None:
        gains = [gain for state, gain in self._runs("voc", 50) if state == "NOT_MET"]
        assert (len(gains), round(statistics.fmean(gains), 2)) == (11, 1.42)


class TestScheduleLengthAndDStar:
    """yolo11n for 30 and 60 epochs at several data scales of african-wildlife (aw) and VOC, with a new image draw per
    seed and criteria fixed before training (docs/validation/real-cases.md, section 21)."""

    SETS: ClassVar[dict[str, tuple[tuple[int, ...], tuple[int, ...]]]] = {
        "aw": ((256, 513, 1027), tuple(range(300, 348))), "voc": ((1002, 2004), tuple(range(300, 324)))}

    def _runs(self, data: str, epochs: int) -> list[ScalingRun]:
        sizes, seeds = self.SETS[data]
        return _scaling_runs("length", seeds, {n: n for n in sizes},
                             lambda n, seed: f"length/{data}_n{n}_e{epochs}_s{seed}")

    def _values(self, data: str, images: int, epochs: int) -> list[float]:
        return [100 * run.value for run in self._runs(data, epochs) if run.images == images]

    def _gains(self, data: str, start: int, end: int, epochs: int) -> list[float]:
        return [(b - a) / math.log2(end / start) for a, b in zip(
            self._values(data, start, epochs), self._values(data, end, epochs), strict=True)]

    @pytest.mark.parametrize(("data", "images", "change", "spread"), [
        ("aw", 256, (1.02, 0.72, 1.32), (1.04, 1.03)), ("aw", 513, (0.99, 0.73, 1.24), (1.14, 0.92)),
        ("aw", 1027, (0.85, 0.66, 1.03), (0.59, 0.58)), ("voc", 1002, (-1.77, -2.14, -1.40), (0.71, 1.21)),
        ("voc", 2004, (-1.60, -1.86, -1.34), (0.50, 0.75))])
    def test_twice_the_epochs_move_every_scale_alike(self, data: str, images: int, change: tuple[float, float, float],
                                                     spread: tuple[float, float]) -> None:
        short, long = (self._values(data, images, epochs) for epochs in (30, 60))
        assert _mean_interval([b - a for a, b in zip(short, long, strict=True)]) == pytest.approx(change, abs=0.011)
        assert (statistics.stdev(short), statistics.stdev(long)) == pytest.approx(spread, abs=0.0051)

    @pytest.mark.parametrize(("data", "start", "end", "gains", "change"), [
        ("aw", 256, 513, (4.24, 4.20), (-0.04, -0.47, 0.39)), ("aw", 513, 1027, (3.64, 3.50), (-0.14, -0.44, 0.16)),
        ("voc", 1002, 2004, (2.55, 2.72), (0.18, -0.17, 0.52))])
    def test_the_gain_per_doubling_changes_little_on_one_set_and_is_open_on_the_other(
            self, data: str, start: int, end: int, gains: tuple[float, float], change: tuple[float, float, float]) -> None:
        short, long = (self._gains(data, start, end, epochs) for epochs in (30, 60))
        assert (statistics.fmean(short), statistics.fmean(long)) == pytest.approx(gains, abs=0.0051)
        interval = _mean_interval([b - a for a, b in zip(short, long, strict=True)])
        assert interval == pytest.approx(change, abs=0.011)
        assert (-0.5 < interval[1] and interval[2] < 0.5) == (data == "aw")

    def test_both_lengths_state_the_same_bound_at_the_default_epsilon(self) -> None:
        for data, bound in (("aw", 513), ("voc", 1002)):
            for epochs in (30, 60):
                assert measured_d_star(self._runs(data, epochs), SCALING_DEFAULTS["epsilon"])[0] == {"greater_than": bound}

    def test_short_run_statements_fit_the_longer_schedule_as_well_as_their_own(self) -> None:
        """Separate seed pairs and triples at 30 epochs, against the gain of all seeds at 30 and at 60 epochs."""
        total, wrong = 0, {30: 0, 60: 0}
        for data, (sizes, seeds) in self.SETS.items():
            runs = self._runs(data, 30)
            truth = {e: _mean_interval(self._gains(data, sizes[-2], sizes[-1], e)) for e in (30, 60)}
            groups = [seeds[i:i + size] for size in (2, 3) for i in range(0, len(seeds), size)]
            for epsilon, group in itertools.product([0.25 * k for k in range(1, 21)], groups):
                value = measured_d_star([run for run in runs if run.seed in group], epsilon / 100)[0]
                if value is None:
                    continue
                total += 1
                for epochs, (_, lower, upper) in truth.items():
                    wrong[epochs] += lower > epsilon if "less_than" in value else upper < epsilon
        assert (total, wrong) == (490, {30: 8, 60: 7})


class TestBelowTheDataAtTheDefaultEpsilon:
    """freeze=23 on VOC2007 and VOC2012, a new image draw per seed, with the 10,022-image runs held out and criteria fixed
    before training (docs/validation/real-cases.md, section 22)."""

    SEEDS: ClassVar[tuple[int, ...]] = tuple(range(510, 534))
    STATED: ClassVar[tuple[int, ...]] = (1252, 2505, 5011)
    EPSILON: ClassVar[float] = SCALING_DEFAULTS["epsilon"]

    @staticmethod
    def _file(images: int, seed: int) -> str:
        return f"plateau/n{images}_s{seed}"

    def _runs(self, sizes: tuple[int, ...]) -> list[ScalingRun]:
        return _scaling_runs("plateau", self.SEEDS, {n: n for n in sizes}, self._file)

    @staticmethod
    def _gains(prefix: str, start: int, end: int, seeds: tuple[int, ...]) -> list[float]:
        low, high = ([_best_pp(CASES / f"plateau/{prefix}n{n}_s{seed}.csv") for seed in seeds] for n in (start, end))
        return [(b - a) / math.log2(end / start) for a, b in zip(low, high, strict=True)]

    @pytest.mark.parametrize(("freeze", "gains"), [(10, (2.27, 1.51)), (22, (1.30, 1.22)), (23, (1.11, 0.54))])
    def test_no_pilot_setting_met_the_limit(self, freeze: int, gains: tuple[float, float]) -> None:
        measured = [statistics.fmean(self._gains(f"pilot_f{freeze}_", start, end, (400, 401, 402)))
                    for start, end in ((1252, 2505), (2505, 5011))]
        assert measured == pytest.approx(gains, abs=0.0051)
        assert max(measured) > 1

    def test_the_gate_passed_narrowly(self) -> None:
        assert statistics.fmean(self._gains("gate_", 2505, 5011, (500, 501, 502))) == pytest.approx(0.785, abs=0.0005)

    def test_the_statement_holds_on_the_held_out_doubling(self) -> None:
        assert measured_d_star(self._runs(self.STATED), self.EPSILON)[0] == {"less_than": 5011}
        assert [_mean_interval(self._gains("", start, end, self.SEEDS))
                for start, end in ((1252, 2505), (2505, 5011), (5011, 10022))] == [
            (0.91, 0.81, 1.01), (0.72, 0.6, 0.84), (0.53, 0.46, 0.6)]

    def test_few_repeats_mostly_say_nothing_and_are_not_contradicted(self) -> None:
        runs = self._runs(self.STATED)
        same = _mean_interval(self._gains("", 2505, 5011, self.SEEDS))
        held_out = _mean_interval(self._gains("", 5011, 10022, self.SEEDS))
        counts: dict[float, Counter[str]] = {}
        for epsilon in [0.25 * k for k in range(1, 13)]:
            counts[epsilon] = Counter()
            for group in (self.SEEDS[i:i + size] for size in (2, 3, 4) for i in range(0, len(self.SEEDS), size)):
                value = measured_d_star([run for run in runs if run.seed in group], epsilon / 100)[0]
                side = next(iter(value)) if value else "none"
                counts[epsilon][side] += 1
                counts[epsilon]["wrong"] += (side == "less_than" and held_out[1] > epsilon) or (
                    side == "greater_than" and same[2] < epsilon)
        assert +counts[1.0] == {"less_than": 4, "none": 22}
        total = sum(counts.values(), Counter())
        assert (total["less_than"], total["greater_than"], total["wrong"]) == (192, 18, 0)

    def test_the_report_needs_a_fourth_scale(self) -> None:
        """The validation read the rule itself: on its three scales the report gives no D* by default."""
        reasons = [_scaling("plateau", self.SEEDS, {n: n for n in sizes}, self._file)["reason_code"]
                   for sizes in (self.STATED, (*self.STATED, 10022))]
        assert reasons == ["insufficient_scales", None]


WIDER_SEEDS = tuple(range(600, 648))


@pytest.fixture(scope="module")
def wider_runs() -> list[ScalingRun]:
    return _scaling_runs("wider", WIDER_SEEDS, {n: n for n in (626, 1252, 2505, 5011, 10022)},
                         lambda images, seed: f"wider/n{images}_s{seed}")


class TestWiderIntervalOnNewRuns:
    """No frozen layers on VOC2007 and VOC2012, 48 new seeds, a new image draw per seed, the 10,022-image runs held out and
    criteria fixed before training (docs/validation/real-cases.md, section 23)."""

    SEEDS: ClassVar[tuple[int, ...]] = WIDER_SEEDS
    STATED: ClassVar[tuple[int, ...]] = (626, 1252, 2505, 5011)
    EPSILON: ClassVar[float] = SCALING_DEFAULTS["epsilon"]

    @pytest.fixture(autouse=True)
    def _quantiles_once(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Thousands of groups need the same few t quantiles."""
        monkeypatch.setattr("scaling_fit.t_quantile", functools.cache(t_quantile))

    @pytest.fixture
    def values(self, wider_runs: list[ScalingRun]) -> dict[int, dict[int, float]]:
        """Best accuracy by scale and seed."""
        return {n: {run.seed: run.value for run in wider_runs if run.images == n} for n in (*self.STATED, 10022)}

    def _gains(self, values: dict[int, dict[int, float]], start: int, end: int) -> list[float]:
        """Each seed's gain per doubling, in pp."""
        return [100 * (values[end][s] - values[start][s]) / math.log2(end / start) for s in self.SEEDS]

    def test_the_mean_seed_spread_and_gain_at_each_scale(self, values: dict[int, dict[int, float]]) -> None:
        assert [(round(100 * statistics.fmean(v.values()), 2), round(100 * statistics.stdev(v.values()), 2))
                for v in values.values()] == [(44.57, 0.83), (47.2, 0.68), (49.77, 0.59), (52.68, 0.53), (55.67, 0.47)]
        assert [_mean_interval(self._gains(values, start, end)) for start, end in itertools.pairwise(values)] == [
            (2.63, 2.4, 2.86), (2.57, 2.37, 2.78), (2.91, 2.76, 3.06), (2.98, 2.8, 3.16)]

    @pytest.mark.parametrize(("size", "groups", "missed"), [(2, 1128, 28), (3, 17296, 409)])
    def test_the_interval_misses_the_gain_of_all_seeds_in_fewer_than_a_tenth_of_groups(
            self, values: dict[int, dict[int, float]], size: int, groups: int, missed: int) -> None:
        gain = 100 * statistics.fmean(values[5011][s] - values[2505][s] for s in self.SEEDS) / math.log2(5011 / 2505)
        intervals = [_doubling_gain({n: [values[n][s] for s in group] for n in self.STATED})[0]["interval"]
                     for group in itertools.combinations(self.SEEDS, size)]
        assert len(intervals) == groups
        assert sum(not i["lower"] <= gain <= i["upper"] for i in intervals) == missed < groups / 10

    @pytest.mark.parametrize(("size", "wider", "two_scale"), [(2, 18, 59), (3, 136, 468)])
    def test_the_statements_that_the_interval_of_all_seeds_contradicts(
            self, values: dict[int, dict[int, float]], size: int, wider: int, two_scale: int) -> None:
        """Counted as in section 18, at epsilon 0.25 to 5pp."""
        _, lower, upper = _mean_interval(self._gains(values, 2505, 5011))
        _, held_out, _ = _mean_interval(self._gains(values, 5011, 10022))
        wrong: Counter[str] = Counter()
        for group in itertools.combinations(self.SEEDS, size):
            by_scale = {n: [values[n][s] for s in group] for n in self.STATED}
            two_scales = _gain_between(2505, 5011, by_scale, [2505, 5011])
            for rule, gain in (("wider", _doubling_gain(by_scale)[0]), ("two-scale", two_scales)):
                read = gain["interval"]
                wrong[rule] += sum((read["upper"] < epsilon < max(lower, held_out) or upper < epsilon < read["lower"])
                                   and _contradiction(by_scale, epsilon) is None
                                   for epsilon in [0.25 * k for k in range(1, 21)])
        assert wrong == {"wider": wider, "two-scale": two_scale}

    def test_the_gain_grew_although_each_seed_had_its_own_images(self, values: dict[int, dict[int, float]]) -> None:
        growth = [late - early for early, late in zip(self._gains(values, 626, 2505), self._gains(values, 2505, 10022), strict=True)]
        assert _mean_interval(growth) == (0.35, 0.18, 0.51)
        assert sum(change > 0 for change in growth) == 33

    def test_two_seeds_at_the_default_epsilon_say_above_2505_or_nothing(self, wider_runs: list[ScalingRun]) -> None:
        by_seed = {s: [run for run in wider_runs if run.seed == s and run.images in self.STATED] for s in self.SEEDS}
        said = [measured_d_star(by_seed[a] + by_seed[b], self.EPSILON)[0]
                for a, b in itertools.combinations(self.SEEDS, 2)]
        assert (said.count({"greater_than": 2505}), said.count(None)) == (749, 379)
        everything = [run for seed_runs in by_seed.values() for run in seed_runs]
        assert measured_d_star(everything, self.EPSILON)[0] == {"greater_than": 2505}

    @pytest.mark.parametrize(("size", "above", "nothing"), [(2, 13, 11), (3, 16, 0)])
    def test_the_report_of_separate_groups(self, wider_runs: list[ScalingRun], size: int, above: int, nothing: int) -> None:
        config = {**SCALING_DEFAULTS, "metric_id": "box_map50_95", "source": "scaling_runs.yaml"}
        reports = [_estimate(config, [run for run in wider_runs if run.seed in self.SEEDS[i:i + size] and run.images in self.STATED])
                   for i in range(0, len(self.SEEDS), size)]
        said = [report.metric["value"] for report in reports]
        assert (said.count({"greater_than": 2505}), said.count(None)) == (above, nothing)
        assert all(report.curve is None for report in reports)

    @pytest.mark.parametrize("sizes", [(626, 1252, 2505, 5011), (626, 1252, 2505, 5011, 10022)])
    def test_no_saturation_curve_fits_all_seeds(self, wider_runs: list[ScalingRun], sizes: tuple[int, ...]) -> None:
        config = {**SCALING_DEFAULTS, "metric_id": "box_map50_95", "source": "scaling_runs.yaml"}
        details = _estimate(config, [run for run in wider_runs if run.images in sizes]).details
        assert details is not None and details["fit_unavailable"].startswith("unstable_fit")

    def test_the_runs_that_never_beat_their_first_epoch_are_flagged(self, wider_runs: list[ScalingRun]) -> None:
        first = {(run.images, run.seed) for run in wider_runs if run.best_epoch == 1}
        assert first == {(626, 607), (1252, 616), (1252, 623), (1252, 634), (2505, 623), (2505, 626)}
        assert {(run.images, run.seed) for run in wider_runs if run.early_peak} == first


class TestWhatTheCurvePredicts:
    """The saturation curve of the runs up to 5,011 images against the 10,022-image runs, with criteria fixed before the
    curves were read (docs/validation/real-cases.md, section 25). The pairs share no seed and are among the 61 of 1,128 for
    which the report shows a curve."""

    @pytest.mark.parametrize(("pair", "gain", "ceiling"), [
        ((602, 617), 2.0, 64.5), ((603, 624), 1.83, 65.0), ((618, 642), 1.91, 62.0), ((621, 622), 1.44, 57.7),
        ((627, 631), 2.36, 75.9), ((632, 636), 1.81, 62.8)])
    def test_a_curve_that_is_shown_predicts_too_little(self, wider_runs: list[ScalingRun], pair: tuple[int, int],
                                                       gain: float, ceiling: float) -> None:
        value = {(run.images, run.seed): run.value for run in wider_runs}
        _, measured, _ = _mean_interval([100 * (value[10022, s] - value[5011, s]) for s in WIDER_SEEDS])
        reached = statistics.fmean(value[10022, s] for s in WIDER_SEEDS)
        config = {**SCALING_DEFAULTS, "metric_id": "box_map50_95", "source": "scaling_runs.yaml"}
        report = _estimate(config, [run for run in wider_runs if run.seed in pair and run.images < 10022])
        observed = {"source": "results.csv", "images": 5011, "value": statistics.fmean(value[5011, s] for s in pair)}
        bar = saturation_progress(report, observed, None, [])
        assert report.curve is not None
        predicted = [100 * (fit.predict(10022) - fit.predict(5011)) for fit in (report.curve.fit, *report.curve.fits)]
        assert round(predicted[0], 2) == gain
        assert percentile_interval(predicted[1:])["upper"] < measured == 2.8
        assert round(100 * bar["asymptote"]["value"], 1) == ceiling
        assert bar["asymptote"]["interval"]["upper"] > reached


def _seed_only_setups() -> list[list[str]]:
    """30 setups whose recorded runs differ in the seed alone, as the files of each (section 26)."""
    ten, up = range(10), range(10, 20)
    setups = [[f"{data}/p20_s{s}" for s in (0, 1)] + [f"noise/{data}_p20_s{s}" for s in range(2, 10)]
              for data in ("voc", "kitti")]
    setups.append([f"noise/voc_p20_cuda_s{s}" for s in ten] + [f"dstar/p20_s{s}" for s in up])
    setups += [[f"calib/p{share}_s{s}" for s in ten] + [f"dstar/p{share}_s{s}" for s in up] for share in (40, 60, 80, 100)]
    for images in (64, 128, 256, 513, 1027):
        more = {256: "fixed_n256", 513: "fixed_n513", 1027: "full_n1027"}.get(images)
        setups += [[f"wildlife/n{images}_s{s}" for s in ten],
                   [f"wildlife_pooled/f22_n{images}_s{s}" for s in up],
                   [*(f"wildlife_f23/n{images}_s{s}" for s in up),
                    *(f"wildlife_pooled/f23_n{images}_s{s}" for s in range(20, 30)),
                    *(f"wildlife_draws/{more}_s{s}" for s in range(100, 160) if more)]]
    for epochs in (30, 60, 120, 240):
        setups += [[f"epochs/voc_e{epochs}_s{s}" for s in range(200, 212)],
                   [*(f"epochs/aw_e{epochs}_s{s}" for s in range(200, 212)),
                    *(f"length/aw_n1027_e{epochs}_s{s}" for s in range(300, 348) if epochs <= 60)]]
    return setups


@pytest.fixture(scope="module")
def seed_only_values() -> list[list[float]]:
    values = [[_best_pp(CASES / f"{file}.csv") for file in files] for files in _seed_only_setups()]
    assert len(values) == 30 and sum(map(len, values)) == 692
    return values


class TestTheSeedLimitWithFewRuns:
    """Section 26: two runs that differ in the seed alone against a limit from the seed_sd of other runs of their setup.
    The recorded rates come from 20,000 draws per setup; these draw fewer, so they are held to one point."""

    DRAWS = 1000

    @pytest.mark.parametrize(("runs", "exact", "stated"), [(2, 29.6, 5.2), (3, 18.8, 5.1), (5, 12.2, 5.2)])
    def test_the_stated_number_of_runs_brings_the_limit_back_to_what_it_promises(
            self, seed_only_values: list[list[float]], runs: int, exact: float, stated: float) -> None:
        rng = random.Random(runs)
        beyond = Counter[str]()
        for setup in seed_only_values:
            for _ in range(self.DRAWS):
                *others, baseline, current = rng.sample(setup, runs + 2)
                sd = statistics.stdev(others)
                beyond["exact"] += not seed_spread(current, baseline, SeedSd(sd))[1]
                beyond["stated"] += not seed_spread(current, baseline, SeedSd(sd, runs))[1]
        draws = len(seed_only_values) * self.DRAWS
        assert 100 * beyond["exact"] / draws == pytest.approx(exact, abs=1.0)
        assert 100 * beyond["stated"] / draws == pytest.approx(stated, abs=1.0)


class TestADeclineThatIsOnlyTheSeed:
    """Section 27: runs of one setup dealt to four made-up data scales, so that nothing declines. The recorded rates come
    from 49 setups and 20,000 draws each; these use the 30 whose runs differ in the seed only, and fewer draws."""

    DRAWS = 300

    @staticmethod
    def _run(seed: int, images: int, value: float) -> ScalingRun:
        return ScalingRun(results=f"r{seed}", images=images, subset=str(images), seed=seed, value=value, best_epoch=1,
                          last_epoch=1, split_hash="", evaluator=None, missing=(), conditions={})

    @pytest.mark.parametrize(("runs", "dropped", "declined"), [(1, 76.2, 0.0), (2, 63.9, 2.2)])
    def test_the_seed_alone_rarely_gives_a_decline(self, seed_only_values: list[list[float]], runs: int, dropped: float,
                                                   declined: float) -> None:
        rng, found = random.Random(runs), Counter[str]()
        for setup in seed_only_values:
            for _ in range(self.DRAWS):
                values = rng.sample(setup, 4 * runs)
                dealt = [self._run(i, 100 * 2 ** (i % 4), value / 100) for i, value in enumerate(values)]
                found[(_decline(dealt, SCALING_DEFAULTS["decline_tolerance"]) or {}).get("verdict", "none")] += 1
        draws = len(seed_only_values) * self.DRAWS
        assert 100 * (draws - found["none"]) / draws == pytest.approx(dropped, abs=2.0)
        assert 100 * found["decline"] / draws == pytest.approx(declined, abs=1.0)
        assert (found["not_judged"] > 0) is (runs == 1)


@pytest.fixture(scope="module")
def flattened_scales() -> dict[str, list[list[float]]]:
    """The runs of section 28 by dataset and data scale, as distances from the mean of their scale in pp."""
    found = {}
    for data, seeds in {"aw": range(700, 748), "voc": range(700, 732), "kitti": range(700, 730)}.items():
        scales = [[_best_pp(CASES / f"decline/{data}_n{n}_s{s}.csv") for s in seeds] for n in (64, 128, 256, 513, 1027)]
        found[data] = [[value - statistics.fmean(scale) for value in scale] for scale in scales]
    return found


class TestTheDeclineLimitOnNewRuns:
    """Section 28: groups of runs with the same seeds at every scale, the scales moved to one mean, and the largest lowered
    by 3pp to show what is seen. The recorded rates come from more draws of another kind; these are a plain recount."""

    DRAWS = 400

    @pytest.mark.parametrize(("scales", "runs", "false", "seen"), [(4, 2, 2.2, 46.5), (5, 2, 2.4, 42.3), (4, 3, 1.4, 88.1),
                                                                   (5, 3, 1.9, 73.8)])
    def test_false_declines_are_rare_and_two_runs_miss_half_of_the_drops(
            self, flattened_scales: dict[str, list[list[float]]], scales: int, runs: int, false: float, seen: float) -> None:
        rng, declined = random.Random(scales * runs), Counter[float]()
        for family in flattened_scales.values():
            for _ in range(self.DRAWS):
                picked = rng.sample(range(len(family[0])), runs)
                for drop in (0.0, 3.0):
                    group = [TestADeclineThatIsOnlyTheSeed._run(i, 100 * 2 ** k, (50 + values[i] - drop * (k == scales - 1)) / 100)
                             for k, values in enumerate(family[-scales:]) for i in picked]
                    decline = _decline(group, SCALING_DEFAULTS["decline_tolerance"])
                    declined[drop] += decline is not None and decline["verdict"] == "decline"
        draws = len(flattened_scales) * self.DRAWS
        assert 100 * declined[0.0] / draws == pytest.approx(false, abs=1.5)
        assert 100 * declined[3.0] / draws == pytest.approx(seen, abs=4.0)


EARLY_SCALES = {"yolo11n": (32, 64, 128, 256, 513, 1027), "yolo11s": (125, 251, 501, 1002, 2004, 4008)}


def _run_with_early_peak(name: str, seed: int, images: int) -> ScalingRun:
    values = [r["metrics/mAP50-95(B)"] for r in read_results_csv(CASES / f"{name}.csv")]
    near = max(epoch for epoch, value in enumerate(values, 1) if value >= max(values) - CONVERGENCE_DEFAULTS["delta"])
    return replace(TestADeclineThatIsOnlyTheSeed._run(seed, images, max(values)),
                   early_peak=peaked_early(near, len(values), CONVERGENCE_DEFAULTS["window"]))


@pytest.fixture(scope="module")
def early_runs() -> dict[str, dict[int, list[ScalingRun]]]:
    """The runs of section 29 by model and seed, with early peaks as analyze_scaling reads them."""
    return {model: {seed: [_run_with_early_peak(f"early/{model}_n{images}_s{seed}", seed, images) for images in scales]
                    for seed in range(800, 824)} for model, scales in EARLY_SCALES.items()}


class TestAnUpperBoundFromRunsThatPeakEarly:
    """Section 29: D* on scales whose runs mostly peak early, against larger scales that still gain."""

    EPSILON = SCALING_DEFAULTS["epsilon"]

    @staticmethod
    def _scale(runs: dict[int, list[ScalingRun]], images: int) -> list[ScalingRun]:
        return [run for by_scale in runs.values() for run in by_scale if run.images == images]

    @pytest.mark.parametrize(("model", "means", "early"), [
        ("yolo11n", [42.20, 42.08, 41.63, 41.81, 44.65, 47.05], [24, 24, 24, 1, 0, 0]),
        ("yolo11s", [47.64, 47.57, 50.51, 53.18, 52.95, 55.65], [24, 24, 23, 24, 15, 0])])
    def test_yolo11s_gains_between_scales_that_peak_early(self, early_runs: dict[str, dict[int, list[ScalingRun]]],
                                                          model: str, means: list[float], early: list[int]) -> None:
        scales = [self._scale(early_runs[model], images) for images in EARLY_SCALES[model]]
        assert [round(100 * statistics.fmean(run.value for run in scale), 2) for scale in scales] == means
        assert [sum(run.early_peak for run in scale) for scale in scales] == early

    @pytest.mark.parametrize(("model", "scales", "below", "above"), [("yolo11n", 4, 48, 0), ("yolo11n", 5, 0, 0),
                                                                     ("yolo11s", 4, 0, 18), ("yolo11s", 5, 25, 0),
                                                                     ("yolo11s", 6, 0, 15)])
    def test_only_the_wrong_upper_bounds_go(self, early_runs: dict[str, dict[int, list[ScalingRun]]],
                                            monkeypatch: pytest.MonkeyPatch, model: str, scales: int, below: int,
                                            above: int) -> None:
        monkeypatch.setattr("scaling_fit.t_quantile", functools.cache(t_quantile))
        said, blind = Counter[str](), Counter[str]()
        for pair in itertools.combinations(early_runs[model].values(), 2):
            runs = [run for by_scale in pair for run in by_scale[:scales]]
            for counts, group in ((said, runs), (blind, [replace(run, early_peak=False) for run in runs])):
                value = measured_d_star(group, self.EPSILON)[0]
                counts["none" if value is None else next(iter(value))] += 1
        assert (blind["less_than"], blind["greater_than"]) == (below, above)
        assert (said["less_than"], said["greater_than"]) == (0, above)


FLAT_SCALES = (626, 1252, 2505, 5011, 10022)


@pytest.fixture(scope="module")
def flat_runs() -> dict[int, list[ScalingRun]]:
    """The runs of section 30 by seed, smallest scale first."""
    return {seed: [_run_with_early_peak(f"flat/n{images}_s{seed}", seed, images) for images in FLAT_SCALES] for seed in range(920, 944)}


def _gains_per_doubling(runs: dict[int, list[ScalingRun]], start: int, end: int) -> list[float]:
    """Each seed's gain per doubling in pp between two positions in its scales."""
    return [100 * (seed[end].value - seed[start].value) / math.log2(seed[end].images / seed[start].images)
            for seed in runs.values()]


class TestAnUpperBoundWithEveryLayerTrained:
    """Section 30: a setting picked for its small gain, whose gain then grew with more data."""

    EPSILON = SCALING_DEFAULTS["epsilon"]

    @pytest.mark.parametrize(("setting", "gains", "early"), [
        ("n_lr3", (0.95, 1.75), [0, 0, 0]), ("n_lr10", (1.18, 1.50), [0, 0, 0]),
        ("s_lr3", (1.39, 0.86), [0, 0, 0]), ("s_lr10", (0.97, 0.39), [2, 1, 0])])
    def test_the_pilot_chose_the_smallest_gain(self, setting: str, gains: tuple[float, float], early: list[int]) -> None:
        runs = {seed: [_run_with_early_peak(f"flat/pilot_{setting}_n{images}_s{seed}", seed, images) for images in FLAT_SCALES[1:4]]
                for seed in (900, 901, 902)}
        measured = [statistics.fmean(_gains_per_doubling(runs, i, i + 1)) for i in (0, 1)]
        assert measured == pytest.approx(gains, abs=0.0051)
        assert [sum(seed[i].early_peak for seed in runs.values()) for i in range(3)] == early
        assert (measured[1] <= 0.7) is (setting == "s_lr10")

    def test_the_gate_passed(self) -> None:
        runs = {seed: [_run_with_early_peak(f"flat/gate_n{images}_s{seed}", seed, images) for images in (2505, 5011)] for seed in (910, 911, 912)}
        assert statistics.fmean(_gains_per_doubling(runs, 0, 1)) == pytest.approx(0.715, abs=0.0005)

    def test_the_gain_grew_with_more_data(self, flat_runs: dict[int, list[ScalingRun]]) -> None:
        scales = list(zip(*flat_runs.values(), strict=True))
        assert [(round(100 * statistics.fmean(run.value for run in scale), 2), sum(run.early_peak for run in scale))
                for scale in scales] == [(61.54, 7), (62.44, 10), (63.27, 10), (64.52, 3), (65.86, 1)]
        assert [_mean_interval(_gains_per_doubling(flat_runs, i, i + 1)) for i in range(4)] == [
            (0.91, 0.68, 1.13), (0.82, 0.68, 0.96), (1.26, 1.07, 1.44), (1.34, 1.19, 1.5)]
        growth = [late - early for early, late in zip(_gains_per_doubling(flat_runs, 0, 2), _gains_per_doubling(flat_runs, 2, 4),
                                                      strict=True)]
        assert _mean_interval(growth) == (0.43, 0.25, 0.62)
        assert sum(change > 0 for change in growth) == 19

    def test_the_report_gives_no_d_star_because_the_gains_do_not_shrink(self, flat_runs: dict[int, list[ScalingRun]]) -> None:
        config = {**SCALING_DEFAULTS, "metric_id": "box_map50_95", "source": "scaling_runs.yaml"}
        report = _estimate(config, [run for seed in flat_runs.values() for run in seed[:4]]).metric
        assert report["value"] is None
        assert report["reason"].startswith("undetermined_d_star")
        assert "the gains do not shrink as data grows" in report["reason"]

    @pytest.mark.parametrize(("family", "seeds", "scales", "said", "blind"), [
        ("decline/aw_n{n}_s{s}", range(700, 748), tuple(WILDLIFE_SCALE_IMAGES), [0], [0]),
        ("decline/kitti_n{n}_s{s}", range(700, 730), tuple(WILDLIFE_SCALE_IMAGES), [0], [0]),
        ("decline/voc_n{n}_s{s}", range(700, 732), tuple(WILDLIFE_SCALE_IMAGES), [1], [1]),
        ("early/yolo11n_n{n}_s{s}", range(800, 824), EARLY_SCALES["yolo11n"], [0, 0], [48, 0]),
        ("early/yolo11s_n{n}_s{s}", range(800, 824), EARLY_SCALES["yolo11s"], [0, 0], [0, 25]),
        ("flat/n{n}_s{s}", range(920, 944), FLAT_SCALES, [0], [0]),
        ("wider/n{n}_s{s}", WIDER_SEEDS, FLAT_SCALES, [0], [0]),
        ("wildlife/n{n}_s{s}", range(10), tuple(WILDLIFE_SCALE_IMAGES), [0], [0]),
        (None, range(20), tuple(VOC_SCALE_IMAGES.values()), [0], [0])])
    def test_an_upper_bound_is_rare_and_always_wrong(self, monkeypatch: pytest.MonkeyPatch, family: str | None, seeds: range,
                                                     scales: tuple[int, ...], said: list[int], blind: list[int]) -> None:
        """Readings on two seeds that say "< N", with and without the early-peak rule, on the first four or more scales of every
        recorded family with all layers trained, ten or more seeds and a larger scale to check the statement on. No family
        name: the VOC runs of sections 14 and 15."""
        share = {images: scale for scale, images in VOC_SCALE_IMAGES.items()}
        monkeypatch.setattr("scaling_fit.t_quantile", functools.cache(t_quantile))
        runs = {seed: [_run_with_early_peak(family.format(n=images, s=seed) if family else _voc_twenty_file(share[images], seed), seed, images)
                       for images in scales] for seed in seeds}
        counts: dict[bool, list[int]] = {True: [], False: []}
        for read in range(4, len(scales)):
            later = [_mean_interval(_gains_per_doubling(runs, i, i + 1))[1] for i in range(read - 1, len(scales) - 1)]
            assert max(later) > 100 * self.EPSILON
            pairs = [a[:read] + b[:read] for a, b in itertools.combinations(runs.values(), 2)]
            for rule, found in counts.items():
                values = [measured_d_star([replace(run, early_peak=rule and run.early_peak) for run in pair], self.EPSILON)[0]
                          for pair in pairs]
                found.append(sum(value is not None and "less_than" in value for value in values))
        assert (counts[True], counts[False]) == (said, blind)


class TestTaskRuns:
    """Section 11: the results.csv of an Ultralytics 8.4 segment, pose and obb run, read with their own columns."""

    OWN_COLUMN: ClassVar[dict[str, str]] = {"segment": "metrics/mAP50-95(M)", "pose": "metrics/mAP50-95(P)",
                                            "obb": "metrics/mAP50-95(B)"}

    @staticmethod
    def _report(tmp_path: Path, task: str) -> dict:
        run = tmp_path / "runs" / task / "train"
        run.mkdir(parents=True)
        shutil.copy(CASES / "tasks" / f"{task}.csv", run / "results.csv")
        (run / "args.yaml").write_text(f"task: {task}\nmode: train\nmodel: yolo11n-{task.replace('ment', '')}.pt\n"
                                       "epochs: 40\nbatch: 4\nimgsz: 640\ndevice: mps\nseed: 0\n")
        return inspect_project(tmp_path, runner=FakeRunner({}), reader=lambda _: None, now=lambda: NOW,
                               sleep=lambda _: None, system="Darwin")

    @pytest.mark.parametrize("task", ["segment", "pose", "obb"])
    def test_box_metrics_and_every_loss_term_are_read(self, tmp_path: Path, task: str) -> None:
        report = self._report(tmp_path, task)
        assert schema_errors("report.schema.json", report) == []
        assert report["framework"]["task"] == task
        assert self.OWN_COLUMN[task] in report["framework"]["task_note"]
        with (CASES / "tasks" / f"{task}.csv").open() as handle:
            rows = [{k.strip(): float(v) for k, v in row.items()} for row in csv.DictReader(handle)]
        box = max(row["metrics/mAP50-95(B)"] for row in rows)
        measured = next(m for m in report["metrics"] if m["metric_id"] == "box_map50_95")
        assert measured["value"] == pytest.approx(box)
        losses = [sum(v for k, v in row.items() if k.startswith("val/") and k.endswith("_loss")) for row in rows]
        assert len({k for k in rows[0] if k.startswith("val/")}) > 3
        convergence = next(m for m in report["metrics"] if m["metric_id"] == "training_convergence")
        assert convergence["provenance"]["conditions"]["val_loss_min_epoch"] == losses.index(min(losses)) + 1
