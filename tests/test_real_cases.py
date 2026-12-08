"""PRD §12.6: the diagnostic rules on real training logs. The tool's verdicts must match an independent
implementation of the rules, and the documented results of checking each verdict against later evaluations must hold
(docs/validation/real-cases.md)."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pytest
from analyze_training import CONVERGENCE_DEFAULTS, convergence_metric, is_converged, read_results_csv
from common import schema_errors
from conftest import FakeRunner
from detection_rules import _training_observations
from real_cases import (
    CASES,
    DELTA,
    Series,
    against_later,
    degraded,
    diag_series,
    dips,
    disagreements,
    final_ap,
    still_improving,
    voc_series,
    yolo_converged,
    zoo_series,
)
from run_inspection import inspect_project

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


class TestTrainAndClassBreakdowns:
    """Every saved checkpoint of the four 200-image runs and the VOC crop classifier, evaluated on its train and val
    splits (docs/validation/real-cases.md, section 4)."""

    @pytest.fixture(scope="class")
    def diagnostics(self, tmp_path_factory: pytest.TempPathFactory) -> list[dict]:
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
