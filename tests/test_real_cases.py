"""PRD §12.6: the diagnostic rules on real training logs. The tool's verdicts must match an independent
implementation of the rules, and the documented results of checking each verdict against later evaluations must hold
(docs/validation/real-cases.md)."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pytest
from analyze_training import is_converged, read_results_csv
from common import schema_errors
from conftest import FakeRunner
from real_cases import (
    CASES,
    DELTA,
    Series,
    against_later,
    degraded,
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
