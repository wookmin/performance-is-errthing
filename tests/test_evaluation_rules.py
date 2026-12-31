"""PRD §10.12: diagnostic rules over evaluation records. Every rule has an application condition, a refusal
condition, and a reproduction test here."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from common import ConfigError, schema_errors
from conftest import FakeRunner
from evaluations import EVALUATIONS_FILE
from generate_report import render_markdown
from run_inspection import inspect_project

NOW = datetime(2026, 12, 1, 7, 0, tzinfo=timezone.utc)
HASH = "sha256:" + "a" * 64
EVALUATOR = {"package": "torchmetrics", "version": "1.4.2"}


def _rec(evaluation_id: str, values: dict[str, float], step: int | None = None, *, unit: str = "epoch",
         split: str = "val", checkpoint: dict | None = None, evaluator: dict | None = None,
         conditions: dict | None = None, task: str = "classification", model_version: str = "v1",
         training_run: str | None = "run-1", split_hash: str | None = HASH,
         source: dict | None = None) -> dict[str, Any]:
    record: dict[str, Any] = {
        "evaluation_id": evaluation_id, "model": {"id": "resnet", "version": model_version, "checkpoint": checkpoint},
        "task": task, "split": split, "dataset": {"id": "flowers", "split_hash": split_hash},
        "training_run": training_run, "evaluator": evaluator or dict(EVALUATOR),
        "conditions": {"input_size": 224} if conditions is None else conditions,
        "metrics": [{"metric_id": m, "raw_value": v} for m, v in values.items()],
        "source": source or {"kind": "USER_DECLARED"},
    }
    return record | ({"step": {"value": step, "unit": unit}} if step is not None else {})


def _series(values: list[float], metric: str = "top1_accuracy", *, every: int = 5, unit: str = "epoch",
            **kwargs: Any) -> list[dict[str, Any]]:
    return [_rec(f"e{(i + 1) * every}", {metric: v}, (i + 1) * every, unit=unit, **kwargs)
            for i, v in enumerate(values)]


def _report(tmp_path: Path, records: list[dict], diagnostics: list[dict] | None = None) -> dict:
    content: dict[str, Any] = {"version": 1, "evaluations": records}
    if diagnostics is not None:
        content["diagnostics"] = diagnostics
    tmp_path.joinpath(EVALUATIONS_FILE).write_text(json.dumps(content))
    report = inspect_project(tmp_path, runner=FakeRunner({}), reader=lambda _: None, now=lambda: NOW,
                             sleep=lambda _: None, system="Linux")
    assert schema_errors("report.schema.json", report) == []
    return report


def _results(report: dict, rule: str) -> list[dict]:
    return [d for d in report["evaluations"]["diagnostics"] if d["rule"] == rule]


def _one(report: dict, rule: str) -> dict:
    results = _results(report, rule)
    assert len(results) == 1, results
    return results[0]


def _levels(report: dict) -> set[str]:
    return {m["support_level"] for r in report["evaluations"]["records"] for m in r["metrics"]}


def _observation(report: dict, rule: str) -> dict:
    return next(o for o in report["observations"] if o["id"] == rule)


class TestOneSeries:
    OTHER = "sha256:" + "c" * 64

    @staticmethod
    def _last(tmp_path: Path, earlier: dict, last: dict) -> dict:
        records = _series([0.50, 0.60, 0.44])
        for record, split in zip(records, (earlier, earlier, last)):
            record["dataset"] |= split
        return _report(tmp_path, records, [{"metric_id": "top1_accuracy", "degradation_tolerance": 0.02}])

    @pytest.mark.parametrize(("earlier", "last"), [
        ({}, {"subset": "night"}), ({"subset": "day"}, {"subset": "night"}),
        ({"unnamed_classes": "none"}, {"unnamed_classes": OTHER})])
    def test_evaluations_on_other_images_are_not_one_series(self, tmp_path: Path, earlier: dict, last: dict) -> None:
        results = _results(self._last(tmp_path, earlier, last), "performance_degradation")
        assert "observed" not in {r["status"] for r in results}

    @pytest.mark.parametrize(("earlier", "last"), [
        ({}, {}), ({"subset": "day"}, {"subset": "day"}), ({"subset": None}, {}), ({}, {"unnamed_classes": "none"}),
        ({"unnamed_classes": OTHER}, {"unnamed_classes": OTHER})])
    def test_evaluations_on_the_same_images_are(self, tmp_path: Path, earlier: dict, last: dict) -> None:
        assert _one(self._last(tmp_path, earlier, last), "performance_degradation")["status"] == "observed"

    def test_a_record_that_does_not_say_which_images_were_left_out_holds_the_series(self, tmp_path: Path) -> None:
        results = _results(self._last(tmp_path, {}, {"unnamed_classes": self.OTHER}), "performance_degradation")
        assert {r["status"] for r in results} == {"not_applied"}
        assert any("unnamed_classes" in r["reason"] for r in results)


class TestDegradation:
    def test_last_value_worse_than_the_best_is_observed(self, tmp_path: Path) -> None:
        report = _report(tmp_path, _series([0.80, 0.86, 0.83]),
                         [{"metric_id": "top1_accuracy", "degradation_tolerance": 0.02}])
        result = _one(report, "performance_degradation")
        assert result["status"] == "observed"
        assert result["evaluation_ids"] == ["e5", "e10", "e15"]
        causes = _observation(report, "performance_degradation")["possible_causes"]
        assert "temporary dip" in causes[0] and "later evaluations" in causes[0]
        assert "epoch 15" in result["fact"] and "epoch 10" in result["fact"] and "3.0pp" in result["fact"]
        assert _observation(report, "performance_degradation")["severity"] == "WARNING"
        assert _levels(report) == {"diagnose"}

    def test_drop_within_the_tolerance_is_not_observed(self, tmp_path: Path) -> None:
        report = _report(tmp_path, _series([0.80, 0.86, 0.83]),
                         [{"metric_id": "top1_accuracy", "degradation_tolerance": 0.05}])
        assert _one(report, "performance_degradation")["status"] == "not_observed"
        assert not any(o["id"] == "performance_degradation" for o in report["observations"])
        assert _levels(report) == {"diagnose"}

    def test_lower_is_better_follows_the_direction(self, tmp_path: Path) -> None:
        records = _series([2.0, 1.5, 1.7], "rmse", task="regression", conditions={})
        report = _report(tmp_path, records, [{"metric_id": "rmse", "degradation_tolerance": 0.1}])
        result = _one(report, "performance_degradation")
        assert result["status"] == "observed" and "0.2" in result["fact"]

    def test_a_last_value_equal_to_an_earlier_best_is_zero_worse(self, tmp_path: Path) -> None:
        records = _series([3, 4, 3], "rmse", task="regression", conditions={})
        report = _report(tmp_path, records, [{"metric_id": "rmse", "degradation_tolerance": 0.1}])
        assert ", 0 unitless worse than the best" in _one(report, "performance_degradation")["fact"]

    def test_improving_lower_is_better_series_is_not_observed(self, tmp_path: Path) -> None:
        records = _series([2.0, 1.7, 1.5], "rmse", task="regression", conditions={})
        report = _report(tmp_path, records, [{"metric_id": "rmse", "degradation_tolerance": 0.1}])
        assert _one(report, "performance_degradation")["status"] == "not_observed"

    def test_without_a_declared_tolerance_the_rule_is_not_applied(self, tmp_path: Path) -> None:
        report = _report(tmp_path, _series([0.80, 0.86, 0.83]))
        result = _one(report, "performance_degradation")
        assert result["status"] == "not_applied" and "degradation_tolerance" in result["reason"]
        assert "diagnose" not in _levels(report)
        inputs = report["evaluations"]["records"][0]["metrics"][0]["next_level_inputs"]
        assert any("diagnostics" in item for item in inputs)

    def test_repeated_step_is_not_applied(self, tmp_path: Path) -> None:
        records = [*_series([0.80, 0.86]), _rec("dup", {"top1_accuracy": 0.70}, 10)]
        report = _report(tmp_path, records, [{"metric_id": "top1_accuracy", "degradation_tolerance": 0.02}])
        result = _one(report, "performance_degradation")
        assert result["status"] == "not_applied" and "more than one record at step 10" in result["reason"]

    def test_records_from_another_evaluator_version_are_another_series(self, tmp_path: Path) -> None:
        records = [_rec("a", {"top1_accuracy": 0.86}, 5),
                   _rec("b", {"top1_accuracy": 0.70}, 10, evaluator={"package": "torchmetrics", "version": "1.5.0"})]
        report = _report(tmp_path, records, [{"metric_id": "top1_accuracy", "degradation_tolerance": 0.02}])
        results = _results(report, "performance_degradation")
        assert {r["status"] for r in results} == {"not_applied"}
        assert all("fewer than 2" in r["reason"] for r in results)

    def test_declared_metric_without_steps_says_a_step_is_needed(self, tmp_path: Path) -> None:
        report = _report(tmp_path, [_rec("a", {"top1_accuracy": 0.9})],
                         [{"metric_id": "top1_accuracy", "degradation_tolerance": 0.02}])
        result = _one(report, "performance_degradation")
        assert result["status"] == "not_applied" and "step" in result["reason"]
        assert result["evaluation_ids"] == ["a"]

    def test_undeclared_metric_without_steps_has_no_series_rule(self, tmp_path: Path) -> None:
        report = _report(tmp_path, [_rec("a", {"top1_accuracy": 0.9})])
        assert _results(report, "performance_degradation") == []


DEGRADATION = [{"metric_id": "top1_accuracy", "degradation_tolerance": 0.02}]
LOG_SOURCE = {"kind": "FILE", "path": "runs/a/log.json", "method": "evaluation line"}


class TestSeriesNeedsKnownSetup:
    def test_records_without_a_training_run_are_not_a_series(self, tmp_path: Path) -> None:
        report = _report(tmp_path, _series([0.80, 0.86, 0.83], training_run=None), DEGRADATION)
        result = _one(report, "performance_degradation")
        assert result["status"] == "not_applied" and "training_run" in result["reason"]
        assert "diagnose" not in _levels(report)

    def test_records_of_different_training_runs_are_separate_series(self, tmp_path: Path) -> None:
        records = [_rec("a5", {"top1_accuracy": 0.86}, 5, training_run="a"),
                   _rec("b10", {"top1_accuracy": 0.70}, 10, training_run="b")]
        results = _results(_report(tmp_path, records, DEGRADATION), "performance_degradation")
        assert [r["status"] for r in results] == ["not_applied", "not_applied"]

    @pytest.mark.parametrize("kwargs, fragment", [
        ({"evaluator": {"package": "torchmetrics", "version": None}}, "evaluator version"),
        ({"split_hash": None}, "split_hash"),
    ])
    def test_unknown_evaluator_or_split_is_not_a_series(self, tmp_path: Path, kwargs: dict, fragment: str) -> None:
        result = _one(_report(tmp_path, _series([0.80, 0.86, 0.83], **kwargs), DEGRADATION), "performance_degradation")
        assert result["status"] == "not_applied" and fragment in result["reason"]

    def test_missing_required_condition_is_not_a_series(self, tmp_path: Path) -> None:
        records = _series([0.30, 0.36, 0.33], "box_map50_95", task="detection", conditions={})
        report = _report(tmp_path, records, [{"metric_id": "box_map50_95", "degradation_tolerance": 0.02}])
        result = _one(report, "performance_degradation")
        assert result["status"] == "not_applied" and "input_size" in result["reason"]

    def test_one_log_file_vouches_for_its_unknown_setup(self, tmp_path: Path) -> None:
        tmp_path.joinpath("runs", "a").mkdir(parents=True)
        tmp_path.joinpath("runs", "a", "log.json").write_text("{}")
        records = _series([0.30, 0.36, 0.33], "box_map50_95", task="detection", conditions={}, split_hash=None,
                          evaluator={"package": "mmdet", "version": None}, source=LOG_SOURCE)
        report = _report(tmp_path, records, [{"metric_id": "box_map50_95", "degradation_tolerance": 0.02}])
        assert _one(report, "performance_degradation")["status"] == "observed"


CONVERGENCE = [{"metric_id": "top1_accuracy", "convergence": {"window": 10, "unit": "epoch", "delta": 0.002}}]


class TestStillImproving:
    def test_flat_window_is_not_observed(self, tmp_path: Path) -> None:
        values = [0.50, 0.70, 0.80, 0.85, 0.860, 0.861, 0.861, 0.860, 0.861, 0.861]
        report = _report(tmp_path, _series(values, every=2), CONVERGENCE)
        assert _one(report, "still_improving")["status"] == "not_observed"

    def test_rising_window_is_observed(self, tmp_path: Path) -> None:
        values = [0.50, 0.60, 0.65, 0.70, 0.72, 0.74, 0.76, 0.78, 0.80, 0.82]
        report = _report(tmp_path, _series(values, every=2), CONVERGENCE)
        result = _one(report, "still_improving")
        assert result["status"] == "observed" and "epoch 11" in result["fact"]
        assert _observation(report, "still_improving")["severity"] == "INFO"

    @pytest.mark.parametrize(("low", "high", "delta"), [(0.500, 0.502, 0.002), (0.400, 0.410, 0.01)])
    def test_an_improvement_of_exactly_delta_is_not_above_it(self, tmp_path: Path, low: float, high: float,
                                                             delta: float) -> None:
        convergence = [{"metric_id": "top1_accuracy", "convergence": {"window": 10, "unit": "epoch", "delta": delta}}]
        report = _report(tmp_path, _series([low] * 10 + [high] * 10, every=1), convergence)
        assert _one(report, "still_improving")["status"] == "not_observed"

    def test_the_advice_depends_on_whether_the_schedule_had_finished(self, tmp_path: Path) -> None:
        report = _report(tmp_path, _series([0.5 + 0.01 * i for i in range(20)], every=1),
                         [{"metric_id": "top1_accuracy", "convergence": {"window": 10, "unit": "epoch", "delta": 0.002}}])
        advice = _observation(report, "still_improving")["verification"]
        assert "if training stopped before its schedule ended" in advice
        assert "a longer schedule and compare the best values" in advice

    def test_rise_below_the_earlier_best_is_still_improving(self, tmp_path: Path) -> None:
        values = [0.90, 0.80, 0.80, 0.80, 0.80, 0.80, 0.81, 0.82, 0.83, 0.84]
        report = _report(tmp_path, _series(values, every=2), CONVERGENCE)
        assert _one(report, "still_improving")["status"] == "observed"

    def test_lower_is_better_decrease_is_still_improving(self, tmp_path: Path) -> None:
        values = [3.0, 2.5, 2.2, 2.0, 1.9, 1.8, 1.7, 1.6, 1.5, 1.4]
        records = _series(values, "rmse", every=2, task="regression", conditions={})
        report = _report(tmp_path, records,
                         [{"metric_id": "rmse", "convergence": {"window": 10, "unit": "epoch", "delta": 0.01}}])
        assert _one(report, "still_improving")["status"] == "observed"

    def test_the_fact_shows_values_of_any_size(self, tmp_path: Path) -> None:
        values = [5e-6, 4e-6, 3e-6, 2.5e-6, 2e-6, 1.5e-6]
        report = _report(tmp_path, _series(values, "rmse", every=1, task="regression", conditions={}),
                         [{"metric_id": "rmse", "convergence": {"window": 3, "unit": "epoch", "delta": 1e-7}}])
        fact = _one(report, "still_improving")["fact"]
        assert "earlier best by 1.5e-06 " in fact and "earlier half by 1e-06 " in fact and "(delta 1e-07 " in fact

    def test_a_small_ratio_threshold_is_not_shown_as_zero(self, tmp_path: Path) -> None:
        report = _report(tmp_path, _series([0.5] * 10 + [0.5001] * 10, every=1),
                         [{"metric_id": "top1_accuracy", "convergence": {"window": 10, "unit": "epoch", "delta": 0.0002}}])
        fact = _one(report, "still_improving")["fact"]
        assert "earlier best by 0.01pp" in fact and "(delta 0.02pp)" in fact

    def test_step_unit_must_match_the_declaration(self, tmp_path: Path) -> None:
        report = _report(tmp_path, _series([0.5, 0.6, 0.7, 0.8], unit="iteration"), CONVERGENCE)
        result = _one(report, "still_improving")
        assert result["status"] == "not_applied" and "iteration" in result["reason"]

    def test_sparse_evaluations_leave_too_few_points_in_the_window(self, tmp_path: Path) -> None:
        report = _report(tmp_path, _series([0.5, 0.6, 0.7], every=10), CONVERGENCE)
        result = _one(report, "still_improving")
        assert result["status"] == "not_applied" and "1 evaluation" in result["reason"]

    def test_irregular_intervals_are_counted_in_steps(self, tmp_path: Path) -> None:
        steps = [1, 2, 3, 15, 18, 20]
        values = [0.50, 0.60, 0.70, 0.80, 0.81, 0.82]
        records = [_rec(f"e{s}", {"top1_accuracy": v}, s) for s, v in zip(steps, values, strict=True)]
        result = _one(_report(tmp_path, records, CONVERGENCE), "still_improving")
        assert result["status"] == "observed" and "epoch 11–20 (3 evaluations)" in result["fact"]

    def test_irregular_gap_before_the_last_point_leaves_one_point(self, tmp_path: Path) -> None:
        records = [_rec(f"e{s}", {"top1_accuracy": v}, s) for s, v in ((1, 0.5), (2, 0.6), (3, 0.7), (20, 0.8))]
        result = _one(_report(tmp_path, records, CONVERGENCE), "still_improving")
        assert result["status"] == "not_applied" and "1 evaluation" in result["reason"]

    def test_window_needs_an_earlier_point(self, tmp_path: Path) -> None:
        report = _report(tmp_path, _series([0.5, 0.6, 0.7], every=2), CONVERGENCE)
        result = _one(report, "still_improving")
        assert result["status"] == "not_applied" and "before the window" in result["reason"]


CHECKPOINT = {"name": "epoch_30.pt", "sha256": "sha256:" + "c" * 64}
GAP = [{"metric_id": "top1_accuracy", "train_val_gap": 0.05}]


class TestTrainValGap:
    def _pair(self, train: dict | None = None, val: dict | None = None) -> list[dict]:
        base = {"checkpoint": CHECKPOINT}
        return [_rec("train", {"top1_accuracy": 0.97}, 30, split="train", **(base | (train or {}))),
                _rec("val", {"top1_accuracy": 0.86}, 30, **(base | (val or {})))]

    def test_same_checkpoint_gap_is_observed(self, tmp_path: Path) -> None:
        report = _report(tmp_path, self._pair(), GAP)
        result = _one(report, "train_val_gap")
        assert result["status"] == "observed" and result["evaluation_ids"] == ["train", "val"]
        assert "11.0pp" in result["fact"]
        assert _observation(report, "train_val_gap")["severity"] == "WARNING"

    def test_equal_lower_is_better_values_are_zero_apart(self, tmp_path: Path) -> None:
        records = [_rec(split, {"rmse": 3}, 30, split=split, checkpoint=CHECKPOINT, task="regression", conditions={})
                   for split in ("train", "val")]
        report = _report(tmp_path, records, [{"metric_id": "rmse", "train_val_gap": 0.1}])
        assert "train is better by 0 unitless" in _one(report, "train_val_gap")["fact"]

    def test_one_evaluator_version_written_in_two_ways_is_one_evaluator(self, tmp_path: Path) -> None:
        pair = self._pair({"evaluator": {"package": "torchmetrics", "version": "1.4.2.0"}})
        assert _one(_report(tmp_path, pair, GAP), "train_val_gap")["status"] == "observed"

    def test_records_of_one_evaluator_version_written_in_two_ways_are_one_series(self, tmp_path: Path) -> None:
        records = _series([0.5, 0.6, 0.7, 0.8])
        records[1]["evaluator"] = {"package": "torchmetrics", "version": "1.4.2.0"}
        mixed = _report(tmp_path, records, CONVERGENCE)["evaluations"]["diagnostics"]
        assert mixed == _report(tmp_path, _series([0.5, 0.6, 0.7, 0.8]), CONVERGENCE)["evaluations"]["diagnostics"]

    def test_gap_within_the_threshold_is_not_observed(self, tmp_path: Path) -> None:
        report = _report(tmp_path, self._pair(), [{"metric_id": "top1_accuracy", "train_val_gap": 0.2}])
        assert _one(report, "train_val_gap")["status"] == "not_observed"

    @pytest.mark.parametrize("train, val, fragment", [
        ({"checkpoint": None}, {"checkpoint": None}, "checkpoint"),
        ({"checkpoint": {"name": "epoch_30.pt"}}, {}, "checkpoint"),
        ({"checkpoint": {"name": "last.pt"}}, {"checkpoint": {"name": "best.pt"}}, "checkpoint"),
        ({"evaluator": {"package": "torchmetrics", "version": None}}, {}, "evaluator"),
        ({"evaluator": {"package": "torchmetrics", "version": "1.5.0"}}, {}, "evaluator"),
        ({"conditions": {"input_size": 256}}, {}, "conditions"),
        ({"model_version": "v2"}, {}, "model versions"),
    ])
    def test_different_checkpoint_or_evaluation_is_not_applied(self, tmp_path: Path, train: dict, val: dict,
                                                               fragment: str) -> None:
        result = _one(_report(tmp_path, self._pair(train, val), GAP), "train_val_gap")
        assert result["status"] == "not_applied" and fragment in result["reason"]

    @pytest.mark.parametrize("train_run, val_run, status", [
        (None, None, "not_applied"),
        ("run-1", "run-2", "not_applied"),
        ("run-1", "run-1", "observed"),
    ])
    def test_checkpoint_without_a_hash_needs_the_same_training_run(self, tmp_path: Path, train_run: str | None,
                                                                   val_run: str | None, status: str) -> None:
        name_only = {"checkpoint": {"name": "last.pt"}}
        records = self._pair(name_only | {"training_run": train_run}, name_only | {"training_run": val_run})
        result = _one(_report(tmp_path, records, GAP), "train_val_gap")
        assert result["status"] == status
        if status == "not_applied":
            assert "training_run" in result["reason"]

    @pytest.mark.parametrize("checkpoint, status", [
        ({"name": "best.pt"}, "not_applied"),
        (CHECKPOINT, "observed"),
    ])
    def test_records_without_a_step_need_the_checkpoint_hash(self, tmp_path: Path, checkpoint: dict,
                                                             status: str) -> None:
        records = [_rec("train", {"top1_accuracy": 0.97}, split="train", checkpoint=checkpoint),
                   _rec("val", {"top1_accuracy": 0.86}, checkpoint=checkpoint)]
        result = _one(_report(tmp_path, records, GAP), "train_val_gap")
        assert result["status"] == status
        if status == "not_applied":
            assert "step" in result["reason"] and "sha256" in result["reason"]

    def test_missing_required_condition_is_not_applied(self, tmp_path: Path) -> None:
        records = [_rec("train", {"box_map50": 0.9}, 30, split="train", checkpoint=CHECKPOINT, task="detection",
                        conditions={}),
                   _rec("val", {"box_map50": 0.6}, 30, checkpoint=CHECKPOINT, task="detection", conditions={})]
        result = _one(_report(tmp_path, records, [{"metric_id": "box_map50", "train_val_gap": 0.05}]), "train_val_gap")
        assert result["status"] == "not_applied" and "input_size" in result["reason"]

    def test_without_a_declared_gap_the_rule_is_not_applied(self, tmp_path: Path) -> None:
        result = _one(_report(tmp_path, self._pair()), "train_val_gap")
        assert result["status"] == "not_applied" and "train_val_gap" in result["reason"]

    def test_records_of_different_models_are_not_paired(self, tmp_path: Path) -> None:
        records = self._pair()
        records[0]["model"]["id"] = "other"
        assert _results(_report(tmp_path, records, GAP), "train_val_gap") == []

    def test_different_steps_are_not_applied(self, tmp_path: Path) -> None:
        records = self._pair()
        records[0]["step"]["value"] = 29
        result = _one(_report(tmp_path, records, GAP), "train_val_gap")
        assert result["status"] == "not_applied" and "step" in result["reason"]

    def _checkpoints(self, versions: tuple[str, ...] = ("v1",), steps: tuple[int, ...] = (10, 20, 30)) -> list[dict]:
        records = []
        for version in versions:
            for step in steps:
                checkpoint = {"name": f"epoch{step}.pt", "sha256": "sha256:" + f"{len(version)}{step}".ljust(64, "0")}
                for split, value in (("train", 0.97), ("val", 0.86)):
                    records.append(_rec(f"{version}-{step}-{split}", {"top1_accuracy": value}, step, split=split,
                                        checkpoint=checkpoint, model_version=version))
        return records

    def test_each_checkpoint_is_paired_only_with_its_own_val_record(self, tmp_path: Path) -> None:
        results = _results(_report(tmp_path, self._checkpoints(), GAP), "train_val_gap")
        assert [r["evaluation_ids"] for r in results] == [[f"v1-{s}-train", f"v1-{s}-val"] for s in (10, 20, 30)]
        assert {r["status"] for r in results} == {"observed"}

    def test_records_of_other_model_versions_are_not_paired(self, tmp_path: Path) -> None:
        results = _results(_report(tmp_path, self._checkpoints(("v1", "v22"), (30,)), GAP), "train_val_gap")
        assert [r["evaluation_ids"] for r in results] == [["v1-30-train", "v1-30-val"], ["v22-30-train", "v22-30-val"]]

    def test_a_train_record_without_a_matching_val_record_is_reported_once(self, tmp_path: Path) -> None:
        records = [r for r in self._checkpoints() if r["evaluation_id"] != "v1-30-val"]
        results = _results(_report(tmp_path, records, GAP), "train_val_gap")
        unmatched = [r for r in results if r["evaluation_ids"][0] == "v1-30-train"]
        assert len(results) == 3 and len(unmatched) == 1
        assert unmatched[0]["status"] == "not_applied" and "no val record" in unmatched[0]["reason"]

    def test_an_undeclared_gap_is_reported_once_per_metric(self, tmp_path: Path) -> None:
        results = _results(_report(tmp_path, self._checkpoints(("v1", "v22"))), "train_val_gap")
        assert len(results) == 1 and "train_val_gap" in results[0]["reason"]


class TestMetricRelation:
    def test_gap_is_an_observation_without_causes(self, tmp_path: Path) -> None:
        report = _report(tmp_path, [_rec("a", {"top1_accuracy": 0.91, "macro_f1": 0.80})],
                         [{"metric_id": "macro_f1", "relation_gap": 0.05}])
        result = _one(report, "metric_relation")
        assert result["status"] == "observed" and "11.0pp" in result["fact"]
        observation = _observation(report, "metric_relation")
        assert observation["severity"] == "INFO" and observation["possible_causes"] == []
        assert "per-class F1" in observation["verification"]
        assert "diagnose" not in _levels(report)

    def test_only_the_latest_record_of_a_series_is_checked(self, tmp_path: Path) -> None:
        records = [_rec("e5", {"top1_accuracy": 0.80, "macro_f1": 0.60}, 5),
                   _rec("e10", {"top1_accuracy": 0.90, "macro_f1": 0.88}, 10)]
        result = _one(_report(tmp_path, records, [{"metric_id": "macro_f1", "relation_gap": 0.05}]), "metric_relation")
        assert result["evaluation_ids"] == ["e10"] and result["status"] == "not_observed"

    def test_regression_pair_uses_the_target_unit(self, tmp_path: Path) -> None:
        record = _rec("a", {"rmse": 3.2, "mae": 1.1}, task="regression", conditions={})
        result = _one(_report(tmp_path, [record], [{"metric_id": "mae", "relation_gap": 1.0}]), "metric_relation")
        assert result["status"] == "observed" and "2.1" in result["fact"]

    def test_a_difference_is_shown_without_float_noise(self, tmp_path: Path) -> None:
        record = _rec("a", {"rmse": 0.3, "mae": 0.1}, task="regression", conditions={})
        fact = _one(_report(tmp_path, [record], [{"metric_id": "mae", "relation_gap": 1e-7}]), "metric_relation")["fact"]
        assert "RMSE − MAE = 0.2 " in fact and "(relation_gap 1e-07 " in fact

    def test_relation_gap_on_a_metric_without_a_pair_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="relation_gap"):
            _report(tmp_path, [_rec("a", {"top1_accuracy": 0.9})],
                    [{"metric_id": "top1_accuracy", "relation_gap": 0.05}])


class TestDeclarations:
    @pytest.mark.parametrize("entry, fragment", [
        ({"metric_id": "custom.unknown", "degradation_tolerance": 0.1}, "no definition"),
        ({"metric_id": "top1_accuracy", "degradation_tolerance": 1.5}, "[0, 1]"),
    ])
    def test_invalid_declaration_is_refused(self, tmp_path: Path, entry: dict, fragment: str) -> None:
        with pytest.raises(ConfigError, match=fragment.replace("[", r"\[").replace("]", r"\]")):
            _report(tmp_path, _series([0.8, 0.9]), [entry])

    def test_duplicate_declaration_is_refused(self, tmp_path: Path) -> None:
        entry = {"metric_id": "top1_accuracy", "degradation_tolerance": 0.1}
        with pytest.raises(ConfigError, match="duplicate"):
            _report(tmp_path, _series([0.8, 0.9]), [entry, entry])

    def test_negative_threshold_fails_the_schema(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="invalid"):
            _report(tmp_path, _series([0.8, 0.9]), [{"metric_id": "top1_accuracy", "degradation_tolerance": -1}])


class TestReport:
    def test_markdown_lists_the_diagnostics(self, tmp_path: Path) -> None:
        report = _report(tmp_path, _series([0.80, 0.86, 0.83]),
                         [{"metric_id": "top1_accuracy", "degradation_tolerance": 0.02}])
        markdown = render_markdown(report)
        assert "Diagnostics" in markdown and "performance_degradation" in markdown

    def test_report_carries_diagnostics_from_schema_0_8_0(self, tmp_path: Path) -> None:
        report = _report(tmp_path, _series([0.8, 0.9]))
        assert report["schema_version"] == "0.14.0" and "diagnostics" in report["evaluations"]
