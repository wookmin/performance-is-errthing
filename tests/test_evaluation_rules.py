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
         conditions: dict | None = None, task: str = "classification", model_version: str = "v1") -> dict[str, Any]:
    record: dict[str, Any] = {
        "evaluation_id": evaluation_id, "model": {"id": "resnet", "version": model_version, "checkpoint": checkpoint},
        "task": task, "split": split, "dataset": {"id": "flowers", "split_hash": HASH},
        "evaluator": evaluator or dict(EVALUATOR), "conditions": conditions or {"input_size": 224},
        "metrics": [{"metric_id": m, "raw_value": v} for m, v in values.items()], "source": {"kind": "USER_DECLARED"},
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


class TestDegradation:
    def test_last_value_worse_than_the_best_is_observed(self, tmp_path: Path) -> None:
        report = _report(tmp_path, _series([0.80, 0.86, 0.83]),
                         [{"metric_id": "top1_accuracy", "degradation_tolerance": 0.02}])
        result = _one(report, "performance_degradation")
        assert result["status"] == "observed"
        assert result["evaluation_ids"] == ["e5", "e10", "e15"]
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

    def test_records_without_steps_have_no_series_rule(self, tmp_path: Path) -> None:
        report = _report(tmp_path, [_rec("a", {"top1_accuracy": 0.9})],
                         [{"metric_id": "top1_accuracy", "degradation_tolerance": 0.02}])
        assert _results(report, "performance_degradation") == []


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

    def test_step_unit_must_match_the_declaration(self, tmp_path: Path) -> None:
        report = _report(tmp_path, _series([0.5, 0.6, 0.7, 0.8], unit="iteration"), CONVERGENCE)
        result = _one(report, "still_improving")
        assert result["status"] == "not_applied" and "iteration" in result["reason"]

    def test_sparse_evaluations_leave_too_few_points_in_the_window(self, tmp_path: Path) -> None:
        report = _report(tmp_path, _series([0.5, 0.6, 0.7], every=10), CONVERGENCE)
        result = _one(report, "still_improving")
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

    def test_different_steps_are_not_applied(self, tmp_path: Path) -> None:
        records = self._pair()
        records[0]["step"]["value"] = 29
        result = _one(_report(tmp_path, records, GAP), "train_val_gap")
        assert result["status"] == "not_applied" and "step" in result["reason"]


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

    def test_regression_pair_uses_the_target_unit(self, tmp_path: Path) -> None:
        record = _rec("a", {"rmse": 3.2, "mae": 1.1}, task="regression", conditions={})
        result = _one(_report(tmp_path, [record], [{"metric_id": "mae", "relation_gap": 1.0}]), "metric_relation")
        assert result["status"] == "observed" and "2.1" in result["fact"]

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

    def test_report_uses_schema_0_8_0(self, tmp_path: Path) -> None:
        assert _report(tmp_path, _series([0.8, 0.9]))["schema_version"] == "0.8.0"
