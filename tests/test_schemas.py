from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator, FormatChecker
from referencing import Registry, Resource

SCHEMA_DIR = Path(__file__).resolve().parent.parent / "schemas"
SPLIT_HASH = "sha256:" + "0" * 64


def _load(name: str) -> dict[str, Any]:
    return json.loads((SCHEMA_DIR / name).read_text())


SCHEMAS = {name: _load(name) for name in (
    "report.schema.json",
    "hardware.schema.json",
    "inspector-config.schema.json",
)}

REGISTRY = Registry().with_resources(
    (schema["$id"], Resource.from_contents(schema)) for schema in SCHEMAS.values()
)


def _validator(name: str) -> Draft202012Validator:
    return Draft202012Validator(SCHEMAS[name], registry=REGISTRY, format_checker=FormatChecker())


def _errors(name: str, instance: Any) -> list:
    return list(_validator(name).iter_errors(instance))


def _measured_metric(**overrides: Any) -> dict[str, Any]:
    metric = {
        "metric_id": "box_map50_95",
        "value": 0.82,
        "unit": "ratio",
        "status": "MEASURED",
        "comparability": "SAME_CONDITIONS",
        "provenance": {
            "source": "runs/detect/train3/results.csv",
            "measured_at": "2026-11-28T10:12:00Z",
            "evaluator": {"package": "ultralytics", "version": "8.3.40", "version_source": "lockfile"},
            "target": {"model": "yolov8s", "dataset": "data.yaml", "split": "val", "split_hash": SPLIT_HASH},
            "conditions": {"imgsz": 640},
            "method": "best_epoch",
        },
        "baseline": {"value": 0.852, "source": "inspector.yaml"},
        "gap_pp": -3.2,
        "uncertainty": None,
        "reason": None,
    }
    metric.update(overrides)
    return metric


def _unknown_metric(**overrides: Any) -> dict[str, Any]:
    metric = {
        "metric_id": "data_sufficiency",
        "value": None,
        "unit": "ratio",
        "status": "UNKNOWN",
        "comparability": "N/A",
        "provenance": None,
        "baseline": None,
        "gap_pp": None,
        "uncertainty": None,
        "reason": "no multi-scale experiment results",
    }
    metric.update(overrides)
    return metric


def _report(
    metrics: list[dict[str, Any]] | None = None,
    devices: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": "0.1.0",
        "tool": {"name": "performance-is-errthing", "version": "0.1.0.dev0"},
        "generated_at": "2026-12-01T07:00:00Z",
        "config": {
            "primary_metric": "box_map50_95",
            "secondary_metric": "box_map50",
            "primary_metric_overridden": False,
            "config_file": None,
        },
        "devices": devices if devices is not None else [
            {"role": "analysis_host", "source": "DETECTED", "accessible": True, "gpus": []},
        ],
        "metrics": metrics if metrics is not None else [_measured_metric(), _unknown_metric()],
        "uncomputed": [],
    }


@pytest.mark.parametrize("name", sorted(SCHEMAS))
def test_schema_is_valid_draft_2020_12(name: str) -> None:
    Draft202012Validator.check_schema(SCHEMAS[name])


class TestReportSchema:
    def test_accepts_valid_report(self) -> None:
        assert _errors("report.schema.json", _report()) == []

    def test_unknown_metric_requires_reason(self) -> None:
        report = _report(metrics=[_unknown_metric(reason=None)])
        assert _errors("report.schema.json", report)

    def test_unknown_metric_must_have_null_value(self) -> None:
        report = _report(metrics=[_unknown_metric(value=0.5)])
        assert _errors("report.schema.json", report)

    def test_gap_requires_same_conditions(self) -> None:
        report = _report(metrics=[_measured_metric(comparability="PARTIAL")])
        assert _errors("report.schema.json", report)

    def test_partial_comparability_without_gap_is_valid(self) -> None:
        report = _report(metrics=[_measured_metric(comparability="PARTIAL", gap_pp=None)])
        assert _errors("report.schema.json", report) == []

    def test_gap_requires_baseline(self) -> None:
        report = _report(metrics=[_measured_metric(baseline=None)])
        assert _errors("report.schema.json", report)

    def test_ratio_value_must_be_within_unit_interval(self) -> None:
        report = _report(metrics=[_measured_metric(value=82.0, gap_pp=None, baseline=None)])
        assert _errors("report.schema.json", report)

    def test_known_metric_requires_provenance(self) -> None:
        report = _report(metrics=[_measured_metric(provenance=None)])
        assert _errors("report.schema.json", report)

    def test_rejects_unsupported_primary_metric(self) -> None:
        report = _report()
        report["config"]["primary_metric"] = "box_map75"
        assert _errors("report.schema.json", report)

    def test_rejects_unknown_top_level_field(self) -> None:
        report = _report()
        report["overall_score"] = 0.9
        assert _errors("report.schema.json", report)


class TestHardwareSchema:
    def test_accepts_detected_analysis_host(self) -> None:
        device = {
            "role": "analysis_host",
            "source": "DETECTED",
            "accessible": True,
            "cpu": {"model": "AMD Ryzen 9 7950X", "cores": 16, "threads": 32},
            "ram_gib": 64,
            "gpus": [{"index": 0, "name": "NVIDIA GeForce RTX 4090", "memory_total_gib": 24, "driver_version": "550.54"}],
        }
        assert _errors("hardware.schema.json", device) == []

    def test_analysis_host_must_be_detected(self) -> None:
        device = {"role": "analysis_host", "source": "USER_SPECIFIED", "accessible": True}
        assert _errors("hardware.schema.json", device)

    def test_deployment_device_cannot_be_detected(self) -> None:
        device = {"role": "deployment_device", "source": "DETECTED", "accessible": True}
        assert _errors("hardware.schema.json", device)

    def test_inaccessible_device_requires_reason(self) -> None:
        device = {"role": "training_device", "source": "DECLARED", "accessible": False}
        assert _errors("hardware.schema.json", device)

    def test_unknown_deployment_device_with_reason_is_valid(self) -> None:
        device = {
            "role": "deployment_device",
            "source": "UNKNOWN",
            "accessible": False,
            "reason": "not specified in inspector.yaml",
        }
        assert _errors("hardware.schema.json", device) == []


class TestConfigSchema:
    VALID = {
        "version": 1,
        "primary_metric": "box_map50",
        "devices": {"deployment_device": {"label": "RPi 5 + Hailo-8L", "runtime": "HailoRT"}},
        "baselines": [{
            "metric_id": "box_map50_95",
            "value": 0.852,
            "source": "runs/detect/baseline/results.csv",
            "evaluation": {
                "evaluator": {"package": "ultralytics", "version": "8.3.40"},
                "imgsz": 640,
                "split_hash": SPLIT_HASH,
            },
        }],
        "throughput_baselines": [{
            "device": "RPi 5 + Hailo-8L",
            "fps": 30.0,
            "imgsz": 640,
            "precision": "INT8",
            "batch": 1,
            "includes_pre_post": True,
            "source": "benchmarks/hailo.csv",
        }],
        "convergence": {"min_epochs": 20, "window": 15, "delta": 0.001},
        "leakage": {"session_pattern": "^(.+?)_\\d+$"},
    }

    def test_accepts_full_config(self) -> None:
        assert _errors("inspector-config.schema.json", self.VALID) == []

    def test_accepts_minimal_config(self) -> None:
        assert _errors("inspector-config.schema.json", {"version": 1}) == []

    def test_baseline_value_must_be_ratio(self) -> None:
        config = copy.deepcopy(self.VALID)
        config["baselines"][0]["value"] = 85.2
        assert _errors("inspector-config.schema.json", config)

    def test_baseline_requires_exact_evaluator_version(self) -> None:
        config = copy.deepcopy(self.VALID)
        del config["baselines"][0]["evaluation"]["evaluator"]["version"]
        assert _errors("inspector-config.schema.json", config)

    def test_throughput_baseline_requires_all_conditions(self) -> None:
        config = copy.deepcopy(self.VALID)
        del config["throughput_baselines"][0]["includes_pre_post"]
        assert _errors("inspector-config.schema.json", config)

    def test_rejects_unknown_field(self) -> None:
        config = {"version": 1, "api_key": "secret"}
        assert _errors("inspector-config.schema.json", config)
