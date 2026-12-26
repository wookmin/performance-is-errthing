from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, ClassVar

import pytest
from jsonschema import Draft202012Validator, FormatChecker
from referencing import Registry, Resource

SCHEMA_DIR = Path(__file__).resolve().parent.parent / "skills/performance-is-errthing/assets/schemas"
SPLIT_HASH = "sha256:" + "0" * 64
REPORT = "report.schema.json"
HARDWARE = "hardware.schema.json"
CONFIG = "inspector-config.schema.json"
SCALING = "scaling-runs.schema.json"


def _load(name: str) -> dict[str, Any]:
    return json.loads((SCHEMA_DIR / name).read_text())


SCHEMAS = {name: _load(name) for name in (REPORT, HARDWARE, CONFIG, SCALING)}

REGISTRY = Registry().with_resources(
    (schema["$id"], Resource.from_contents(schema)) for schema in SCHEMAS.values()
)


def _errors(name: str, instance: Any) -> list:
    validator = Draft202012Validator(SCHEMAS[name], registry=REGISTRY, format_checker=FormatChecker())
    return list(validator.iter_errors(instance))


def _accuracy_evaluation() -> dict[str, Any]:
    return {
        "evaluator": {"package": "ultralytics", "version": "8.3.40", "version_source": "lockfile"},
        "split_hash": SPLIT_HASH,
        "imgsz": 640,
    }


def _throughput_conditions() -> dict[str, Any]:
    return {
        "device": "RPi 5 + Hailo-8L",
        "imgsz": 640,
        "precision": "INT8",
        "batch": 1,
        "includes_pre_post": True,
    }


def _metric(**fields: Any) -> dict[str, Any]:
    base = {
        "value": None,
        "unit": "ratio",
        "status": "MEASURED",
        "comparability": "N/A",
        "provenance": {"source": "runs/detect/train3/results.csv", "method": "best_epoch"},
        "baseline": None,
        "gap_pp": None,
        "gap_fps": None,
        "uncertainty": None,
        "reason": None,
    }
    return {**base, **fields}


def _accuracy_with_gap(**overrides: Any) -> dict[str, Any]:
    evaluation = _accuracy_evaluation()
    metric = _metric(
        metric_id="box_map50_95",
        value=0.82,
        comparability="SAME_CONDITIONS",
        provenance={
            "source": "runs/detect/train3/results.csv",
            "measured_at": "2026-11-28T10:12:00Z",
            "evaluator": evaluation["evaluator"],
            "target": {"model": "yolov8s", "dataset": "data.yaml", "split": "val", "split_hash": SPLIT_HASH},
            "conditions": {"imgsz": 640},
            "method": "best_epoch",
        },
        baseline={"value": 0.852, "source": "inspector.yaml", "evaluation": evaluation},
        gap_pp=-3.2,
    )
    return {**metric, **overrides}


def _throughput_with_gap(**overrides: Any) -> dict[str, Any]:
    metric = _metric(
        metric_id="throughput",
        value=25.5,
        unit="fps",
        comparability="SAME_CONDITIONS",
        provenance={"source": "benchmarks/run.csv", "method": "benchmark_import", "conditions": _throughput_conditions()},
        baseline={"value": 30.0, "source": "inspector.yaml", "conditions": _throughput_conditions()},
        gap_fps=-4.5,
    )
    return {**metric, **overrides}


def _unknown(metric_id: str, unit: str = "ratio", **overrides: Any) -> dict[str, Any]:
    metric = _metric(metric_id=metric_id, unit=unit, status="UNKNOWN", provenance=None, reason="insufficient evidence")
    return {**metric, **overrides}


def _valid_metrics() -> list[dict[str, Any]]:
    return [
        _accuracy_with_gap(),
        _metric(metric_id="box_map50", value=0.95),
        _metric(
            metric_id="box_recall_per_class",
            unit="ratio_by_class",
            value={"person": 0.91, "cup": 0.74},
            provenance={"source": "runs/detect/val/recall.json", "method": "import", "conditions": {"conf": 0.25}},
        ),
        _metric(metric_id="training_convergence", unit="state", value="NOT_MET"),
        _unknown("data_sufficiency", unit="images", reason="no multi-scale experiment results"),
        _metric(
            metric_id="gpu_memory_used",
            unit="GiB",
            value=10.1,
            provenance={"source": "nvidia-smi", "method": "nvidia-smi", "measured_at": "2026-12-01T07:00:00Z"},
        ),
        _metric(
            metric_id="gpu_compute_activity",
            value=0.78,
            provenance={
                "source": "nvidia-smi",
                "method": "nvidia-smi",
                "measured_at": "2026-12-01T07:00:00Z",
                "conditions": {"sample_count": 10, "sample_interval_s": 1.0},
            },
        ),
        _throughput_with_gap(),
        _metric(
            metric_id="runtime_compatibility",
            unit="state_by_check",
            value={"ultralytics_torch": "SUPPORTED", "operators": "UNVERIFIED"},
            provenance={"source": "uv.lock", "method": "declared_version_check"},
        ),
    ]


def _report(metrics: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "schema_version": "0.2.0",
        "tool": {"name": "performance-is-errthing", "version": "0.1.0.dev0"},
        "generated_at": "2026-12-01T07:00:00Z",
        "config": {
            "primary_metric": "box_map50_95",
            "secondary_metric": "box_map50",
            "primary_metric_overridden": False,
            "config_file": None,
        },
        "devices": [{"role": "analysis_host", "source": "DETECTED", "accessible": True, "gpus": []}],
        "metrics": metrics if metrics is not None else _valid_metrics(),
        "data_profile": {
            "source": "data.yaml",
            "splits": {"train": {"images": 4200, "labels": 4200, "empty_labels": 12, "malformed_labels": 0}},
            "class_counts": {"person": 9000},
        },
        "observations": [{
            "id": "not_converged",
            "severity": "WARNING",
            "fact": "box_map50_95 improved by 2.0pp over the last 10 epochs.",
            "possible_causes": ["training stopped before convergence"],
            "verification": "continue training and check whether the metric plateaus",
            "evidence": ["training_convergence"],
        }],
        "uncomputed": [],
    }


def _report_errors(*metrics: dict[str, Any]) -> list:
    return _errors(REPORT, _report(list(metrics)))


@pytest.mark.parametrize("name", sorted(SCHEMAS))
def test_schema_is_valid_draft_2020_12(name: str) -> None:
    Draft202012Validator.check_schema(SCHEMAS[name])


class TestReportGeneralRules:
    def test_accepts_valid_report(self) -> None:
        assert _errors(REPORT, _report()) == []

    def test_unknown_metric_requires_reason(self) -> None:
        assert _report_errors(_unknown("box_map50_95", reason=None))

    def test_unknown_metric_must_have_null_value(self) -> None:
        assert _report_errors(_unknown("box_map50_95", value=0.5))

    def test_known_metric_requires_provenance(self) -> None:
        assert _report_errors(_metric(metric_id="box_map50", value=0.9, provenance=None))

    def test_gap_requires_same_conditions(self) -> None:
        assert _report_errors(_accuracy_with_gap(comparability="PARTIAL"))

    def test_partial_comparability_without_gap_is_valid(self) -> None:
        assert _report_errors(_accuracy_with_gap(comparability="PARTIAL", gap_pp=None)) == []

    def test_gap_requires_baseline(self) -> None:
        assert _report_errors(_accuracy_with_gap(baseline=None))

    def test_rejects_unsupported_primary_metric(self) -> None:
        report = _report()
        report["config"]["primary_metric"] = "box_map75"
        assert _errors(REPORT, report)

    def test_rejects_unknown_top_level_field(self) -> None:
        report = _report()
        report["overall_score"] = 0.9
        assert _errors(REPORT, report)


class TestReportPerMetricRules:
    def test_rejects_unregistered_metric_id(self) -> None:
        assert _report_errors(_metric(metric_id="overall_score", value=0.9))

    def test_data_sufficiency_rejects_ratio_value(self) -> None:
        assert _report_errors(_metric(metric_id="data_sufficiency", value=0.7))

    def test_data_sufficiency_accepts_estimated_image_count(self) -> None:
        assert not _report_errors(_metric(metric_id="data_sufficiency", unit="images", status="ESTIMATED", value=6513))

    def test_data_sufficiency_accepts_lower_bound_beyond_range(self) -> None:
        value = {"greater_than": 20044}
        assert not _report_errors(_metric(metric_id="data_sufficiency", unit="images", status="ESTIMATED", value=value))

    def test_data_sufficiency_cannot_be_measured(self) -> None:
        assert _report_errors(_metric(metric_id="data_sufficiency", unit="images", status="MEASURED", value=6513))

    def test_accuracy_metric_rejects_non_ratio_unit(self) -> None:
        assert _report_errors(_metric(metric_id="box_map50_95", unit="fps", value=82))

    def test_accuracy_value_must_be_within_unit_interval(self) -> None:
        assert _report_errors(_metric(metric_id="box_map50_95", value=82.0))

    def test_throughput_rejects_ratio_unit(self) -> None:
        assert _report_errors(_throughput_with_gap(unit="ratio"))

    def test_throughput_gap_must_use_gap_fps(self) -> None:
        assert _report_errors(_throughput_with_gap(gap_fps=None, gap_pp=-4.5))

    def test_accuracy_gap_must_use_gap_pp(self) -> None:
        assert _report_errors(_accuracy_with_gap(gap_pp=None, gap_fps=-3.2))

    def test_convergence_rejects_unknown_state(self) -> None:
        assert _report_errors(_metric(metric_id="training_convergence", unit="state", value="ALMOST"))

    def test_convergence_cannot_have_baseline_comparison(self) -> None:
        assert _report_errors(
            _metric(metric_id="training_convergence", unit="state", value="MET", comparability="SAME_CONDITIONS")
        )

    def test_runtime_compatibility_rejects_unknown_check_state(self) -> None:
        assert _report_errors(
            _metric(metric_id="runtime_compatibility", unit="state_by_check", value={"operators": "MAYBE"})
        )

    def test_compute_activity_requires_sampling_conditions(self) -> None:
        assert _report_errors(
            _metric(metric_id="gpu_compute_activity", value=0.78, provenance={"source": "nvidia-smi", "method": "nvidia-smi"})
        )

    def test_recall_per_class_requires_confidence_threshold(self) -> None:
        assert _report_errors(
            _metric(metric_id="box_recall_per_class", unit="ratio_by_class", value={"person": 0.9})
        )


class TestReportComparisonEvidence:
    def test_accuracy_gap_requires_evaluator_in_provenance(self) -> None:
        metric = _accuracy_with_gap()
        del metric["provenance"]["evaluator"]
        assert _report_errors(metric)

    def test_accuracy_gap_requires_split_hash(self) -> None:
        metric = _accuracy_with_gap()
        del metric["provenance"]["target"]["split_hash"]
        assert _report_errors(metric)

    def test_accuracy_gap_requires_imgsz(self) -> None:
        metric = _accuracy_with_gap()
        metric["provenance"]["conditions"] = {}
        assert _report_errors(metric)

    def test_accuracy_gap_rejects_unknown_evaluator_version(self) -> None:
        metric = _accuracy_with_gap()
        metric["provenance"]["evaluator"] = {"package": "ultralytics", "version": None, "version_source": "UNKNOWN"}
        assert _report_errors(metric)

    def test_accuracy_gap_requires_baseline_evaluation(self) -> None:
        metric = _accuracy_with_gap()
        del metric["baseline"]["evaluation"]
        assert _report_errors(metric)

    def test_minimal_provenance_cannot_claim_same_conditions(self) -> None:
        metric = _accuracy_with_gap(provenance={"source": "runs/detect/train3/results.csv", "method": "best_epoch"})
        assert _report_errors(metric)

    def test_throughput_gap_requires_full_conditions(self) -> None:
        metric = _throughput_with_gap()
        del metric["provenance"]["conditions"]["includes_pre_post"]
        assert _report_errors(metric)

    def test_throughput_gap_requires_baseline_conditions(self) -> None:
        metric = _throughput_with_gap()
        del metric["baseline"]["conditions"]
        assert _report_errors(metric)


class TestEvaluatorVersion:
    @pytest.mark.parametrize("version", ["8.3.40", "8.4.219", "2.3.1+cu121", "8.3.0rc1", "8.3.0.post1"])
    def test_accepts_exact_versions(self, version: str) -> None:
        metric = _accuracy_with_gap()
        metric["provenance"]["evaluator"]["version"] = version
        assert _report_errors(metric) == []

    @pytest.mark.parametrize("version", ["8.x", "8", "8.3", ">=8.3", "8.3.*", "~=8.3.0", "latest", ""])
    def test_rejects_ranges_and_wildcards_in_report(self, version: str) -> None:
        metric = _accuracy_with_gap()
        metric["provenance"]["evaluator"]["version"] = version
        assert _report_errors(metric)

    @pytest.mark.parametrize("version", ["8.x", ">=8.3", "8.3.*"])
    def test_rejects_ranges_and_wildcards_in_config(self, version: str) -> None:
        config = copy.deepcopy(TestConfigSchema.VALID)
        config["baselines"][0]["evaluation"]["evaluator"]["version"] = version
        assert _errors(CONFIG, config)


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
        assert _errors(HARDWARE, device) == []

    def test_analysis_host_must_be_detected(self) -> None:
        assert _errors(HARDWARE, {"role": "analysis_host", "source": "USER_SPECIFIED", "accessible": True})

    def test_training_device_cannot_be_detected(self) -> None:
        assert _errors(HARDWARE, {"role": "training_device", "source": "DETECTED", "accessible": True})

    @pytest.mark.parametrize("source", ["DECLARED", "USER_SPECIFIED"])
    def test_training_device_accepts_declared_sources(self, source: str) -> None:
        assert _errors(HARDWARE, {"role": "training_device", "source": source, "accessible": True}) == []

    def test_deployment_device_cannot_be_detected(self) -> None:
        assert _errors(HARDWARE, {"role": "deployment_device", "source": "DETECTED", "accessible": True})

    def test_inaccessible_device_requires_reason(self) -> None:
        assert _errors(HARDWARE, {"role": "training_device", "source": "DECLARED", "accessible": False})

    def test_unknown_deployment_device_with_reason_is_valid(self) -> None:
        device = {
            "role": "deployment_device",
            "source": "UNKNOWN",
            "accessible": False,
            "reason": "not specified in inspector.yaml",
        }
        assert _errors(HARDWARE, device) == []


class TestConfigSchema:
    VALID: ClassVar[dict] = {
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
        assert _errors(CONFIG, self.VALID) == []

    def test_accepts_minimal_config(self) -> None:
        assert _errors(CONFIG, {"version": 1}) == []

    def test_baseline_value_must_be_ratio(self) -> None:
        config = copy.deepcopy(self.VALID)
        config["baselines"][0]["value"] = 85.2
        assert _errors(CONFIG, config)

    @pytest.mark.parametrize(("seed_sd", "accepted"), [(0.5657, True), (0.71, False), (0.73, False)])
    def test_baseline_seed_sd_is_at_most_root_half(self, seed_sd: float, accepted: bool) -> None:
        # the sample standard deviation of values in [0, 1] cannot exceed √½ (runs at 0 and 1); 0.73 is 0.73pp written
        # in the wrong scale
        config = copy.deepcopy(self.VALID)
        config["baselines"][0]["seed_sd"] = seed_sd
        assert (_errors(CONFIG, config) == []) is accepted

    @pytest.mark.parametrize(("stated", "accepted"), [
        ({"seed_sd": 0.01, "seed_sd_runs": 2}, True), ({"seed_sd": 0.01, "seed_sd_runs": 1}, False),
        ({"seed_sd": 0.01, "seed_sd_runs": True}, False), ({"seed_sd_runs": 3}, False)])
    def test_baseline_seed_sd_runs_needs_seed_sd_and_two_runs(self, stated: dict, accepted: bool) -> None:
        config = copy.deepcopy(self.VALID)
        config["baselines"][0] |= stated
        assert (_errors(CONFIG, config) == []) is accepted

    def test_baseline_requires_evaluator_version(self) -> None:
        config = copy.deepcopy(self.VALID)
        del config["baselines"][0]["evaluation"]["evaluator"]["version"]
        assert _errors(CONFIG, config)

    def test_throughput_baseline_requires_all_conditions(self) -> None:
        config = copy.deepcopy(self.VALID)
        del config["throughput_baselines"][0]["includes_pre_post"]
        assert _errors(CONFIG, config)

    def test_rejects_unknown_field(self) -> None:
        assert _errors(CONFIG, {"version": 1, "api_key": "secret"})


def _scaling_runs() -> dict[str, Any]:
    return {
        "version": 1,
        "metric_id": "box_map50_95",
        "runs": [
            {"results": f"runs/scale/p{p}_s{seed}/results.csv", "split_hash": SPLIT_HASH}
            for p in (20, 40, 60, 80, 100) for seed in (0, 1)
        ],
    }


class TestScalingRunsSchema:
    def test_minimal_file_is_valid(self) -> None:
        assert _errors(SCALING, _scaling_runs()) == []

    def test_policy_overrides_are_valid(self) -> None:
        doc = {**_scaling_runs(), "epsilon": 0.005, "min_sizes": 5, "max_extrapolation": 2, "target_value": 0.6}
        assert _errors(SCALING, doc) == []

    @pytest.mark.parametrize("field", ["version", "metric_id", "runs"])
    def test_required_fields(self, field: str) -> None:
        doc = _scaling_runs()
        del doc[field]
        assert _errors(SCALING, doc)

    def test_run_requires_training_time_split_hash(self) -> None:
        doc = _scaling_runs()
        del doc["runs"][0]["split_hash"]
        assert _errors(SCALING, doc)

    @pytest.mark.parametrize("metric_id", ["rmse", "throughput", "custom.ndcg"])
    def test_any_well_formed_metric_is_accepted_and_refused_later(self, metric_id: str) -> None:
        assert _errors(SCALING, {**_scaling_runs(), "metric_id": metric_id}) == []

    @pytest.mark.parametrize("metric_id", ["Box mAP", "../x", "", "a" * 80])
    def test_malformed_metric_ids_are_rejected(self, metric_id: str) -> None:
        assert _errors(SCALING, {**_scaling_runs(), "metric_id": metric_id})

    @pytest.mark.parametrize(("field", "value"), [
        ("epsilon", 0), ("epsilon", 1.5), ("min_sizes", 3), ("max_extrapolation", 0.5), ("target_value", 1.2),
    ])
    def test_policy_bounds(self, field: str, value: float) -> None:
        assert _errors(SCALING, {**_scaling_runs(), field: value})

    def test_unknown_fields_are_rejected(self) -> None:
        doc = _scaling_runs()
        doc["runs"][0]["train_images"] = 100
        assert _errors(SCALING, doc)
        assert _errors(SCALING, {**_scaling_runs(), "notes": "x"})

    def test_duplicate_results_are_rejected(self) -> None:
        doc = _scaling_runs()
        doc["runs"].append(dict(doc["runs"][0]))
        assert _errors(SCALING, doc)
