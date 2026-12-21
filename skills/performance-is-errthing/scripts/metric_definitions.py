"""Task rules: fixed metric definitions and each task's default metrics (PRD §10.2, §10.4).

The common engine looks definitions up here instead of naming task-specific metrics itself.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from common import relpath

HIGHER, LOWER = "higher_is_better", "lower_is_better"
VISION = ["input_size"]
RUNTIME = ["batch_size", "precision", "device"]
TIMING = [*VISION, *RUNTIME, "includes_pre_post"]


def _definition(kind: str, unit: str, direction: str | None, aggregation: str, required: list[str]) -> dict[str, Any]:
    return {"kind": kind, "unit": unit, "direction": direction, "aggregation": aggregation,
            "required_conditions": required, "origin": "standard"}


STANDARD_DEFINITIONS: dict[str, dict[str, Any]] = {
    "box_map50_95": _definition("quality", "ratio", HIGHER, "mean", VISION),
    "box_map50": _definition("quality", "ratio", HIGHER, "mean", VISION),
    "top1_accuracy": _definition("quality", "ratio", HIGHER, "micro", []),
    "macro_f1": _definition("quality", "ratio", HIGHER, "macro", []),
    "rmse": _definition("quality", "unitless", LOWER, "mean", []),
    "mae": _definition("quality", "unitless", LOWER, "mean", []),
    "latency_p50": _definition("latency", "ms", LOWER, "p50", TIMING),
    "latency_p95": _definition("latency", "ms", LOWER, "p95", TIMING),
    "throughput": _definition("throughput", "fps", HIGHER, "mean", TIMING),
    "peak_memory": _definition("resource", "GiB", LOWER, "max", RUNTIME),
}

REPORT_DEFINITIONS: dict[str, dict[str, Any]] = {
    **STANDARD_DEFINITIONS,
    "training_convergence": _definition("state", "state", None, "window", []),
    "data_sufficiency": _definition("data", "images", None, "measured_doubling_gain", []),
    "gpu_memory_used": _definition("resource", "GiB", None, "sum", []),
    "gpu_compute_activity": _definition("resource", "ratio", None, "mean", []),
    "runtime_compatibility": _definition("state", "state_by_check", None, "per_check", []),
}
NON_NEGATIVE_METRICS = {"rmse", "mae"}

TASK_DEFAULTS: dict[str, dict[str, str]] = {
    "detection": {"primary": "box_map50_95", "secondary": "box_map50"},
}


def metric_config(config: dict[str, Any], config_path: Path | None, root: Path, task: str = "detection") -> dict[str, Any]:
    """The report's config section: the task's default metrics, or the primary metric set in inspector.yaml."""
    defaults = TASK_DEFAULTS[task]
    primary = config.get("primary_metric", defaults["primary"])
    secondary = defaults["secondary"] if primary == defaults["primary"] else defaults["primary"]
    return {
        "primary_metric": primary,
        "secondary_metric": secondary,
        "primary_metric_overridden": "primary_metric" in config,
        "config_file": relpath(config_path, root) if config_path else None,
    }
