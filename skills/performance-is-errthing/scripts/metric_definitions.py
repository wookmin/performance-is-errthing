"""Task rules: fixed metric definitions and each task's default metrics (PRD §10.2, §10.4).

The common engine looks definitions up here instead of naming task-specific metrics itself.
"""

from __future__ import annotations

from typing import Any

HIGHER, LOWER = "higher_is_better", "lower_is_better"
VISION = ["input_size"]
RUNTIME = ["batch_size", "precision", "device"]
TIMING = [*RUNTIME, "includes_pre_post"]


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
    "data_sufficiency": _definition("data", "images", None, "power_law_fit", []),
    "gpu_memory_used": _definition("resource", "GiB", None, "sum", []),
    "gpu_compute_activity": _definition("resource", "ratio", None, "mean", []),
    "runtime_compatibility": _definition("state", "state_by_check", None, "per_check", []),
}
NON_NEGATIVE_METRICS = {"rmse", "mae"}

TASK_DEFAULTS: dict[str, dict[str, str]] = {
    "detection": {"primary": "box_map50_95", "secondary": "box_map50"},
}
