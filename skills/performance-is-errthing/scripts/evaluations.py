"""Evaluation records from evaluations.json and their comparison with baselines (PRD §10).

This module is the common engine: it knows metric definitions, units, directions and comparison
conditions, and nothing about any training framework or its log formats.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from common import (
    ConfigError,
    configuration_file,
    contained_file,
    exact_difference,
    load_json,
    schema_errors,
    settled,
    version_key,
)
from evaluation_conditions import read_condition, says_nothing
from evaluation_splits import CurrentSplit, EvaluationSplit, evaluation_split, image_issues
from metric_definitions import HIGHER, NON_NEGATIVE_METRICS, STANDARD_DEFINITIONS
from seed_noise import SeedSd, ratio_sd_problem, seed_spread, stated_runs

EVALUATIONS_FILE = "evaluations.json"
EVALUATIONS_INPUTS = [
    (f"an {EVALUATIONS_FILE} in the project root with evaluation records "
    "(see references/configuration.md and the examples folder)"),
]
NON_NEGATIVE_UNITS = {"ms", "fps", "GiB"}
MAX_MAGNITUDE = 1e12
MAX_RECORDS = 1000
GAP_UNITS = {"ratio": "pp", "ms": "ms", "fps": "fps", "GiB": "GiB", "unitless": "unitless"}
DIAGNOSTICS_INPUT = "the inputs a diagnostic rule needs (see diagnostics in evaluations.json and its results)"


def _load(root: Path) -> dict[str, Any] | None:
    path = configuration_file(root, EVALUATIONS_FILE)
    if path is None:
        return None
    try:
        content = load_json(path)
    except ValueError as error:
        raise ConfigError(str(error)) from error
    errors = schema_errors("evaluations.schema.json", content)
    if errors:
        raise ConfigError(f"{EVALUATIONS_FILE} is invalid:\n  " + "\n  ".join(errors))
    return content


def _definitions(content: dict[str, Any]) -> dict[str, dict[str, Any]]:
    definitions = dict(STANDARD_DEFINITIONS)
    for index, custom in enumerate(content.get("metric_definitions", [])):
        metric_id = custom["metric_id"]
        if metric_id in definitions:
            raise ConfigError(f"{EVALUATIONS_FILE}: metric_definitions/{index} is defined more than once")
        definitions[metric_id] = {**{k: v for k, v in custom.items() if k != "metric_id"}, "origin": "custom"}
    return definitions


def _unique(items: list[dict[str, Any]], key: str, where: str) -> None:
    seen: set[str] = set()
    for index, item in enumerate(items):
        if item[key] in seen:
            raise ConfigError(f"{EVALUATIONS_FILE}: {where}/{index} has a duplicate {key}")
        seen.add(item[key])


def _require_definition(metric_id: str, definitions: dict[str, Any], where: str) -> None:
    if metric_id not in definitions:
        raise ConfigError(
            f"{EVALUATIONS_FILE}: {where} uses a metric_id with no definition; "
            "use a standard metric or define a custom.* metric in metric_definitions"
        )


def _check_source(root: Path, source: dict[str, Any], where: str) -> None:
    if source["kind"] == "FILE" and not contained_file(root / source["path"], root):
        raise ConfigError(
            f"{EVALUATIONS_FILE}: {where}/source.path is missing, resolves outside the project, or is a protected file"
        )


def _check_steps(record: dict[str, Any], where: str) -> None:
    steps = {(m["step"]["value"], m["step"]["unit"]) for m in record["metrics"] if "step" in m}
    record_step = record.get("step")
    if record_step:
        steps.add((record_step["value"], record_step["unit"]))
    if len(steps) > 1:
        raise ConfigError(
            f"{EVALUATIONS_FILE}: {where} holds metrics from a different evaluation point; "
            "record each evaluation point as its own record"
        )


def check_seed_sd(entry: dict[str, Any], raw_scale: str | None, unit: str, where: str) -> None:
    """A seed_sd that no metric of its unit can have over its seed_sd_runs would make every gap look like noise, or
    overflow the limit."""
    seed_sd = entry["seed_sd"]
    if seed_sd > MAX_MAGNITUDE:
        raise ConfigError(f"{EVALUATIONS_FILE}: {where}/seed_sd is above {MAX_MAGNITUDE:g}, too large to compare reliably")
    if unit == "ratio" and (problem := ratio_sd_problem(seed_sd_in_unit(seed_sd, raw_scale, unit), stated_runs(entry))):
        raise ConfigError(f"{EVALUATIONS_FILE}: {where}/seed_sd is {problem}; give it in the scale of raw_value")


def _validate(root: Path, content: dict[str, Any], definitions: dict[str, Any]) -> None:
    records, baselines = content["evaluations"], content.get("baselines", [])
    _unique(records, "evaluation_id", "evaluations")
    _unique(baselines, "baseline_id", "baselines")
    for index, record in enumerate(records):
        where = f"evaluations/{index}"
        _unique(record["metrics"], "metric_id", f"{where}/metrics")
        for position, item in enumerate(record["metrics"]):
            _require_definition(item["metric_id"], definitions, f"{where}/metrics/{position}")
        _check_steps(record, where)
        _check_source(root, record["source"], where)
    for index, baseline in enumerate(baselines):
        _require_definition(baseline["metric_id"], definitions, f"baselines/{index}")
        if "seed_sd" in baseline:
            check_seed_sd(baseline, baseline.get("raw_scale"), definitions[baseline["metric_id"]]["unit"],
                          f"baselines/{index}")
        _check_source(root, baseline["source"], f"baselines/{index}")


def normalize(metric_id: str, raw: float, scale: str | None, unit: str) -> tuple[float | None, str | None]:
    """The value in the metric's unit, or None and the reason it was refused. Scales are never guessed."""
    if abs(raw) > MAX_MAGNITUDE:
        return None, f"the value's magnitude is above {MAX_MAGNITUDE:g}, too large to compare reliably"
    if unit != "ratio":
        if scale is not None:
            return None, "raw_scale applies only to ratio metrics"
        if (unit in NON_NEGATIVE_UNITS or metric_id in NON_NEGATIVE_METRICS) and raw < 0:
            return None, f"{metric_id} cannot be negative"
        return raw, None
    value = raw / 100 if scale == "percent" else raw
    if 0 <= value <= 1:
        return value, None
    if scale is None:
        return None, ("ratio value is outside [0, 1] and no raw_scale is declared; declare raw_scale 'percent' "
                      "if the evaluator reports 0–100")
    return None, f"ratio value is outside [0, 1] after applying the declared raw_scale '{scale}'"


def _compare_conditions(
    current: dict[str, Any], baseline: dict[str, Any], required: list[str]
) -> tuple[list[str], list[str]]:
    mismatched, unknown = [], []
    for name in sorted(set(current) | set(baseline) | set(required)):
        if name in current and name in baseline:
            if read_condition(name, current[name]) != read_condition(name, baseline[name]):
                mismatched.append(f"{name} differs ({current[name]} vs {baseline[name]})")
        elif name in current or name in baseline:
            side, stated = ("baseline", current) if name in current else ("current evaluation", baseline)
            if not says_nothing(name, stated[name]):
                unknown.append(f"{name} is not declared for the {side}")
        else:
            unknown.append(f"required condition {name} is declared for neither side")
    return mismatched, unknown


def _evaluator_issues(current: dict[str, Any], baseline: dict[str, Any]) -> tuple[list[str], list[str]]:
    if current["package"] != baseline["package"]:
        return [f"evaluator package differs ({current['package']} vs {baseline['package']})"], []
    if current["version"] is None or baseline["version"] is None:
        return [], ["evaluator version is unknown for one side"]
    if version_key(current["version"]) != version_key(baseline["version"]):
        return [], [f"evaluator version differs ({current['version']} vs {baseline['version']})"]
    return [], []


def record_step(record: dict[str, Any]) -> dict[str, Any] | None:
    """The record's evaluation point: its own step, or the step its metrics share (one per record, PRD §10.5)."""
    return record.get("step") or next((m["step"] for m in record["metrics"] if "step" in m), None)


def split_of(record: dict[str, Any]) -> EvaluationSplit:
    """The split of an evaluation record or baseline."""
    merged = read_condition("single_cls", record.get("conditions", {}).get("single_cls", False)) is True
    return evaluation_split(record["dataset"], merged)


def _split_issues(record: EvaluationSplit, baseline: EvaluationSplit,
                  val_split: CurrentSplit | None) -> tuple[list[str], list[str]]:
    if None not in (record.split_hash, baseline.split_hash) and record.split_hash != baseline.split_hash:
        return ["split_hash differs"], []
    differing, unknown = image_issues(record, baseline, val_split, ("current evaluation", "baseline"))
    unhashed = ["split_hash is unknown for one side"] if None in (record.split_hash, baseline.split_hash) else []
    return differing, unhashed + unknown


def _change(gap: float, direction: str) -> str:
    if gap == 0:
        return "unchanged"
    return "improved" if (gap > 0) == (direction == HIGHER) else "worsened"


def compare(
    record: dict[str, Any], value: float, definition: dict[str, Any], baseline: dict[str, Any],
    val_split: CurrentSplit | None = None
) -> dict[str, Any]:
    evaluator = _evaluator_issues(record["evaluator"], baseline["evaluator"])
    split = _split_issues(split_of(record), split_of(baseline), val_split)
    conditions = _compare_conditions(record.get("conditions", {}), baseline.get("conditions", {}),
                                     definition["required_conditions"])
    mismatched = evaluator[0] + split[0] + conditions[0]
    unknown = evaluator[1] + split[1] + conditions[1]
    if baseline["value"] is None:
        mismatched.insert(0, f"baseline value was refused: {baseline['reason']}")
    result: dict[str, Any] = {"baseline_id": baseline["baseline_id"], "baseline_value": baseline["value"],
                              "gap": None, "gap_unit": None, "change": None, "reasons": mismatched + unknown}
    if mismatched:
        return {**result, "comparability": "NOT_COMPARABLE"}
    if unknown:
        return {**result, "comparability": "PARTIAL"}
    difference = exact_difference(value, baseline["value"])
    ratio = definition["unit"] == "ratio"
    result = {**result, "comparability": "SAME_CONDITIONS", "gap_unit": GAP_UNITS[definition["unit"]],
              "change": _change(difference, definition["direction"])}
    seed = SeedSd(baseline["seed_sd"], stated_runs(baseline)) if baseline.get("seed_sd") is not None else None
    limit, within = seed_spread(value, baseline["value"], seed) if seed else (0.0, False)
    gap, shown_limit = settled(100 * difference, 100 * limit) if ratio else (difference, float(limit))
    if seed is None:
        return {**result, "gap": gap}
    sd = settled(100 * seed.sd, 0.0)[0] if ratio else float(seed.sd)
    return {**result, "gap": gap,
            "seed_spread": {"sd": sd, "sd_runs": seed.runs, "limit": shown_limit, "within": within}}


def _next_inputs(metric_id: str, definition: dict[str, Any], level: str, reason: str | None) -> list[str]:
    if level == "none":
        return [f"a value the {metric_id} definition accepts ({reason})"]
    if level == "compare":
        return [DIAGNOSTICS_INPUT]
    required = ", ".join(definition["required_conditions"]) or "every condition either side declares"
    return [
        (f"a baseline in {EVALUATIONS_FILE} for {metric_id} with the same evaluator package and exact version, "
        f"split_hash, and conditions ({required})")
    ]


def _metric(
    record: dict[str, Any], item: dict[str, Any], definition: dict[str, Any], baselines: list[dict[str, Any]],
    val_split: CurrentSplit | None
) -> dict[str, Any]:
    metric_id = item["metric_id"]
    value, reason = normalize(metric_id, item["raw_value"], item.get("raw_scale"), definition["unit"])
    comparisons = [] if value is None else [
        compare(record, value, definition, baseline, val_split) for baseline in baselines if baseline["metric_id"] == metric_id
    ]
    if value is None:
        level = "none"
    elif any(c["comparability"] == "SAME_CONDITIONS" for c in comparisons):
        level = "compare"
    else:
        level = "read"
    return {
        "metric_id": metric_id,
        "definition": definition,
        "value": value,
        "raw_value": item["raw_value"],
        "raw_scale": item.get("raw_scale"),
        "status": "UNKNOWN" if value is None else "MEASURED",
        "reason": reason,
        "support_level": level,
        "next_level_inputs": _next_inputs(metric_id, definition, level, reason),
        "comparisons": comparisons,
    }


def _baseline(baseline: dict[str, Any], definitions: dict[str, Any]) -> dict[str, Any]:
    unit = definitions[baseline["metric_id"]]["unit"]
    value, reason = normalize(baseline["metric_id"], baseline["raw_value"], baseline.get("raw_scale"), unit)
    return {
        "baseline_id": baseline["baseline_id"],
        "metric_id": baseline["metric_id"],
        "value": value,
        "raw_value": baseline["raw_value"],
        "raw_scale": baseline.get("raw_scale"),
        "reason": reason,
        "evaluator": baseline["evaluator"],
        "dataset": baseline["dataset"],
        "conditions": baseline.get("conditions", {}),
        "source": baseline["source"],
        **({"seed_sd": seed_sd_in_unit(baseline["seed_sd"], baseline.get("raw_scale"), unit)}
           if "seed_sd" in baseline else {}),
        **({"seed_sd_runs": stated_runs(baseline)} if "seed_sd_runs" in baseline else {}),
    }


def seed_sd_in_unit(seed_sd: float, raw_scale: str | None, unit: str) -> float:
    """seed_sd in the metric's unit: it is given in the scale of raw_value."""
    return seed_sd / 100 if unit == "ratio" and raw_scale == "percent" else seed_sd


def _record(record: dict[str, Any], definitions: dict[str, Any], baselines: list[dict[str, Any]],
            val_split: CurrentSplit | None) -> dict[str, Any]:
    return {
        "evaluation_id": record["evaluation_id"],
        "model": record["model"],
        "task": record["task"],
        "evaluated_at": record.get("evaluated_at"),
        "split": record["split"],
        "dataset": record["dataset"],
        "training_run": record.get("training_run"),
        "step": record.get("step"),
        "evaluator": record["evaluator"],
        "conditions": record.get("conditions", {}),
        "source": record["source"],
        "evidence": list(record.get("evidence", {})),
        "metrics": [_metric(record, item, definitions[item["metric_id"]], baselines, val_split)
                    for item in record["metrics"]],
    }


def load_evaluations(root: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]] | None:
    """The validated evaluations.json content and its metric definitions, or None if there is no file."""
    root = Path(root).resolve()
    content = _load(root)
    if content is None:
        return None
    definitions = _definitions(content)
    _validate(root, content, definitions)
    return content, definitions


def add_records(loaded: tuple[dict[str, Any], dict[str, dict[str, Any]]] | None,
                records: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, dict[str, Any]]] | None:
    """The evaluations content with records read by an input adapter appended. Their evaluation_ids are reserved."""
    if not records:
        return loaded
    content, definitions = loaded or ({"version": 1, "evaluations": []}, dict(STANDARD_DEFINITIONS))
    reserved = {r["evaluation_id"] for r in records}
    for index, record in enumerate(content["evaluations"]):
        if record["evaluation_id"] in reserved:
            raise ConfigError(f"{EVALUATIONS_FILE}: evaluations/{index} uses evaluation_id {record['evaluation_id']}, "
                              "which is reserved for the records read from the training log")
    total = len(content["evaluations"]) + len(records)
    if total > MAX_RECORDS:
        raise ConfigError(f"{EVALUATIONS_FILE} has {len(content['evaluations'])} evaluation records; with the "
                          f"{len(records)} read from the training log there are more than {MAX_RECORDS}")
    merged = {**content, "evaluations": [*content["evaluations"], *records]}
    errors = schema_errors("evaluations.schema.json", merged)
    if errors:
        raise ValueError("internal error: an adapter record failed validation:\n  " + "\n  ".join(errors))
    return merged, definitions


def build_section(content: dict[str, Any], definitions: dict[str, dict[str, Any]],
                  source: str = EVALUATIONS_FILE, val_split: CurrentSplit | None = None) -> dict[str, Any]:
    baselines = [_baseline(b, definitions) for b in content.get("baselines", [])]
    return {
        "source": source,
        "records": [_record(r, definitions, baselines, val_split) for r in content["evaluations"]],
        "baselines": baselines,
    }


def unavailable_section(reason: str | None = None) -> dict[str, Any]:
    return {"reason": reason or f"no {EVALUATIONS_FILE} in the project", "required_inputs": list(EVALUATIONS_INPUTS)}


def evaluations_section(loaded: tuple[dict[str, Any], dict[str, dict[str, Any]]] | None,
                        source: str = EVALUATIONS_FILE, val_split: CurrentSplit | None = None) -> dict[str, Any]:
    """The report's evaluations section, or why there are no records to show. val_split is the current val split
    of the project's dataset, if it has one."""
    if loaded is None:
        return unavailable_section()
    if not loaded[0]["evaluations"]:
        return unavailable_section(f"{EVALUATIONS_FILE} has no evaluation records, and no training log provided one")
    return build_section(*loaded, source=source, val_split=val_split)


def analyze_evaluations(root: Path) -> dict[str, Any]:
    """The report's evaluations section: the records with their comparisons, or why there are none."""
    loaded = load_evaluations(root)
    return evaluations_section(loaded)
