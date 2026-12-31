"""Task rules: diagnostic rules over evaluation records (PRD §10.12).

Thresholds come only from the user's diagnostics declarations, in each metric's own unit. No rule borrows the YOLO
convergence defaults.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from common import (
    ConfigError,
    agreeing,
    evaluator_key,
    exact_decimal,
    exact_difference,
    exceeds,
    observation,
    pp,
    pp_against,
    significant,
)
from diagnostic_evidence import EVIDENCE_NEEDS, check_evidence, explain, guidance
from evaluation_conditions import comparable
from evaluation_splits import NO_UNNAMED_CLASSES, UNRECORDED, CurrentSplit, leaves_open
from evaluations import record_step, split_of
from metric_definitions import HIGHER
from regression_evidence import INCONSISTENT_NEED, Relation, relation, sums_need

EVALUATIONS_FILE = "evaluations.json"
RELATIONS = {
    "macro_f1": ("top1_accuracy", "top-1 − macro-F1", "per-class F1 and per-class sample counts"),
    "box_map50_95": ("box_map50", "mAP50 − mAP50-95", "AP at each IoU threshold"),
    "mae": ("rmse", "RMSE − MAE", "the error distribution and the samples with the largest errors"),
}
SETUP_KEYS = ("task", "split", "training_run")


def check_declarations(content: dict[str, Any], definitions: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """The diagnostics declarations by metric_id. Raises ConfigError on an invalid declaration."""
    declared: dict[str, dict[str, Any]] = {}
    for index, entry in enumerate(content.get("diagnostics", [])):
        where = f"{EVALUATIONS_FILE}: diagnostics/{index}"
        metric_id = entry["metric_id"]
        if metric_id not in definitions:
            raise ConfigError(f"{where} uses a metric_id with no definition")
        if metric_id in declared:
            raise ConfigError(f"{where} is a duplicate declaration for its metric_id")
        if "relation_gap" in entry and metric_id not in RELATIONS:
            raise ConfigError(f"{where} declares relation_gap for a metric that is not the second metric of a pair")
        thresholds = [entry.get(k) for k in ("degradation_tolerance", "train_val_gap", "relation_gap")]
        thresholds.append(entry.get("convergence", {}).get("delta"))
        if definitions[metric_id]["unit"] == "ratio" and any(t is not None and t > 1 for t in thresholds):
            raise ConfigError(f"{where} declares a threshold outside [0, 1] for a ratio metric")
        declared[metric_id] = entry
    return declared


def _sign(definition: dict[str, Any]) -> int:
    return 1 if definition["direction"] == HIGHER else -1


def _train_better(definition: dict[str, Any], train: float, val: float, gap: float) -> bool:
    return exceeds(train, val, gap) if _sign(definition) > 0 else exceeds(val, train, gap)


def _better_by(definition: dict[str, Any], first: float, second: float) -> float:
    """How much better first is than second, in the metric's direction."""
    return exact_difference(first, second) if _sign(definition) > 0 else exact_difference(second, first)


def _amount(value: float, unit: str) -> str:
    return pp(value) if unit == "ratio" else f"{value:g} {unit}".rstrip()


def _amounts_against(limit: float, unit: str, *values: float) -> list[str]:
    """Amounts and then the declared limit they are judged by, as text that tells them apart."""
    if unit == "ratio":
        return pp_against(limit, *values)
    texts = agreeing(lambda bound, *rest: [value > bound for value in rest], (limit, *values), [6] * (len(values) + 1),
                     significant)
    return [f"{text} {unit}".rstrip() for text in (*texts[1:], texts[0])]


def _value(value: float, unit: str) -> str:
    return f"{100 * value:.1f}%" if unit == "ratio" else f"{value:g} {unit}".rstrip()


def _range(bounds: tuple[float, float], unit: str, show: Any) -> str:
    low, high = show(bounds[0], unit), show(bounds[1], unit)
    return low if low == high else f"{low.removesuffix(' ' + unit)}–{high}"


def _result(rule: str, metric_id: str, ids: Iterable[str], status: str, *, fact: str | None = None,
            reason: str | None = None, needs: str | None = None, evidence: str | None = None,
            cause: str | None = None, cause_status: str | None = None) -> dict[str, Any]:
    result = {"rule": rule, "metric_id": metric_id, "evaluation_ids": list(ids), "status": status, "fact": fact,
              "reason": reason, "needs": needs, "evidence": evidence, "cause": cause}
    return {**result, "cause_status": cause_status} if cause_status else result


def _measured(section: dict[str, Any]) -> dict[tuple[str, str], float]:
    return {(r["evaluation_id"], m["metric_id"]): m["value"] for r in section["records"] for m in r["metrics"]
            if m["status"] == "MEASURED"}


def _setup_key(record: dict[str, Any], step_unit: str) -> tuple[Any, ...]:
    model, dataset, evaluator, split = record["model"], record["dataset"], record["evaluator"], split_of(record)
    left_out = None if split.merged or split.unnamed_classes == NO_UNNAMED_CLASSES else split.unnamed_classes
    return (model["id"], model.get("version"), *(record.get(k) for k in SETUP_KEYS), dataset["id"],
            split.split_hash, split.subset, left_out, evaluator_key(evaluator["package"], evaluator["version"]),
            tuple(sorted(comparable(record.get("conditions", {})).items())), step_unit)


def _series_key(record: dict[str, Any], metric_id: str, step_unit: str) -> tuple[Any, ...]:
    return (metric_id, *_setup_key(record, step_unit))


def _missing_conditions(records: Iterable[dict[str, Any]], definition: dict[str, Any]) -> list[str]:
    return sorted({c for r in records for c in definition["required_conditions"] if c not in r.get("conditions", {})})


def _setup_gap(records: list[dict[str, Any]], definition: dict[str, Any]) -> str | None:
    """Why records with an equal setup key are still not known to be one series. An unknown evaluator version,
    split_hash, or condition is accepted only when every record was read from the same log file."""
    if any(r.get("training_run") is None for r in records):
        return "the records do not record a training_run, so evaluations of different runs could be mixed"
    sources = {(r["source"]["kind"], r["source"].get("path")) for r in records}
    if len(sources) == 1 and next(iter(sources))[0] == "FILE":
        return None
    if any(r["evaluator"]["version"] is None for r in records):
        return "the records do not record the exact evaluator version"
    if any(r["dataset"]["split_hash"] is None for r in records):
        return "the records do not record the split_hash of the evaluation set"
    missing = _missing_conditions(records, definition)
    return f"the records do not record the required conditions ({', '.join(missing)})" if missing else None


def _left_out_gap(series: list[dict[str, Any]], records: list[dict[str, Any]],
                  val_split: CurrentSplit | None) -> str | None:
    """Why the records of a series may not all cover the same images: one does not say which were left out, although another
    record of the same files or the files themselves show that some may have been."""
    known = [*map(split_of, records), val_split]
    open_ended = any(leaves_open(split_of(record), other) for record in series for other in known)
    return f"a {UNRECORDED}" if open_ended else None


def _series(records: list[dict[str, Any]], values: dict[tuple[str, str], float]) -> dict[tuple, list]:
    groups: dict[tuple, list[tuple[int, float, str]]] = {}
    for record in records:
        step = record_step(record)
        if not step:
            continue
        for item in record["metrics"]:
            value = values.get((record["evaluation_id"], item["metric_id"]))
            if value is not None:
                key = _series_key(record, item["metric_id"], step["unit"])
                groups.setdefault(key, []).append((step["value"], value, record["evaluation_id"]))
    return {key: sorted(points) for key, points in groups.items()}


def _repeated_step(points: list[tuple[int, float, str]]) -> int | None:
    steps = [step for step, _, _ in points]
    return next((step for step in steps if steps.count(step) > 1), None)


def _degradation(metric_id: str, points: list, unit: str, definition: dict[str, Any], tolerance: float) -> dict:
    ids = [eid for _, _, eid in points]
    sign = _sign(definition)
    best_step, best, _ = max(points, key=lambda p: (sign * p[1], -p[0]))
    last_step, last, _ = points[-1]
    drop = _better_by(definition, best, last)
    ratio_unit = definition["unit"]
    shown_drop, shown_tolerance = _amounts_against(tolerance, ratio_unit, drop)
    compared = ("the best of the series" if best_step == last_step else
                f"{shown_drop} worse than the best {_value(best, ratio_unit)} at {unit} {best_step}")
    fact = (f"{metric_id} at {unit} {last_step} is {_value(last, ratio_unit)}, {compared} "
            f"(tolerance {shown_tolerance})")
    worse = exceeds(best, last, tolerance) if sign > 0 else exceeds(last, best, tolerance)
    return _result("performance_degradation", metric_id, ids, "observed" if worse else "not_observed", fact=fact)


def _still_improving(metric_id: str, points: list, unit: str, definition: dict[str, Any],
                     declared: dict[str, Any]) -> dict:
    ids = [eid for _, _, eid in points]
    rule = "still_improving"
    if unit != declared["unit"]:
        return _result(rule, metric_id, ids, "not_applied",
                       reason=f"the series is in {unit} steps, but the convergence window is declared in {declared['unit']}",
                       needs=f"a convergence window in {unit} for {metric_id}")
    last_step = points[-1][0]
    start = last_step - declared["window"]
    sign, delta, ratio_unit = _sign(definition), declared["delta"], definition["unit"]
    inside = [sign * exact_decimal(v) for step, v, _ in points if step > start]
    before = [sign * exact_decimal(v) for step, v, _ in points if step <= start]
    if len(inside) < 2:
        return _result(rule, metric_id, ids, "not_applied",
                       reason=(f"the last window of {declared['window']} {unit}s holds {len(inside)} evaluation; "
                               "2 or more are needed"),
                       needs="more frequent evaluations, or a wider convergence window")
    if not before:
        return _result(rule, metric_id, ids, "not_applied", reason="no evaluation lies before the window",
                       needs="evaluations before the last convergence window")
    improvement = max(inside) - max(before)
    half = len(inside) // 2
    rise = (sum(inside[-half:]) - sum(inside[:half])) / half
    improved, rose, shown_delta = _amounts_against(delta, ratio_unit, float(improvement), float(rise))
    fact = (f"over {unit} {start + 1}–{last_step} ({len(inside)} evaluations), the best {metric_id} improved on the "
            f"earlier best by {improved} and the later half improved on the earlier half by {rose} (delta {shown_delta})")
    status = "observed" if max(improvement, rise) > exact_decimal(delta) else "not_observed"
    return _result(rule, metric_id, ids, status, fact=fact)


SERIES_RULES = (("performance_degradation", "degradation_tolerance"), ("still_improving", "convergence"))
SERIES_SETUP = ("training_run, exact evaluator version, split_hash, and required conditions on each record, "
                "or records read from one log file")


def _unstepped(records: list[dict[str, Any]], values: dict, declared: dict[str, dict[str, Any]],
               stepped: set[str]) -> list[dict[str, Any]]:
    """Not-applied results for declared metrics that no record places at a step."""
    ids: dict[str, list[str]] = {}
    for record in records:
        if record_step(record):
            continue
        for item in record["metrics"]:
            if (record["evaluation_id"], item["metric_id"]) in values and item["metric_id"] not in stepped:
                ids.setdefault(item["metric_id"], []).append(record["evaluation_id"])
    return [_result(rule, metric_id, ids[metric_id], "not_applied", reason=f"no record of {metric_id} has a step",
                    needs="a step (epoch, iteration, or evaluation_index) on each record")
            for metric_id in sorted(ids) for rule, field in SERIES_RULES if field in declared.get(metric_id, {})]


def _series_rules(records: list[dict[str, Any]], values: dict, definitions: dict[str, Any],
                  declared: dict[str, dict[str, Any]], val_split: CurrentSplit | None) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    series = _series(records, values)
    by_id = {r["evaluation_id"]: r for r in records}
    stepped = {key[0] for key in series}
    for metric_id in sorted(stepped):
        entry = declared.get(metric_id, {})
        for rule, field in SERIES_RULES:
            if field not in entry:
                ids = [eid for key, points in series.items() if key[0] == metric_id for _, _, eid in points]
                results.append(_result(rule, metric_id, ids, "not_applied", reason=f"no {field} is declared",
                                       needs=f"{field} for {metric_id} under diagnostics in {EVALUATIONS_FILE}"))
    results += _unstepped(records, values, declared, stepped)
    for key, points in series.items():
        metric_id, unit, entry = key[0], key[-1], declared.get(key[0], {})
        ids = [eid for _, _, eid in points]
        repeated = _repeated_step(points)
        members = [by_id[eid] for eid in ids]
        gap, needs = _setup_gap(members, definitions[metric_id]), SERIES_SETUP
        if gap is None:
            gap, needs = _left_out_gap(members, records, val_split), "unnamed_classes beside the split_hash of each record"
        for rule, field in SERIES_RULES:
            if field not in entry:
                continue
            if gap:
                results.append(_result(rule, metric_id, ids, "not_applied", reason=gap, needs=needs))
            elif repeated is not None:
                results.append(_result(rule, metric_id, ids, "not_applied",
                                       reason=f"more than one record at step {repeated} in one series",
                                       needs="one record per step in each series"))
            elif len(points) < 2:
                results.append(_result(rule, metric_id, ids, "not_applied",
                                       reason="the series has fewer than 2 evaluations",
                                       needs="evaluations of the same setup at 2 or more steps"))
            elif rule == "performance_degradation":
                results.append(_degradation(metric_id, points, unit, definitions[metric_id], entry[field]))
            else:
                results.append(_still_improving(metric_id, points, unit, definitions[metric_id], entry[field]))
    return results


def _checkpoint_issue(train_record: dict[str, Any], val_record: dict[str, Any]) -> str | None:
    train, val = train_record["model"].get("checkpoint"), val_record["model"].get("checkpoint")
    if not train or not val:
        return "a checkpoint is not recorded for both records"
    if train["name"] != val["name"]:
        return "the records are for different checkpoints"
    if "sha256" in train or "sha256" in val:
        return "the checkpoint hashes differ or one is missing" if train.get("sha256") != val.get("sha256") else None
    run = train_record.get("training_run")
    if run is None or run != val_record.get("training_run"):
        return ("the checkpoint is known only by name, and the records do not record the same training_run; "
                "record its sha256 or the training_run")
    if record_step(train_record) is None:
        return ("the checkpoint is known only by name and the records have no step, so a file such as best.pt may "
                "have changed between the evaluations; record its sha256 or the step")
    return None


def _pair_issue(train: dict[str, Any], val: dict[str, Any], definition: dict[str, Any]) -> str | None:
    checkpoint = _checkpoint_issue(train, val)
    if checkpoint:
        return checkpoint
    if train["model"].get("version") != val["model"].get("version"):
        return "the model versions differ"
    if record_step(train) != record_step(val):
        return "the records are at different steps"
    evaluators = {evaluator_key(r["evaluator"]["package"], r["evaluator"]["version"]) for r in (train, val)}
    if len(evaluators) > 1 or any(version is None for _, version in evaluators):
        return "the evaluator package and exact version are not the same known version"
    if train["dataset"]["id"] != val["dataset"]["id"]:
        return "the dataset ids differ"
    subsets = {r["dataset"].get("subset") for r in (train, val)} - {None}
    if len(subsets) > 1:
        return "the records cover different subsets"
    if comparable(train.get("conditions", {})) != comparable(val.get("conditions", {})):
        return "the evaluation conditions differ"
    missing = _missing_conditions((train, val), definition)
    return f"the records do not record the required conditions ({', '.join(missing)})" if missing else None


UNMATCHED_TRAIN = "no val record of the same model version evaluates this checkpoint"


def _same_checkpoint(train: dict[str, Any], val: dict[str, Any]) -> bool:
    return train["model"].get("version") == val["model"].get("version") and train["model"].get("checkpoint") == \
        val["model"].get("checkpoint")


def _train_val_rules(records: list[dict[str, Any]], values: dict, definitions: dict[str, Any],
                     declared: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Each train record is judged against the val records of the same checkpoint. A train record with none is
    reported once, with the reason its closest val record (same checkpoint, else none) does not qualify."""
    results: list[dict[str, Any]] = []
    undeclared: set[str] = set()
    vals = [r for r in records if r["split"] == "val"]
    for train in (r for r in records if r["split"] == "train"):
        for metric_id in sorted({m["metric_id"] for m in train["metrics"]}):
            train_value = values.get((train["evaluation_id"], metric_id))
            candidates = [v for v in vals if v["model"]["id"] == train["model"]["id"]
                          and values.get((v["evaluation_id"], metric_id)) is not None]
            if train_value is None or not candidates:
                continue
            gap = declared.get(metric_id, {}).get("train_val_gap")
            if gap is None:
                if metric_id not in undeclared:
                    undeclared.add(metric_id)
                    results.append(_result("train_val_gap", metric_id,
                                           [train["evaluation_id"], candidates[0]["evaluation_id"]], "not_applied",
                                           reason="no train_val_gap is declared",
                                           needs=f"train_val_gap for {metric_id} under diagnostics in {EVALUATIONS_FILE}"))
                continue
            issues = [(v, _pair_issue(train, v, definitions[metric_id])) for v in candidates]
            clean = [v for v, issue in issues if issue is None]
            if not clean:
                if len(candidates) == 1:
                    closest, reason = issues[0]
                else:
                    same = [(v, issue) for v, issue in issues if _same_checkpoint(train, v)]
                    closest, reason = same[0] if same else (candidates[0], UNMATCHED_TRAIN)
                results.append(_result("train_val_gap", metric_id, [train["evaluation_id"], closest["evaluation_id"]],
                                       "not_applied", reason=reason,
                                       needs="train and val records of the same checkpoint, step, evaluator "
                                             "version, and conditions"))
                continue
            for val in clean:
                val_value = values[(val["evaluation_id"], metric_id)]
                unit = definitions[metric_id]["unit"]
                difference = _better_by(definitions[metric_id], train_value, val_value)
                shown, threshold = _amounts_against(gap, unit, difference)
                fact = (f"{metric_id} is {_value(train_value, unit)} on train and {_value(val_value, unit)} on "
                        f"val for the same checkpoint; train is better by {shown} (threshold {threshold})")
                results.append(_result("train_val_gap", metric_id, [train["evaluation_id"], val["evaluation_id"]],
                                       "observed" if _train_better(definitions[metric_id], train_value, val_value,
                                                                   gap) else "not_observed", fact=fact))
    return results


def _latest(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Records without a step, and each setup's records at its last step. Earlier evaluations are left out."""
    last: dict[tuple, int] = {}
    for record in records:
        step = record_step(record)
        if step:
            key = _setup_key(record, step["unit"])
            last[key] = max(last.get(key, step["value"]), step["value"])
    return [r for r in records if not (step := record_step(r)) or step["value"] == last[_setup_key(r, step["unit"])]]


def _relation_hold(found: Relation | None, observed: bool, label: str, record: dict[str, Any]) -> tuple[str, str] | None:
    """Why the error sums leave whether the gap is above relation_gap open, and what would settle it, or None."""
    if found is None or (found.agrees and found.above is not None) or found.above == observed:
        return None
    if found.agrees:
        return (f"the error sums leave {label} on both sides of relation_gap, and the recorded values are coarser, so "
                "whether the gap is above it cannot be told"), sums_need(record["evidence"]["abs_error"])
    return (f"the error sums do not agree with the recorded values or put {label} on the same side of relation_gap, so "
            "whether the gap is above it cannot be told"), f"{INCONSISTENT_NEED}, added up in float64"


def _relation_rules(records: list[dict[str, Any]], values: dict, definitions: dict[str, Any],
                    declared: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for record in _latest(records):
        eid = record["evaluation_id"]
        for second, (first, label, _) in RELATIONS.items():
            first_value, second_value = values.get((eid, first)), values.get((eid, second))
            if first_value is None or second_value is None:
                continue
            gap = declared.get(second, {}).get("relation_gap")
            if gap is None:
                results.append(_result("metric_relation", second, [eid], "not_applied",
                                       reason="no relation_gap is declared",
                                       needs=f"relation_gap for {second} under diagnostics in {EVALUATIONS_FILE}"))
                continue
            unit = definitions[second]["unit"]
            difference = exact_difference(first_value, second_value)
            shown, threshold = _amounts_against(gap, unit, difference)
            fact = (f"{first} {_value(first_value, unit)} and {second} {_value(second_value, unit)} in {eid}: {label} = "
                    f"{shown}")
            observed = exceeds(first_value, second_value, gap)
            from_errors = relation(record, first_value, second_value, gap) if second == "mae" else None
            if from_errors:
                fact += (f"; from the error sums, {first} {_range(from_errors.rmse, unit, _value)} and {second} "
                         f"{_range(from_errors.mae, unit, _value)}, {label} = "
                         f"{_range(from_errors.gap, unit, _amount)}")
            fact += f" (relation_gap {threshold})"
            hold = _relation_hold(from_errors, observed, label, record)
            if hold:
                results.append(_result("metric_relation", second, [eid], "not_applied", reason=f"{fact}: {hold[0]}",
                                       needs=hold[1]))
                continue
            if from_errors:
                observed = bool(from_errors.above)
            evidence, cause, cause_status, need = explain(second, record, first_value, second_value, observed)
            results.append(_result("metric_relation", second, [eid], "observed" if observed else "not_observed",
                                   fact=fact, needs=need, evidence=evidence, cause=cause, cause_status=cause_status))
    return results


OBSERVATIONS = {
    "performance_degradation": ("WARNING", [
        ("the last evaluation is a temporary dip, from evaluation noise or a high learning-rate phase, and later "
        "evaluations may recover; this is likely if training had not finished"),
        "the model kept training past its best point and started to overfit",
        "the learning-rate schedule or another training setting changed late in training",
    ], ("check whether training had finished; if it had, evaluate the checkpoint at the best step and the last one on "
       "the same split, and compare their training curves")),
    "still_improving": ("INFO", [
        "training stopped while the metric was still improving by more than the declared delta",
        "accuracy often rises as a learning-rate schedule ends, whatever its length",
    ], ("if training stopped before its schedule ended, continue it from the last checkpoint; if the schedule had "
       "finished, train the same setup with a longer schedule and compare the best values")),
    "train_val_gap": ("WARNING", [
        "the model fits the training split more closely than it generalizes",
        "the train and val splits differ in distribution",
    ], "compare the train and val curves over steps, and inspect samples the model gets wrong on val but not on train"),
}


SETTLED = ("supported", "not_supported")


def _observation(result: dict[str, Any]) -> dict[str, Any]:
    if result["rule"] == "metric_relation":
        verify = RELATIONS[result["metric_id"]][2]
        if result["cause"]:
            return observation("metric_relation", "INFO", f"{result['fact']}. Evidence: {result['evidence']}",
                               [result["cause"]], f"check {verify}", result["evaluation_ids"])
        fact = f"{result['fact']}. Evidence: {result['evidence']}" if result.get("cause_status") else result["fact"]
        return observation("metric_relation", "INFO", fact, [],
                           f"check {verify}; {guidance(result.get('cause_status'), result['needs'])}",
                           result["evaluation_ids"])
    severity, causes, verify = OBSERVATIONS[result["rule"]]
    return observation(result["rule"], severity, result["fact"], causes, verify, result["evaluation_ids"])


def _with_levels(section: dict[str, Any], results: list[dict[str, Any]]) -> dict[str, Any]:
    applied = {(eid, r["metric_id"]) for r in results if r["status"] != "not_applied"
               and (r["rule"] != "metric_relation" or r["cause"] or r.get("cause_status") in SETTLED)
               for eid in r["evaluation_ids"]}
    needs: dict[tuple[str, str], list[str]] = {}
    for result in results:
        need = result["needs"] if result["status"] == "not_applied" else None
        if result["rule"] == "metric_relation" and result["status"] == "observed" and not result["cause"]:
            need = result["needs"] if result.get("cause_status") else EVIDENCE_NEEDS[result["metric_id"]]
        if need:
            for eid in result["evaluation_ids"]:
                needs.setdefault((eid, result["metric_id"]), []).append(need)

    def metric(eid: str, item: dict[str, Any]) -> dict[str, Any]:
        key = (eid, item["metric_id"])
        if key in applied:
            return {**item, "support_level": "diagnose", "next_level_inputs": []}
        extra = [n for n in dict.fromkeys(needs.get(key, [])) if n not in item["next_level_inputs"]]
        return {**item, "next_level_inputs": [*item["next_level_inputs"], *extra]}

    records = [{**r, "metrics": [metric(r["evaluation_id"], m) for m in r["metrics"]]} for r in section["records"]]
    return {**section, "records": records, "diagnostics": results}


def apply_rules(section: dict[str, Any], content: dict[str, Any] | None,
                definitions: dict[str, dict[str, Any]] | None,
                val_split: CurrentSplit | None = None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The evaluations section with diagnostic results and support levels, and the observations of observed rules. val_split
    is the current val split of the project's dataset, if it has one."""
    if "records" not in section or content is None or definitions is None:
        return section, []
    declared = check_declarations(content, definitions)
    check_evidence(content["evaluations"])
    values = _measured(section)
    records = content["evaluations"]
    results = (_series_rules(records, values, definitions, declared, val_split)
               + _train_val_rules(records, values, definitions, declared)
               + _relation_rules(records, values, definitions, declared))
    observed = [_observation(r) for r in results if r["status"] == "observed"]
    return _with_levels(section, results), observed
