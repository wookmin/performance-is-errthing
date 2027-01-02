"""Task rules: diagnostic rules over evaluation records (PRD §10.12).

Thresholds come only from the user's diagnostics declarations, in each metric's own unit. No rule borrows the YOLO
convergence defaults.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Iterator
from typing import Any

from common import (
    ConfigError,
    agreeing,
    exact_decimal,
    exact_difference,
    exceeds,
    observation,
    pp,
    pp_against,
    significant,
)
from comparison import (
    Context,
    Decision,
    Evaluation,
    Purpose,
    check_series,
    compare_conditions,
    evaluation_of,
    pair_key,
    record_step,
    series_key,
    setup_key,
)
from diagnostic_evidence import EVIDENCE_NEEDS, check_evidence, explain, guidance
from evaluation_splits import UNRECORDED
from metric_definitions import HIGHER
from regression_evidence import INCONSISTENT_NEED, Relation, relation, sums_need

EVALUATIONS_FILE = "evaluations.json"
RELATIONS = {
    "macro_f1": ("top1_accuracy", "top-1 − macro-F1", "per-class F1 and per-class sample counts"),
    "box_map50_95": ("box_map50", "mAP50 − mAP50-95", "AP at each IoU threshold"),
    "mae": ("rmse", "RMSE − MAE", "the error distribution and the samples with the largest errors"),
}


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


SERIES_SETUP = ("training_run, exact evaluator version, split_hash, and required conditions on each record, "
                "or records read from one log file")
SERIES_REASONS = {
    "training_run_unknown": "the records do not record a training_run, so evaluations of different runs could be mixed",
    "version_unknown": "the records do not record the exact evaluator version",
    "split_hash_unknown": "the records do not record the split_hash of the evaluation set",
    "condition_undeclared": "the records do not record the required conditions ({fields})",
    "unnamed_unrecorded": f"a {UNRECORDED}",
}


def _series_gap(decision: Decision) -> tuple[str | None, str]:
    """Why records with an equal setup are still not known to be one series, and what would show it."""
    if decision.agrees:
        return None, SERIES_SETUP
    code = decision.issues[0].code
    reason = SERIES_REASONS[code].format(fields=", ".join(decision.fields(code)))
    return reason, "unnamed_classes beside the split_hash of each record" if code == "unnamed_unrecorded" else SERIES_SETUP


def _series(records: list[dict[str, Any]], evaluations: dict[str, Evaluation],
            values: dict[tuple[str, str], float]) -> dict[tuple, list]:
    groups: dict[tuple, list[tuple[int, float, str]]] = {}
    for record in records:
        evaluation = evaluations[record["evaluation_id"]]
        if evaluation.model.step is None:
            continue
        for item in record["metrics"]:
            value = values.get((record["evaluation_id"], item["metric_id"]))
            if value is not None:
                groups.setdefault(series_key(evaluation, item["metric_id"]), []).append(
                    (evaluation.model.step[1], value, record["evaluation_id"]))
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
                  declared: dict[str, dict[str, Any]], evaluations: dict[str, Evaluation],
                  left_out: frozenset[str]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    series = _series(records, evaluations, values)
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
        gap, needs = _series_gap(check_series(
            [evaluations[eid] for eid in ids], required=definitions[metric_id]["required_conditions"], left_out=left_out))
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


CHECKPOINT_HASHES = "the checkpoint hashes differ or one is missing"
OTHER_EVALUATOR = "the evaluator package and exact version are not the same known version"
PAIR_REASONS = {
    "checkpoint_unknown": "a checkpoint is not recorded for both records",
    "checkpoint_differs": "the records are for different checkpoints",
    "checkpoint_hash_differs": CHECKPOINT_HASHES,
    "checkpoint_hash_unknown": CHECKPOINT_HASHES,
    "training_run_differs": "the checkpoint is known only by name, and the training_run of the records differs",
    "training_run_unknown": ("the checkpoint is known only by name, and the records do not both record the training_run; record "
                             "its sha256 or the training_run"),
    "step_unknown": ("the checkpoint is known only by name and the records have no step, so a file such as best.pt may have "
                     "changed between the evaluations; record its sha256 or the step"),
    "model_version_differs": "the model versions differ",
    "step_differs": "the records are at different steps",
    "task_differs": "the records are of different tasks",
    "package_differs": OTHER_EVALUATOR,
    "version_differs": OTHER_EVALUATOR,
    "version_unknown": OTHER_EVALUATOR,
    "dataset_differs": "the dataset ids differ",
    "subset_differs": "the records cover different subsets",
    "condition_differs": "the evaluation conditions differ",
}


def _pair_issue(train: Evaluation, val: Evaluation, required: tuple[str, ...]) -> str | None:
    """Why a train and a val record are not known to evaluate one checkpoint in one way, or None."""
    decision = compare_conditions(train, val, purpose=Purpose.TRAIN_VAL, context=Context(required=required))
    if decision.agrees:
        return None
    first = decision.issues[0]
    if first.code != "condition_undeclared":
        return PAIR_REASONS[first.code]
    missing = [name for name in dict.fromkeys(decision.fields(first.code)) if name in required]
    return f"the records do not record the required conditions ({', '.join(missing)})" if missing else PAIR_REASONS["condition_differs"]


UNMATCHED_TRAIN = "no val record of the same model version evaluates this checkpoint"


class _ValRecords:
    """The val records with a value of one metric for one model. A train record is compared only with those that share its
    pair_key, as no other can match it."""

    def __init__(self, evaluations: list[tuple[str, Evaluation]]) -> None:
        self.all = evaluations
        self._alike: dict[Hashable, list[tuple[str, Evaluation]]] = {}
        self._near: dict[Hashable, tuple[str, Evaluation]] = {}
        for entry in evaluations:
            self._alike.setdefault(pair_key(entry[1]), []).append(entry)
            for key in self._checkpoint(entry[1]):
                self._near.setdefault(key, entry)

    @staticmethod
    def _checkpoint(evaluation: Evaluation) -> Iterator[tuple[Hashable, ...]]:
        """What says which checkpoint a record evaluates, from the most to the least exact: one file name stands for a checkpoint
        of every run. A record of the same task comes before any other."""
        model, checkpoint = evaluation.model, evaluation.model.checkpoint or {}
        file = (model.version, checkpoint.get("name"), checkpoint.get("sha256"))
        keys = ((*file, model.training_run, model.step), (*file, model.training_run), file)
        yield from ((evaluation.task, key) for key in keys)
        yield from keys

    def matching(self, train: Evaluation, required: tuple[str, ...]) -> list[str]:
        """The records that evaluate the train record's checkpoint in the same way."""
        return [evaluation_id for evaluation_id, val in self._alike.get(pair_key(train), [])
                if _pair_issue(train, val, required) is None]

    def closest(self, train: Evaluation, required: tuple[str, ...]) -> tuple[str, str | None]:
        """When none matches, the closest record and why it does not."""
        near = (self._near[key] for key in self._checkpoint(train) if key in self._near)
        entry = self.all[0] if len(self.all) == 1 else next(near, None)
        return (self.all[0][0], UNMATCHED_TRAIN) if entry is None else (entry[0], _pair_issue(train, entry[1], required))


def _val_records(records: list[dict[str, Any]], values: dict, evaluations: dict[str, Evaluation]) -> dict[tuple, _ValRecords]:
    found: dict[tuple, list[tuple[str, Evaluation]]] = {}
    for record in records:
        for item in record["metrics"]:
            if record["split"] == "val" and values.get((record["evaluation_id"], item["metric_id"])) is not None:
                found.setdefault((record["model"]["id"], item["metric_id"]), []).append(
                    (record["evaluation_id"], evaluations[record["evaluation_id"]]))
    return {key: _ValRecords(entries) for key, entries in found.items()}


def _train_val_gap(metric_id: str, train_id: str, val_id: str, values: dict, definition: dict[str, Any],
                   gap: float) -> dict[str, Any]:
    train, val, unit = values[(train_id, metric_id)], values[(val_id, metric_id)], definition["unit"]
    shown, threshold = _amounts_against(gap, unit, _better_by(definition, train, val))
    fact = (f"{metric_id} is {_value(train, unit)} on train and {_value(val, unit)} on val for the same checkpoint; train is "
            f"better by {shown} (threshold {threshold})")
    return _result("train_val_gap", metric_id, [train_id, val_id],
                   "observed" if _train_better(definition, train, val, gap) else "not_observed", fact=fact)


def _train_val_rules(records: list[dict[str, Any]], values: dict, definitions: dict[str, Any],
                     declared: dict[str, dict[str, Any]], evaluations: dict[str, Evaluation]) -> list[dict[str, Any]]:
    """Each train record is judged against the val records of the same checkpoint. A train record with none is
    reported once, with the reason its closest val record (same checkpoint, else none) does not qualify. Records are
    taken by id, so their order in the file does not decide which pair is named."""
    results: list[dict[str, Any]] = []
    undeclared: set[str] = set()
    ordered = sorted(records, key=lambda r: r["evaluation_id"])
    vals = _val_records(ordered, values, evaluations)
    for train in (r for r in ordered if r["split"] == "train"):
        train_id = train["evaluation_id"]
        for metric_id in sorted({m["metric_id"] for m in train["metrics"]}):
            candidates = vals.get((train["model"]["id"], metric_id))
            if values.get((train_id, metric_id)) is None or candidates is None:
                continue
            gap = declared.get(metric_id, {}).get("train_val_gap")
            if gap is None:
                if metric_id not in undeclared:
                    undeclared.add(metric_id)
                    results.append(_result("train_val_gap", metric_id, [train_id, candidates.all[0][0]], "not_applied",
                                           reason="no train_val_gap is declared",
                                           needs=f"train_val_gap for {metric_id} under diagnostics in {EVALUATIONS_FILE}"))
                continue
            definition, required = definitions[metric_id], tuple(definitions[metric_id]["required_conditions"])
            matching = candidates.matching(evaluations[train_id], required)
            if not matching:
                closest, reason = candidates.closest(evaluations[train_id], required)
                results.append(_result("train_val_gap", metric_id, [train_id, closest], "not_applied", reason=reason,
                                       needs="train and val records of the same checkpoint, step, evaluator "
                                             "version, and conditions"))
            results += [_train_val_gap(metric_id, train_id, val_id, values, definition, gap) for val_id in matching]
    return results


def _latest(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Records without a step, and each setup's records at its last step. Earlier evaluations are left out."""
    last: dict[tuple, int] = {}
    stepped = [(record, evaluation.model.step, setup_key(evaluation)) for record in records
               for evaluation in [evaluation_of(record)]]
    for _, step, key in stepped:
        if step:
            last[key] = max(last.get(key, step[1]), step[1])
    return [record for record, step, key in stepped if not step or step[1] == last[key]]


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
                left_out: frozenset[str]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The evaluations section with diagnostic results and support levels, and the observations of observed rules. left_out
    holds the split hashes known to cover label files with unnamed classes."""
    if "records" not in section or content is None or definitions is None:
        return section, []
    declared = check_declarations(content, definitions)
    check_evidence(content["evaluations"])
    values = _measured(section)
    records = content["evaluations"]
    evaluations = {r["evaluation_id"]: evaluation_of(r) for r in records}
    results = (_series_rules(records, values, definitions, declared, evaluations, left_out)
               + _train_val_rules(records, values, definitions, declared, evaluations)
               + _relation_rules(records, values, definitions, declared))
    observed = [_observation(r) for r in results if r["status"] == "observed"]
    return _with_levels(section, results), observed
