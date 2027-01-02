"""The best among measured setups under the deployment device's constraints (PRD §9.9)."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from common import ConfigError, contained_file, exact_decimal, exact_difference, within
from comparison import (
    DEFAULT_BOX_TYPE,
    SCOPE,
    Context,
    Decision,
    Evaluation,
    Issue,
    Purpose,
    Side,
    check_group,
    check_together,
    compare_conditions,
    decide,
    evaluation_of,
    measured_apart,
    one_scope_settles,
    unheld_conditions,
)
from evaluation_splits import UNNAMED_DIFFER, UNRECORDED, WHOLE_SPLIT
from evaluations import EVALUATIONS_FILE, GAP_UNITS, check_seed_sd, seed_sd_in_unit
from metric_definitions import HIGHER
from saturation import refits_beyond_range, saturation_point
from scaling_fit import ScalingAnalysis, d_star_value
from seed_noise import SeedSd, pair_seed_limit, stated_runs

ScalingReader = Callable[[Path, str, bool], ScalingAnalysis]
UNSTATED_WORDS = {"box_type": DEFAULT_BOX_TYPE, "classes": "every class", "single_cls": "classes not merged"}

PRIVATE_SATURATION = {"evaluations"}  # read by the ranking only

ENVIRONMENT_INPUTS = [
    (f"a deployment section in {EVALUATIONS_FILE} naming the device, the accuracy metric, the constraints, and the "
    "setups to compare (see references/configuration.md)"),
    ("for each setup: an evaluation record with its accuracy, and evaluation records measured on the deployment "
    "device with conditions.device set to that device"),
]


@dataclass(frozen=True)
class Deployment:
    """The deployment section with what its settings refer to: the records as written and as reported, their definitions,
    and the split hashes known to cover label files with unnamed classes."""
    declared: dict[str, Any]
    raw: dict[str, dict[str, Any]]
    out: dict[str, dict[str, Any]]
    definitions: dict[str, Any]
    left_out: frozenset[str]

    @property
    def accuracy_metric(self) -> str:
        return self.declared["accuracy_metric"]


def _fail(message: str) -> ConfigError:
    return ConfigError(f"{EVALUATIONS_FILE}: deployment/{message}")


def _validate(root: Path, deployment: dict[str, Any], definitions: dict[str, Any], records: dict[str, Any]) -> None:
    for name, metric_id in [("accuracy_metric", deployment["accuracy_metric"]),
                            *((f"constraints/{i}", c["metric_id"]) for i, c in enumerate(deployment["constraints"]))]:
        if metric_id not in definitions:
            raise _fail(f"{name} uses a metric_id with no definition")
    if definitions[deployment["accuracy_metric"]]["kind"] != "quality":
        raise _fail("accuracy_metric is not a quality metric; setups are compared by their accuracy, and speed and memory "
                    "are limits under constraints")
    for index, constraint in enumerate(deployment["constraints"]):
        if definitions[constraint["metric_id"]]["unit"] == "ratio" and not 0 <= constraint["limit"] <= 1:
            raise _fail(f"constraints/{index}/limit is not a ratio in [0, 1]; 60% is 0.6")
    seen: set[str] = set()
    for index, setting in enumerate(deployment["settings"]):
        where = f"settings/{index}"
        if setting["setting_id"] in seen:
            raise _fail(f"{where} has a duplicate setting_id")
        seen.add(setting["setting_id"])
        for evaluation_id in [setting["accuracy"], *setting["measurements"]]:
            if evaluation_id not in records:
                raise _fail(f"{where} refers to an unknown evaluation_id")
        accuracy = _metric_out(records[setting["accuracy"]], deployment["accuracy_metric"])
        if accuracy is None:
            raise _fail(f"{where}/accuracy refers to a record without the accuracy_metric")
        if "seed_sd" in setting:
            check_seed_sd(setting, accuracy.get("raw_scale"),
                          definitions[deployment["accuracy_metric"]]["unit"], f"deployment/{where}")
        path = setting.get("scaling_runs")
        if path is not None and not contained_file(root / path, root):
            raise _fail(f"{where}/scaling_runs is missing, resolves outside the project, or is a protected file")


def _metric_out(record: dict[str, Any], metric_id: str) -> dict[str, Any] | None:
    return next((m for m in record["metrics"] if m["metric_id"] == metric_id), None)


def _passes(value: float, limit: float, direction: str) -> bool:
    actual, bound = exact_decimal(value), exact_decimal(limit)
    return actual >= bound if direction == HIGHER else actual <= bound


LINK_SIDES = {Side.LEFT: "measurement", Side.RIGHT: "accuracy"}
ANOTHER_MODEL = "is for a different model or model version than the accuracy record"
ANOTHER_EVALUATOR = "does not have the same evaluator package and known exact version as the accuracy record"
ANOTHER_SPLIT = "is not known to be on the same evaluation split as the accuracy record (split and split_hash)"
LINK_REASONS = {
    "model_differs": ANOTHER_MODEL, "model_version_differs": ANOTHER_MODEL,
    "training_run_differs": "is of another training run than the accuracy record",
    "task_differs": "is of another task than the accuracy record",
    "package_differs": ANOTHER_EVALUATOR, "version_differs": ANOTHER_EVALUATOR, "version_unknown": ANOTHER_EVALUATOR,
    "split_differs": ANOTHER_SPLIT, "split_hash_differs": ANOTHER_SPLIT, "split_hash_unknown": ANOTHER_SPLIT,
}


def _link_reason(issue: Issue, measured: Evaluation, accuracy: Evaluation) -> str:
    """Why a linked record's value does not count for the setup of the accuracy record."""
    if words := LINK_REASONS.get(issue.code):
        return words
    if issue.code == "step_differs" and measured.model.step and accuracy.model.step:
        ours, expected = (" ".join(map(str, step)) for step in (measured.model.step, accuracy.model.step))
        return f"is of another point of training than the accuracy record ({ours}, not {expected})"
    if issue.field in ("dataset.subset", "dataset.unnamed_classes"):
        subsets = " vs ".join(evaluation.split.subset or WHOLE_SPLIT for evaluation in (measured, accuracy))
        images = {"subset_differs": f"subset differs ({subsets})", "unnamed_differs": UNNAMED_DIFFER}.get(
            issue.code, f"the {LINK_SIDES.get(issue.side)}'s {UNRECORDED}")
        return f"is not known to cover the same images as the accuracy record: {images}"
    name = issue.field.removeprefix("conditions.")
    if issue.code == "condition_undeclared":
        return {Side.LEFT: f"does not declare {name}, which the accuracy record requires",
                Side.RIGHT: f"declares {name}, but the accuracy record does not, so they may describe different setups",
                }.get(issue.side, f"and the accuracy record do not declare {name}")
    absent = name in UNSTATED_WORDS and any(name not in evaluation.conditions for evaluation in (measured, accuracy))
    return f"does not have the same {name} as the accuracy record" + (
        f" (a record without {name} is taken as {UNSTATED_WORDS[name]})" if absent else "")


def _measurement_issue(record: dict[str, Any], metric_id: str, accuracy: dict[str, Any], found: Deployment) -> str | None:
    """Why a linked record's value cannot be held against a constraint. Speed and memory may come from a benchmark that
    states less than the accuracy record. A quality value must come from the same evaluation of the same weights, or be the
    accuracy record's own: mAP50 on the train split or at an earlier epoch says nothing about that setup."""
    quality = found.definitions[metric_id]["kind"] == "quality" and record is not accuracy
    measured, expected = evaluation_of(record), evaluation_of(accuracy)
    decision = compare_conditions(
        measured, expected, purpose=Purpose.QUALITY_LINK if quality else Purpose.RUNTIME_LINK,
        context=Context(left_out=found.left_out, device=found.declared["device"],
                        required=tuple(found.definitions[found.accuracy_metric]["required_conditions"]),
                        measured_required=tuple(found.definitions[metric_id]["required_conditions"])))
    if decision.agrees:
        return None
    if "device_differs" in {issue.code for issue in decision.issues}:
        return f"{metric_id} was measured on another device or without conditions.device"
    first = decision.issues[0]
    if first.code == "required_undeclared":
        return f"the {metric_id} record does not declare {', '.join(decision.fields(first.code))}"
    return f"the {metric_id} record {_link_reason(first, measured, expected)}"


def _constraint(setting: dict[str, Any], constraint: dict[str, Any], deployment: Deployment) -> dict[str, Any]:
    metric_id, limit = constraint["metric_id"], constraint["limit"]
    accuracy = deployment.raw[setting["accuracy"]]
    found, issues, refused = [], [], None
    for evaluation_id in setting["measurements"]:
        measured = _metric_out(deployment.out[evaluation_id], metric_id)
        if measured is None:
            continue
        issue = _measurement_issue(deployment.raw[evaluation_id], metric_id, accuracy, deployment)
        if issue:
            issues.append(issue)
        elif measured["status"] != "MEASURED":
            refused = measured["reason"]
        else:
            found.append((evaluation_id, measured["value"]))
    result: dict[str, Any] = {"metric_id": metric_id, "limit": limit, "value": None, "evaluation_id": None,
                              "status": "unmeasured", "reason": None}
    if len(found) > 1:
        return {**result, "reason": f"{metric_id} was measured more than once on the deployment device"}
    if not found:
        if refused:
            reason = f"the measured {metric_id} was refused: {refused}"
        elif issues:
            reason = issues[0]
        else:
            reason = f"no measurement of {metric_id} on the deployment device"
        return {**result, "reason": reason}
    evaluation_id, value = found[0]
    definition = deployment.definitions[metric_id]
    status = "pass" if _passes(value, limit, definition["direction"]) else "fail"
    own = _metric_out(deployment.out[setting["accuracy"]], metric_id) if definition["kind"] == "quality" else None
    if own and own["status"] == "MEASURED" and _passes(own["value"], limit, definition["direction"]) != (status == "pass"):
        return {**result, "reason": (f"the accuracy record itself gives {metric_id} {own['value']:g} and the linked record "
                                     f"{value:g}, on the two sides of the limit")}
    return {**result, "value": value, "evaluation_id": evaluation_id, "status": status}


def _two_models(decision: Decision, first: Evaluation, second: Evaluation) -> str:
    apart = "in different training runs"
    if "training_run_differs" not in {issue.code for issue in decision.issues} and first.model.step and second.model.step:
        steps = (" ".join(map(str, step)) for step in (first.model.step, second.model.step))
        apart = f"at different points of training ({' and '.join(steps)})"
    return f"were measured {apart}, so no one model is known to meet both constraints; measure both on the deployed model"


def _two_configurations(decision: Decision, first: Evaluation, second: Evaluation) -> str:
    differing = " and ".join(f"{name} ({first.conditions[name]} vs {second.conditions[name]})"
                             for name in decision.fields("condition_differs"))
    return (f"were measured with different {differing}, so no one configuration is known to meet both constraints; list each "
            "configuration as its own setting")


def _met_together(constraints: list[dict[str, Any]], deployment: Deployment) -> list[dict[str, Any]]:
    """The constraints, where one that passed only apart from the rest is not taken as met: a quality value of other weights, or
    speed and memory of another configuration, as the batch size that is fast enough may not be the one that fits in memory."""
    reasons = {}
    for quality, purpose, words in ((True, Purpose.QUALITY_GROUP, _two_models),
                                    (False, Purpose.RUNTIME_GROUP, _two_configurations)):
        measured = [c for c in constraints if c["status"] != "unmeasured"
                    and (deployment.definitions[c["metric_id"]]["kind"] == "quality") is quality]
        evaluations = [evaluation_of(deployment.raw[c["evaluation_id"]]) for c in measured]
        for index, (other, decision) in check_together(evaluations, purpose).items():
            first, second = sorted((index, other))
            reasons[id(measured[index])] = (f"{measured[first]['metric_id']} and {measured[second]['metric_id']} "
                                            + words(decision, evaluations[first], evaluations[second]))
    return [{**c, "value": None, "evaluation_id": None, "status": "unmeasured", "reason": reasons[id(c)]}
            if c["status"] == "pass" and id(c) in reasons else c for c in constraints]


def _saturation(root: Path, path: str | None, read_scaling: ScalingReader, read_classes: bool) -> dict[str, Any] | None:
    if path is None:
        return None
    analysis = read_scaling(root, path, read_classes)
    curve = analysis.curve
    metric_id = (analysis.details or {}).get("metric_id")
    left_out = (analysis.details or {}).get("left_out_images") or []
    reason = analysis.contradiction or (analysis.details or {}).get("fit_unavailable") or analysis.metric["reason"]
    if curve is not None and analysis.contradiction is None:
        config, images = curve.config, [r.images for r in curve.runs]
        _, reason = d_star_value(curve.fit.d_star(config["epsilon"]), min(images), max(images),
                                 config["max_extrapolation"])
    if curve is None or reason is not None:
        return {"source": path, "status": "UNKNOWN", "value": None, "interval": None, "epsilon": None,
                "reason": reason, "metric_id": metric_id, "evaluations": [], "left_out_images": left_out}
    value, interval = saturation_point(curve)
    beyond = refits_beyond_range(curve)
    return {"source": path, "status": "ESTIMATED", "value": round(value, 6), "interval": interval,
            "epsilon": config["epsilon"], "reason": None, "metric_id": metric_id,
            "evaluations": [run.evaluation.with_conditions(epsilon=config["epsilon"]) for run in curve.runs],
            "left_out_images": left_out,
            **({"refits_beyond_range": beyond} if beyond else {})}


def _setting(root: Path, setting: dict[str, Any], deployment: Deployment, read_scaling: ScalingReader) -> dict[str, Any]:
    accuracy = _metric_out(deployment.out[setting["accuracy"]], deployment.accuracy_metric) or {}
    constraints = _met_together([_constraint(setting, c, deployment) for c in deployment.declared["constraints"]], deployment)
    filtered = "classes" in deployment.raw[setting["accuracy"]].get("conditions", {})
    reasons = [f"{c['metric_id']} {c['status']}" + (f" ({c['reason']})" if c["reason"] else "")
               for c in constraints if c["status"] != "pass"]
    if accuracy.get("status") != "MEASURED":
        reasons.insert(0, f"accuracy not measured: {accuracy.get('reason')}")
    return {
        "setting_id": setting["setting_id"],
        "accuracy": {"evaluation_id": setting["accuracy"], "value": accuracy.get("value"),
                     "status": accuracy.get("status", "UNKNOWN"), "reason": accuracy.get("reason")},
        "constraints": constraints,
        "eligible": not reasons,
        "reason": "; ".join(reasons) or None,
        "saturation": _saturation(root, setting.get("scaling_runs"), read_scaling, read_classes=filtered),
    }


def _seed_sds(deployment: dict[str, Any], raw: dict[str, Any], unit: str) -> dict[str, SeedSd | None]:
    """Each setting's seed_sd in the accuracy metric's unit, or None when it states none."""
    sds: dict[str, SeedSd | None] = {}
    for setting in deployment["settings"]:
        accuracy = _metric_out(raw[setting["accuracy"]], deployment["accuracy_metric"]) or {}
        sd = setting.get("seed_sd")
        sds[setting["setting_id"]] = None if sd is None else SeedSd(
            seed_sd_in_unit(sd, accuracy.get("raw_scale"), unit), stated_runs(setting))
    return sds


def _ties(setting: dict[str, Any], best: float) -> bool:
    return exact_decimal(setting["accuracy"]["value"]) == exact_decimal(best)


def _seed_spread(ordered: list[dict[str, Any]], best: float, seed_sds: dict[str, SeedSd | None],
                 scale: float) -> tuple[list[dict[str, Any]], bool | None]:
    """For each setting below the best, whether its difference could come from the seed alone, and whether the order
    is established: not when one could, unknown when a seed_sd needed to tell is missing."""
    tops = [seed_sds[s["setting_id"]] for s in ordered if _ties(s, best)]
    fields: list[dict[str, Any]] = []
    within_any, unchecked = False, False
    for setting in ordered:
        own = seed_sds[setting["setting_id"]]
        top = _ties(setting, best)
        if top or own is None or None in tops:
            unchecked = unchecked or not top
            fields.append({"within_seed_spread": None, "seed_limit": None})
            continue
        limit = max(pair_seed_limit(own, top) for top in tops if top is not None)
        close = within(setting["accuracy"]["value"], best, limit)
        within_any = within_any or close
        fields.append({"within_seed_spread": close, "seed_limit": scale * limit})
    return fields, False if within_any else (None if unchecked else True)


RANK_EVALUATORS = "the accuracy records do not share one evaluator package and exact version"
RANK_SPLITS = "the accuracy records do not share one known split_hash"
RANK_CLASSES = ("the accuracy records were not evaluated on the same classes (conditions classes and single_cls; absent means "
                "every class)")
RANK_REASONS = {
    "task_differs": "the accuracy records are of different tasks",
    "package_differs": RANK_EVALUATORS, "version_differs": RANK_EVALUATORS, "version_unknown": RANK_EVALUATORS,
    "split_hash_differs": RANK_SPLITS, "split_hash_unknown": RANK_SPLITS,
    "split_differs": "the accuracy records name different splits",
    "subset_differs": "the accuracy records do not cover the same subset of the split (absent means all of it)",
    "unnamed_differs": f"the accuracy records' {UNNAMED_DIFFER}",
    "unnamed_unrecorded": f"an accuracy {UNRECORDED}",
}


RANK_CONDITIONS = {"conditions.box_type": "the accuracy records do not share one box_type (absent means axis_aligned)",
                   "conditions.classes": RANK_CLASSES, "conditions.single_cls": RANK_CLASSES}


def _rank_reason(issue: Issue) -> str:
    name = issue.field.removeprefix("conditions.")
    if issue.code == "condition_undeclared":
        return f"an accuracy record does not declare {name}, which the accuracy metric requires"
    return RANK_REASONS.get(issue.code) or RANK_CONDITIONS.get(issue.field) or (
        f"the accuracy records differ in {name}, which the accuracy metric requires")


def _judged(settings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The settings whose limits decide whether they are ranked: an unmeasured value or accuracy keeps the others out anyway."""
    return [s for s in settings if s["accuracy"]["status"] == "MEASURED"
            and all(c["status"] != "unmeasured" for c in s["constraints"])]


def _outcomes(values: Iterable[dict[str, Any]], deployment: Deployment) -> list[tuple[Evaluation, bool]]:
    """The measurements behind the values held against one limit, each once, and whether they meet it."""
    met = {value["evaluation_id"]: value["status"] == "pass" for value in values}
    return [(evaluation_of(deployment.raw[evaluation_id]), passed) for evaluation_id, passed in met.items()]


def _settled(outcomes: list[tuple[Evaluation, bool]], definition: dict[str, Any]) -> bool:
    """Whether the values are known to meet and miss a limit as they do whatever their scope is. What the scope adds to a metric
    that the project defines is not known."""
    return definition["origin"] == "standard" and one_scope_settles(outcomes)


def _measured_alike(settings: list[dict[str, Any]], index: int, deployment: Deployment) -> Decision:
    """Whether the values held against one limit were measured in one way, or are known to meet and miss it as if they had been."""
    definition = deployment.definitions[deployment.declared["constraints"][index]["metric_id"]]
    runtime = definition["kind"] != "quality"
    held = _outcomes([s["constraints"][index] for s in settings], deployment)
    decision = check_group([evaluation for evaluation, _ in held] if len(held) > 1 else [],
                           Purpose.RUNTIME_LIMIT if runtime else Purpose.MEASURED_RANK,
                           Context(left_out=deployment.left_out, required=tuple(definition["required_conditions"])))
    if runtime and _settled(held, definition):
        return decide(issue for issue in decision.issues if issue.field != f"conditions.{SCOPE}")
    return decision


def _limits_apart(settings: list[dict[str, Any]], deployment: Deployment) -> str | None:
    """Why the limits do not judge the setups alike, or None. A setup that fails a limit measured in one way is out whatever
    its other values are, so those are not asked about."""
    judged, constraints = _judged(settings), deployment.declared["constraints"]
    while True:
        apart = {index: decision for index in range(len(constraints))
                 if not (decision := _measured_alike(judged, index, deployment)).agrees}
        left = [s for s in judged if not any(c["status"] == "fail" and index not in apart
                                             for index, c in enumerate(s["constraints"]))]
        if len(left) == len(judged):
            break
        judged = left
    found = []
    for index, decision in apart.items():
        names = dict.fromkeys(issue.field.removeprefix("conditions.").removeprefix("dataset.") for issue in decision.issues)
        found.append(f"the {constraints[index]['metric_id']} values held against one limit were not measured in one way: they "
                     f"differ in, or do not all state, {', '.join(names)}")
    return "; ".join([*dict.fromkeys(found), "measure every setup in the same way"]) if found else None


def _unheld(settings: list[dict[str, Any]], deployment: Deployment) -> list[str]:
    """The conditions that differ between the records behind the ranking and that their metrics do not require, which do not hold it
    back: between the accuracy records of the ranked setups and of those that a quality limit put out, and for each limit between
    the values of the ranked setups and of those that it put out."""
    judged = _judged(settings)
    scored = [s for s in judged if s["eligible"] or any(
        c["status"] == "fail" and deployment.definitions[c["metric_id"]]["kind"] == "quality" for c in s["constraints"])]
    behind = [(deployment.accuracy_metric, [s["accuracy"] for s in scored])]
    for index, limit in enumerate(deployment.declared["constraints"]):
        behind.append((limit["metric_id"], _behind_limit(judged, index)))
    found: set[str] = set()
    for metric_id, values in behind:
        evaluations = [evaluation_of(deployment.raw[i]) for i in dict.fromkeys(value["evaluation_id"] for value in values)]
        found.update(unheld_conditions(evaluations, deployment.definitions[metric_id]["required_conditions"]))
    return sorted(found)


def _behind_limit(judged: list[dict[str, Any]], index: int) -> list[dict[str, Any]]:
    """The values of the ranked setups under one limit, and of those that it put out."""
    return [s["constraints"][index] for s in judged if s["eligible"] or s["constraints"][index]["status"] == "fail"]


def _apart(settings: list[dict[str, Any]], deployment: Deployment) -> list[dict[str, Any]]:
    """For each limit on speed or memory, what tells the values behind the ranking apart without holding it back."""
    judged, found = _judged(settings), []
    for index, limit in enumerate(deployment.declared["constraints"]):
        definition = deployment.definitions[limit["metric_id"]]
        outcomes = _outcomes(_behind_limit(judged, index), deployment)
        differs_in = measured_apart([evaluation for evaluation, _ in outcomes]) if definition["kind"] != "quality" else []
        if differs_in:
            found.append({"metric_id": limit["metric_id"], "limit": limit["limit"], "differs_in": differs_in,
                          **({"verdicts_hold": _settled(outcomes, definition)} if SCOPE in differs_in else {})})
    return found


def _measured_ranking(eligible: list[dict[str, Any]], raw: dict[str, Any], definition: dict[str, Any],
                      seed_sds: dict[str, SeedSd | None], left_out: frozenset[str]) -> dict[str, Any]:
    if not eligible:
        return {"reason": "no setting meets every constraint with a measured accuracy"}
    records = {s["accuracy"]["evaluation_id"]: raw[s["accuracy"]["evaluation_id"]] for s in eligible}
    decision = check_group(map(evaluation_of, records.values()), Purpose.MEASURED_RANK,
                           Context(left_out=left_out, required=tuple(definition["required_conditions"])))
    if not decision.agrees:
        return {"reason": "; ".join(dict.fromkeys(map(_rank_reason, decision.issues)))}
    sign = -1 if definition["direction"] == HIGHER else 1
    ordered = sorted(eligible, key=lambda s: (sign * exact_decimal(s["accuracy"]["value"]), s["setting_id"]))
    best = ordered[0]["accuracy"]["value"]
    scale = 100 if definition["unit"] == "ratio" else 1
    spread, established = _seed_spread(ordered, best, seed_sds, scale)
    stated = [seed for s in ordered if (seed := seed_sds[s["setting_id"]]) is not None]
    return {
        "ranked": [{"setting_id": s["setting_id"], "value": s["accuracy"]["value"],
                    "difference": exact_difference(scale * s["accuracy"]["value"], scale * best),
                    "difference_unit": GAP_UNITS[definition["unit"]], **seed}
                   for s, seed in zip(ordered, spread)],
        "best": [s["setting_id"] for s in ordered if _ties(s, best)],
        "order_established": established,
        "unstated_seed_sd": len(ordered) - len(stated),
        "unstated_seed_sd_runs": sum(seed.runs is None for seed in stated),
    }


def rank_saturation(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Rank by A(D*). The order is established only if no other setting's interval reaches the interval of a best one."""
    ordered = sorted(entries, key=lambda e: (-e["value"], e["setting_id"]))
    best_value = ordered[0]["value"]
    best_lower = min(e["interval"]["lower"] for e in entries if e["value"] == best_value)
    ranked = [{"setting_id": e["setting_id"], "value": e["value"], "interval": e["interval"],
               "difference_pp": round(100 * (e["value"] - best_value), 4),
               "overlaps_best": e["value"] != best_value and e["interval"]["upper"] >= best_lower} for e in ordered]
    return {"ranked": ranked, "best": [e["setting_id"] for e in ordered if e["value"] == best_value],
            "order_established": not any(r["overlaps_best"] for r in ranked)}


LINKED_CLASSES = ("the runs behind a saturation estimate are not known to have been evaluated on the classes that the setting's "
                  "accuracy record declares (conditions classes and single_cls; absent means every class)")
LINKED_CURVE = {
    "conditions.input_size": ("the runs behind a saturation estimate were trained at another input size than the setting's "
                              "accuracy record declares (conditions.input_size), so they may be another setup's"),
    "conditions.classes": LINKED_CLASSES, "conditions.single_cls": LINKED_CLASSES,
    "conditions.box_type": ("the runs behind a saturation estimate have another or an unknown box type than the setting's "
                            "accuracy record (absent means axis_aligned)"),
}
CURVE_CLASSES = ("the saturation estimates were evaluated on different classes, or on datasets that name different numbers of "
                 "them")
CURVE_BASIS = "the saturation estimates differ in epsilon, evaluator version, or split_hash"
BETWEEN_CURVES = {
    "conditions.classes": CURVE_CLASSES, "conditions.single_cls": CURVE_CLASSES, "dataset.class_count": CURVE_CLASSES,
    "conditions.box_type": "the saturation estimates differ in box type",
    "dataset.keypoints": ("the dataset YAMLs behind the saturation estimates declare different kpt_shape, which can change the "
                          "boxes read from their label files"),
    "dataset.unnamed_classes": ("the runs behind the saturation estimates are not known to have left the same images out of their "
                                "evaluation (unnamed_classes, recorded under training_runs in inspector.yaml)"),
}


def _curve_gap(eligible: list[dict[str, Any]], raw: dict[str, Any], left_out: frozenset[str]) -> str | None:
    """Why the curves do not stand for the setups they are listed for, or are not comparable with each other; None when they
    are. The accuracy record may be of another split, so its class filter is read on the labels of the runs."""
    for setting in eligible:
        accuracy = evaluation_of(raw[setting["accuracy"]["evaluation_id"]])
        for run in setting["saturation"]["evaluations"]:
            link = compare_conditions(replace(accuracy, labels=run.labels), run, purpose=Purpose.CURVE_LINK)
            if not link.agrees:
                return LINKED_CURVE[link.issues[0].field]
    runs = [run for setting in eligible for run in setting["saturation"]["evaluations"]]
    between = check_group(runs, Purpose.SATURATION_RANK, Context(left_out=left_out))
    return None if between.agrees else BETWEEN_CURVES.get(between.issues[0].field, CURVE_BASIS)


def _saturation_ranking(eligible: list[dict[str, Any]], raw: dict[str, Any], accuracy_metric: str,
                        left_out: frozenset[str]) -> dict[str, Any]:
    if not eligible:
        return {"reason": "no setting meets every constraint with a measured accuracy"}
    missing = [s["setting_id"] for s in eligible if s["saturation"] is None]
    if missing:
        return {"reason": f"{len(missing)} eligible setting(s) have no scaling_runs"}
    unknown = [s for s in eligible if s["saturation"]["status"] != "ESTIMATED"]
    if unknown:
        return {"reason": (f"the saturation estimate is UNKNOWN for {len(unknown)} eligible setting(s); "
                           f"{unknown[0]['setting_id']}: {unknown[0]['saturation']['reason']}")}
    others = sorted({s["saturation"]["metric_id"] for s in eligible} - {accuracy_metric})
    if others:
        return {"reason": (f"the scaling runs were read on {', '.join(others)}, not on the deployment's accuracy_metric "
                           f"{accuracy_metric}")}
    if reason := _curve_gap(eligible, raw, left_out):
        return {"reason": reason}
    ranking = rank_saturation([{"setting_id": s["setting_id"], **{k: s["saturation"][k] for k in ("value", "interval")}}
                               for s in eligible])
    return {"metric_id": accuracy_metric, **ranking}


def _rankings(settings: list[dict[str, Any]], found: Deployment) -> dict[str, Any]:
    eligible = [s for s in settings if s["eligible"]]
    if eligible and (apart := _limits_apart(settings, found)):
        return {"measured_accuracy": {"reason": apart}, "saturation_point": {"reason": apart}}
    definition = found.definitions[found.accuracy_metric]
    measured = _measured_ranking(eligible, found.raw, definition, _seed_sds(found.declared, found.raw, definition["unit"]),
                                 found.left_out)
    notes = {"differing_conditions": _unheld(settings, found), "measured_apart": _apart(settings, found)} if "ranked" in measured else {}
    return {"measured_accuracy": {**measured, **{name: note for name, note in notes.items() if note}},
            "saturation_point": _saturation_ranking(eligible, found.raw, found.accuracy_metric, found.left_out)}


def analyze_environment(root: Path, loaded: tuple[dict[str, Any], dict[str, Any]] | None,
                        section: dict[str, Any], read_scaling: ScalingReader, left_out: frozenset[str]) -> dict[str, Any]:
    """The report's environment_best section, or what it needs. read_scaling is the input adapter's reader for a
    setup's scaling_runs file. left_out holds the split hashes known to cover label files with unnamed classes."""
    deployment = loaded[0].get("deployment") if loaded else None
    if loaded is None or deployment is None:
        return {"reason": f"no deployment section in {EVALUATIONS_FILE}", "required_inputs": list(ENVIRONMENT_INPUTS)}
    root = Path(root).resolve()
    content, definitions = loaded
    raw = {r["evaluation_id"]: r for r in content["evaluations"]}
    out = {r["evaluation_id"]: r for r in section["records"]}
    _validate(root, deployment, definitions, raw)
    found = Deployment(deployment, raw, out, definitions, left_out)
    settings = [_setting(root, s, found, read_scaling) for s in deployment["settings"]]
    public = [{**s, "saturation": s["saturation"] and {k: v for k, v in s["saturation"].items()
                                                       if k not in PRIVATE_SATURATION}} for s in settings]
    return {
        "device": deployment["device"],
        "accuracy_metric": deployment["accuracy_metric"],
        "accuracy_unit": definitions[deployment["accuracy_metric"]]["unit"],
        "constraints": [{**c, "direction": definitions[c["metric_id"]]["direction"],
                         "unit": definitions[c["metric_id"]]["unit"]} for c in deployment["constraints"]],
        "settings": public,
        "rankings": _rankings(settings, found),
    }
