"""The best among measured setups under the deployment device's constraints (PRD §9.9)."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from common import ConfigError, contained_file, evaluator_key, exact_decimal, exact_difference, within
from evaluation_conditions import comparable, read_condition
from evaluation_splits import UNNAMED_DIFFER, UNRECORDED, EvaluationSplit, leaves_open, unnamed_differ
from evaluations import EVALUATIONS_FILE, GAP_UNITS, check_seed_sd, seed_sd_in_unit, split_of
from metric_definitions import HIGHER
from saturation import saturation_point
from scaling_fit import ScalingAnalysis, d_star_value
from seed_noise import SeedSd, pair_seed_limit, stated_runs

ScalingReader = Callable[[Path, str], ScalingAnalysis]
SETUP_INDEPENDENT = {"device", "batch_size", "includes_pre_post"}
DEFAULT_BOX_TYPE = "axis_aligned"  # as for an inspector.yaml baseline without box_type
LABEL_CONDITIONS = ("classes", "single_cls")
# What a record without one of these conditions says: axis-aligned boxes, and every class as it is.
UNSTATED = {"box_type": DEFAULT_BOX_TYPE, "classes": None, "single_cls": False}
UNSTATED_WORDS = {"box_type": DEFAULT_BOX_TYPE, "classes": "every class", "single_cls": "classes not merged"}

PRIVATE_SATURATION = {"key", "box_type", "input_sizes", "labels", "class_count",
                      "scored_classes"}  # read by the ranking only

ENVIRONMENT_INPUTS = [
    (f"a deployment section in {EVALUATIONS_FILE} naming the device, the accuracy metric, the constraints, and the "
    "setups to compare (see references/configuration.md)"),
    ("for each setup: an evaluation record with its accuracy, and evaluation records measured on the deployment "
    "device with conditions.device set to that device"),
]


def _fail(message: str) -> ConfigError:
    return ConfigError(f"{EVALUATIONS_FILE}: deployment/{message}")


def _validate(root: Path, deployment: dict[str, Any], definitions: dict[str, Any], records: dict[str, Any]) -> None:
    for name, metric_id in [("accuracy_metric", deployment["accuracy_metric"]),
                            *((f"constraints/{i}", c["metric_id"]) for i, c in enumerate(deployment["constraints"]))]:
        if metric_id not in definitions:
            raise _fail(f"{name} uses a metric_id with no definition")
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


def _stated(record: dict[str, Any]) -> dict[str, Any]:
    """The conditions a record states, by declaring them or by leaving out one whose absence says something."""
    return UNSTATED | {name: read_condition(name, value) for name, value in record.get("conditions", {}).items()}


def _setup_difference(record: dict[str, Any], accuracy: dict[str, Any], names: set[str]) -> str | None:
    """Why a linked record may describe a different setup than the accuracy record, or None. Each named condition must
    be stated by both with the same value, so an INT8 measurement is never paired with an accuracy of unknown
    precision."""
    if (record["model"]["id"], record["model"].get("version")) != (accuracy["model"]["id"],
                                                                   accuracy["model"].get("version")):
        return "is for a different model or model version than the accuracy record"
    mine, theirs = _stated(record), _stated(accuracy)
    for name in sorted(names):
        if name not in theirs:
            return f"declares {name}, but the accuracy record does not, so they may describe different setups"
        if name not in mine:
            return f"does not declare {name}, which the accuracy record requires"
        if mine[name] != theirs[name]:
            absent = any(name not in r.get("conditions", {}) for r in (record, accuracy))
            return f"does not have the same {name} as the accuracy record" + (
                f" (a record without {name} is taken as {UNSTATED_WORDS[name]})" if absent else "")
    return None


def _evaluators(records: Iterable[dict[str, Any]]) -> set[tuple[str, tuple[Any, ...] | None]]:
    return {evaluator_key(r["evaluator"]["package"], r["evaluator"]["version"]) for r in records}


def _evaluation_difference(record: dict[str, Any], accuracy: dict[str, Any]) -> str | None:
    """Why a quality value was not computed on what the accuracy record was, or None: mAP50 on the train split says
    nothing about the setup the accuracy record describes, however good it is."""
    evaluators = _evaluators((record, accuracy))
    if len(evaluators) > 1 or any(version is None for _, version in evaluators):
        return "does not have the same evaluator package and known exact version as the accuracy record"
    hashes = {record["dataset"]["split_hash"], accuracy["dataset"]["split_hash"]}
    if record["split"] != accuracy["split"] or len(hashes) > 1 or None in hashes:
        return "is not known to be on the same evaluation split as the accuracy record (split and split_hash)"
    if record["dataset"].get("subset") != accuracy["dataset"].get("subset"):
        return "is for another subset of the evaluation split than the accuracy record"
    return None


def _measurement_issue(record: dict[str, Any], metric_id: str, device: str, accuracy: dict[str, Any],
                       definitions: dict[str, Any], accuracy_metric: str) -> str | None:
    """Why a linked record's value cannot be held against a constraint. The device, batch size, and timing scope need not
    match the accuracy record: they do not change accuracy, which may be measured on another machine. Speed and memory may
    come from a benchmark that states less than the accuracy record; a quality value must come from the same evaluation."""
    conditions = record.get("conditions", {})
    if conditions.get("device") != device:
        return f"{metric_id} was measured on another device or without conditions.device"
    quality = definitions[metric_id]["kind"] == "quality" and record is not accuracy
    names = set(definitions[accuracy_metric]["required_conditions"]) | (set(conditions) - SETUP_INDEPENDENT)
    if quality:
        names |= set(accuracy.get("conditions", {})) - SETUP_INDEPENDENT
    difference = _setup_difference(record, accuracy, names) or (_evaluation_difference(record, accuracy) if quality else None)
    if difference:
        return f"the {metric_id} record {difference}"
    missing = [name for name in definitions[metric_id]["required_conditions"] if name not in conditions]
    if missing:
        return f"the {metric_id} record does not declare {', '.join(missing)}"
    return None


def _constraint(setting: dict[str, Any], constraint: dict[str, Any], deployment: dict[str, Any],
                raw: dict[str, Any], out: dict[str, Any], definitions: dict[str, Any]) -> dict[str, Any]:
    metric_id, limit = constraint["metric_id"], constraint["limit"]
    accuracy = raw[setting["accuracy"]]
    found, issues, refused = [], [], None
    for evaluation_id in setting["measurements"]:
        measured = _metric_out(out[evaluation_id], metric_id)
        if measured is None:
            continue
        issue = _measurement_issue(raw[evaluation_id], metric_id, deployment["device"], accuracy, definitions,
                                   deployment["accuracy_metric"])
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
    status = "pass" if _passes(value, limit, definitions[metric_id]["direction"]) else "fail"
    return {**result, "value": value, "evaluation_id": evaluation_id, "status": status}


def _saturation(root: Path, path: str | None, read_scaling: ScalingReader) -> dict[str, Any] | None:
    if path is None:
        return None
    analysis = read_scaling(root, path)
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
                "reason": reason, "metric_id": metric_id, "key": None, "box_type": None, "input_sizes": frozenset(),
                "labels": {}, "class_count": None, "scored_classes": None, "left_out_images": left_out}
    value, interval = saturation_point(curve)
    run = curve.runs[0]
    box_types = {r.box_type for r in curve.runs}
    return {"source": path, "status": "ESTIMATED", "value": round(value, 6), "interval": interval,
            "epsilon": config["epsilon"], "reason": None, "metric_id": metric_id,
            "key": (config["epsilon"], run.evaluator and evaluator_key(*run.evaluator), run.split_hash),
            "box_type": box_types.pop() if len(box_types) == 1 else None, "input_sizes": run.input_sizes,
            "labels": _label_conditions(run.evaluated_labels), "class_count": run.class_count,
            "scored_classes": run.scored_classes, "left_out_images": left_out}


def _setting(root: Path, setting: dict[str, Any], deployment: dict[str, Any], raw: dict[str, Any],
             out: dict[str, Any], definitions: dict[str, Any], read_scaling: ScalingReader) -> dict[str, Any]:
    accuracy = _metric_out(out[setting["accuracy"]], deployment["accuracy_metric"]) or {}
    constraints = [_constraint(setting, c, deployment, raw, out, definitions)
                   for c in deployment["constraints"]]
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
        "saturation": _saturation(root, setting.get("scaling_runs"), read_scaling),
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


def _measured_ranking(eligible: list[dict[str, Any]], raw: dict[str, Any], definition: dict[str, Any],
                      seed_sds: dict[str, SeedSd | None], val_split: EvaluationSplit | None) -> dict[str, Any]:
    if not eligible:
        return {"reason": "no setting meets every constraint with a measured accuracy"}
    keys = {s["setting_id"]: raw[s["accuracy"]["evaluation_id"]] for s in eligible}
    evaluators = _evaluators(keys.values())
    splits = {split_of(r) for r in keys.values()}
    box_types = {_box_type(r) for r in keys.values()}
    issues = []
    if len(evaluators) > 1 or any(version is None for _, version in evaluators):
        issues.append("the accuracy records do not share one evaluator package and exact version")
    hashes = {split.split_hash for split in splits}
    if len(hashes) > 1 or None in hashes:
        issues.append("the accuracy records do not share one known split_hash")
    if any(unnamed_differ(first, second) for first, second in itertools.combinations(splits, 2)):
        issues.append(f"the accuracy records' {UNNAMED_DIFFER}")
    if len(keys) > 1 and any(leaves_open(split, other) for split in splits for other in (*splits, val_split)):
        issues.append(f"an accuracy {UNRECORDED}")
    if len(box_types) > 1:
        issues.append("the accuracy records do not share one box_type (absent means axis_aligned)")
    if len({tuple(_label_conditions(r.get("conditions", {})).items()) for r in keys.values()}) > 1:
        issues.append("the accuracy records were not evaluated on the same classes (conditions classes and single_cls; "
                      "absent means every class)")
    if issues:
        return {"reason": "; ".join(issues)}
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


def _box_type(record: dict[str, Any]) -> str:
    return record.get("conditions", {}).get("box_type", DEFAULT_BOX_TYPE)


def _label_conditions(conditions: dict[str, Any], class_count: int | None = None) -> dict[str, Any]:
    """The class filter or merged classes among a record's conditions or a run's evaluated_labels, on a dataset with this
    many classes if known."""
    return comparable({name: conditions[name] for name in LABEL_CONDITIONS if name in conditions}, class_count)


def _saturation_ranking(eligible: list[dict[str, Any]], raw: dict[str, Any], accuracy_metric: str) -> dict[str, Any]:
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
    if len({s["saturation"]["key"] for s in eligible}) > 1:
        return {"reason": "the saturation estimates differ in epsilon, evaluator version, or split_hash"}
    if any(raw[s["accuracy"]["evaluation_id"]].get("conditions", {}).get("input_size")
           not in s["saturation"]["input_sizes"] for s in eligible):
        return {"reason": ("the runs behind a saturation estimate were trained at another input size than the setting's "
                           "accuracy record declares (conditions.input_size), so they may be another setup's")}
    if any(s["saturation"]["labels"] != _label_conditions(raw[s["accuracy"]["evaluation_id"]].get("conditions", {}),
                                                          s["saturation"]["class_count"]) for s in eligible):
        return {"reason": ("the runs behind a saturation estimate were evaluated on other classes than the setting's "
                           "accuracy record declares (conditions classes and single_cls; absent means every class)")}
    if len({(tuple(sorted(s["saturation"]["labels"].items())), s["saturation"]["scored_classes"]) for s in eligible}) > 1:
        return {"reason": "the saturation estimates were evaluated on different classes, or on datasets that name different "
                          "numbers of them"}
    if any(s["saturation"]["box_type"] is None for s in eligible):
        return {"reason": "the box type of the runs behind a saturation estimate is unknown or differs between them"}
    if any(s["saturation"]["box_type"] != _box_type(raw[s["accuracy"]["evaluation_id"]]) for s in eligible):
        return {"reason": ("the runs behind a saturation estimate have another box type than the setting's accuracy "
                           "record (absent means axis_aligned)")}
    if len({s["saturation"]["box_type"] for s in eligible}) > 1:
        return {"reason": "the saturation estimates differ in box type"}
    ranking = rank_saturation([{"setting_id": s["setting_id"], **{k: s["saturation"][k] for k in ("value", "interval")}}
                               for s in eligible])
    return {"metric_id": accuracy_metric, **ranking}


def analyze_environment(root: Path, loaded: tuple[dict[str, Any], dict[str, Any]] | None,
                        section: dict[str, Any], read_scaling: ScalingReader,
                        val_split: EvaluationSplit | None = None) -> dict[str, Any]:
    """The report's environment_best section, or what it needs. read_scaling is the input adapter's reader for a
    setup's scaling_runs file. val_split is the current val split of the project's dataset, if it has one."""
    deployment = loaded[0].get("deployment") if loaded else None
    if loaded is None or deployment is None:
        return {"reason": f"no deployment section in {EVALUATIONS_FILE}", "required_inputs": list(ENVIRONMENT_INPUTS)}
    root = Path(root).resolve()
    content, definitions = loaded
    raw = {r["evaluation_id"]: r for r in content["evaluations"]}
    out = {r["evaluation_id"]: r for r in section["records"]}
    _validate(root, deployment, definitions, raw)
    settings = [_setting(root, s, deployment, raw, out, definitions, read_scaling) for s in deployment["settings"]]
    eligible = [s for s in settings if s["eligible"]]
    accuracy_unit = definitions[deployment["accuracy_metric"]]["unit"]
    rankings = {
        "measured_accuracy": _measured_ranking(eligible, raw, definitions[deployment["accuracy_metric"]],
                                               _seed_sds(deployment, raw, accuracy_unit), val_split),
        "saturation_point": _saturation_ranking(eligible, raw, deployment["accuracy_metric"]),
    }
    public = [{**s, "saturation": s["saturation"] and {k: v for k, v in s["saturation"].items()
                                                       if k not in PRIVATE_SATURATION}} for s in settings]
    return {
        "device": deployment["device"],
        "accuracy_metric": deployment["accuracy_metric"],
        "accuracy_unit": definitions[deployment["accuracy_metric"]]["unit"],
        "constraints": [{**c, "direction": definitions[c["metric_id"]]["direction"],
                         "unit": definitions[c["metric_id"]]["unit"]} for c in deployment["constraints"]],
        "settings": public,
        "rankings": rankings,
    }
