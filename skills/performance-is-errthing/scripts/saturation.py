"""Saturation bar and the effect of adding data (PRD §9.3, §9.4), derived from the fitted scaling curve."""

from __future__ import annotations

import math
from typing import Any

from analyze_scaling import (
    SAFE_FIELD_NAME,
    SCALING_FILE,
    ScalingAnalysis,
    ScalingFit,
    ScalingRun,
    ScalingUnavailable,
    canonical,
    percentile_interval,
    read_scaling_run,
    rounded,
)
from analyze_training import recorded_split_hash
from common import relpath
from scan_project import ProjectScan

SATURATION_INPUTS = [
    f"a {SCALING_FILE} listing training runs at 4 or more distinct data scales (one more for holdout validation)",
    "two or more repeats per scale with a different seed or data subset (recommended)",
    ("for every run: its results.csv and args.yaml, the validation split hash recorded right after training, "
    "and the exact evaluator version"),
]
EXTRAPOLATION_CLIP = 10.0


def _unavailable(reason: str) -> dict[str, Any]:
    return {"reason": reason, "required_inputs": list(SATURATION_INPUTS)}


def _power(base: float, exponent: float) -> float:
    try:
        return base ** exponent
    except OverflowError:
        return math.inf


def _images(value: float, cap: float) -> Any:
    """An image count, or a lower bound when it lies beyond the supported extrapolation range."""
    if not math.isfinite(value) or value > cap:
        return {"greater_than": round(cap)}
    return round(value)


def _differing_fields(conditions: dict[str, Any], reference: dict[str, Any]) -> str | None:
    differing = {k for k in set(conditions) | set(reference)
                 if canonical(conditions.get(k)) != canonical(reference.get(k))}
    if not differing:
        return None
    named = sorted(k for k in differing if isinstance(k, str) and SAFE_FIELD_NAME.match(k))
    unnamed = len(differing) - len(named)
    return ", ".join(named + ([f"{unnamed} field(s) with unusual names"] if unnamed else []))


def _evaluation_issues(scan: ProjectScan, reference: ScalingRun) -> list[str]:
    issues = []
    split_hash = recorded_split_hash(scan)
    if split_hash is None:
        issues.append("no split hash is recorded for the analyzed run under training_runs in inspector.yaml")
    elif split_hash != reference.split_hash:
        issues.append("the analyzed run's recorded split hash differs from the scaling runs'")
    evaluator = scan.evaluator
    if evaluator["version"] is None:
        issues.append("the analyzed run's evaluator version is unknown")
    elif (evaluator["package"], evaluator["version"]) != reference.evaluator:
        package, version = reference.evaluator or ("", "")
        issues.append(f"the evaluator differs ({evaluator['package']} {evaluator['version']} vs {package} {version})")
    return issues


def _observed(scan: ProjectScan, curve: ScalingFit) -> tuple[dict[str, Any] | None, str | None]:
    """The analyzed run's training-set size and best value, only when it matches the scaling runs. The run is read
    the same way as a scaling run, so its size and training conditions are directly comparable."""
    if scan.run is None:
        return None, "no training run was analyzed"
    reference = curve.runs[0]
    source = relpath(scan.run.results_csv, scan.root)
    issues = _evaluation_issues(scan, reference)
    try:
        package, version = reference.evaluator or ("", "")
        entry = {"results": source, "split_hash": reference.split_hash,
                 "evaluator": {"package": package, "version": version}}
        run = read_scaling_run(scan.root, entry, curve.config["metric_id"])
    except ScalingUnavailable as unavailable:
        return None, "; ".join([*issues, str(unavailable)])
    differing = _differing_fields(run.conditions, reference.conditions)
    if differing:
        issues.append(f"training conditions differ from the scaling runs: {differing}")
    if issues:
        return None, "; ".join(issues)
    return {"source": source, "images": run.images, "value": run.value}, None


def _data_status(images: int, d_star: Any, interval: dict[str, Any] | None) -> str:
    if isinstance(d_star, dict):
        return "below_saturation" if "greater_than" in d_star else "at_or_above_saturation"
    if interval is not None:
        if images < interval["lower"]:
            return "below_saturation"
        return "at_or_above_saturation" if images > interval["upper"] else "within_interval"
    return "below_saturation" if images < d_star else "at_or_above_saturation"


def _additional(images: int, d_star: Any, interval: dict[str, Any] | None) -> dict[str, Any]:
    if isinstance(d_star, dict):
        value = {"greater_than": d_star["greater_than"] - images} if "greater_than" in d_star else 0
        return {"value": value, "interval": None}
    bounds = None if interval is None else {
        "level": interval["level"], "lower": max(0, interval["lower"] - images),
        "upper": max(0, interval["upper"] - images),
    }
    return {"value": max(0, d_star - images), "interval": bounds}


def _observed_effects(curve: ScalingFit, observed: dict[str, Any], scaling: ScalingAnalysis,
                      saturation_value: float) -> dict[str, Any]:
    fit, fits, noise = curve.fit, curve.fits, curve.noise
    images, value = observed["images"], observed["value"]
    prediction = rounded(percentile_interval([f.predict(images) + e for f, e in zip(fits, noise)]))
    d_star, d_interval = scaling.metric["value"], scaling.metric["uncertainty"]
    return {
        "curve_at_observed": {"value": round(fit.predict(images), 6), "interval": prediction},
        "accuracy_gap_pp": round(100 * (saturation_value - value), 4),
        "data_status": _data_status(images, d_star, d_interval),
        "doubling_gain_pp": {
            "value": round(100 * (fit.predict(2 * images) - fit.predict(images)), 4),
            "interval": rounded(percentile_interval(
                [100 * (f.predict(2 * images) - f.predict(images)) for f in fits]), 4),
        },
        "additional_images": _additional(images, d_star, d_interval),
        "below_scaling_curve": round(value, 6) < prediction["lower"],
    }


def _images_for(target: float, a_inf: float, a: float, b: float) -> float:
    return _power(a / (a_inf - target), 1 / b) if a_inf > target else math.inf


def _target(curve: ScalingFit, cap: float, asymptote: dict[str, Any]) -> dict[str, Any] | None:
    target = curve.config.get("target_value")
    if target is None:
        return None
    fit, bounds = curve.fit, asymptote["interval"]
    point = _images_for(target, fit.a_inf, fit.a, fit.b)
    needed: dict[str, Any] | None
    if target < bounds["lower"]:
        samples = [min(_images_for(target, f.a_inf, f.a, f.b), EXTRAPOLATION_CLIP * cap) for f in curve.fits]
        spread = percentile_interval(samples)
        relation, needed = "below_asymptote_interval", {
            "value": _images(point, cap),
            "interval": {"level": spread["level"], "lower": _images(spread["lower"], cap),
                         "upper": _images(spread["upper"], cap)},
        }
    elif target <= bounds["upper"]:
        relation = "within_asymptote_interval"
        above = asymptote["value"] > target
        needed = {"value": _images(point, cap), "interval": None} if above and math.isfinite(point) else None
    else:
        relation, needed = "above_asymptote_interval", None
    return {"value": target, "relation": relation, "asymptote_interval": bounds, "images_needed": needed}


def saturation_point(curve: ScalingFit) -> tuple[float, dict[str, float]]:
    """A(D*) on the fitted curve and its bootstrap interval."""
    epsilon = curve.config["epsilon"]
    value = curve.fit.predict(curve.fit.d_star(epsilon))
    return value, rounded(percentile_interval([f.predict(f.d_star(epsilon)) for f in curve.fits]))


def saturation_progress(scan: ProjectScan, scaling: ScalingAnalysis) -> dict[str, Any]:
    """The report's progress.saturation section: the saturation bar's values, or the experiments it needs."""
    curve = scaling.curve
    if curve is None:
        return _unavailable(scaling.metric["reason"])
    fit, fits, config = curve.fit, curve.fits, curve.config
    epsilon = config["epsilon"]
    cap = config["max_extrapolation"] * max(r.images for r in curve.runs)
    saturation_value, saturation_interval = saturation_point(curve)
    asymptote = {"value": round(fit.a_inf, 6), "interval": rounded(percentile_interval([f.a_inf for f in fits]))}
    reference = curve.runs[0].conditions
    imgsz = reference.get("imgsz")
    observed, reason = _observed(scan, curve)
    empty: dict[str, Any] = {"curve_at_observed": None, "accuracy_gap_pp": None, "data_status": None,
                             "doubling_gain_pp": None, "additional_images": None, "below_scaling_curve": False}
    return {
        "metric_id": config["metric_id"],
        "epsilon": epsilon,
        "model": str(reference["model"]) if reference.get("model") is not None else None,
        "imgsz": imgsz if isinstance(imgsz, int) and not isinstance(imgsz, bool) else None,
        "observed": observed,
        "observed_unavailable": reason,
        "saturation": {
            "images": scaling.metric["value"],
            "images_interval": None if isinstance(scaling.metric["value"], dict) or not scaling.metric["uncertainty"]
            else {k: scaling.metric["uncertainty"][k] for k in ("level", "lower", "upper")},
            "value": round(saturation_value, 6),
            "interval": saturation_interval,
        },
        "asymptote": asymptote,
        **(empty if observed is None else _observed_effects(curve, observed, scaling, saturation_value)),
        "target": _target(curve, cap, asymptote),
    }
