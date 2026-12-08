"""Saturation bar and the effect of adding data (PRD §9.3, §9.4), derived from the fitted scaling curve."""

from __future__ import annotations

import math
from typing import Any

from scaling_fit import PowerLaw, ScalingAnalysis, ScalingFit, percentile_interval, rounded

EXTRAPOLATION_CLIP = 10.0
FINITE_CEILING = 1e300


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


def _bounded(images: float, smallest: int, cap: float) -> Any:
    """An image count inside the supported range, or the bound it lies beyond (PRD §8.5)."""
    if images > cap:
        return {"greater_than": round(cap)}
    if images < smallest:
        return {"less_than": smallest}
    return round(images)


def _images_interval(curve: ScalingFit, smallest: int, cap: float) -> dict[str, Any]:
    """The bootstrap interval of D*. A bound outside the supported range stays a bound, never a count."""
    epsilon = curve.config["epsilon"]
    spread = percentile_interval([min(f.d_star(epsilon), FINITE_CEILING) for f in curve.fits])
    return {"level": spread["level"], "lower": _bounded(spread["lower"], smallest, cap),
            "upper": _bounded(spread["upper"], smallest, cap)}


def _certainly_below(images: int, bound: Any) -> bool:
    if isinstance(bound, dict):
        return "greater_than" in bound and images <= bound["greater_than"]
    return bool(images < bound)


def _certainly_above(images: int, bound: Any) -> bool:
    if isinstance(bound, dict):
        return "less_than" in bound and images >= bound["less_than"]
    return bool(images > bound)


def _certainly_at_least(images: int, bound: Any) -> bool:
    if isinstance(bound, dict):
        return "less_than" in bound and images >= bound["less_than"]
    return bool(images >= bound)


def _certainly_at_most(images: int, bound: Any) -> bool:
    if isinstance(bound, dict):
        return "greater_than" in bound and images <= bound["greater_than"]
    return bool(images <= bound)


def _data_status(images: int, interval: dict[str, Any]) -> str:
    """Where the data size lies against the D* interval; unknown when a bound outside the supported range could
    lie on either side of it."""
    lower, upper = interval["lower"], interval["upper"]
    if _certainly_below(images, lower):
        return "below_saturation"
    if _certainly_above(images, upper):
        return "at_or_above_saturation"
    return "within_interval" if _certainly_at_least(images, lower) and _certainly_at_most(images, upper) else "unknown"


def _remaining(bound: Any, images: int) -> Any:
    if not isinstance(bound, dict):
        return max(0, bound - images)
    if "greater_than" in bound:
        return {"greater_than": bound["greater_than"] - images} if images <= bound["greater_than"] else {"at_least": 0}
    return 0 if images >= bound["less_than"] else {"less_than": bound["less_than"] - images}


def _additional(images: int, d_star: Any, interval: dict[str, Any]) -> dict[str, Any]:
    return {"value": _remaining(d_star, images),
            "interval": {"level": interval["level"], "lower": _remaining(interval["lower"], images),
                         "upper": _remaining(interval["upper"], images)}}


def _curve_at(curve: ScalingFit, images: int) -> dict[str, Any]:
    prediction = rounded(percentile_interval([f.predict(images) + e for f, e in zip(curve.fits, curve.noise)]))
    return {"value": round(curve.fit.predict(images), 6), "interval": prediction}


def _doubling_gain(curve: ScalingFit, images: int) -> dict[str, Any]:
    return {
        "value": round(100 * (curve.fit.predict(2 * images) - curve.fit.predict(images)), 4),
        "interval": rounded(percentile_interval(
            [100 * (f.predict(2 * images) - f.predict(images)) for f in curve.fits]), 4),
    }


def _observed_effects(curve: ScalingFit, observed: dict[str, Any], scaling: ScalingAnalysis,
                      saturation_value: float, d_interval: dict[str, Any], smallest: int,
                      cap: float) -> dict[str, Any]:
    """Values read from the curve at the observed size exist only inside the supported range [smallest, cap]."""
    images, value = observed["images"], observed["value"]
    readable = smallest <= images <= cap
    curve_value = _curve_at(curve, images) if readable else None
    return {
        "curve_at_observed": curve_value,
        "accuracy_gap_pp": round(100 * (saturation_value - value), 4),
        "data_status": _data_status(images, d_interval),
        "doubling_gain_pp": _doubling_gain(curve, images) if readable and 2 * images <= cap else None,
        "additional_images": _additional(images, scaling.metric["value"], d_interval),
        "below_scaling_curve": curve_value is not None and round(value, 6) < curve_value["interval"]["lower"],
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
    """A(D*) on the fitted curve and its bootstrap interval. The curve is never read below the smallest observed
    scale: a D* below it is read at that scale, where the fit is still supported by data."""
    epsilon = curve.config["epsilon"]
    smallest = min(r.images for r in curve.runs)

    def at_saturation(fit: PowerLaw) -> float:
        return fit.predict(max(fit.d_star(epsilon), smallest))

    return at_saturation(curve.fit), rounded(percentile_interval([at_saturation(f) for f in curve.fits]))


def saturation_progress(scaling: ScalingAnalysis, observed: dict[str, Any] | None, observed_reason: str | None,
                        required_inputs: list[str]) -> dict[str, Any]:
    """The report's progress.saturation section: the saturation bar's values, or the experiments it needs.
    observed is the analyzed run's {source, images, value}, given only when an adapter found it comparable."""
    curve = scaling.curve
    if curve is None:
        return {"reason": scaling.metric["reason"], "required_inputs": list(required_inputs)}
    fit, fits, config = curve.fit, curve.fits, curve.config
    epsilon = config["epsilon"]
    cap = config["max_extrapolation"] * max(r.images for r in curve.runs)
    smallest = min(r.images for r in curve.runs)
    images_interval = _images_interval(curve, smallest, cap)
    saturation_value, saturation_interval = saturation_point(curve)
    asymptote = {"value": round(fit.a_inf, 6), "interval": rounded(percentile_interval([f.a_inf for f in fits]))}
    reference = curve.runs[0].conditions
    imgsz = reference.get("imgsz")
    empty: dict[str, Any] = {"curve_at_observed": None, "accuracy_gap_pp": None, "data_status": None,
                             "doubling_gain_pp": None, "additional_images": None, "below_scaling_curve": False}
    return {
        "metric_id": config["metric_id"],
        "epsilon": epsilon,
        "model": str(reference["model"]) if reference.get("model") is not None else None,
        "imgsz": imgsz if isinstance(imgsz, int) and not isinstance(imgsz, bool) else None,
        "observed": observed,
        "observed_unavailable": None if observed else observed_reason,
        "saturation": {
            "images": scaling.metric["value"],
            "images_interval": images_interval,
            "value": round(saturation_value, 6),
            "interval": saturation_interval,
        },
        "asymptote": asymptote,
        **(empty if observed is None else _observed_effects(curve, observed, scaling, saturation_value, images_interval, smallest, cap)),
        "target": _target(curve, cap, asymptote),
    }
