"""Saturation bar and where a target lies against the asymptote (PRD §9.3, §9.4), derived from the fitted scaling curve."""

from __future__ import annotations

from typing import Any

from scaling_fit import (
    EARLY_PEAKS,
    PowerLaw,
    ScalingAnalysis,
    ScalingFit,
    ScalingRun,
    d_star_value,
    percentile_interval,
    rounded,
)


def _data_status(images: int, d_star: Any) -> str:
    """Where the data size lies against the D* the runs measured; unknown when the statement does not reach it."""
    if isinstance(d_star, dict) and "greater_than" in d_star and images <= d_star["greater_than"]:
        return "below_saturation"
    if isinstance(d_star, dict) and "less_than" in d_star and images >= d_star["less_than"]:
        return "at_or_above_saturation"
    return "unknown"


def _curve_at(curve: ScalingFit, images: int) -> dict[str, Any]:
    prediction = rounded(percentile_interval([f.predict(images) + e for f, e in zip(curve.fits, curve.noise)]))
    return {"value": round(curve.fit.predict(images), 6), "interval": prediction}


def _observed_effects(curve: ScalingFit, observed: dict[str, Any], scaling: ScalingAnalysis,
                      saturation_value: float | None, smallest: int, cap: float) -> dict[str, Any]:
    """Values read from the curve at the observed size exist only inside the supported range [smallest, cap]."""
    images, value = observed["images"], observed["value"]
    curve_value = _curve_at(curve, images) if smallest <= images <= cap else None
    return {
        "curve_at_observed": curve_value,
        "accuracy_gap_pp": None if saturation_value is None else round(100 * (saturation_value - value), 4),
        "data_status": _data_status(images, scaling.metric["value"]),
        "below_scaling_curve": curve_value is not None and round(value, 6) < curve_value["interval"]["lower"],
    }


def _reached(target: float, runs: list[ScalingRun], observed: dict[str, Any] | None) -> dict[str, Any] | None:
    """The best scaling run if it scored the target, else the analyzed run if that did."""
    best = max(runs, key=lambda run: (run.value, -run.images, run.results))
    scored = [{"source": best.results, "images": best.images, "value": best.value}, *([observed] if observed else [])]
    return next((run for run in scored if run["value"] >= target), None)


def _target(target: float | None, asymptote: dict[str, Any], runs: list[ScalingRun],
            observed: dict[str, Any] | None) -> dict[str, Any] | None:
    if target is None:
        return None
    bounds = asymptote["interval"]
    relation = ("below_asymptote_interval" if target < bounds["lower"]
                else "within_asymptote_interval" if target <= bounds["upper"] else "above_asymptote_interval")
    return {"value": target, "relation": relation, "asymptote_interval": bounds,
            "reached": _reached(target, runs, observed)}


def saturation_point(curve: ScalingFit) -> tuple[float, dict[str, float]]:
    """A(D*) on the fitted curve and its bootstrap interval. The curve is never read below the smallest observed
    scale: a D* below it is read at that scale, where the fit is still supported by data."""
    epsilon = curve.config["epsilon"]
    smallest = min(r.images for r in curve.runs)

    def at_saturation(fit: PowerLaw) -> float:
        return fit.predict(max(fit.d_star(epsilon), smallest))

    return at_saturation(curve.fit), rounded(percentile_interval([at_saturation(f) for f in curve.fits]))


def beyond_range(curve: ScalingFit) -> str | None:
    """Why A(D*) is not read from the curve, or None: its D* is more than max_extrapolation times the largest scale."""
    images, config = [r.images for r in curve.runs], curve.config
    d_star = curve.fit.d_star(config["epsilon"])
    return d_star_value(d_star, min(images), max(images), config["max_extrapolation"])[1] if d_star > min(images) else None


def refits_beyond_range(curve: ScalingFit) -> dict[str, int] | None:
    """How many bootstrap refits put D* beyond the range the curve is read in, if any. They stay in the interval of A(D*):
    without them it would be narrower, not more certain (real-cases.md, section 35)."""
    limit = curve.config["max_extrapolation"] * max(r.images for r in curve.runs)
    count = sum(fit.d_star(curve.config["epsilon"]) > limit for fit in curve.fits)
    return {"count": count, "refits": len(curve.fits)} if count else None


def _saturation_out(curve: ScalingFit, images: Any) -> dict[str, Any]:
    """The bar's saturation entry: D* as the runs give it, and the curve's accuracy there when it can be read."""
    if reason := beyond_range(curve):
        return {"images": images, "value": None, "interval": None, "unavailable": reason}
    value, interval = saturation_point(curve)
    beyond = refits_beyond_range(curve)
    return {"images": images, "value": round(value, 6), "interval": interval,
            **({"refits_beyond_range": beyond} if beyond else {})}


CONTRADICTION_INPUTS = [
    ("more repeats at the scales compared here, each with a new seed and, below the full data, its own draw of the "
     "images: repeats that share one set of images can make the gain seem to grow"),
]


EARLY_PEAK_INPUTS = [
    ("a data scale at least twice the largest one, with at least 2 runs that still improve after the first convergence "
     "window"),
]


def data_sufficiency_inputs(scaling: ScalingAnalysis) -> list[str] | None:
    """What would settle a D* left open for a reason that more data scales do not settle; None for any other."""
    if scaling.inputs:
        return list(scaling.inputs)
    reason = scaling.metric["reason"] or ""
    if scaling.contradiction is not None and scaling.contradiction in reason:
        return list(CONTRADICTION_INPUTS)
    return list(EARLY_PEAK_INPUTS) if scaling.metric["value"] is None and EARLY_PEAKS in reason else None


def saturation_progress(scaling: ScalingAnalysis, observed: dict[str, Any] | None, observed_reason: str | None,
                        required_inputs: list[str]) -> dict[str, Any]:
    """The report's progress.saturation section: the saturation bar's values, or the experiments it needs.
    observed is the analyzed run's {source, images, value}, given only when an adapter found it comparable."""
    curve = scaling.curve
    if scaling.contradiction is not None:
        return {"reason": scaling.contradiction, "required_inputs": list(CONTRADICTION_INPUTS)}
    if curve is None:
        reason = (scaling.details or {}).get("fit_unavailable") or scaling.metric["reason"]
        return {"reason": reason, "required_inputs": list(scaling.inputs or required_inputs)}
    fit, fits, config = curve.fit, curve.fits, curve.config
    epsilon = config["epsilon"]
    cap = config["max_extrapolation"] * max(r.images for r in curve.runs)
    smallest = min(r.images for r in curve.runs)
    saturation = _saturation_out(curve, scaling.metric["value"])
    asymptote = {"value": round(fit.a_inf, 6), "interval": rounded(percentile_interval([f.a_inf for f in fits]))}
    reference = curve.runs[0].conditions
    imgsz = reference.get("imgsz")
    empty: dict[str, Any] = {"curve_at_observed": None, "accuracy_gap_pp": None, "data_status": None,
                             "below_scaling_curve": False}
    return {
        "metric_id": config["metric_id"],
        "epsilon": epsilon,
        "model": str(reference["model"]) if reference.get("model") is not None else None,
        "imgsz": imgsz if isinstance(imgsz, int) and not isinstance(imgsz, bool) else None,
        "observed": observed,
        "observed_unavailable": None if observed else observed_reason,
        "saturation": saturation,
        "asymptote": asymptote,
        **(empty if observed is None else _observed_effects(curve, observed, scaling, saturation["value"], smallest, cap)),
        "target": _target(config.get("target_value"), asymptote, curve.runs, observed),
    }
