"""Saturating power-law fit A(D) = A_inf - a * D^-b over data scales, with bootstrap intervals (PRD §8, §9.5).

Framework-independent: runs arrive as ScalingRun values from an input adapter.
"""

from __future__ import annotations

import itertools
import math
import random
import statistics
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from common import agreeing, exceeds, fixed, metric, settled
from comparison import Evaluation
from evaluation_conditions import LabelIds
from evaluation_splits import EvaluationSplit
from student_t import t_quantile

B_BOUNDS = (0.01, 5.0)
GRID_POINTS = 60
REFINE_STEPS = 60
BOOTSTRAP_SAMPLES = 400
BOOTSTRAP_SEED = 0
INTERVAL_LEVEL = 0.9
DECLINE_LEVEL = 0.05
DROP_VERDICTS = ("decline", "not_judged", "within_spread")
MAX_BOOTSTRAP_FAILURES = 0.2
MAX_ACCURACY = 1.0
ACCURACY_TOLERANCE = 1e-9
PP_DIGITS = 4
EARLY_PEAKS = "peaked in the first convergence window and never came back to it"


class ScalingUnavailable(Exception):
    """Why there is no estimate. inputs are what would settle it, where that is not more or other scaling runs."""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None, inputs: tuple[str, ...] = ()) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.details = details or {}
        self.inputs = inputs


@dataclass(frozen=True)
class PowerLaw:
    a_inf: float
    a: float
    b: float
    sse: float

    def predict(self, images: float) -> float:
        return self.a_inf - self.a * images ** -self.b

    def d_star(self, epsilon: float) -> float:
        try:
            return (self.a * (1 - 2 ** -self.b) / epsilon) ** (1 / self.b)
        except OverflowError:
            return math.inf


@dataclass(frozen=True)
class ScalingRun:
    results: str
    images: int
    subset: str
    seed: Any
    value: float
    best_epoch: int
    last_epoch: int
    split_hash: str | None
    evaluator: tuple[str, str] | None
    missing: tuple[str, ...]
    conditions: dict[str, Any]
    converged: bool | None = None
    early_peak: bool = False
    from_scratch: bool = False
    logged_epoch: int | None = None
    box_type: str | None = None
    digest: str | None = None
    input_sizes: frozenset[int] = frozenset()
    classes: tuple[int, ...] | None = None  # the class filter it trained and was validated with, as args.yaml states it
    single_cls: bool = False
    class_count: int | None = None  # of the dataset it trained on
    labels: LabelIds = field(default_factory=LabelIds)  # of the images it trained and was validated on, if read
    left_out: int = 0  # images of its train split that it did not train on because of their labels
    keypoints: tuple[int, int] | None = None  # per label, as its dataset declares
    keypoints_read: bool = False  # whether that decides, or may, how one of its labels is read
    unnamed_classes: str | None = None  # as recorded for the run
    shows_unnamed: bool = False  # where none is recorded, whether the files of its split_hash show now that images may be missing

    @property
    def scored_classes(self) -> int | None:
        """The number of classes of the run's dataset, or None when it is not known or they were merged into one."""
        return None if self.single_cls else self.class_count

    @property
    def evaluation(self) -> Evaluation:
        """What the run's accuracy was computed on."""
        return Evaluation(
            evaluator=self.evaluator or ("", None),
            split=EvaluationSplit(self.split_hash, self.unnamed_classes, self.single_cls),
            conditions={"input_size": self.input_sizes, "box_type": self.box_type, "classes": self.classes,
                        "single_cls": self.single_cls},
            labels=self.labels, class_count=self.scored_classes, keypoints=self.keypoints, keypoints_read=self.keypoints_read,
            unsettled=frozenset({"conditions.box_type"} if self.box_type is None else ()))


def peaked_early(last_near_best_epoch: int, last_epoch: int, window: int) -> bool:
    """Every epoch within delta of the best is in the first convergence window, and training went past it."""
    return last_near_best_epoch <= window < last_epoch


@dataclass(frozen=True)
class ScalingFit:
    """The fitted curve with its bootstrap refits and resampled residuals, for values derived from the curve."""
    fit: PowerLaw
    fits: list[PowerLaw]
    noise: list[float]
    runs: list[ScalingRun]
    config: dict[str, Any]


@dataclass(frozen=True)
class ScalingAnalysis:
    metric: dict[str, Any]
    details: dict[str, Any] | None
    curve: ScalingFit | None = None
    contradiction: str | None = None  # why the measured gains do not shrink, which reading A(D*) on the curve assumes
    inputs: tuple[str, ...] = ()  # of the ScalingUnavailable behind it


def _fit_fixed_b(points: Sequence[tuple[float, float]], b: float) -> PowerLaw | None:
    xs = [d ** -b for d, _ in points]
    ys = [a for _, a in points]
    mean_x, mean_y = sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mean_x) ** 2 for x in xs)
    if sxx <= 0:
        return None
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / sxx
    if slope >= 0:
        return None
    intercept = mean_y - slope * mean_x
    sse = sum((intercept + slope * x - y) ** 2 for x, y in zip(xs, ys))
    return PowerLaw(a_inf=intercept, a=-slope, b=b, sse=sse)


def _sse(points: Sequence[tuple[float, float]], b: float) -> float:
    fit = _fit_fixed_b(points, b)
    return math.inf if fit is None else fit.sse


def fit_power_law(points: Sequence[tuple[float, float]]) -> PowerLaw | None:
    """Least-squares fit with a > 0, b inside B_BOUNDS and A_inf <= 1. None if no such interior minimum exists."""
    if len({d for d, _ in points}) < 2:
        return None
    low, high = math.log(B_BOUNDS[0]), math.log(B_BOUNDS[1])
    grid = [math.exp(low + (high - low) * i / (GRID_POINTS - 1)) for i in range(GRID_POINTS)]
    errors = [_sse(points, b) for b in grid]
    best = min(range(GRID_POINTS), key=lambda i: errors[i])
    if not math.isfinite(errors[best]) or best in (0, GRID_POINTS - 1):
        return None
    left, right = grid[best - 1], grid[best + 1]
    ratio = (math.sqrt(5) - 1) / 2
    for _ in range(REFINE_STEPS):
        c, d = right - ratio * (right - left), left + ratio * (right - left)
        if _sse(points, c) <= _sse(points, d):
            right = d
        else:
            left = c
    fit = _fit_fixed_b(points, (left + right) / 2)
    if fit is None or fit.a_inf > MAX_ACCURACY + ACCURACY_TOLERANCE:
        return None
    return replace(fit, a_inf=min(fit.a_inf, MAX_ACCURACY))


def canonical(value: Any) -> Any:
    """Order-independent, type-preserving representation for comparing YAML values."""
    if isinstance(value, dict):
        return tuple(sorted((repr(k), canonical(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(canonical(v) for v in value)
    return repr(value)


def _decline(runs: list[ScalingRun], floor: float) -> dict[str, Any] | None:
    """The drop of more than floor from a smaller data scale to a larger one that says most, or None: a decline beyond the
    limit of its two scales, else a drop that is not judged because one of them has a single run, else one within the
    limit. Of equals, the first larger scale and its largest drop."""
    by_scale = _by_scale(runs)
    means = {images: statistics.fmean(values) for images, values in by_scale.items()}
    limits = _drop_limits(by_scale)
    found = []
    for small, large in itertools.combinations(sorted(by_scale), 2):
        drop, limit = means[small] - means[large], max(floor, limits.get((small, large), floor))
        if round(100 * drop, PP_DIGITS) <= round(100 * floor, PP_DIGITS):
            continue
        above = exceeds(100 * drop, 0, 100 * limit)
        verdict = "not_judged" if (small, large) not in limits else "decline" if above else "within_spread"
        found.append((DROP_VERDICTS.index(verdict), large, -drop, small, limit))
    if not found:
        return None
    rank, large, negative_drop, small, limit = min(found)
    drop_pp, limit_pp = settled(-100 * negative_drop, 100 * limit)
    return {"images": large, "reference_images": small, "drop_pp": drop_pp, "tolerance_pp": limit_pp,
            "verdict": DROP_VERDICTS[rank]}


def _welch(low: list[float], high: list[float]) -> tuple[float, int]:
    """The standard error of the difference of two means when their spreads may differ, and Welch's degrees of freedom
    rounded down."""
    first, second = statistics.variance(low) / len(low), statistics.variance(high) / len(high)
    total = first + second
    if total == 0:
        return 0.0, len(low) + len(high) - 2
    dof = total ** 2 / (first ** 2 / (len(low) - 1) + second ** 2 / (len(high) - 1))
    return math.sqrt(total), max(min(len(low), len(high)) - 1, math.floor(dof))


def _drop_limits(by_scale: dict[int, list[float]]) -> dict[tuple[int, int], float]:
    """The drop that the seed alone exceeds in at most DECLINE_LEVEL of cases over all pairs of repeated scales: a one-sided t
    limit divided among the pairs, with the pooled spread, or a scale's own where that is wider. When the scales have
    different numbers of runs, never below Welch's limit: the runs of one scale do not tell how much another varies
    (real-cases.md, section 32)."""
    repeated = _repeated_scales(by_scale)
    pairs = list(itertools.combinations(repeated, 2))
    if not pairs:
        return {}
    variances = {images: statistics.variance(by_scale[images]) for images in repeated}
    dof = sum(len(by_scale[images]) - 1 for images in repeated)
    pooled = sum((len(by_scale[images]) - 1) * variances[images] for images in repeated) / dof
    level = 1 - DECLINE_LEVEL / len(pairs)
    quantile = t_quantile(level, dof)
    errors = {images: max(pooled, variances[images]) / len(by_scale[images]) for images in repeated}
    limits = {(small, large): quantile * math.sqrt(errors[small] + errors[large]) for small, large in pairs}
    if len({len(by_scale[images]) for images in repeated}) == 1:
        return limits
    welch = {(small, large): _welch(by_scale[small], by_scale[large]) for small, large in pairs}
    return {pair: max(limit, t_quantile(level, welch[pair][1]) * welch[pair][0]) for pair, limit in limits.items()}


def _residual_scale(points: Sequence[tuple[float, float]], fit: PowerLaw) -> list[float]:
    n = len(points)
    inflation = math.sqrt(n / (n - 3)) if n > 3 else 1.0
    return [(a - fit.predict(d)) * inflation for d, a in points]


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = q * (len(ordered) - 1)
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def percentile_interval(values: list[float]) -> dict[str, float]:
    tail = (1 - INTERVAL_LEVEL) / 2
    return {"level": INTERVAL_LEVEL, "lower": _percentile(values, tail), "upper": _percentile(values, 1 - tail)}


def _bootstrap(points: Sequence[tuple[float, float]], fit: PowerLaw) -> tuple[list[PowerLaw], list[float]]:
    """Residual bootstrap. Returns the successful refits and the resampled residuals for prediction noise."""
    rng = random.Random(BOOTSTRAP_SEED)
    points = sorted(points)  # the draws follow this order, so the order the runs were listed in does not matter
    residuals = _residual_scale(points, fit)
    fits, noise = [], []
    for _ in range(BOOTSTRAP_SAMPLES):
        resampled = [(d, fit.predict(d) + rng.choice(residuals)) for d, _ in points]
        refit = fit_power_law(resampled)
        if refit is not None:
            fits.append(refit)
            noise.append(rng.choice(residuals))
    return fits, noise


def _holdout(runs: list[ScalingRun], min_sizes: int) -> tuple[dict[str, Any] | None, str | None]:
    scales = sorted({r.images for r in runs})
    if len(scales) < min_sizes + 1:
        return None, f"holdout validation needs {min_sizes + 1} distinct data scales, found {len(scales)}"
    largest = scales[-1]
    kept = [(float(r.images), r.value) for r in runs if r.images != largest]
    actual = [r.value for r in runs if r.images == largest]
    fit = fit_power_law(kept)
    if fit is None:
        return None, "the fit without the largest data scale failed"
    fits, noise = _bootstrap(kept, fit)
    if not _enough(fits):
        return None, f"{BOOTSTRAP_SAMPLES - len(fits)} of {BOOTSTRAP_SAMPLES} bootstrap refits without the largest data scale failed"
    interval = percentile_interval([f.predict(largest) + e for f, e in zip(fits, noise)])
    predicted = fit.predict(largest)
    mean_actual = sum(actual) / len(actual)
    covered = sum(interval["lower"] <= a <= interval["upper"] for a in actual)
    return {
        "held_out_images": largest,
        "predicted": round(predicted, 6),
        "actual": round(mean_actual, 6),
        "error_pp": round(100 * (predicted - mean_actual), 4),
        "interval": rounded(interval),
        "coverage": round(covered / len(actual), 4),
    }, None


def _enough(fits: list[PowerLaw]) -> bool:
    return len(fits) >= BOOTSTRAP_SAMPLES * (1 - MAX_BOOTSTRAP_FAILURES)


def rounded(interval: dict[str, float], digits: int = 6) -> dict[str, float]:
    return {k: round(v, digits) for k, v in interval.items()}


def _target(config: dict[str, Any], runs: list[ScalingRun], fit: PowerLaw) -> dict[str, Any] | None:
    target = config.get("target_value")
    if target is None:
        return None
    return {"value": target, "observed_met": max(r.value for r in runs) >= target, "asymptote_met": fit.a_inf >= target}


def _base_details(config: dict[str, Any], runs: list[ScalingRun]) -> dict[str, Any]:
    return {
        "metric_id": config["metric_id"],
        "epsilon": config["epsilon"],
        "decline_tolerance": config["decline_tolerance"],
        "min_sizes": config["min_sizes"],
        "max_extrapolation": config["max_extrapolation"],
        "points": [
            {"results": r.results, "images": r.images, "seed": r.seed, "value": r.value,
             "best_epoch": r.best_epoch, "last_epoch": r.last_epoch}
            for r in sorted(runs, key=lambda r: (r.images, r.results))
        ],
        "distinct_scales": len({r.images for r in runs}),
        "max_observed_images": max((r.images for r in runs), default=None),
        "unconverged_runs": [r.results for r in sorted(runs, key=lambda r: (r.images, r.results))
                             if r.best_epoch == r.last_epoch or r.converged is False],
        "early_peak_runs": [r.results for r in sorted(runs, key=lambda r: (r.images, r.results)) if r.early_peak],
        "from_scratch_runs": [r.results for r in sorted(runs, key=lambda r: (r.images, r.results)) if r.from_scratch],
        "blank_tail_runs": [{"results": r.results, "last_epoch": r.last_epoch, "logged_epoch": r.logged_epoch}
                            for r in sorted(runs, key=lambda r: (r.images, r.results))
                            if r.logged_epoch is not None and r.logged_epoch > r.last_epoch],
        "left_out_images": [{"results": r.results, "images": r.left_out}
                            for r in sorted(runs, key=lambda r: (r.images, r.results)) if r.left_out],
        "decline": None,
        "doubling_gain": None,
        "fit": None,
        "fit_unavailable": None,
        "target": None,
        "holdout": None,
        "holdout_unavailable": None,
        "reason_code": None,
    }


def _estimate(config: dict[str, Any], runs: list[ScalingRun]) -> ScalingAnalysis:
    details = _base_details(config, runs)
    distinct = details["distinct_scales"]
    if distinct < config["min_sizes"]:
        raise ScalingUnavailable(
            "insufficient_scales", f"{distinct} distinct data scales, at least {config['min_sizes']} required")
    decline = _decline(runs, config["decline_tolerance"])
    if decline is not None and decline["verdict"] == "decline":
        raise ScalingUnavailable(
            "non_monotonic_scaling",
            f"{_drop_text(decline)} (limit {decline['tolerance_pp']}pp); a curve that never decreases cannot be fitted",
            details={"decline": decline})
    epsilon = config["epsilon"]
    value, statement, gain = measured_d_star(runs, epsilon)
    package, version = runs[0].evaluator or ("", "")
    result = metric(
        "data_sufficiency", "images", value, status="UNKNOWN" if value is None else "ESTIMATED", reason=statement,
        provenance={
            "source": config["source"],
            "method": "measured_doubling_gain",
            "evaluator": {"package": package, "version": version, "version_source": "USER_SPECIFIED"},
            "conditions": {"metric_id": config["metric_id"], "epsilon": epsilon, "runs": len(runs)},
        },
    )
    details.update({"decline": decline, "doubling_gain": gain,
                    "reason_code": "undetermined_d_star" if value is None else None})
    contradiction = _contradiction(_by_scale(runs), round(100 * epsilon, PP_DIGITS))
    points = [(float(r.images), r.value) for r in runs]
    curve, unavailable = _curve(points) if decline is None or decline["verdict"] == "within_spread" else (None, (
        f"unjudged_drop: {_drop_text(decline)}; one of the two scales has a single run, so the seed alone may explain it, "
        "and a curve that never decreases is not fitted"))
    if curve is None:
        details.update({"fit_unavailable": unavailable, "holdout_unavailable": "the saturation curve was not fitted"})
        return ScalingAnalysis(metric=result, details=details, contradiction=contradiction)
    fit, fits, noise = curve
    holdout, holdout_reason = _holdout(runs, config["min_sizes"])
    details.update({
        "fit": {
            "a_inf": round(fit.a_inf, 6), "a": round(fit.a, 6), "b": round(fit.b, 6),
            "residual_rmse": round(math.sqrt(fit.sse / len(points)), 6),
            "a_inf_interval": rounded(percentile_interval([f.a_inf for f in fits])),
        },
        "target": _target(config, runs, fit),
        "holdout": holdout,
        "holdout_unavailable": holdout_reason,
    })
    return ScalingAnalysis(metric=result, details=details, contradiction=contradiction,
                           curve=ScalingFit(fit=fit, fits=fits, noise=noise, runs=runs, config=config))


def _drop_text(decline: dict[str, Any]) -> str:
    return (f"mean accuracy at {decline['images']} images is {decline['drop_pp']}pp below the "
            f"{decline['reference_images']}-image scale")


def _curve(points: list[tuple[float, float]]) -> tuple[tuple[PowerLaw, list[PowerLaw], list[float]] | None, str | None]:
    """The fitted curve with its bootstrap refits and resampled residuals, or why it is not given."""
    fit = fit_power_law(points)
    if fit is None:
        return None, ("unstable_fit: accuracy does not follow a saturating power law with a ceiling at or below 100% "
                      "over the data scales")
    fits, noise = _bootstrap(points, fit)
    if not _enough(fits):
        return None, f"unstable_fit: {BOOTSTRAP_SAMPLES - len(fits)} of {BOOTSTRAP_SAMPLES} bootstrap refits failed"
    return (fit, fits, noise), None


def _by_scale(runs: list[ScalingRun]) -> dict[int, list[float]]:
    by_scale: dict[int, list[float]] = {}
    for run in runs:
        by_scale.setdefault(run.images, []).append(run.value)
    return by_scale


def _gain(start: int, end: int, by_scale: dict[int, list[float]], spread_scales: list[int]) -> dict[str, Any]:
    """The gain per doubling from start to end, with a t interval from the spread of the runs pooled over
    spread_scales, in pp. When start and end have different numbers of runs, the interval is never narrower than
    Welch's: pooling would let the scale with more runs stand in for the spread of the other (real-cases.md,
    section 32)."""
    low, high = by_scale[start], by_scale[end]
    repeats = [by_scale[images] for images in sorted(spread_scales)]
    dof = sum(len(values) - 1 for values in repeats)
    pooled = sum((len(values) - 1) * statistics.variance(values) for values in repeats) / dof
    error = math.sqrt(pooled * (1 / len(low) + 1 / len(high)))
    doublings = math.log2(end / start)
    gain = (statistics.fmean(high) - statistics.fmean(low)) / doublings
    level = 1 - (1 - INTERVAL_LEVEL) / 2
    half = t_quantile(level, dof) * error / doublings
    if len(low) != len(high):
        welch_error, welch_dof = _welch(low, high)
        half = max(half, t_quantile(level, welch_dof) * welch_error / doublings)
    return {"from_images": start, "to_images": end, "runs": {"from": len(low), "to": len(high)},
            "value_pp": round(100 * gain, PP_DIGITS),
            "interval": {"level": INTERVAL_LEVEL, "lower": round(100 * (gain - half), PP_DIGITS),
                         "upper": round(100 * (gain + half), PP_DIGITS)}}


def _repeated_scales(by_scale: dict[int, list[float]]) -> list[int]:
    return sorted(images for images, values in by_scale.items() if len(values) >= 2)


def _doubling_gain(by_scale: dict[int, list[float]]) -> tuple[dict[str, Any] | None, str | None]:
    """The measured gain per doubling from Dh, the largest scale at most half the largest scale Dmax, to Dmax; or why
    it cannot be measured. The interval is the wider of two: with the spread of every repeated scale, since two runs at
    each of the two can agree by chance, and with that of the two alone, since the other scales can vary less."""
    largest = max(by_scale)
    starts = [images for images in by_scale if images <= largest / 2]
    if not starts:
        return None, f"no observed scale is at most half the largest ({largest} images), so no doubling was measured"
    start = max(starts)
    low, high = by_scale[start], by_scale[largest]
    if len(low) < 2 or len(high) < 2:
        return None, (f"the gain over the largest doubling needs at least 2 runs at {start} and at {largest} images "
                      f"(found {len(low)} and {len(high)})")
    gains = [_gain(start, largest, by_scale, scales) for scales in (_repeated_scales(by_scale), [start, largest])]
    return max(gains, key=lambda gain: gain["interval"]["upper"] - gain["interval"]["lower"]), None


def _measured(gain: dict[str, Any], epsilon_pp: float) -> tuple[str, str]:
    """The measured gain and epsilon as text, with the digits it takes to tell the interval's ends from epsilon."""
    interval = gain["interval"]
    value, lower, upper, epsilon = agreeing(
        lambda _, low, high, bound: (low > bound, high < bound),
        (gain["value_pp"], interval["lower"], interval["upper"], epsilon_pp), (2, 2, 2, 2), fixed)
    return (f"doubling from {gain['from_images']} to {gain['to_images']} images gained {value}pp per "
            f"doubling ({interval['level']:.0%} interval {lower}–{upper}pp)"), f"epsilon {epsilon}pp"


def _contradiction(by_scale: dict[int, list[float]], epsilon_pp: float) -> str | None:
    """Two scale pairs whose gains, read with the assumption that the gain per doubling shrinks as data grows, put D*
    both above and below one size. A pair from a to b gaining more than epsilon per doubling puts D* above
    min(a, b/2); gaining less puts it below max(a, b/2). Each pair is read twice: with the spread of its own two
    scales, and with the spread pooled over every repeated scale."""
    above: tuple[float, dict[str, Any]] | None = None
    below: tuple[float, dict[str, Any]] | None = None
    repeated = _repeated_scales(by_scale)
    for (start, end), pooled in itertools.product(itertools.combinations(repeated, 2), (True, False)):
        gain = _gain(start, end, by_scale, repeated if pooled else [start, end])
        if gain["interval"]["lower"] > epsilon_pp and (above is None or min(start, end / 2) > above[0]):
            above = (min(start, end / 2), gain)
        if gain["interval"]["upper"] < epsilon_pp and (below is None or max(start, end / 2) < below[0]):
            below = (max(start, end / 2), gain)
    if above is None or below is None or above[0] < below[0]:
        return None
    return (f"{_measured(above[1], epsilon_pp)[0]} while {_measured(below[1], epsilon_pp)[0]}: the gains do not shrink as data grows, which reading "
            "D* from them assumes")


def _early_scales(runs: list[ScalingRun], start: int) -> list[int]:
    """The scales from start on where more than half of the runs peak early."""
    early: dict[int, list[bool]] = {}
    for run in runs:
        if run.images >= start:
            early.setdefault(run.images, []).append(run.early_peak)
    return sorted(images for images, peaks in early.items() if 2 * sum(peaks) > len(peaks))


def measured_d_star(runs: list[ScalingRun], epsilon: float) -> tuple[Any, str, dict[str, Any] | None]:
    """D* from the runs alone, without the fitted curve: above Dh when the whole interval of the gain per doubling
    from Dh to Dmax exceeds epsilon, below Dmax when it lies below epsilon, otherwise undetermined (value None). It is
    also undetermined when repeated scales contradict it or each other (_contradiction), and "below Dmax" is not said
    when most runs of a scale from Dh to Dmax peak early. Returns the value, the statement or the reason it is
    undetermined, and the measured gain."""
    by_scale = _by_scale(runs)
    gain, missing = _doubling_gain(by_scale)
    if gain is None:
        return None, f"undetermined_d_star: {missing}", None
    epsilon_pp = round(100 * epsilon, PP_DIGITS)
    start, end, interval = gain["from_images"], gain["to_images"], gain["interval"]
    measured, shown_epsilon = _measured(gain, epsilon_pp)
    if interval["lower"] <= epsilon_pp <= interval["upper"]:
        return None, f"undetermined_d_star: {measured}, an interval that contains {shown_epsilon}", gain
    conflict = _contradiction(by_scale, epsilon_pp)
    if conflict is not None:
        return None, f"undetermined_d_star: {conflict}", gain
    if interval["lower"] > epsilon_pp:
        return {"greater_than": start}, (f"{measured}, more than {shown_epsilon}: D* is above {start} "
                                         "images; the runs do not say how far"), gain
    early = _early_scales(runs, start)
    if early:
        return None, (f"undetermined_d_star: {measured}, less than {shown_epsilon}, but more than half of the "
                      f"runs at {', '.join(map(str, early))} images {EARLY_PEAKS}, which can hide a gain that shows with "
                      f"more data: D* is not said to be below {end} images"), gain
    return {"less_than": end}, (f"{measured}, less than {shown_epsilon}: D* is below {end} images, if the gain "
                                "per doubling does not grow again with more data"), gain


def d_star_value(d_star: float, smallest: int, largest: int, max_extrapolation: float) -> tuple[Any, str | None]:
    """D* as a number inside the supported range, or as a bound with the reason when it falls outside."""
    if d_star > max_extrapolation * largest:
        return {"greater_than": round(max_extrapolation * largest)}, (
            f"D* exceeds {max_extrapolation} x the largest observed scale ({largest} images); "
            "the estimate is outside the observed range")
    if d_star < smallest:
        return {"less_than": smallest}, (
            f"D* is below the smallest observed scale ({smallest} images); doubling the data gains less than "
            "epsilon already at the smallest observed scale")
    return round(d_star), None
