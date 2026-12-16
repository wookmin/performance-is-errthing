"""Task rules: diagnostic evidence on evaluation records and the causes it supports (PRD §10.14).

Evidence is a breakdown from the same evaluation: per-class F1 and sample counts or a confusion matrix
(classification), AP at each IoU threshold (detection), or the absolute-error distribution (regression). A cause is
given only when the evidence agrees with the recorded metrics.
"""

from __future__ import annotations

import decimal
import functools
import itertools
import math
import random
import statistics
from collections import Counter
from typing import Any, NamedTuple

from common import ConfigError

EVIDENCE_TASKS = {
    "per_class": "classification",
    "confusion_matrix": "classification",
    "ap_by_iou": "detection",
    "abs_error": "regression",
}
RELATION_EVIDENCE = {
    "macro_f1": ("confusion_matrix", "per_class"),
    "box_map50_95": ("ap_by_iou",),
    "mae": ("abs_error",),
}
EVIDENCE_NEEDS = {
    "macro_f1": "per_class (F1 and sample count of each class) or confusion_matrix under evidence on the record",
    "box_map50_95": "ap_by_iou (AP at each IoU threshold, including 0.50) under evidence on the record",
    "mae": "abs_error (count, p50/p90/p99/max, and the largest errors) under evidence on the record",
}
INCONSISTENT_NEED = "RMSE, MAE and abs_error taken from the same evaluation"
STATUS_GUIDANCE = {
    "not_supported": "the evidence was checked and does not point to a few samples, so no cause is given",
    "insufficient_evidence": "the evidence cannot settle a cause",
    "inconsistent_evidence": "the evidence does not agree with the recorded metrics, so no cause is given; check "
                             "that RMSE, MAE and abs_error were taken from the same evaluation",
}


def guidance(status: str | None, need: str | None) -> str:
    """What to do next about a metric_relation result without a cause."""
    if status is None:
        return "without evidence that agrees with the recorded metrics no cause is given"
    if status == "insufficient_evidence":
        return STATUS_GUIDANCE[status] + (f"; give {need}" if need else
                                          f", and a record cannot list more than {MAX_LISTED} errors")
    return STATUS_GUIDANCE[status]


RATIO_TOLERANCE = 0.005
IOU_STEP = 0.05
COCO_IOUS = tuple(round(0.5 + IOU_STEP * i, 2) for i in range(10))
TIERS = (("max", 0.0), ("p99", 0.01), ("p90", 0.1), ("p50", 0.5))
LISTED = 3
MISMATCH = "; this does not match the recorded metrics, so no cause is given"


def _pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def _pp(value: float) -> str:
    return f"{100 * value:.1f}pp"


def _num(value: float) -> str:
    return f"{round(value, 6):g}"


def _divisor(item: dict[str, Any]) -> float:
    return 100.0 if item.get("raw_scale") == "percent" else 1.0


def _check_per_class(per_class: dict[str, Any], where: str) -> None:
    classes = per_class["classes"]
    if len({c["name"] for c in classes}) != len(classes):
        raise ConfigError(f"{where}/per_class has a duplicate class name")
    if any(c["f1"] / _divisor(per_class) > 1 for c in classes):
        raise ConfigError(f"{where}/per_class has an F1 outside [0, 1] after its raw_scale; declare raw_scale "
                          "'percent' if the evaluator reports 0–100")
    if not sum(c["support"] for c in classes):
        raise ConfigError(f"{where}/per_class has no samples")


def _check_matrix(matrix: dict[str, Any], where: str) -> None:
    labels, counts = matrix["labels"], matrix["counts"]
    if len(set(labels)) != len(labels):
        raise ConfigError(f"{where}/confusion_matrix has a duplicate label")
    if len(counts) != len(labels) or any(len(row) != len(labels) for row in counts):
        raise ConfigError(f"{where}/confusion_matrix is not a square matrix with one row and column per label")
    if not sum(map(sum, counts)):
        raise ConfigError(f"{where}/confusion_matrix has no samples")


def _check_ap(ap_by_iou: dict[str, Any], where: str) -> None:
    ious = [round(v["iou"], 2) for v in ap_by_iou["values"]]
    if len(set(ious)) != len(ious):
        raise ConfigError(f"{where}/ap_by_iou repeats an IoU threshold")
    if 0.5 not in ious:
        raise ConfigError(f"{where}/ap_by_iou needs the AP at IoU 0.50")
    if any(v["ap"] / _divisor(ap_by_iou) > 1 for v in ap_by_iou["values"]):
        raise ConfigError(f"{where}/ap_by_iou has an AP outside [0, 1] after its raw_scale; declare raw_scale "
                          "'percent' if the evaluator reports 0–100")


def _check_errors(errors: dict[str, Any], where: str) -> None:
    q = errors["quantiles"]
    if not q["p50"] <= q["p90"] <= q["p99"] <= q["max"]:
        raise ConfigError(f"{where}/abs_error quantiles must be nondecreasing from p50 to max")
    largest = errors.get("largest", [])
    if any(e["abs_error"] > q["max"] for e in largest):
        raise ConfigError(f"{where}/abs_error lists a largest error above its max")
    if len(largest) > errors["count"]:
        raise ConfigError(f"{where}/abs_error lists more largest errors than its count")
    if largest:
        top = max(e["abs_error"] for e in largest)
        if abs(top - q["max"]) > min(_half_unit(top), _half_unit(q["max"])) + FLOAT_TOLERANCE * q["max"]:
            raise ConfigError(f"{where}/abs_error lists largest errors whose largest is not its max")


CHECKS = {"per_class": _check_per_class, "confusion_matrix": _check_matrix, "ap_by_iou": _check_ap,
          "abs_error": _check_errors}


def check_evidence(records: list[dict[str, Any]], file: str = "evaluations.json") -> None:
    """Raises ConfigError when a record's evidence does not fit its task or is inconsistent in itself."""
    for index, record in enumerate(records):
        where = f"{file}: evaluations/{index}/evidence"
        for kind, item in record.get("evidence", {}).items():
            if EVIDENCE_TASKS[kind] != record["task"]:
                raise ConfigError(f"{where}/{kind} applies only to {EVIDENCE_TASKS[kind]} records")
            CHECKS[kind](item, where)


def _classes(evidence: dict[str, Any]) -> tuple[str, list[tuple[str, int, float]], list[float], float | None]:
    """The evidence's name, each class's (name, support, F1) among classes with samples, the macro-F1 values an
    evaluator may report, and the accuracy when a confusion matrix gives it. Evaluators differ on classes without
    samples: a confusion matrix's never-seen label may count as F1 0 or be left out, and so may a listed class
    with no samples."""
    matrix = evidence.get("confusion_matrix")
    if matrix:
        counts = matrix["counts"]
        rows, cols = [sum(r) for r in counts], [sum(c) for c in zip(*counts)]
        seen: list[tuple[str, int, float]] = [(label, rows[i], 2 * counts[i][i] / (rows[i] + cols[i]))
                                              for i, label in enumerate(matrix["labels"]) if rows[i] + cols[i]]
        total = sum(f for _, _, f in seen)
        means = [total / len(seen), total / len(rows)]
        return "the confusion matrix", seen, means, sum(counts[i][i] for i in range(len(counts))) / sum(rows)
    per_class = evidence["per_class"]
    divisor = _divisor(per_class)
    listed = [(c["name"], int(c["support"]), c["f1"] / divisor) for c in per_class["classes"]]
    classes = [c for c in listed if c[1]]
    means = [statistics.fmean(f for _, _, f in listed), statistics.fmean(f for _, _, f in classes)]
    return "the per-class list", classes, means, None


def _confusions(matrix: dict[str, Any]) -> tuple[str, str]:
    labels, counts = matrix["labels"], matrix["counts"]
    pairs = sorted(((counts[i][j], labels[i], labels[j]) for i in range(len(labels)) for j in range(len(labels))
                    if i != j and counts[i][j]), key=lambda p: -p[0])[:LISTED]
    excess = Counter({labels[j]: sum(r[j] for r in counts) - sum(counts[j]) for j in range(len(labels))})
    absorbing = [(label, extra) for label, extra in excess.most_common(LISTED) if extra > 0]
    confused = ", ".join(f"{t} → {p} {n}" for n, t, p in pairs)
    return (f". Most confused: {confused}" if confused else "",
            ", ".join(f"{label} (+{extra})" for label, extra in absorbing))


def _f1_cause(evidence: dict[str, Any], top1: float, macro: float) -> tuple[str, str | None]:
    source, classes, means, accuracy = _classes(evidence)
    mean = min(means, key=lambda m: abs(m - macro))
    weighted = sum(s * f for _, s, f in classes) / sum(s for _, s, _ in classes)
    lowest = ", ".join(f"{n} {_pct(f)} ({s} samples)" for n, s, f in sorted(classes, key=lambda c: c[2])[:LISTED])
    text = (f"per-class F1 from {source} averages to {_pct(mean)} (recorded macro_f1 {_pct(macro)}); "
            f"support-weighted F1 is {_pct(weighted)}. Lowest F1: {lowest}")
    if accuracy is not None:
        text += f". Accuracy {_pct(accuracy)} (recorded top1_accuracy {_pct(top1)})"
    matrix = evidence.get("confusion_matrix")
    confused, absorbing = _confusions(matrix) if matrix else ("", "")
    text += confused
    if abs(mean - macro) > RATIO_TOLERANCE or (accuracy is not None and abs(accuracy - top1) > RATIO_TOLERANCE):
        return text + MISMATCH, None
    if weighted - macro >= top1 - weighted:
        return text, (f"classes with low F1 have few samples: macro-F1 counts every class equally while top-1 counts "
                      f"every sample; weighted by class size, F1 is {_pct(weighted)} instead of {_pct(macro)}")
    cause = (f"some classes are predicted for samples of other classes, which lowers their F1 but not top-1; "
             f"weighted by class size, F1 is still {_pct(weighted)}, so class sizes do not explain the gap")
    return text, cause + (f". Predicted more often than they occur: {absorbing}" if absorbing else "")


def _ap_cause(evidence: dict[str, Any], map50: float, map50_95: float) -> tuple[str, str | None]:
    item = evidence["ap_by_iou"]
    divisor = _divisor(item)
    points = sorted((round(v["iou"], 2), v["ap"] / divisor) for v in item["values"])
    ap50 = points[0][1]
    falls = [(points[i][1] - points[i + 1][1], points[i][0], points[i + 1][0]) for i in range(len(points) - 1)]
    fall, low, high = max(falls, key=lambda f: f[0])
    adjacent = round(high - low, 2) == IOU_STEP
    text = "AP at IoU " + ", ".join(f"{iou:.2f} {_pct(ap)}" for iou, ap in points)
    if fall > 0:
        text += f"; the largest fall, {_pp(fall)}, is between IoU {low:.2f} and {high:.2f}"
        text += "" if adjacent else " (no AP is given between them)"
    else:
        text += "; AP does not fall between the given thresholds"
    full = tuple(iou for iou, _ in points) == COCO_IOUS
    mean = statistics.fmean(ap for _, ap in points)
    if full:
        text += f"; mean of 10 thresholds {_pct(mean)} (recorded box_map50_95 {_pct(map50_95)})"
    if abs(ap50 - map50) > RATIO_TOLERANCE or (full and abs(mean - map50_95) > RATIO_TOLERANCE):
        return text + MISMATCH, None
    last_iou, last = points[-1]
    if fall <= 0 or ap50 <= last:
        return text, None
    where = ""
    if adjacent:
        where = (f", most of it between {low:.2f} and {high:.2f}" if fall > (ap50 - last) / 2 else
                 f"; the largest fall between adjacent thresholds is {_pp(fall)}, between {low:.2f} and {high:.2f}")
    return text, (f"objects are found at IoU 0.50 but many boxes are not tightly placed: AP falls by "
                  f"{_pp(ap50 - last)} from IoU 0.50 to {last_iou:.2f}{where}")


def _short(value: float) -> str:
    return f"{value:.3g}"


FLOAT_TOLERANCE = 1e-9
SIGNIFICANT = 12
MAX_LISTED = 20
Interval = tuple[float, float]


def _half_unit(value: float) -> float:
    """Half a unit in the last significant digit of a recorded value: how far it may be from what it rounds. Digits
    past the 12th significant one are float noise from arithmetic such as a change of units (9.38 × 0.1 gives
    0.9380000000000002), and trailing zeros are not taken as significant, so 9380 may be anything from 9375 to 9385.
    Zero is taken as exact."""
    if not value:
        return 0.0
    exponent = decimal.Decimal(f"{value:.{SIGNIFICANT}g}").normalize().as_tuple().exponent
    return 0.5 * 10.0 ** exponent if isinstance(exponent, int) else 0.0


def _around(value: float) -> Interval:
    unit = _half_unit(value)
    return max(value - unit, 0.0), value + unit


def _overlap(first: Interval, second: Interval) -> bool:
    tolerance = FLOAT_TOLERANCE * max(first[1], second[1])
    return first[0] <= second[1] + tolerance and second[0] <= first[1] + tolerance


def _exact(value: float) -> Interval:
    return value, value


def _recorded_totals(count: int, rmse: float, mae: float) -> tuple[Interval, Interval]:
    """The absolute sum S and squared sum Q of all errors that the recorded MAE and RMSE allow, each rounded in its
    own last digit."""
    (a_lo, a_hi), (r_lo, r_hi) = _around(mae), _around(rmse)
    return (count * a_lo, count * a_hi), (count * r_lo ** 2, count * r_hi ** 2)


def _totals(item: dict[str, Any], count: int, rmse: float, mae: float,
            errors: list[float]) -> tuple[tuple[Interval, Interval] | None, bool]:
    """The S and Q ranges the cause is judged on, and whether they are exact: exact from the errors when every sample
    is listed, else exact from sum_abs_error and sum_squared_error when given, else what the recorded RMSE and MAE
    allow. None when the sources given do not agree within the rounding of RMSE and MAE. Listed errors and the sums
    are taken as exact."""
    sources = [_recorded_totals(count, rmse, mae)]
    exact = None
    if "sum_abs_error" in item:
        exact = _exact(item["sum_abs_error"]), _exact(item["sum_squared_error"])
        sources.append(exact)
    if len(errors) == count:
        exact = _exact(sum(errors)), _exact(sum(e * e for e in errors))
        sources.append(exact)
    if not all(_overlap(a[i], b[i]) for i in (0, 1) for a in sources for b in sources):
        return None, False
    return exact or sources[0], exact is not None


def _rest_max_squared(total: float, ceiling: float) -> float:
    """The largest squared sum of nonnegative values, none above ceiling, that add up to total."""
    if ceiling <= 0:
        return 0.0
    full = math.floor(total / ceiling)
    return full * ceiling ** 2 + (total - full * ceiling) ** 2


def _rest_sum_reaching(squared: float, ceiling: float, left: int) -> float:
    """The smallest sum of `left` nonnegative values, none above ceiling, whose squared sum can reach `squared`: the
    inverse of _rest_max_squared. Infinite when no such values reach it."""
    if squared <= 0:
        return 0.0
    if ceiling <= 0 or squared > left * ceiling ** 2:
        return math.inf
    full = min(math.floor(squared / ceiling ** 2), left)
    return full * ceiling + math.sqrt(max(squared - full * ceiling ** 2, 0.0))


def _hull(count: int, errors: list[float], absolute: Interval, squared: Interval) -> tuple[Interval, Interval] | None:
    """The smallest box of S and Q holding every total in the given ranges that the listed errors leave room for, or
    None when there is none. The m samples left, none above the smallest listed error e, have a sum s with
    0 ≤ s ≤ m·e and a squared sum q with s²/m ≤ q ≤ ⌊s/e⌋e² + (s mod e)². Both bounds rise with s, so an s is
    possible exactly when s²/m is at most the largest q and its largest q reaches the smallest: the box is exact and
    is empty exactly when no total fits."""
    if len(errors) == count:
        return absolute, squared
    listed_s, listed_q, left, last = sum(errors), sum(e * e for e in errors), count - len(errors), errors[-1]
    tol_s = FLOAT_TOLERANCE * max(absolute[1], listed_s)
    tol_q = FLOAT_TOLERANCE * max(squared[1], listed_q)
    q_box = squared[0] - listed_q, squared[1] - listed_q
    if q_box[1] < -tol_q:
        return None
    s_lo = max(absolute[0] - listed_s, 0.0, _rest_sum_reaching(q_box[0] - tol_q, last, left))
    s_hi = min(absolute[1] - listed_s, left * last, math.sqrt(left * max(q_box[1], 0.0)))
    if s_hi < s_lo - tol_s:
        return None
    s_hi = max(s_hi, s_lo)
    q_lo = max(q_box[0], s_lo * s_lo / left)
    q_hi = min(q_box[1], _rest_max_squared(s_hi, last))
    if q_hi < q_lo - tol_q:
        return None
    return (s_lo + listed_s, s_hi + listed_s), (q_lo + listed_q, max(q_hi, q_lo) + listed_q)


def _feasible_point(count: int, errors: list[float], hull: tuple[Interval, Interval], absolute: float,
                    squared: float) -> tuple[float, float]:
    """The S and Q closest to the given ones that the listed errors and the hull allow together: S within the hull,
    then Q within what the samples left allow at that S."""
    (s_lo, s_hi), (q_lo, q_hi) = hull
    s = min(max(absolute, s_lo), s_hi)
    if len(errors) == count:
        return s, min(max(squared, q_lo), q_hi)
    if not errors:
        low = max(q_lo, s * s / count)
        return s, min(max(squared, low), max(q_hi, low))
    listed_s, listed_q, left = sum(errors), sum(e * e for e in errors), count - len(errors)
    rest = max(s - listed_s, 0.0)
    low = max(q_lo, listed_q + rest * rest / left)
    high = max(min(q_hi, listed_q + _rest_max_squared(rest, errors[-1])), low)
    return s, min(max(squared, low), high)


def _gaps(count: int, errors: list[float], absolute: float, squared: float) -> tuple[float, list[float]]:
    """RMSE − MAE of all samples and of those left without the k largest, for k = 1 .. len(errors) (at most
    count − 1), from the totals S and Q."""
    gap = math.sqrt(squared / count) - absolute / count
    gaps = []
    for k, error in enumerate(errors[:count - 1], start=1):
        squared, absolute, left = squared - error * error, absolute - error, count - k
        gaps.append(max(math.sqrt(max(squared, 0.0) / left) - max(absolute, 0.0) / left, 0.0))
    return gap, gaps


def _halving_count(gap: float, gaps: list[float], scale: float) -> int | None:
    """The fewest largest errors whose removal first leaves at most half the gap. Removing more does not always leave
    less, so every count is checked in order. A gap is a difference of values near scale (the RMSE), so float
    arithmetic leaves it uncertain by a few units in scale's last place; within FLOAT_TOLERANCE × scale of half the
    gap counts as half, so the same errors in other units give the same count."""
    half = max(gap, 0.0) / 2 + FLOAT_TOLERANCE * scale
    return next((k for k, rest in enumerate(gaps, start=1) if rest <= half), None)


def _count_at(count: int, errors: list[float], absolute: float, squared: float) -> int | None:
    return _halving_count(*_gaps(count, errors, absolute, squared), math.sqrt(max(squared, 0.0) / count))


def _halving_range(count: int, errors: list[float], hull: tuple[Interval, Interval]) -> tuple[int | None, int | None]:
    """The halving count at the hull's easiest corner (largest S, smallest Q) and its hardest (smallest S, largest
    Q). Whether removing the k largest halves the gap only turns true as S rises and false as Q rises, so every total
    in the hull halves at k when the hardest corner does and none does when the easiest corner does not: the two
    counts are equal exactly when the count is settled."""
    (s_lo, s_hi), (q_lo, q_hi) = hull
    return _count_at(count, errors, s_hi, q_lo), _count_at(count, errors, s_lo, q_hi)


NORMAL_DRAWS, NORMAL_CAP, NORMAL_LEVEL = 1000, 500, 0.05
NEAR_LEVEL_Z = 2.576


@functools.lru_cache(maxsize=64)
def _normal_halving_counts(count: int) -> tuple[int, ...]:
    """The halving count of NORMAL_DRAWS samples of `count` absolute values of independent zero-mean normal errors
    with equal variance, drawn with a fixed seed. Above NORMAL_CAP samples they are drawn at NORMAL_CAP."""
    size = min(count, NORMAL_CAP)
    inverse, rng, counts = statistics.NormalDist().inv_cdf, random.Random(0), []
    for _ in range(NORMAL_DRAWS):
        errors = sorted((inverse(0.5 + rng.random() / 2) for _ in range(size)), reverse=True)
        counts.append(_count_at(size, errors, sum(errors), sum(e * e for e in errors)) or size)
    return tuple(counts)


def _normal_p(count: int, k: int) -> float:
    """Monte Carlo p-value of a halving count of k or fewer under normal errors, ties included:
    (1 + #{K_b ≤ k}) / (B + 1). Above NORMAL_CAP samples the counts are compared as shares of the sample."""
    draws = _normal_halving_counts(count)
    size = min(count, NORMAL_CAP)
    at_most = sum(1 for drawn in draws if drawn * count <= k * size)
    return (1 + at_most) / (len(draws) + 1)


def _near_level(p_value: float) -> bool:
    """Whether the level lies within NEAR_LEVEL_Z standard errors of a Monte Carlo p-value from NORMAL_DRAWS draws."""
    return abs(p_value - NORMAL_LEVEL) <= NEAR_LEVEL_Z * math.sqrt(p_value * (1 - p_value) / NORMAL_DRAWS)


def _lower_at(position: int, count: int, quantiles: dict[str, float]) -> float:
    """The least the error at this position (1 = largest) can be: at least floor(share × count) samples (one, for max)
    lie at or above each quantile."""
    for name, share in TIERS:
        if position <= (1 if name == "max" else math.floor(share * count)):
            return quantiles[name]
    return 0.0


def _upper_at(position: int, count: int, quantiles: dict[str, float]) -> float:
    """The most the error at this position can be: at least floor((1 − share) × count) samples lie at or below each
    quantile, and none above max."""
    return min([quantiles["max"]] + [quantiles[name] for name, share in TIERS[1:]
                                     if position > count - math.floor((1 - share) * count)])


def _position_bounds(count: int, low: dict[str, float], high: dict[str, float], errors: list[float],
                     power: int) -> Interval:
    """Bounds on the sum of the errors raised to power: the listed largest errors exactly, and each other position
    between what the quantiles allow, none above the smallest listed error. Positions are taken in runs on which the
    bounds do not change."""
    listed = len(errors)
    cuts = {listed, count, 1, *(math.floor(share * count) for _, share in TIERS[1:]),
            *(count - math.floor((1 - share) * count) for _, share in TIERS[1:])}
    edges = sorted(c for c in cuts if listed <= c <= count)
    exact = sum(e ** power for e in errors)
    lower = upper = exact
    for start, stop in itertools.pairwise(edges):
        top = _upper_at(start + 1, count, high)
        top = min(top, errors[-1]) if errors else top
        lower += (stop - start) * _lower_at(start + 1, count, low) ** power
        upper += (stop - start) * top ** power
    return lower, upper


def _consistent(count: int, quantiles: dict[str, float], totals: tuple[Interval, Interval],
                errors: list[float]) -> bool:
    """Whether the quantiles, each rounded in its own last digit, and the listed largest errors allow the totals and
    each other, and the totals allow RMSE ≥ MAE (Q ≥ S²/n)."""
    low = {name: _around(value)[0] for name, value in quantiles.items()}
    high = {name: _around(value)[1] for name, value in quantiles.items()}
    (s_lo, _), (_, q_hi) = totals
    if q_hi < s_lo * s_lo / count * (1 - FLOAT_TOLERANCE):
        return False
    tolerance = FLOAT_TOLERANCE * high["max"]
    if any(not _lower_at(j, count, low) - tolerance <= e <= _upper_at(j, count, high) + tolerance
           for j, e in enumerate(errors, start=1)):
        return False
    return all(_overlap(interval, _position_bounds(count, low, high, errors, power))
               for interval, power in zip(totals, (1, 2)))


REGRESSION_ASSUMPTION = "independent zero-mean normal errors with equal variance"
INCONSISTENT = ("; the listed errors and the recorded RMSE and MAE cannot all hold, even allowing for rounding in "
                "their last digit, so no cause is given")


def _list_need(count: int, listed: int) -> str | None:
    if listed >= min(count, MAX_LISTED):
        return None
    return f"more of the largest absolute errors under abs_error (up to {min(count, MAX_LISTED)})"


def _sums_need(count: int) -> str:
    return ("sum_abs_error and sum_squared_error (the exact sums of the absolute and squared errors) under abs_error"
            + (", or every error" if count <= MAX_LISTED else ""))


Verdict = tuple[str, str | None, str | None, str | None]


class _Checked(NamedTuple):
    """The abs_error evidence checked against the recorded RMSE and MAE. problem is "mismatch" when the totals or
    quantiles disagree with RMSE and MAE, "listed" when the listed errors leave no room for the totals, else None."""
    samples: int
    largest: list[dict[str, Any]]
    errors: list[float]
    totals: tuple[Interval, Interval] | None
    exact: bool
    hull: tuple[Interval, Interval] | None
    problem: str | None


def _check(item: dict[str, Any], rmse: float, mae: float) -> _Checked:
    count = int(item["count"])
    largest = sorted(item.get("largest", []), key=lambda e: -e["abs_error"])
    errors = [e["abs_error"] for e in largest]
    totals, exact = _totals(item, count, rmse, mae, errors)
    if totals is None or not _consistent(count, item["quantiles"], totals, errors):
        return _Checked(count, largest, errors, None, False, None, "mismatch")
    hull = _hull(count, errors, *totals) if errors else totals
    return _Checked(count, largest, errors, totals, exact, hull, None if hull else "listed")


def exact_rmse_mae(record: dict[str, Any], rmse: float, mae: float) -> tuple[float, float] | None:
    """RMSE and MAE from the record's exact error sums, or from every listed error, when they agree with the recorded
    values and the rest of the evidence; None otherwise. The recorded values are rounded, so a gap near relation_gap
    is judged on these."""
    item = record.get("evidence", {}).get("abs_error")
    if not item:
        return None
    checked = _check(item, rmse, mae)
    if checked.problem or not checked.exact or checked.totals is None:
        return None
    (absolute, _), (squared, _) = checked.totals
    return math.sqrt(squared / checked.samples), absolute / checked.samples


def _error_cause(evidence: dict[str, Any], rmse: float, mae: float) -> Verdict:
    """The evidence text, the cause, the cause_status, and what input would settle a held verdict."""
    item = evidence["abs_error"]
    q = item["quantiles"]
    checked = _check(item, rmse, mae)
    count, largest, errors, hull = checked.samples, checked.largest, checked.errors, checked.hull
    shown = (count * mae, count * rmse ** 2)
    if hull is not None:
        shown = _feasible_point(count, errors if largest else [], hull, *shown)
    variance = shown[1] / count - (shown[0] / count) ** 2
    source = " (from the exact sums)" if checked.exact else ""
    text = (f"absolute errors over {count} samples: p50 {_num(q['p50'])}, p90 {_num(q['p90'])}, p99 {_num(q['p99'])}, "
            f"max {_num(q['max'])}; RMSE² − MAE² = {_num(variance)} is their variance{source}")
    if checked.problem == "mismatch":
        return text + MISMATCH, None, "inconsistent_evidence", INCONSISTENT_NEED
    if not largest:
        return (text + "; without the largest errors, how much of the gap they cause cannot be told", None, None,
                None)
    text += "; largest: " + ", ".join(f"{e['sample']} {_num(e['abs_error'])}" for e in largest[:5])
    if hull is None:
        return text + INCONSISTENT, None, "inconsistent_evidence", INCONSISTENT_NEED
    gap, gaps = _gaps(count, errors, *shown)
    if gap <= 0:
        return text, None, None, None
    text += f"; RMSE − MAE {_short(gap)}, without the k largest: " + ", ".join(
        f"{k}: {_short(rest)}" for k, rest in enumerate(gaps, start=1))
    easiest, hardest = _halving_range(count, errors, hull)
    if easiest != hardest:
        upper = f"more than {len(gaps)}" if hardest is None else str(hardest)
        return text + (f"; with RMSE and MAE rounded in their last digit, the number of largest errors that first "
                       f"halves the gap could be anywhere from {easiest} to {upper}, so it cannot be told"), None, \
            "insufficient_evidence", _sums_need(count)
    if easiest is None:
        need = _list_need(count, len(errors))
        held = ("" if need else f"; a record lists at most {MAX_LISTED} errors, so this record cannot settle it")
        return text + (f"; removing all {len(gaps)} listed errors does not halve the gap, so how many it takes cannot "
                       f"be told from this list{held}"), None, "insufficient_evidence", need
    k = easiest
    p_value = _normal_p(count, k)
    hits = round(p_value * (NORMAL_DRAWS + 1)) - 1
    drawn = (f" (drawn at {NORMAL_CAP} and compared as a share of the sample)" if count > NORMAL_CAP else "")
    reach = (f"; removing the {k} largest first halves the gap; samples of {count} {REGRESSION_ASSUMPTION}{drawn} "
             f"needed {k} or fewer in {hits} of {NORMAL_DRAWS:,} draws (p = {p_value:.3f}, ties included)")
    if _near_level(p_value):
        reach += (f", within the simulation's error of the {NORMAL_LEVEL} level, so more draws could change the "
                  "verdict")
    if p_value > NORMAL_LEVEL:
        return text + reach + ", so the gap does not point to a few samples", None, "not_supported", None
    share = sum(e * e for e in errors[:k]) / shown[1]
    return text + reach, (f"the error is concentrated in a few samples: the {k} largest errors ({_pct(k / count)} of "
                          f"samples) make up {_pct(share)} of the squared error, and without them RMSE − MAE is "
                          f"{_short(gaps[k - 1])} instead of {_short(gap)}; check those samples' inputs and labels "
                          "(this shows concentration, not what causes it)"), "supported", None


CAUSES = {"macro_f1": _f1_cause, "box_map50_95": _ap_cause}


def explain(metric_id: str, record: dict[str, Any], first: float, second: float,
            observed: bool) -> tuple[str | None, str | None, str | None, str | None]:
    """The evidence summary for a metric_relation pair, its cause when the gap was observed and the evidence
    supports one, and, for regression, what the evidence shows about the cause and what input would settle a held
    verdict. All None without evidence."""
    evidence = record.get("evidence", {})
    if not any(kind in evidence for kind in RELATION_EVIDENCE[metric_id]):
        return None, None, None, None
    if metric_id == "mae":
        text, cause, status, need = _error_cause(evidence, first, second)
        return text, cause if observed else None, status, need
    text, cause = CAUSES[metric_id](evidence, first, second)
    return text, cause if observed else None, None, None
