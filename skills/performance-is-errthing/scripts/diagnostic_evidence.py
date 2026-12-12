"""Task rules: diagnostic evidence on evaluation records and the causes it supports (PRD §10.14).

Evidence is a breakdown from the same evaluation: per-class F1 and sample counts or a confusion matrix
(classification), AP at each IoU threshold (detection), or the absolute-error distribution (regression). A cause is
given only when the evidence agrees with the recorded metrics.
"""

from __future__ import annotations

import decimal
import functools
import math
import random
import statistics
from collections import Counter
from typing import Any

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
STATUS_NEEDS = {
    "insufficient_evidence": "more of the largest absolute errors under abs_error, every error, or RMSE and MAE "
                             "recorded with more digits",
    "inconsistent_evidence": "RMSE, MAE and abs_error taken from the same evaluation and recorded with enough digits",
}
STATUS_GUIDANCE = {
    "not_supported": "the evidence was checked and does not point to a few samples, so no cause is given",
    "insufficient_evidence": "the evidence cannot yet settle a cause; give " + STATUS_NEEDS["insufficient_evidence"],
    "inconsistent_evidence": "the evidence does not agree with the recorded metrics, so no cause is given; check "
                             "that " + STATUS_NEEDS["inconsistent_evidence"].replace("taken", "were taken")
                             .replace("and recorded", "and were recorded"),
}
RATIO_TOLERANCE = 0.005
RELATIVE_TOLERANCE = 0.01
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
    listed = [(c["name"], c["support"], c["f1"] / divisor) for c in per_class["classes"]]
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


def _totals_match(count: int, rmse: float, mae: float, errors: list[float]) -> bool:
    """With every sample listed, the listed errors must give the recorded RMSE and MAE (within rounding)."""
    if len(errors) != count:
        return True
    squared, absolute = sum(e * e for e in errors), sum(errors)
    return (abs(squared - count * rmse ** 2) <= RELATIVE_TOLERANCE * count * rmse ** 2
            and abs(absolute - count * mae) <= RELATIVE_TOLERANCE * count * mae)


FLOAT_TOLERANCE = 1e-9
GRID = 20


def _half_unit(value: float) -> float:
    """Half a unit in the last digit shown: how far a recorded value may be from what it rounds."""
    exponent = decimal.Decimal(repr(value)).as_tuple().exponent
    return 0.5 * 10.0 ** exponent if isinstance(exponent, int) else 0.0


def _totals_range(count: int, rmse: float, mae: float, errors: list[float]) -> tuple[tuple[float, float], ...]:
    """The absolute sum S and squared sum Q of all errors, as (low, high) ranges: exact when every sample is listed,
    else what the recorded MAE and RMSE allow when each may be off by half a unit in the finer of their last shown
    digits (a recorded number does not keep trailing zeros, so the coarser one may only look coarser)."""
    if len(errors) == count:
        absolute, squared = sum(errors), sum(e * e for e in errors)
        return (absolute, absolute), (squared, squared)
    unit = min(_half_unit(mae), _half_unit(rmse))
    return ((count * max(mae - unit, 0.0), count * (mae + unit)),
            (count * max(rmse - unit, 0.0) ** 2, count * (rmse + unit) ** 2))


def _feasible_totals(count: int, rmse: float, mae: float, errors: list[float]) -> list[tuple[float, float]] | None:
    """(S, Q) pairs spanning the totals that the recorded RMSE and MAE allow and the listed errors leave room for,
    the recorded ones (or the nearest that fit) first. The m samples left after the listed errors, none larger than
    the smallest listed e, have an absolute sum s and squared sum q with 0 ≤ s ≤ m·e and s²/m ≤ q ≤ min(s², e·s).
    None when no totals fit. Tolerances are relative, so a change of units does not change the result."""
    absolute, squared = _totals_range(count, rmse, mae, errors)
    if len(errors) == count:
        return [(absolute[0], squared[0])]
    listed_s, listed_q, left, last = sum(errors), sum(e * e for e in errors), count - len(errors), errors[-1]
    tol_s, tol_q = FLOAT_TOLERANCE * absolute[1], FLOAT_TOLERANCE * squared[1]
    s_lo, s_hi = max(absolute[0] - listed_s, 0.0), min(absolute[1] - listed_s, left * last)
    if s_hi < s_lo - tol_s:
        return None
    s_hi = max(s_hi, s_lo)
    q_lo, q_hi = squared[0] - listed_q, squared[1] - listed_q

    def q_range(s: float) -> tuple[float, float] | None:
        lo, hi = max(q_lo, s * s / left), min(q_hi, s * s, last * s)
        return (lo, max(lo, hi)) if lo <= hi + tol_q else None

    recorded_s = min(max(count * mae - listed_s, s_lo), s_hi)
    recorded = q_range(recorded_s)
    points = ([(recorded_s, min(max(count * rmse ** 2 - listed_q, recorded[0]), recorded[1]))] if recorded else [])
    for i in range(GRID + 1):
        s = s_lo + (s_hi - s_lo) * i / GRID
        bounds = q_range(s)
        points += [(s, q) for q in bounds] if bounds else []
    return [(s + listed_s, q + listed_q) for s, q in points] or None


def _gaps(count: int, errors: list[float], absolute: float, squared: float) -> tuple[float, list[float]]:
    """RMSE − MAE of all samples and of those left without the k largest, for k = 1 .. len(errors) (at most
    count − 1), from the totals S and Q."""
    gap = math.sqrt(squared / count) - absolute / count
    gaps = []
    for k, error in enumerate(errors[:count - 1], start=1):
        squared, absolute, left = squared - error * error, absolute - error, count - k
        gaps.append(max(math.sqrt(max(squared, 0.0) / left) - max(absolute, 0.0) / left, 0.0))
    return gap, gaps


def _halving_count(gap: float, gaps: list[float]) -> int | None:
    """The fewest largest errors whose removal first leaves at most half the gap. Removing more does not always leave
    less, so every count is checked in order."""
    return next((k for k, rest in enumerate(gaps, start=1) if rest <= gap / 2), None)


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
        counts.append(_halving_count(*_gaps(size, errors, sum(errors), sum(e * e for e in errors))) or size)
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


def _tier_bounds(count: int, quantiles: dict[str, float], power: int) -> tuple[float, float]:
    """Bounds on the sum of the errors raised to power that the quantiles allow. At least floor(share × count)
    samples (one, for max) lie at or above each quantile, and at least floor((1 − share) × count) at or below it."""
    lower, above = 0.0, 0
    for name, share in TIERS:
        at_least = max(above, 1 if name == "max" else math.floor(share * count))
        lower += (at_least - above) * quantiles[name] ** power
        above = at_least
    upper, below = 0.0, 0
    for name, share in reversed(TIERS):
        at_most = count if name == "max" else max(below, math.floor((1 - share) * count))
        upper += (at_most - below) * quantiles[name] ** power
        below = at_most
    return lower, upper


def _consistent(count: int, quantiles: dict[str, float], rmse: float, mae: float) -> bool:
    if rmse < mae * (1 - RELATIVE_TOLERANCE):
        return False
    for value, power in ((mae, 1), (rmse ** 2, 2)):
        lower, upper = _tier_bounds(count, quantiles, power)
        if count * value < lower * (1 - RELATIVE_TOLERANCE) or count * value > upper * (1 + RELATIVE_TOLERANCE):
            return False
    return True


REGRESSION_ASSUMPTION = "independent zero-mean normal errors with equal variance"


def _error_cause(evidence: dict[str, Any], rmse: float, mae: float) -> tuple[str, str | None, str | None]:
    item = evidence["abs_error"]
    q, count = item["quantiles"], item["count"]
    largest = sorted(item.get("largest", []), key=lambda e: -e["abs_error"])
    text = (f"absolute errors over {count} samples: p50 {_num(q['p50'])}, p90 {_num(q['p90'])}, p99 {_num(q['p99'])}, "
            f"max {_num(q['max'])}; RMSE² − MAE² = {_num(rmse ** 2 - mae ** 2)} is their variance")
    if not _consistent(count, q, rmse, mae):
        return text + MISMATCH, None, "inconsistent_evidence"
    if not largest:
        return text + "; without the largest errors, how much of the gap they cause cannot be told", None, None
    errors = [e["abs_error"] for e in largest]
    text += "; largest: " + ", ".join(f"{e['sample']} {_num(e['abs_error'])}" for e in largest[:5])
    points = _feasible_totals(count, rmse, mae, errors) if _totals_match(count, rmse, mae, errors) else None
    if points is None:
        return text + ("; the listed errors and the recorded RMSE and MAE cannot all hold, even allowing for rounding "
                       "to their last digit, so no cause is given"), None, "inconsistent_evidence"
    gap, gaps = _gaps(count, errors, *points[0])
    if not gap:
        return text, None, None
    text += f"; RMSE − MAE {_short(gap)}, without the k largest: " + ", ".join(
        f"{k}: {_short(rest)}" for k, rest in enumerate(gaps, start=1))
    counts = {_halving_count(*_gaps(count, errors, a, q)) for a, q in points}
    if len(counts) > 1:
        known = sorted(k for k in counts if k is not None)
        upper = f"more than {len(gaps)}" if None in counts else str(known[-1])
        return text + (f"; with RMSE and MAE rounded to their last digit, the number of largest errors that first "
                       f"halves the gap could be anywhere from {known[0]} to {upper}, so it cannot be told; list every "
                       "error or record RMSE and MAE with more digits"), None, "insufficient_evidence"
    k = counts.pop()
    if k is None:
        return text + (f"; removing all {len(gaps)} listed errors does not halve the gap, so how many it takes cannot "
                       "be told from this list"), None, "insufficient_evidence"
    p_value = _normal_p(count, k)
    hits = round(p_value * (NORMAL_DRAWS + 1)) - 1
    drawn = (f" (drawn at {NORMAL_CAP} and compared as a share of the sample)" if count > NORMAL_CAP else "")
    reach = (f"; removing the {k} largest first halves the gap; samples of {count} {REGRESSION_ASSUMPTION}{drawn} "
             f"needed {k} or fewer in {hits} of {NORMAL_DRAWS:,} draws (p = {p_value:.3f}, ties included)")
    if _near_level(p_value):
        reach += (f", within the simulation's error of the {NORMAL_LEVEL} level, so more draws could change the "
                  "verdict")
    if p_value > NORMAL_LEVEL:
        return text + reach + ", so the gap does not point to a few samples", None, "not_supported"
    share = sum(e * e for e in errors[:k]) / points[0][1]
    return text + reach, (f"the error is concentrated in a few samples: the {k} largest errors ({_pct(k / count)} of "
                          f"samples) make up {_pct(share)} of the squared error, and without them RMSE − MAE is "
                          f"{_short(gaps[k - 1])} instead of {_short(gap)}; check those samples' inputs and labels "
                          "(this shows concentration, not what causes it)"), "supported"


CAUSES = {"macro_f1": _f1_cause, "box_map50_95": _ap_cause}


def explain(metric_id: str, record: dict[str, Any], first: float, second: float,
            observed: bool) -> tuple[str | None, str | None, str | None]:
    """The evidence summary for a metric_relation pair, its cause when the gap was observed and the evidence
    supports one, and, for regression, what the evidence shows about the cause. All None without evidence."""
    evidence = record.get("evidence", {})
    if not any(kind in evidence for kind in RELATION_EVIDENCE[metric_id]):
        return None, None, None
    if metric_id == "mae":
        text, cause, status = _error_cause(evidence, first, second)
        return text, cause if observed else None, status
    text, cause = CAUSES[metric_id](evidence, first, second)
    return text, cause if observed else None, None
