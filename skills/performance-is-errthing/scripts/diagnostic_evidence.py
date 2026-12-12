"""Task rules: diagnostic evidence on evaluation records and the causes it supports (PRD §10.14).

Evidence is a breakdown from the same evaluation: per-class F1 and sample counts or a confusion matrix
(classification), AP at each IoU threshold (detection), or the absolute-error distribution (regression). A cause is
given only when the evidence agrees with the recorded metrics.
"""

from __future__ import annotations

import heapq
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


def _without_largest(count: int, rmse: float, mae: float, largest: list[dict[str, Any]]) -> float | None:
    """RMSE − MAE of the samples left after removing the largest errors, or None if the totals contradict them.
    When every sample is listed, the listed errors must give RMSE and MAE themselves."""
    errors = [e["abs_error"] for e in largest]
    rest = count - len(errors)
    squared = count * rmse ** 2 - sum(e ** 2 for e in errors)
    absolute = count * mae - sum(errors)
    if squared < -RELATIVE_TOLERANCE * count * rmse ** 2 or absolute < -RELATIVE_TOLERANCE * count * mae:
        return None
    if not rest:
        exact = (abs(squared) <= RELATIVE_TOLERANCE * count * rmse ** 2
                 and abs(absolute) <= RELATIVE_TOLERANCE * count * mae)
        return 0.0 if exact else None
    rest_rmse, rest_mae = math.sqrt(max(squared, 0.0) / rest), max(absolute, 0.0) / rest
    return None if rest_mae > rest_rmse * (1 + RELATIVE_TOLERANCE) else rest_rmse - rest_mae


NORMAL_DRAWS, NORMAL_CAP, NORMAL_QUANTILE = 1000, 500, 0.05


def _normal_rest_quantile(count: int, listed: int) -> float:
    """The 5% quantile, over samples of `count` normally distributed absolute errors, of the share of RMSE − MAE left
    when the `listed` largest are removed. Drawn with a fixed seed. Above NORMAL_CAP samples it is drawn at NORMAL_CAP
    with the same share listed, which spreads wider and so gives the cause less often."""
    draws_of, removed = count, listed
    if count > NORMAL_CAP:
        draws_of, removed = NORMAL_CAP, max(1, round(listed * NORMAL_CAP / count))
    inverse, rng, shares = statistics.NormalDist().inv_cdf, random.Random(0), []
    for _ in range(NORMAL_DRAWS):
        errors = [inverse(0.5 + rng.random() / 2) for _ in range(draws_of)]
        top = heapq.nlargest(removed, errors)
        total, squares = sum(errors), sum(e * e for e in errors)
        rest, rest_squares, kept = total - sum(top), squares - sum(e * e for e in top), draws_of - removed
        gap = math.sqrt(squares / draws_of) - total / draws_of
        shares.append((math.sqrt(max(rest_squares, 0.0) / kept) - rest / kept) / gap)
    shares.sort()
    return shares[int(NORMAL_QUANTILE * NORMAL_DRAWS)]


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


def _error_cause(evidence: dict[str, Any], rmse: float, mae: float) -> tuple[str, str | None]:
    item = evidence["abs_error"]
    q, count, largest = item["quantiles"], item["count"], item.get("largest", [])
    text = (f"absolute errors over {count} samples: p50 {_num(q['p50'])}, p90 {_num(q['p90'])}, p99 {_num(q['p99'])}, "
            f"max {_num(q['max'])}; RMSE² − MAE² = {_num(rmse ** 2 - mae ** 2)} is their variance")
    if not _consistent(count, q, rmse, mae):
        return text + MISMATCH, None
    if not largest:
        return text + "; without the largest errors, how much of the gap they cause cannot be told", None
    text += "; largest: " + ", ".join(f"{e['sample']} {_num(e['abs_error'])}" for e in largest[:5])
    rest_gap = _without_largest(count, rmse, mae, largest)
    if rest_gap is None:
        return text + MISMATCH, None
    if not rmse:
        return text, None
    gap, listed = rmse - mae, len(largest)
    few = min(listed, (count - 1) // 2)
    if not few:
        return text + (f"; the {listed} largest errors are {_pct(listed / count)} of samples, not a few, so whether a "
                       "few samples cause the gap cannot be told"), None
    group = largest[:few]
    rest_gap = _without_largest(count, rmse, mae, group)
    assert rest_gap is not None
    if rest_gap < 0:
        return text + (f"; without the {few} largest errors, RMSE − MAE comes out below zero, so the recorded RMSE "
                       "and MAE are too coarse to tell how much of the gap the largest errors cause"), None
    judged = (f"; the {few} largest are judged, since all {listed} listed are {_pct(listed / count)} of samples, "
              "not a few" if few < listed else "")
    if gap - rest_gap < rest_gap:
        return text + (f"{judged}; without the {few} largest errors, RMSE − MAE would still be {_short(rest_gap)} of "
                       f"{_short(gap)}, so they do not explain the gap"), None
    text += f"{judged}; without the {few} largest errors, RMSE − MAE would be {_short(rest_gap)}"
    normal_gap = gap * _normal_rest_quantile(count, few)
    if rest_gap >= normal_gap:
        return text + (f" of {_short(gap)}, but in 95% of samples of {count} normally distributed errors, removing the "
                       f"{few} largest leaves more than {_short(normal_gap)}, so they do not explain the gap"), None
    share = sum(e["abs_error"] ** 2 for e in group) / (count * rmse ** 2)
    return text, (f"a few samples have large errors: the {few} largest errors ({_pct(few / count)} of samples) make "
                  f"up {_pct(share)} of the squared error, and without them RMSE − MAE would be {_short(rest_gap)} "
                  f"instead of {_short(gap)}")


CAUSES = {"macro_f1": _f1_cause, "box_map50_95": _ap_cause, "mae": _error_cause}


def explain(metric_id: str, record: dict[str, Any], first: float, second: float,
            observed: bool) -> tuple[str | None, str | None]:
    """The evidence summary for a metric_relation pair, and its cause when the gap was observed and the evidence
    agrees with the recorded metrics. Both are None when the record has no evidence for the pair."""
    evidence = record.get("evidence", {})
    if not any(kind in evidence for kind in RELATION_EVIDENCE[metric_id]):
        return None, None
    text, cause = CAUSES[metric_id](evidence, first, second)
    return text, cause if observed else None
