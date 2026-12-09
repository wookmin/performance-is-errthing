"""Real cases for the diagnostic rules (PRD §12.6): published Detectron2 and MMDetection training logs, the VOC
scaling runs, and four 200-image VOC runs that end below their best epoch, with an independent implementation of the
rules and a check of each verdict against the evaluations that came after it. Every cut is judged by the product's own functions, and the independent implementation must agree
with them. Run `python3 tests/real_cases.py` to print the tables in docs/validation/real-cases.md."""

from __future__ import annotations

import csv
import json
import statistics
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "skills" / "performance-is-errthing" / "scripts"))

from analyze_training import CONVERGENCE_DEFAULTS, convergence_metric, read_results_csv
from evaluation_rules import _still_improving
from metric_definitions import STANDARD_DEFINITIONS

CASES = Path(__file__).parent / "fixtures" / "cases"
DELTA = 0.002
WINDOW_EVALUATIONS = 10
D2_EVALUATION_PERIOD = 5000
TOLERANCES = (0.002, 0.005, 0.01)


@dataclass(frozen=True)
class Series:
    name: str
    points: tuple[tuple[int, float], ...]
    window: int
    unit: str
    path: Path


def _zoo(path: Path) -> Series:
    points = []
    for line in path.read_text().splitlines():
        entry = json.loads(line)
        if "bbox/AP" in entry:
            points.append((entry["iteration"], entry["bbox/AP"] / 100))
        elif "coco/bbox_mAP" in entry:
            points.append((len(points) + 1, entry["coco/bbox_mAP"]))
    if path.name.startswith("d2_"):
        return Series(path.stem, tuple(points), WINDOW_EVALUATIONS * D2_EVALUATION_PERIOD, "iteration", path)
    return Series(path.stem, tuple(points), WINDOW_EVALUATIONS, "evaluation_index", path)


def _voc(path: Path, prefix: str = "voc") -> Series:
    rows = list(csv.DictReader(path.open()))
    points = tuple((int(r["epoch"]), float(r["metrics/mAP50-95(B)"])) for r in rows)
    return Series(f"{prefix}_{path.stem}", points, WINDOW_EVALUATIONS, "epoch", path)


def zoo_series() -> list[Series]:
    return [_zoo(p) for p in sorted((CASES / "zoo").glob("*.json"))]


def voc_series() -> list[Series]:
    return [_voc(p) for p in sorted((CASES / "voc").glob("*.csv"))]


def diag_series() -> list[Series]:
    """The 200-image VOC runs trained for 100 epochs, whose best epoch is among the first three."""
    return [_voc(p, "diag") for p in sorted((CASES / "diag").glob("n200_*.csv"))
            if p.stem.startswith(("n200_default", "n200_noaug"))]


OVERFIT_WINDOW = 10
LOSS_PARTS = ("box_loss", "cls_loss", "dfl_loss")
# The runs of the overfitting comparison (docs/validation/real-cases.md, section 7), by group.
OVERFIT_GROUPS = {
    "mid-training peak": ["diag/n200_lowlr3e4_s0", "diag/n200_lowlr3e4_s1"],
    "early peak": ["diag/n200_default_s0", "diag/n200_default_s1", "diag/n200_noaug_s0", "diag/n200_noaug_s1",
                   "diag/n200_lowlr_s0"],
    "dip and recovery": [f"voc/p{scale}_s{seed}" for scale in (20, 40, 60, 80, 100) for seed in (0, 1)],
    "did not learn": ["diag/n200_scratch_s0"],
}
# Runs trained after the candidate was frozen, to validate it (section 7): data size and augmentation vary.
OVERFIT_VALIDATION = [f"diag/{config}_s{seed}" for config in ("n200_lowlr3e4_aug", "p20_lowlr3e4_noaug",
                                                               "p20_lowlr3e4_aug") for seed in (0, 1)]
# The same 200 images and schedule as the mid-training peak runs, with yolo11s instead of yolo11n (section 7).
OVERFIT_LARGER_MODEL = ["diag/n200_lowlr3e4_11s_s0", "diag/n200_lowlr3e4_11s_s1"]


def _loss(row: dict[str, str], split: str) -> float:
    return sum(float(row[f"{split}/{part}"]) for part in LOSS_PARTS)


def overfitting_candidate(rows: list[dict[str, str]], gate: bool = True, window: int = OVERFIT_WINDOW,
                          delta: float = DELTA) -> bool:
    """The candidate overfitting rule frozen in section 7, on a results.csv cut. Not the report's rule."""
    values = [float(r["metrics/mAP50-95(B)"]) for r in rows]
    best = max(range(len(values)), key=lambda i: (values[i], -i))
    if len(values) - 1 - best < window or (gate and best + 1 <= window):
        return False
    peak, recent = rows[max(0, best - window // 2):best + window // 2], rows[-window:]

    def median(part: list[dict[str, str]], value: Callable[[dict[str, str]], float]) -> float:
        return statistics.median(value(r) for r in part)

    def accuracy(r: dict[str, str]) -> float:
        return float(r["metrics/mAP50-95(B)"])

    return (median(recent, accuracy) < median(peak, accuracy) - delta
            and median(recent, lambda r: _loss(r, "val")) > median(peak, lambda r: _loss(r, "val"))
            and median(recent, lambda r: _loss(r, "train")) < median(peak, lambda r: _loss(r, "train")))


@dataclass(frozen=True)
class Firings:
    cuts: int
    fired_at: tuple[int, ...]
    false_alarms: tuple[int, ...]
    at_end: bool


def overfitting_firings(name: str, rule: Callable[[list[dict[str, str]]], bool]) -> Firings:
    """A rule applied to a run cut after every epoch past the first window. A firing is a false alarm when a later
    epoch regains the best val mAP50-95 seen up to the cut."""
    rows = list(csv.DictReader((CASES / f"{name}.csv").open()))
    values = [float(r["metrics/mAP50-95(B)"]) for r in rows]
    cuts = range(OVERFIT_WINDOW + 1, len(rows) + 1)
    fired = tuple(n for n in cuts if rule(rows[:n]))
    false = tuple(n for n in fired if any(v >= max(values[:n]) for v in values[n:]))
    return Firings(len(cuts), fired, false, rule(rows))


def recovery_episodes(name: str) -> list[tuple[int, int]]:
    """(best epoch, epoch that regains it), 1-based: a best-so-far epoch after the first window, followed by at least
    a window of epochs below it, then an epoch at or above it (section 7)."""
    values = [float(r["metrics/mAP50-95(B)"]) for r in csv.DictReader((CASES / f"{name}.csv").open())]
    found: list[tuple[int, int]] = []
    start = OVERFIT_WINDOW
    while True:
        episode = None
        for b in range(start, len(values)):
            if values[b] < max(values[:b + 1]):
                continue
            later = next((i for i in range(b + 1, len(values)) if values[i] >= values[b]), None)
            if later is not None and later - b - 1 >= OVERFIT_WINDOW:
                episode = (b + 1, later + 1)
                break
        if episode is None:
            return found
        found.append(episode)
        start = episode[1] - 1


def still_improving(points: tuple[tuple[int, float], ...], window: int, delta: float = DELTA) -> bool | None:
    """PRD §10.12 still_improving on a series, written from the definition; None when it does not apply."""
    last = points[-1][0]
    inside = [v for step, v in points if step > last - window]
    before = [v for step, v in points if step <= last - window]
    if len(inside) < 2 or not before:
        return None
    half = len(inside) // 2
    rise = statistics.fmean(inside[-half:]) - statistics.fmean(inside[:half])
    return max(inside) - max(before) > delta or rise > delta


def yolo_converged(values: list[float], window: int = WINDOW_EVALUATIONS, delta: float = DELTA) -> bool:
    """PRD §6.6 on a full results.csv series, written from the definition."""
    tail = values[-window:]
    half = window // 2
    rise = sum(tail[-half:]) / half - sum(tail[:half]) / half
    return max(tail) - max(values[:-window]) <= delta and rise <= delta


def product_still_improving(series: Series, index: int) -> bool | None:
    """The product's verdict on the series cut after index: PRD §10.12 still_improving for logs, and PRD §6.6
    training_convergence (not met) for Ultralytics results.csv. None when the product does not judge."""
    if series.unit == "epoch":
        result = convergence_metric(read_results_csv(series.path)[:index + 1], "box_map50_95", CONVERGENCE_DEFAULTS, "")
        return None if result["status"] != "MEASURED" else result["value"] == "NOT_MET"
    points = [(step, value, f"e{i}") for i, (step, value) in enumerate(series.points[:index + 1])]
    declared = {"window": series.window, "unit": series.unit, "delta": DELTA}
    status = _still_improving("box_map50_95", points, series.unit, STANDARD_DEFINITIONS["box_map50_95"],
                              declared)["status"]
    return None if status == "not_applied" else status == "observed"


def reference_still_improving(series: Series, index: int) -> bool | None:
    """The same verdict from the independent implementation."""
    prefix = series.points[:index + 1]
    if series.unit != "epoch":
        return still_improving(prefix, series.window)
    values = [v for _, v in prefix]
    minimum = max(CONVERGENCE_DEFAULTS["min_epochs"], CONVERGENCE_DEFAULTS["window"] + 1)
    return None if len(values) < minimum else not yolo_converged(values)


def degraded(points: tuple[tuple[int, float], ...], tolerance: float) -> bool:
    best = max(v for _, v in points)
    return best - points[-1][1] > tolerance


def _kept_improving(points: tuple[tuple[int, float], ...], index: int, window: int) -> bool | None:
    step = points[index][0]
    if points[-1][0] < step + window:
        return None
    best = max(v for _, v in points[:index + 1])
    later = [v for s, v in points[index + 1:] if s <= step + window]
    return max(later) - best > DELTA


@dataclass(frozen=True)
class Confusion:
    true_positive: int = 0
    false_positive: int = 0
    false_negative: int = 0
    true_negative: int = 0
    missed_at: tuple[int, ...] = ()


def disagreements(series: Series) -> list[int]:
    """Cuts where the product and the independent implementation give different verdicts."""
    return [series.points[i][0] for i in range(1, len(series.points))
            if product_still_improving(series, i) != reference_still_improving(series, i)]


def against_later(series: Series) -> Confusion:
    """The product's verdict on every prefix of a series, judged by whether the next window of the real log improved
    on the prefix's best by more than DELTA."""
    tp = fp = fn = tn = 0
    missed: list[int] = []
    for index in range(1, len(series.points)):
        predicted = product_still_improving(series, index)
        actual = _kept_improving(series.points, index, series.window)
        if predicted is None or actual is None:
            continue
        if predicted and actual:
            tp += 1
        elif predicted:
            fp += 1
        elif actual:
            fn += 1
            missed.append(series.points[index][0])
        else:
            tn += 1
    return Confusion(tp, fp, fn, tn, tuple(missed))


def final_ap(series: Series) -> dict[str, float]:
    """The last evaluation's AP, AP50, and AP75 as fractions."""
    for line in reversed(series.path.read_text().splitlines()):
        entry = json.loads(line)
        if "bbox/AP" in entry:
            return {k: entry[f"bbox/{key}"] / 100 for k, key in (("ap", "AP"), ("ap50", "AP50"), ("ap75", "AP75"))}
        if "coco/bbox_mAP" in entry:
            return {k: entry[key] for k, key in (("ap", "coco/bbox_mAP"), ("ap50", "coco/bbox_mAP_50"),
                                                   ("ap75", "coco/bbox_mAP_75"))}
    raise ValueError(f"{series.name} has no evaluation")


def dips(series: Series, tolerance: float) -> tuple[int, int]:
    """Prefixes whose last value is worse than the prefix's best by more than tolerance, and how many of them the
    real log later recovered from (a later value reached that best)."""
    flagged = recovered = 0
    for index in range(1, len(series.points)):
        best = max(v for _, v in series.points[:index])
        if best - series.points[index][1] > tolerance:
            flagged += 1
            recovered += any(v >= best for _, v in series.points[index + 1:])
    return flagged, recovered


def _main() -> None:
    every = zoo_series() + voc_series() + diag_series()
    results = [against_later(s) for s in every]
    totals = [sum(getattr(r, f) for r in results)
              for f in ("true_positive", "false_positive", "false_negative", "true_negative")]
    print(f"Totals TP FP FN TN: {totals}; always answering 'still improving' would be right at "
          f"{totals[0] + totals[2]} of {sum(totals)}")
    print()
    print("| Series | Evaluations | Best | Last | TP | FP | FN | TN | Missed at |")
    print("|---|---|---|---|---|---|---|---|---|")
    for series in every:
        c = against_later(series)
        values = [v for _, v in series.points]
        print(f"| {series.name} | {len(values)} | {100 * max(values):.2f}% | {100 * values[-1]:.2f}% | "
              f"{c.true_positive} | {c.false_positive} | {c.false_negative} | {c.true_negative} | "
              f"{', '.join(map(str, c.missed_at)) or '—'} |")
    print()
    print("| Tolerance | Mid-run drops flagged | Later recovered | Runs whose last value is flagged |")
    print("|---|---|---|---|")
    for tolerance in TOLERANCES:
        counts = [dips(s, tolerance) for s in every]
        final = sum(degraded(s.points, tolerance) for s in every)
        print(f"| {100 * tolerance:.1f}pp | {sum(c[0] for c in counts)} | {sum(c[1] for c in counts)} | {final} |")


if __name__ == "__main__":
    _main()
