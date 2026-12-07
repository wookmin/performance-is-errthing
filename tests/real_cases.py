"""Real cases for the diagnostic rules (PRD §12.6): published Detectron2 and MMDetection training logs and the VOC
scaling runs, with an independent implementation of the rules and a check of each verdict against the evaluations
that came after it. Run `python3 tests/real_cases.py` to print the tables in docs/validation/real-cases.md."""

from __future__ import annotations

import csv
import json
import statistics
from dataclasses import dataclass
from pathlib import Path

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


def _zoo(path: Path) -> Series:
    points = []
    for line in path.read_text().splitlines():
        entry = json.loads(line)
        if "bbox/AP" in entry:
            points.append((entry["iteration"], entry["bbox/AP"] / 100))
        elif "coco/bbox_mAP" in entry:
            points.append((len(points) + 1, entry["coco/bbox_mAP"]))
    if path.name.startswith("d2_"):
        return Series(path.stem, tuple(points), WINDOW_EVALUATIONS * D2_EVALUATION_PERIOD, "iteration")
    return Series(path.stem, tuple(points), WINDOW_EVALUATIONS, "evaluation_index")


def _voc(path: Path) -> Series:
    rows = list(csv.DictReader(path.open()))
    points = tuple((int(r["epoch"]), float(r["metrics/mAP50-95(B)"])) for r in rows)
    return Series(f"voc_{path.stem}", points, WINDOW_EVALUATIONS, "epoch")


def zoo_series() -> list[Series]:
    return [_zoo(p) for p in sorted((CASES / "zoo").glob("*.json"))]


def voc_series() -> list[Series]:
    return [_voc(p) for p in sorted((CASES / "voc").glob("*.csv"))]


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


def against_later(series: Series) -> Confusion:
    """still_improving on every prefix of a series, judged by whether the next window of the real log improved on
    the prefix's best by more than DELTA."""
    tp = fp = fn = tn = 0
    missed: list[int] = []
    for index in range(1, len(series.points)):
        predicted = still_improving(series.points[:index + 1], series.window)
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
    every = zoo_series() + voc_series()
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
