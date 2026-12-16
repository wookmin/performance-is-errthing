"""Regression evidence: whether RMSE − MAE comes from a few large absolute errors (PRD §10.14).

Every recorded number is read as the decimal it was written as, to 12 significant digits (digits past them are float
noise from arithmetic such as a change of units), and computed exactly. The errors not listed are known only through
the quantiles, the listed errors, and the totals S (sum of absolute errors) and Q (sum of squared errors), exact when
every error or the sums are given and otherwise what the rounded RMSE and MAE allow. Together they allow a region of
(S, Q). A verdict is given only when it holds at every point of that region; what cannot be shown is held.
"""

from __future__ import annotations

import decimal
import functools
import itertools
import math
import random
import statistics
from collections.abc import Callable
from fractions import Fraction
from typing import Any, NamedTuple

from common import ConfigError, exact_decimal

MAX_LISTED = 20
TIERS = (("max", 0.0), ("p99", 0.01), ("p90", 0.1), ("p50", 0.5))
NORMAL_DRAWS, NORMAL_CAP, NORMAL_LEVEL = 1000, 500, 0.05
NEAR_LEVEL_Z = 2.576
REGRESSION_ASSUMPTION = "independent zero-mean normal errors with equal variance"
PIECE_LIMIT = 200
SEARCH_BUDGET = 400
SAMPLES_PER_PIECE = 9
DISPLAY_NOISE = 1e-12
MISMATCH = "; this does not match the recorded metrics, so no cause is given"
INCONSISTENT = ("; the listed errors and the recorded RMSE and MAE cannot all hold, even allowing for rounding in "
                "their last digit, so no cause is given")
INCONSISTENT_NEED = "RMSE, MAE and abs_error taken from the same evaluation"
ROOT_CONTEXT = decimal.Context(prec=45)
ROOT_SLACK = Fraction(1, 10 ** 38)
Interval = tuple[Fraction, Fraction]


def _half_unit(value: float) -> Fraction:
    """Half a unit in the last significant digit of a recorded value. Trailing zeros are not significant, so 9380 may
    be anything from 9375 to 9385. Zero is taken as exact."""
    if not value:
        return Fraction(0)
    exponent = decimal.Decimal(f"{value:.12g}").normalize().as_tuple().exponent
    return Fraction(1, 2) * Fraction(10) ** exponent if isinstance(exponent, int) else Fraction(0)


def _around(value: float) -> Interval:
    exact, unit = exact_decimal(value), _half_unit(value)
    return max(exact - unit, Fraction(0)), exact + unit


def _root(value: Fraction) -> Interval:
    """Rational bounds on √value, a few parts in 10³⁸ apart."""
    if value <= 0:
        return Fraction(0), Fraction(0)
    quotient = ROOT_CONTEXT.divide(decimal.Decimal(value.numerator), decimal.Decimal(value.denominator))
    root = Fraction(ROOT_CONTEXT.sqrt(quotient))
    low, high = root * (1 - ROOT_SLACK), root * (1 + ROOT_SLACK)
    if low * low > value or high * high < value:
        raise ArithmeticError("square-root bounds failed")
    return low, high


def _root_at_most(a: Fraction, b: Fraction, c: Fraction) -> bool:
    """Whether √a ≤ √b + c, exactly, for a, b ≥ 0."""
    if c < 0 and b < c * c:
        return False
    d = a - b - c * c
    if c >= 0:
        return d <= 0 or d * d <= 4 * c * c * b
    return d <= 0 and d * d >= 4 * c * c * b


def check_errors(errors: dict[str, Any], where: str) -> None:
    """Raises ConfigError when the abs_error evidence is inconsistent in itself."""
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
        if abs(exact_decimal(top) - exact_decimal(q["max"])) > min(_half_unit(top), _half_unit(q["max"])):
            raise ConfigError(f"{where}/abs_error lists largest errors whose largest is not its max")


class Run(NamedTuple):
    """Consecutive positions among the errors not listed that the quantiles bound alike."""
    size: int
    low: Fraction
    high: Fraction


class Piece(NamedTuple):
    """Part of the edge of what the errors not listed allow: s = s0 + c·t and q = q0 + c·t², for t in [t_low,
    t_high]."""
    s0: Fraction
    q0: Fraction
    c: int
    t_low: Fraction
    t_high: Fraction


def _lower_at(position: int, count: int, quantiles: dict[str, Fraction]) -> Fraction:
    for name, share in TIERS:
        if position <= (1 if name == "max" else math.floor(share * count)):
            return quantiles[name]
    return Fraction(0)


def _upper_at(position: int, count: int, quantiles: dict[str, Fraction]) -> Fraction:
    return min([quantiles["max"]] + [quantiles[name] for name, share in TIERS[1:]
                                     if position > count - math.floor((1 - share) * count)])


def _runs(count: int, listed: list[Fraction], low: dict[str, Fraction], high: dict[str, Fraction]) -> list[Run] | None:
    """The bounds of each position after the listed ones, in runs, or None when the quantiles rule out a listed error
    or leave a position no room."""
    if any(not _lower_at(j, count, low) <= e <= _upper_at(j, count, high) for j, e in enumerate(listed, start=1)):
        return None
    cuts = {len(listed), count, 1, *(math.floor(share * count) for _, share in TIERS[1:]),
            *(count - math.floor((1 - share) * count) for _, share in TIERS[1:])}
    edges = sorted(c for c in cuts if len(listed) <= c <= count)
    runs = []
    for start, stop in itertools.pairwise(edges):
        top = _upper_at(start + 1, count, high)
        top = min(top, listed[-1]) if listed else top
        bottom = _lower_at(start + 1, count, low)
        if bottom > top:
            return None
        runs.append(Run(stop - start, bottom, top))
    return runs


class Rest:
    """What the errors not listed can add up to: their sum s ranges over [lowest, highest], and for each s their
    squared sum q over [least(s), most(s)]. least spreads s as evenly as the bounds allow, most fills the largest
    positions first; both rise with s."""

    def __init__(self, runs: list[Run]) -> None:
        self.runs = [r for r in runs if r.size]
        self.lowest = sum((r.size * r.low for r in self.runs), Fraction(0))
        self.highest = sum((r.size * r.high for r in self.runs), Fraction(0))
        self.even = self._even_pieces()

    def _even_pieces(self) -> list[Piece]:
        levels = sorted({v for r in self.runs for v in (r.low, r.high)})
        pieces = []
        for start, stop in itertools.pairwise(levels):
            s0 = q0 = Fraction(0)
            free = 0
            for run in self.runs:
                if run.high <= start:
                    s0, q0 = s0 + run.size * run.high, q0 + run.size * run.high ** 2
                elif run.low >= stop:
                    s0, q0 = s0 + run.size * run.low, q0 + run.size * run.low ** 2
                else:
                    free += run.size
            if free:
                pieces.append(Piece(s0, q0, free, start, stop))
        return pieces

    def least(self, s: Fraction) -> Fraction:
        for piece in self.even:
            if piece.s0 + piece.c * piece.t_low <= s <= piece.s0 + piece.c * piece.t_high:
                t = (s - piece.s0) / piece.c
                return piece.q0 + piece.c * t * t
        return sum((r.size * (r.high if s >= self.highest else r.low) ** 2 for r in self.runs), Fraction(0))

    def _filled(self, index: int, filled: int) -> Piece:
        """The piece on which position `filled` + 1 of run `index` rises, those before it at their highest and those
        after at their lowest."""
        s0 = q0 = Fraction(0)
        for position, run in enumerate(self.runs):
            if position < index:
                s0, q0 = s0 + run.size * run.high, q0 + run.size * run.high ** 2
            elif position > index:
                s0, q0 = s0 + run.size * run.low, q0 + run.size * run.low ** 2
        run = self.runs[index]
        s0 += filled * run.high + (run.size - filled - 1) * run.low
        q0 += filled * run.high ** 2 + (run.size - filled - 1) * run.low ** 2
        return Piece(s0, q0, 1, run.low, run.high)

    def _spans(self, s_low: Fraction, s_high: Fraction) -> list[tuple[int, int, int]]:
        """For each run, the first and last filling pieces that meet [s_low, s_high]."""
        spans = []
        for index, run in enumerate(self.runs):
            if run.high == run.low:
                continue
            start = self._filled(index, 0).s0 + run.low
            step = run.high - run.low
            first = max(0, math.floor((s_low - start) / step))
            last = min(run.size - 1, math.ceil((s_high - start) / step) - 1)
            if last >= first:
                spans.append((index, first, last))
        return spans

    def most(self, s: Fraction) -> Fraction:
        for index, run in enumerate(self.runs):
            if run.high == run.low:
                continue
            start = self._filled(index, 0).s0 + run.low
            if start <= s <= start + run.size * (run.high - run.low):
                filled = min(run.size - 1, math.floor((s - start) / (run.high - run.low)))
                piece = self._filled(index, filled)
                t = s - piece.s0
                return piece.q0 + t * t
        return self.least(s)

    def full_pieces(self, s_low: Fraction, s_high: Fraction) -> list[Piece] | None:
        """The filling pieces that meet [s_low, s_high] in order of s, or None when there are more than
        PIECE_LIMIT."""
        spans = self._spans(s_low, s_high)
        if sum(last - first + 1 for _, first, last in spans) > PIECE_LIMIT:
            return None
        return [self._filled(i, f) for i, first, last in spans for f in range(first, last + 1)]

    def sample_full_pieces(self, s_low: Fraction, s_high: Fraction, wanted: int) -> list[Piece]:
        """About `wanted` filling pieces spread evenly over those that meet [s_low, s_high], ends included."""
        spans = self._spans(s_low, s_high)
        per_run = max(2, wanted // max(len(spans), 1))
        chosen = []
        for index, first, last in spans:
            picks = sorted({first + (last - first) * i // (per_run - 1) for i in range(per_run)})
            chosen += [self._filled(index, f) for f in picks]
        return chosen


def _invert(pieces: list[Piece], q: Fraction) -> Interval | None:
    """Bounds on the s at which the pieces, in order of s, first reach squared sum q; None when none does."""
    for piece in pieces:
        if piece.q0 + piece.c * piece.t_low ** 2 <= q <= piece.q0 + piece.c * piece.t_high ** 2:
            low, high = _root((q - piece.q0) / piece.c)
            low, high = max(low, piece.t_low), min(high, piece.t_high)
            return piece.s0 + piece.c * low, piece.s0 + piece.c * high
    return None


class Region(NamedTuple):
    """The totals the evidence allows. listed are the listed errors, largest first; s and q are the sum and squared
    sum of the rest; point is set when the totals are exact."""
    samples: int
    listed: list[Fraction]
    rest: Rest
    s_box: Interval
    q_box: Interval
    point: tuple[Fraction, Fraction] | None
    s_outer: Interval
    s_inner: Interval


def _s_limits(rest: Rest, s_box: Interval, q_box: Interval) -> tuple[Interval, Interval] | None:
    """Outer and inner bounds on the sums s at which some squared sum fits: s within [lowest, highest] and the box,
    least(s) ≤ q_high and most(s) ≥ q_low. None when no s fits."""
    (s_lo, s_hi), (q_lo, q_hi) = s_box, q_box
    low, high = max(rest.lowest, s_lo), min(rest.highest, s_hi)
    if low > high or q_hi < rest.least(rest.lowest) or q_lo > rest.most(rest.highest):
        return None
    start = (rest.lowest, rest.lowest) if q_lo <= rest.most(rest.lowest) else _invert(
        rest.full_pieces(rest.lowest, rest.highest) or _crossing(rest, q_lo), q_lo)
    end = (rest.highest, rest.highest) if q_hi >= rest.least(rest.highest) else _invert(rest.even, q_hi)
    if start is None or end is None:
        return None
    outer = max(low, start[0]), min(high, end[1])
    inner = max(low, start[1]), min(high, end[0])
    if outer[0] > outer[1]:
        return None
    return outer, inner


def _crossing(rest: Rest, q: Fraction) -> list[Piece]:
    """The filling piece on which most(s) reaches q, found by bisection on s."""
    low, high = rest.lowest, rest.highest
    for _ in range(200):
        middle = (low + high) / 2
        if rest.most(middle) < q:
            low = middle
        else:
            high = middle
        pieces = rest.full_pieces(low, high)
        if pieces is not None and len(pieces) <= 2:
            return pieces
    return rest.full_pieces(low, high) or []


def region(count: int, listed: list[Fraction], quantiles: dict[str, float], totals: tuple[Interval, Interval],
           exact: bool) -> Region | None:
    """The totals that fit the quantiles (each rounded in its last digit), the listed errors and the given totals
    together, or None when none does."""
    low = {name: _around(value)[0] for name, value in quantiles.items()}
    high = {name: _around(value)[1] for name, value in quantiles.items()}
    runs = _runs(count, listed, low, high)
    if runs is None:
        return None
    rest = Rest(runs)
    listed_s, listed_q = sum(listed, Fraction(0)), sum((e * e for e in listed), Fraction(0))
    (s_lo, s_hi), (q_lo, q_hi) = totals
    s_box, q_box = (s_lo - listed_s, s_hi - listed_s), (q_lo - listed_q, q_hi - listed_q)
    if exact:
        s, q = s_box[0], q_box[0]
        if not (rest.lowest <= s <= rest.highest and rest.least(s) <= q <= rest.most(s)):
            return None
        return Region(count, listed, rest, s_box, q_box, (s, q), (s, s), (s, s))
    limits = _s_limits(rest, s_box, q_box)
    if limits is None:
        return None
    return Region(count, listed, rest, s_box, q_box, None, *limits)


def _clip(piece: Piece, region_: Region) -> tuple[Interval, Interval] | None:
    """Outer and inner bounds on the t of a piece within the region's sums and squared sums."""
    (q_lo, q_hi), c = region_.q_box, piece.c
    from_q_low, from_q_high = _root(max(q_lo - piece.q0, Fraction(0)) / c), _root(max(q_hi - piece.q0, Fraction(0)) / c)
    outer = (max(piece.t_low, (region_.s_outer[0] - piece.s0) / c, from_q_low[0]),
             min(piece.t_high, (region_.s_outer[1] - piece.s0) / c, from_q_high[1]))
    inner = (max(piece.t_low, (region_.s_inner[0] - piece.s0) / c, from_q_low[1]),
             min(piece.t_high, (region_.s_inner[1] - piece.s0) / c, from_q_high[0]))
    if q_hi < piece.q0 or outer[0] > outer[1]:
        return None
    return outer, inner


def _edges(region_: Region) -> tuple[list[tuple[Piece, Interval, Interval]], list[tuple[Fraction, Fraction]],
                                     list[tuple[Piece, Interval, Interval]] | None, list[tuple[Fraction, Fraction]]]:
    """Where a quantity that falls as S rises and rises as Q rises can be lowest (the lower edge: pieces of least(s)
    and the point where the box's lowest q meets the largest s) and highest (the upper edge: pieces of most(s) and the
    point where the box's highest q meets the smallest s). The upper pieces are None when there are too many."""
    rest, (q_lo, q_hi) = region_.rest, region_.q_box
    s_first, s_last = region_.s_inner[0], region_.s_inner[1]
    lower_points = [(s_last, max(q_lo, rest.least(s_last)))] if s_last == region_.s_outer[1] else []
    upper_points = [(s_first, min(q_hi, rest.most(s_first)))] if s_first == region_.s_outer[0] else []
    lower = [(p, *clipped) for p in rest.even if (clipped := _clip(p, region_))]
    full = rest.full_pieces(region_.s_outer[0], region_.s_outer[1])
    upper = None if full is None else [(p, *clipped) for p in full if (clipped := _clip(p, region_))]
    return lower, lower_points, upper, upper_points


class Halving:
    """Whether removing the k largest listed errors leaves at most half of RMSE − MAE, at totals S and Q. With
    r = √(Q_k/m) − S_k/m for the m errors left and g = √(Q/n) − S/n, it holds when r ≤ g/2; r − g/2 falls as S rises
    and rises as Q rises."""

    def __init__(self, region_: Region, k: int) -> None:
        self.n, self.m = region_.samples, region_.samples - k
        self.listed_s = sum(region_.listed, Fraction(0))
        self.listed_q = sum((e * e for e in region_.listed), Fraction(0))
        self.top_s = sum(region_.listed[:k], Fraction(0))
        self.top_q = sum((e * e for e in region_.listed[:k]), Fraction(0))

    def holds(self, s: Fraction, q: Fraction) -> bool:
        total_s, total_q = self.listed_s + s, self.listed_q + q
        return _root_at_most((total_q - self.top_q) / self.m, total_q / (4 * self.n),
                             (total_s - self.top_s) / self.m - total_s / (2 * self.n))

    def bounds(self, piece: Piece, u: Fraction, v: Fraction) -> Interval:
        """Bounds on r − g/2 for t in [u, v] (0 ≤ u ≤ v) along the piece."""
        def parts(t: Fraction) -> tuple[Interval, Interval, Fraction]:
            s, q = self.listed_s + piece.s0 + piece.c * t, self.listed_q + piece.q0 + piece.c * t * t
            return (_root((q - self.top_q) / self.m), _root(q / (4 * self.n)),
                    -(s - self.top_s) / self.m + s / (2 * self.n))
        (left_low, _), (half_low, _), linear_u = parts(u)
        (_, left_high), (_, half_high), linear_v = parts(v)
        return left_low - half_high + linear_v, left_high - half_low + linear_u


def _search(halving: Halving, piece: Piece, outer: Interval, inner: Interval, want: bool) -> bool | None:
    """Whether some t of the piece within its bounds makes halving hold (want True) or fail (want False): True when
    a point inside the inner bounds shows it, False when the bounds rule it out over the outer ones, None when the
    budget runs out first."""
    def point(t: Fraction) -> bool:
        return halving.holds(piece.s0 + piece.c * t, piece.q0 + piece.c * t * t) == want
    if inner[0] <= inner[1] and (point(inner[0]) or point(inner[1])):
        return True
    stack = [outer]
    for _ in range(SEARCH_BUDGET):
        if not stack:
            return False
        u, v = stack.pop()
        low, high = halving.bounds(piece, u, v)
        if (want and low > 0) or (not want and high <= 0):
            continue
        middle = (u + v) / 2
        if inner[0] <= middle <= inner[1] and point(middle):
            return True
        stack += [(u, middle), (middle, v)]
    return False if not stack else None


def _any(region_: Region, k: int, want: bool) -> bool | None:
    """Whether some total in the region makes removing the k largest halve the gap (want True) or not (want False)."""
    halving = Halving(region_, k)
    if region_.point is not None:
        return halving.holds(*region_.point) == want
    lower, lower_points, upper, upper_points = _edges(region_)
    pieces, points = (lower, lower_points) if want else (upper, upper_points)
    if any(halving.holds(s, q) == want for s, q in points):
        return True
    if pieces is None:
        corner = (region_.s_outer[0], min(region_.q_box[1], region_.rest.most(region_.s_outer[1])))
        if halving.holds(*corner):
            return False
        sampled = region_.rest.sample_full_pieces(region_.s_outer[0], region_.s_outer[1], 50)
        pieces = [(p, *clipped) for p in sampled if (clipped := _clip(p, region_))]
        return True if any(_search(halving, p, o, i, want) for p, o, i in pieces) else None
    found = [_search(halving, p, o, i, want) for p, o, i in pieces]
    return True if any(found) else None if None in found else False


class Count(NamedTuple):
    """The halving count over the region: settled when easiest equals hardest; unknown when the search could not
    tell."""
    easiest: int | None
    hardest: int | None
    unknown: bool


def halving_count(region_: Region) -> Count:
    """The fewest largest errors whose removal leaves at most half the gap at some total (easiest) and at every
    total (hardest)."""
    limit = min(len(region_.listed), region_.samples - 1)
    easiest = None
    for k in range(1, limit + 1):
        some = _any(region_, k, True)
        if some is None:
            return Count(None, None, True)
        if some:
            easiest = k
            break
    if easiest is None:
        return Count(None, None, False)
    for k in range(easiest, limit + 1):
        failing = _any(region_, k, False)
        if failing is None:
            return Count(easiest, None, True)
        if not failing:
            return Count(easiest, k, False)
    return Count(easiest, None, False)


def _samples(region_: Region) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Totals on the region's lower and upper edges, as floats, for showing ranges."""
    if region_.point is not None:
        s, q = region_.point
        point = [(float(sum(region_.listed) + s), float(sum(e * e for e in region_.listed) + q))]
        return point, point
    lower, lower_points, upper, upper_points = _edges(region_)
    if upper is None:
        sampled = region_.rest.sample_full_pieces(region_.s_outer[0], region_.s_outer[1], 50)
        upper = [(p, *clipped) for p in sampled if (clipped := _clip(p, region_))]
    listed_s, listed_q = float(sum(region_.listed)), float(sum(e * e for e in region_.listed))

    def along(pieces: list[tuple[Piece, Interval, Interval]], points: list[tuple[Fraction, Fraction]]
              ) -> list[tuple[float, float]]:
        found = [(listed_s + float(s), listed_q + float(q)) for s, q in points]
        for piece, outer, inner in pieces:
            low, high = (inner if inner[0] <= inner[1] else outer)
            for i in range(SAMPLES_PER_PIECE):
                t = float(low + (high - low) * Fraction(i, SAMPLES_PER_PIECE - 1))
                found.append((listed_s + float(piece.s0) + piece.c * t,
                              listed_q + float(piece.q0) + piece.c * t * t))
        return found
    return along(lower, lower_points), along(upper, upper_points)


def spread(region_: Region, quantity: Callable[[float, float], float]) -> tuple[float, float]:
    """The lowest and highest of a quantity that falls as S rises and rises as Q rises, over the region."""
    lower, upper = _samples(region_)
    return min(quantity(s, q) for s, q in lower), max(quantity(s, q) for s, q in upper)


def gap_at(count: int, listed: list[float], k: int) -> Callable[[float, float], float]:
    """RMSE − MAE of the errors left without the k largest, at totals S and Q."""
    top_s, top_q, left = sum(listed[:k]), sum(e * e for e in listed[:k]), count - k

    def gap(s: float, q: float) -> float:
        root, mean = math.sqrt(max(q - top_q, 0.0) / left), max(s - top_s, 0.0) / left
        return 0.0 if root - mean <= DISPLAY_NOISE * root else root - mean
    return gap


def _float_count(errors: list[float]) -> int:
    """The halving count of a sample known exactly, in floats, for the normal benchmark."""
    size = len(errors)
    s, q = sum(errors), sum(e * e for e in errors)
    half = max(math.sqrt(q / size) - s / size, 0.0) / 2
    for k, error in enumerate(errors[:size - 1], start=1):
        s, q = s - error, q - error * error
        if max(math.sqrt(max(q, 0.0) / (size - k)) - max(s, 0.0) / (size - k), 0.0) <= half:
            return k
    return size


@functools.lru_cache(maxsize=64)
def _normal_halving_counts(count: int) -> tuple[int, ...]:
    """The halving count of NORMAL_DRAWS samples of `count` absolute values of independent zero-mean normal errors
    with equal variance, drawn with a fixed seed. Above NORMAL_CAP samples they are drawn at NORMAL_CAP."""
    size = min(count, NORMAL_CAP)
    inverse, rng = statistics.NormalDist().inv_cdf, random.Random(0)
    return tuple(_float_count(sorted((inverse(0.5 + rng.random() / 2) for _ in range(size)), reverse=True))
                 for _ in range(NORMAL_DRAWS))


def normal_p(count: int, k: int) -> float:
    """Monte Carlo p-value of a halving count of k or fewer under normal errors, ties included:
    (1 + #{K_b ≤ k}) / (B + 1). Above NORMAL_CAP samples the counts are compared as shares of the sample."""
    draws = _normal_halving_counts(count)
    size = min(count, NORMAL_CAP)
    at_most = sum(1 for drawn in draws if drawn * count <= k * size)
    return (1 + at_most) / (len(draws) + 1)


def near_level(p_value: float) -> bool:
    """Whether the level lies within NEAR_LEVEL_Z standard errors of a Monte Carlo p-value from NORMAL_DRAWS draws."""
    return abs(p_value - NORMAL_LEVEL) <= NEAR_LEVEL_Z * math.sqrt(p_value * (1 - p_value) / NORMAL_DRAWS)


def _totals(item: dict[str, Any], count: int, rmse: float, mae: float,
            listed: list[Fraction]) -> tuple[tuple[Interval, Interval] | None, bool]:
    """The S and Q ranges, and whether they are exact: from every error when all are listed, else from the sums when
    given, else what the recorded RMSE and MAE allow. None when the sources do not agree."""
    (a_lo, a_hi), (r_lo, r_hi) = _around(mae), _around(rmse)
    sources = [((count * a_lo, count * a_hi), (count * r_lo ** 2, count * r_hi ** 2))]
    exact = None
    if "sum_abs_error" in item:
        s, q = exact_decimal(item["sum_abs_error"]), exact_decimal(item["sum_squared_error"])
        exact = (s, s), (q, q)
        sources.append(exact)
    if len(listed) == count:
        s, q = sum(listed, Fraction(0)), sum((e * e for e in listed), Fraction(0))
        exact = (s, s), (q, q)
        sources.append(exact)
    if not all(a[i][0] <= b[i][1] for i in (0, 1) for a in sources for b in sources):
        return None, False
    if exact is None:
        return sources[0], False
    return exact, True


class Checked(NamedTuple):
    """abs_error evidence checked against the recorded RMSE and MAE. problem is "mismatch" when the totals disagree
    with RMSE, MAE or the quantiles, "listed" when the listed errors leave no room for the totals, else None."""
    samples: int
    largest: list[dict[str, Any]]
    listed: list[Fraction]
    region: Region | None
    exact: bool
    problem: str | None


def check(item: dict[str, Any], rmse: float, mae: float) -> Checked:
    count = int(item["count"])
    largest = sorted(item.get("largest", []), key=lambda e: -e["abs_error"])
    listed = sorted((exact_decimal(e["abs_error"]) for e in largest), reverse=True)
    totals, exact = _totals(item, count, rmse, mae, listed)
    if totals is None or region(count, [], item["quantiles"], totals, exact) is None:
        return Checked(count, largest, listed, None, False, "mismatch")
    found = region(count, listed, item["quantiles"], totals, exact)
    return Checked(count, largest, listed, found, exact, None if found else "listed")


def exact_relation(record: dict[str, Any], rmse: float, mae: float, gap: float) -> tuple[float, float, bool] | None:
    """RMSE and MAE from exact sums or every error, and whether RMSE − MAE exceeds gap, decided exactly; None
    without such evidence or when it disagrees with the record."""
    item = record.get("evidence", {}).get("abs_error")
    if not item:
        return None
    checked = check(item, rmse, mae)
    if checked.problem or not checked.exact or checked.region is None or checked.region.point is None:
        return None
    s, q = checked.region.point
    total_s = s + sum(checked.listed, Fraction(0))
    total_q = q + sum((e * e for e in checked.listed), Fraction(0))
    n, threshold = checked.samples, total_s / checked.samples + exact_decimal(gap)
    observed = threshold < 0 or total_q / n > threshold * threshold
    return math.sqrt(total_q / n), float(total_s / n), observed


def _short(value: float) -> str:
    return f"{value:.3g}"


def _num(value: float) -> str:
    return f"{round(value, 6):g}"


def _pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def _span(low: float, high: float, show: Callable[[float], str] = _short) -> str:
    return show(low) if show(low) == show(high) else f"{show(low)}–{show(high)}"


def _list_need(count: int, listed: int) -> str | None:
    if listed >= min(count, MAX_LISTED):
        return None
    return f"more of the largest absolute errors under abs_error (up to {min(count, MAX_LISTED)})"


def _sums_need(count: int) -> str:
    return ("sum_abs_error and sum_squared_error (the exact sums of the absolute and squared errors) under abs_error"
            + (", or every error" if count <= MAX_LISTED else ""))


Verdict = tuple[str, str | None, str | None, str | None]


def _variance(checked: Checked, rmse: float, mae: float) -> str:
    count = checked.samples
    if checked.region is None:
        return f"{_num(rmse ** 2 - mae ** 2)} is their variance"
    low, high = spread(checked.region, lambda s, q: q / count - (s / count) ** 2)
    if checked.region.point is not None:
        return f"{_num(low)} is their variance (from the exact sums)"
    return f"{_span(low, high)} is their variance"


def _held(text: str, count: Count, checked: Checked, gaps: int) -> Verdict:
    if count.unknown:
        return text + ("; the number of largest errors that first halves the gap could not be settled from these "
                       "totals"), None, "insufficient_evidence", _sums_need(checked.samples)
    if count.easiest is None:
        need = _list_need(checked.samples, len(checked.listed))
        held = "" if need else f"; a record lists at most {MAX_LISTED} errors, so this record cannot settle it"
        return text + (f"; removing all {gaps} listed errors does not halve the gap, so how many it takes cannot be "
                       f"told from this list{held}"), None, "insufficient_evidence", need
    upper = f"more than {gaps}" if count.hardest is None else str(count.hardest)
    return text + (f"; with RMSE and MAE rounded in their last digit, the number of largest errors that first halves "
                   f"the gap could be anywhere from {count.easiest} to {upper}, so it cannot be told"), None, \
        "insufficient_evidence", _sums_need(checked.samples)


def error_cause(evidence: dict[str, Any], rmse: float, mae: float) -> Verdict:
    """The evidence text, the cause, the cause_status, and what input would settle a held verdict."""
    item = evidence["abs_error"]
    q = item["quantiles"]
    checked = check(item, rmse, mae)
    count, largest = checked.samples, checked.largest
    text = (f"absolute errors over {count} samples: p50 {_num(q['p50'])}, p90 {_num(q['p90'])}, p99 {_num(q['p99'])}, "
            f"max {_num(q['max'])}; RMSE² − MAE² = {_variance(checked, rmse, mae)}")
    if checked.problem == "mismatch":
        return text + MISMATCH, None, "inconsistent_evidence", INCONSISTENT_NEED
    if not largest:
        return (text + "; without the largest errors, how much of the gap they cause cannot be told", None, None,
                None)
    text += "; largest: " + ", ".join(f"{e['sample']} {_num(e['abs_error'])}" for e in largest[:5])
    region_ = checked.region
    if region_ is None:
        return text + INCONSISTENT, None, "inconsistent_evidence", INCONSISTENT_NEED
    listed = [float(e) for e in checked.listed]
    limit = min(len(listed), count - 1)
    gap = spread(region_, gap_at(count, listed, 0))
    if gap[1] <= 0:
        return text, None, None, None
    rests = [spread(region_, gap_at(count, listed, k)) for k in range(1, limit + 1)]
    text += f"; RMSE − MAE {_span(*gap)}, without the k largest: " + ", ".join(
        f"{k}: {_span(*rest)}" for k, rest in enumerate(rests, start=1))
    found = halving_count(region_)
    if found.unknown or found.easiest is None or found.easiest != found.hardest:
        return _held(text, found, checked, limit)
    k = found.easiest
    p_value = normal_p(count, k)
    hits = round(p_value * (NORMAL_DRAWS + 1)) - 1
    drawn = f" (drawn at {NORMAL_CAP} and compared as a share of the sample)" if count > NORMAL_CAP else ""
    reach = (f"; removing the {k} largest first halves the gap; samples of {count} {REGRESSION_ASSUMPTION}{drawn} "
             f"needed {k} or fewer in {hits} of {NORMAL_DRAWS:,} draws (p = {p_value:.3f}, ties included)")
    if near_level(p_value):
        reach += (f", within the simulation's error of the {NORMAL_LEVEL} level, so more draws could change the "
                  "verdict")
    if p_value > NORMAL_LEVEL:
        return text + reach + ", so the gap does not point to a few samples", None, "not_supported", None
    top = sum(e * e for e in listed[:k])
    share = spread(region_, lambda s, q_: -top / q_)
    return text + reach, (f"the error is concentrated in a few samples: the {k} largest errors ({_pct(k / count)} of "
                          f"samples) make up {_span(-share[1], -share[0], _pct)} of the squared error, and without "
                          f"them RMSE − MAE is {_span(*rests[k - 1])} instead of {_span(*gap)}; check those samples' "
                          "inputs and labels (this shows concentration, not what causes it)"), "supported", None
