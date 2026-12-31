"""Regression evidence: whether RMSE − MAE comes from a few large absolute errors (PRD §10.14).

Every recorded number is read as the decimal it was written as, to 12 significant digits, and taken as accurate to
half a unit in its last significant digit or to the floating-point error of the arithmetic that produced it, whichever
is larger. Listed errors are exact. The errors not listed are known only through the quantiles, the listed errors, and
the totals S (sum of absolute errors) and Q (sum of squared errors), a single point when every error is listed and
otherwise what the sums or the RMSE and MAE allow. Together they allow a region of (S, Q). A verdict is given only when
it holds at every point of that region; what cannot be shown is held. Values are shifted by a power of ten so that
none overflows, and computed exactly with fractions.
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
REST_NOISE = 1e-12
MISMATCH = "; this does not match the recorded metrics, so no cause is given"
INCONSISTENT = ("; the listed errors and the recorded RMSE and MAE cannot all hold, even allowing for rounding in "
                "their last digit, so no cause is given")
INCONSISTENT_NEED = "RMSE, MAE and abs_error taken from the same evaluation"
ROOT_CONTEXT = decimal.Context(prec=45)
ROOT_SLACK = Fraction(1, 10 ** 38)
FLOAT64_RELATIVE = Fraction(1, 10 ** 9)
FLOAT32_RELATIVE = Fraction(1, 10 ** 5)
FLOAT32_UNIT = 2 ** 24
DECLARE_FLOAT64 = "sum_precision: float64 under abs_error, if the sums were added up in float64"
Interval = tuple[Fraction, Fraction]
Bound = tuple[Fraction, Fraction | None]


def _half_unit(value: float) -> Fraction:
    """Half a unit in the last significant digit of a nonzero recorded value. Trailing zeros are not significant, so
    9380 may be anything from 9375 to 9385."""
    exponent = decimal.Decimal(f"{value:.12g}").normalize().as_tuple().exponent
    return Fraction(1, 2) * Fraction(10) ** exponent if isinstance(exponent, int) else Fraction(0)


def _float_error(value: float, relative: Fraction) -> Fraction:
    """The floating-point error of the arithmetic that produced a value, as a share of it."""
    return relative * abs(exact_decimal(value))


def _width(value: float, relative: Fraction) -> Fraction:
    """How far a nonzero recorded value may be from the quantity it reports: half a unit in its last significant
    digit or its floating-point error, whichever is larger."""
    return max(_half_unit(value), _float_error(value, relative))


def _wider(bound: Bound, share: Fraction) -> Bound:
    """The range of the total behind a running sum in bound, when adding it up lost or gained at most this share of the
    total; open above when all of it may be lost."""
    low, high = bound
    return low / (1 + share), None if high is None or share >= 1 else high / (1 - share)


def _float32_share(count: int) -> Fraction:
    """The largest share of a sum of count nonnegative values, each first rounded or squared, that adding them one by
    one in float32 can lose or add: nu / (1 − nu), u = 2⁻²⁴; 1 when nothing is guaranteed."""
    lost = Fraction(count + 2, FLOAT32_UNIT)
    return lost / (1 - lost) if lost < Fraction(1, 2) else Fraction(1)


def _bounds(values: dict[str, float], factor: Fraction, relative: Fraction = FLOAT32_RELATIVE) -> dict[str, Bound]:
    """Each value's range, times factor. A zero carries no digits, so it is taken as rounded like the coarsest nonzero
    value of its group; with none, it has no upper bound (None)."""
    widths = [_width(v, relative) for v in values.values() if v]
    zero = max(widths) * factor if widths else None
    found: dict[str, Bound] = {}
    for name, value in values.items():
        if value:
            exact, width = exact_decimal(value), _width(value, relative)
            found[name] = (max(exact - width, Fraction(0)) * factor, (exact + width) * factor)
        else:
            found[name] = (Fraction(0), zero)
    return found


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
    """Raises ConfigError when the abs_error evidence is inconsistent in itself. max is a recorded value, so the
    largest listed error must lie within its rounding."""
    q = errors["quantiles"]
    if not q["p50"] <= q["p90"] <= q["p99"] <= q["max"]:
        raise ConfigError(f"{where}/abs_error quantiles must be nondecreasing from p50 to max")
    largest = errors.get("largest", [])
    if len(largest) > errors["count"]:
        raise ConfigError(f"{where}/abs_error lists more largest errors than its count")
    if largest:
        top = max(exact_decimal(e["abs_error"]) for e in largest)
        low, high = _bounds(q, Fraction(1))["max"]
        if high is not None and top > high:
            raise ConfigError(f"{where}/abs_error lists a largest error above its max")
        if top < low:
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


def region(count: int, listed: list[Fraction], low: dict[str, Fraction], high: dict[str, Fraction],
           totals: tuple[Interval, Interval], exact: bool) -> Region | None:
    """The totals that fit the quantiles' ranges, the listed errors and the given totals together, or None when none
    does."""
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


class GapAtMost:
    """Whether RMSE − MAE of all errors, √(Q/n) − S/n, is at most a threshold at totals S and Q; the difference falls
    as S rises and rises as Q rises."""

    def __init__(self, region_: Region, threshold: Fraction) -> None:
        self.n, self.threshold = region_.samples, threshold
        self.listed_s = sum(region_.listed, Fraction(0))
        self.listed_q = sum((e * e for e in region_.listed), Fraction(0))

    def holds(self, s: Fraction, q: Fraction) -> bool:
        total_s, total_q = self.listed_s + s, self.listed_q + q
        return _root_at_most(total_q / self.n, Fraction(0), total_s / self.n + self.threshold)

    def bounds(self, piece: Piece, u: Fraction, v: Fraction) -> Interval:
        def parts(t: Fraction) -> tuple[Interval, Fraction]:
            s, q = self.listed_s + piece.s0 + piece.c * t, self.listed_q + piece.q0 + piece.c * t * t
            return _root(q / self.n), -s / self.n - self.threshold
        (low, _), linear_u = parts(u)
        (_, high), linear_v = parts(v)
        return low + linear_v, high + linear_u


Condition = Halving | GapAtMost


def _search(halving: Condition, piece: Piece, outer: Interval, inner: Interval, want: bool) -> bool | None:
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


def _any(region_: Region, halving: Condition, want: bool) -> bool | None:
    """Whether some total in the region makes the condition hold (want True) or fail (want False)."""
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
        some = _any(region_, Halving(region_, k), True)
        if some is None:
            return Count(None, None, True)
        if some:
            easiest = k
            break
    if easiest is None:
        return Count(None, None, False)
    for k in range(easiest, limit + 1):
        failing = _any(region_, Halving(region_, k), False)
        if failing is None:
            return Count(easiest, None, True)
        if not failing:
            return Count(easiest, k, False)
    return Count(easiest, None, False)


Sample = tuple[Fraction, Fraction, int]


def _samples(region_: Region) -> tuple[list[Sample], list[Sample]]:
    """Totals on the region's lower and upper edges, exactly, for showing ranges, each with the number of the piece it
    lies on (a corner point has its own)."""
    listed_s, listed_q = sum(region_.listed, Fraction(0)), sum((e * e for e in region_.listed), Fraction(0))
    if region_.point is not None:
        s, q = region_.point
        point = [(listed_s + s, listed_q + q, 0)]
        return point, point
    lower, lower_points, upper, upper_points = _edges(region_)
    if upper is None:
        sampled = region_.rest.sample_full_pieces(region_.s_outer[0], region_.s_outer[1], 50)
        upper = [(p, *clipped) for p in sampled if (clipped := _clip(p, region_))]

    def along(pieces: list[tuple[Piece, Interval, Interval]], points: list[tuple[Fraction, Fraction]]
              ) -> list[Sample]:
        found = [(listed_s + s, listed_q + q, -1 - index) for index, (s, q) in enumerate(points)]
        for number, (piece, outer, inner) in enumerate(pieces):
            low, high = (inner if inner[0] <= inner[1] else outer)
            for i in range(SAMPLES_PER_PIECE):
                t = low + (high - low) * Fraction(i, SAMPLES_PER_PIECE - 1)
                found.append((listed_s + piece.s0 + piece.c * t, listed_q + piece.q0 + piece.c * t * t, number))
        return found
    return along(lower, lower_points), along(upper, upper_points)


def _envelope(points: list[Sample], quantity: Callable[[Fraction, Fraction], float | Fraction], lowest: bool) -> float:
    """The lowest (or highest) a quantity that falls as S rises and rises as Q rises can be along an edge through the
    points. S and Q both rise along an edge, so between two neighbouring points the edge stays inside their box, and
    its far corner bounds the quantity there. Every quantity shown is convex along a piece, so its highest on a piece
    is at an end; its lowest may be between samples, and either may be on pieces left out between those sampled."""
    ordered = sorted(set(points))
    values = [quantity(s, q) for s, q, _ in ordered]
    if lowest:
        values += [quantity(max(a[0], b[0]), min(a[1], b[1])) for a, b in itertools.pairwise(ordered)]
        return float(min(values))
    values += [quantity(min(a[0], b[0]), max(a[1], b[1])) for a, b in itertools.pairwise(ordered) if a[2] != b[2]]
    return float(max(values))


def spread(region_: Region, quantity: Callable[[Fraction, Fraction], float | Fraction]) -> tuple[float, float]:
    """Bounds on a quantity that falls as S rises and rises as Q rises, over the region: every value the region allows
    lies within them. Totals are exact, so a quantity that subtracts them before converting to a float loses no
    precision."""
    lower, upper = _samples(region_)
    return _envelope(lower, quantity, True), _envelope(upper, quantity, False)


def gap_at(count: int, listed: list[Fraction], k: int) -> Callable[[Fraction, Fraction], float]:
    """RMSE − MAE of the errors left without the k largest, at totals S and Q, with the largest removed exactly. It is
    read as variance ÷ (RMSE + MAE): subtracting the rounded root and mean loses a gap far smaller than both."""
    top_s, top_q, left = sum(listed[:k], Fraction(0)), sum((e * e for e in listed[:k]), Fraction(0)), count - k

    def gap(s: Fraction, q: Fraction) -> float:
        square, mean = max((q - top_q) / left, Fraction(0)), max((s - top_s) / left, Fraction(0))
        variance = square - mean * mean
        return float(variance) / (math.sqrt(square) + float(mean)) if variance > 0 else 0.0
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


class Evidence(NamedTuple):
    """The evidence in shifted units (each value times 10^-shift): the listed errors, the quantiles' ranges, and the
    totals' ranges, a single point when every error is listed."""
    samples: int
    listed: list[Fraction]
    low: dict[str, Fraction]
    high: dict[str, Fraction]
    totals: tuple[Interval, Interval]
    point: bool
    shift: int
    sums: bool


Recorded = tuple[float, float]


def _shift(item: dict[str, Any], recorded: Recorded | None) -> int:
    """The power of ten of the largest value, so that the shifted values stay near 1 and nothing overflows."""
    count = int(item["count"])
    sizes = [*(recorded or ()), *item["quantiles"].values(), *(e["abs_error"] for e in item.get("largest", []))]
    if item.get("sum_abs_error"):
        sizes.append(item["sum_abs_error"] / count)
    largest = max((abs(v) for v in sizes if v), default=0.0)
    return decimal.Decimal(f"{largest:.12g}").adjusted() if largest else 0


def _metric_totals(recorded: Recorded, count: int, factor: Fraction, relative: Fraction,
                   share: Fraction | None) -> tuple[Bound, Bound]:
    """What the recorded RMSE and MAE allow the totals to be."""
    metrics = _bounds(dict(zip(("rmse", "mae"), recorded)), factor, relative)
    (mae_lo, mae_hi), (rmse_lo, rmse_hi) = metrics["mae"], metrics["rmse"]
    absolute: Bound = (count * mae_lo, None if mae_hi is None else count * mae_hi)
    squared: Bound = (count * rmse_lo ** 2, None if rmse_hi is None else count * rmse_hi ** 2)
    return (absolute, squared) if share is None else (_wider(absolute, share), _wider(squared, share))


def _gather(item: dict[str, Any], recorded: Recorded | None, relative: Fraction,
            share: Fraction | None = None) -> Evidence | None:
    """The evidence with every range resolved, or None when the sources do not agree. The totals are what every
    source allows: the recorded RMSE and MAE (left out when recorded is None, which needs the sums or every error),
    the sums when given, and the listed errors when they are all of them. share is how
    much of a total the sums, and the RMSE and MAE that may come from them, can have lost or gained; None without sums
    or with sums stated to be float64. A range left open by a zero is closed by what the others allow: every error is at most max, and max at most S."""
    count = int(item["count"])
    shift = _shift(item, recorded)
    factor = Fraction(10) ** -shift
    listed = sorted((exact_decimal(e["abs_error"]) * factor for e in item.get("largest", [])), reverse=True)
    quantiles = _bounds(item["quantiles"], factor, relative)
    s_sources: list[Bound] = []
    q_sources: list[Bound] = []
    if recorded is not None:
        s_metric, q_metric = _metric_totals(recorded, count, factor, relative, share)
        s_sources, q_sources = [s_metric], [q_metric]
    sums = "sum_abs_error" in item
    if sums:
        for sources, name, power in ((s_sources, "sum_abs_error", 1), (q_sources, "sum_squared_error", 2)):
            exact, width = exact_decimal(item[name]), _float_error(item[name], relative)
            found = (max(exact - width, Fraction(0)) * factor ** power, (exact + width) * factor ** power)
            sources.append(found if share is None else _wider(found, share))
    point = len(listed) == count
    if point:
        s_sources.append((sum(listed, Fraction(0)),) * 2)
        q_sources.append((sum((e * e for e in listed), Fraction(0)),) * 2)
    s_lo, q_lo = max(b[0] for b in s_sources), max(b[0] for b in q_sources)
    s_hi = min((b[1] for b in s_sources if b[1] is not None), default=None)
    q_hi = min((b[1] for b in q_sources if b[1] is not None), default=None)
    top = quantiles["max"][1]
    if top is None:
        top = listed[0] if listed else s_hi if s_hi is not None else None if q_hi is None else _root(q_hi)[1]
    if top is None:
        return None
    s_hi = count * top if s_hi is None else s_hi
    q_hi = count * top * top if q_hi is None else q_hi
    if s_lo > s_hi or q_lo > q_hi:
        return None
    low = {name: bound[0] for name, bound in quantiles.items()}
    high = {name: top if bound[1] is None else min(bound[1], top) for name, bound in quantiles.items()}
    return Evidence(count, listed, low, high, ((s_lo, s_hi), (q_lo, q_hi)), point, shift, sums)


class Checked(NamedTuple):
    """abs_error evidence checked against the recorded RMSE and MAE. problem is "mismatch" when the totals disagree
    with RMSE, MAE or the quantiles, "listed" when the listed errors leave no room for the totals, "unbounded" when
    every recorded value is 0 and nothing bounds the errors, else None."""
    samples: int
    largest: list[dict[str, Any]]
    evidence: Evidence | None
    region: Region | None
    problem: str | None


def _unbounded(item: dict[str, Any], recorded: Recorded | None) -> bool:
    """Every recorded value is 0 and no sum or listed error bounds the errors, which may all be 0 or rounded to it."""
    return not (any(recorded or ()) or any(item["quantiles"].values()) or "sum_abs_error" in item
                or item.get("largest"))


def _checked(item: dict[str, Any], recorded: Recorded | None, relative: Fraction, share: Fraction | None) -> Checked:
    count = int(item["count"])
    largest = sorted(item.get("largest", []), key=lambda e: -e["abs_error"])
    if _unbounded(item, recorded):
        return Checked(count, largest, None, None, "unbounded")
    found = _gather(item, recorded, relative, share)
    if found is None or region(count, [], found.low, found.high, found.totals, found.point) is None:
        return Checked(count, largest, found, None, "mismatch")
    fitting = region(count, found.listed, found.low, found.high, found.totals, found.point)
    return Checked(count, largest, found, fitting, None if fitting else "listed")


def check(item: dict[str, Any], recorded: Recorded | None) -> Checked:
    """The evidence read with float64 error (10⁻⁹ of each value), or, only when it cannot all hold at that precision,
    with float32 error (10⁻⁵). Which applies follows from the evidence as a whole, never from whether one number
    happens to fit a float32, so a change of units by a power of ten does not change it. Unless the sums are stated to
    be float64, they may have been added up one by one in float32, whose error grows with the number of samples."""
    share = _float32_share(int(item["count"])) if _sums_may_be_float32(item) else None
    first = _checked(item, recorded, FLOAT64_RELATIVE, share)
    return first if first.problem in (None, "unbounded") else _checked(item, recorded, FLOAT32_RELATIVE, share)


def _sums_may_be_float32(item: dict[str, Any]) -> bool:
    return "sum_abs_error" in item and item.get("sum_precision") != "float64"


def _real(value: float, power: int) -> float:
    return float(decimal.Decimal(repr(value)).scaleb(power))


class Relation(NamedTuple):
    """RMSE, MAE and RMSE − MAE as the sums or every listed error give them (lowest, highest), whether the gap is
    above the threshold at every total (True), at none (False), or at some only (None), and whether they agree with
    the recorded RMSE and MAE. When they do not, they are read without them."""
    rmse: tuple[float, float]
    mae: tuple[float, float]
    gap: tuple[float, float]
    above: bool | None
    agrees: bool = True


def _relation(checked: Checked, threshold: float) -> Relation | None:
    found, region_ = checked.evidence, checked.region
    if checked.problem or found is None or region_ is None or not (found.point or found.sums):
        return None
    n, shift = checked.samples, found.shift
    condition = GapAtMost(region_, exact_decimal(threshold) * Fraction(10) ** -shift)
    some_at_most, some_above = _any(region_, condition, True), _any(region_, condition, False)
    above = True if some_at_most is False else False if some_above is False else None
    rmse_range = spread(region_, lambda s, q: math.sqrt(q / n))
    mae_range = spread(region_, lambda s, q: -s / n)
    gap_range = spread(region_, gap_at(n, [], 0))
    def real(pair: tuple[float, float]) -> tuple[float, float]:
        return _real(pair[0], shift), _real(pair[1], shift)
    return Relation(real(rmse_range), real((-mae_range[1], -mae_range[0])), real(gap_range), above)


def relation(record: dict[str, Any], rmse: float, mae: float, threshold: float) -> Relation | None:
    """RMSE − MAE against relation_gap from the sums or every listed error; None without them, or when no errors can
    have them. The verdict is held when the totals the sums allow (check) lie on both sides."""
    item = record.get("evidence", {}).get("abs_error")
    if not item or not ("sum_abs_error" in item or len(item.get("largest", [])) == item["count"]):
        return None
    found = _relation(check(item, (rmse, mae)), threshold)
    if found is not None:
        return found
    alone = _relation(check(item, None), threshold)
    return alone and alone._replace(agrees=False)


def _short(value: float) -> str:
    return f"{value:.3g}"


def _num(value: float) -> str:
    return f"{value:g}"


def _pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def _span(low: float, high: float, show: Callable[[float], str] = _short) -> str:
    return show(low) if show(low) == show(high) else f"{show(low)}–{show(high)}"


def _shifted(power: int, show: Callable[[float], str] = _short) -> Callable[[float], str]:
    """A formatter for values held in shifted units, shown in the record's units; one too large or small for a float
    is formatted as a decimal."""
    def shown(value: float) -> str:
        real = decimal.Decimal(repr(value)).scaleb(power)
        as_float = float(real)
        if math.isfinite(as_float) and (as_float or not value):
            return show(as_float)
        return f"{real:.3g}"
    return shown


def _list_need(count: int, listed: int) -> str | None:
    if listed >= min(count, MAX_LISTED):
        return None
    return f"more of the largest absolute errors under abs_error (up to {min(count, MAX_LISTED)})"


def sums_need(item: dict[str, Any]) -> str:
    """What would settle a verdict that the totals leave open."""
    count = int(item["count"])
    if "sum_abs_error" in item:
        need = DECLARE_FLOAT64 if _sums_may_be_float32(item) else "sums with more digits"
        return need + (", or every error" if count <= MAX_LISTED else "")
    return ("sum_abs_error and sum_squared_error (the sums of the absolute and squared errors) under abs_error"
            + (", or every error" if count <= MAX_LISTED else ""))


Verdict = tuple[str, str | None, str | None, str | None]


def _variance(checked: Checked, rmse: float, mae: float) -> str:
    count = checked.samples
    if checked.region is None or checked.evidence is None:
        recorded = exact_decimal(rmse) ** 2 - exact_decimal(mae) ** 2
        shown = decimal.Decimal(recorded.numerator) / decimal.Decimal(recorded.denominator)
        return f"{_shifted(0, _num)(float(shown)) if abs(shown) < 10 ** 300 else f'{shown:.6g}'} is their variance"
    power = 2 * checked.evidence.shift
    low, high = (max(bound, 0.0) for bound in spread(checked.region, lambda s, q: q / count - (s / count) ** 2))
    if checked.region.point is not None:
        return f"{_shifted(power, _num)(low)} is their variance (from every error)"
    return f"{_span(low, high, _shifted(power))} is their variance"


def _held(text: str, count: Count, checked: Checked, gaps: int, item: dict[str, Any]) -> Verdict:
    if count.unknown:
        return text + ("; the number of largest errors that first halves the gap could not be settled from these "
                       "totals"), None, "insufficient_evidence", sums_need(item)
    if count.easiest is None:
        need = _list_need(checked.samples, len(checked.largest))
        held = "" if need else f"; a record lists at most {MAX_LISTED} errors, so this record cannot settle it"
        return text + (f"; removing all {gaps} listed errors does not halve the gap, so how many it takes cannot be "
                       f"told from this list{held}"), None, "insufficient_evidence", need
    upper = f"more than {gaps}" if count.hardest is None else str(count.hardest)
    return text + (f"; with the totals known only to their rounding or floating-point error, the number of largest "
                   f"errors that first halves the gap could be anywhere from {count.easiest} to {upper}, so it cannot "
                   "be told"), None, \
        "insufficient_evidence", sums_need(item)


def _rest_gaps(region_: Region, count: int, removed: list[Fraction], whole: float) -> list[tuple[float, float]]:
    """RMSE − MAE without the 1, 2, … largest errors. A gap that may have closed, with nothing but rounding above 0, is
    shown as 0; one that is above 0 whatever the rounding is shown however small it is."""
    gaps = [spread(region_, gap_at(count, removed, k)) for k in range(1, len(removed) + 1)]
    return [(0.0, 0.0) if low <= 0 and high <= REST_NOISE * whole else (max(low, 0.0), high) for low, high in gaps]


def error_cause(evidence: dict[str, Any], rmse: float, mae: float) -> Verdict:
    """The evidence text, the cause, the cause_status, and what input would settle a held verdict."""
    item = evidence["abs_error"]
    q = item["quantiles"]
    checked = check(item, (rmse, mae))
    count, largest = checked.samples, checked.largest
    text = (f"absolute errors over {count} samples: p50 {_num(q['p50'])}, p90 {_num(q['p90'])}, p99 {_num(q['p99'])}, "
            f"max {_num(q['max'])}; RMSE² − MAE² = {_variance(checked, rmse, mae)}")
    if checked.problem == "mismatch":
        return text + MISMATCH, None, "inconsistent_evidence", INCONSISTENT_NEED
    if checked.problem == "unbounded":
        return (text + "; every recorded value is 0 and nothing bounds the errors, so no cause is given", None,
                "insufficient_evidence", sums_need(item))
    if not largest:
        return (text + "; without the largest errors, how much of the gap they cause cannot be told", None, None,
                None)
    text += "; largest: " + ", ".join(f"{e['sample']} {_num(e['abs_error'])}" for e in largest[:5])
    region_, found_evidence = checked.region, checked.evidence
    if region_ is None or found_evidence is None:
        return text + INCONSISTENT, None, "inconsistent_evidence", INCONSISTENT_NEED
    show = _shifted(found_evidence.shift)
    listed = found_evidence.listed
    limit = min(len(listed), count - 1)
    gap = spread(region_, gap_at(count, listed, 0))
    if gap[1] <= 0:
        return text, None, None, None
    rests = _rest_gaps(region_, count, listed[:limit], gap[0])
    text += f"; RMSE − MAE {_span(*gap, show)}, without the k largest: " + ", ".join(
        f"{k}: {_span(*rest, show)}" for k, rest in enumerate(rests, start=1))
    found = halving_count(region_)
    if found.unknown or found.easiest is None or found.easiest != found.hardest:
        return _held(text, found, checked, limit, item)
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
    top = sum((e * e for e in listed[:k]), Fraction(0))
    share = spread(region_, lambda s, q_: -top / q_ if q_ else Fraction(-1))
    return text + reach, (f"the error is concentrated in a few samples: the {k} largest errors ({_pct(k / count)} of "
                          f"samples) make up {_span(-share[1], -share[0], _pct)} of the squared error, and without "
                          f"them RMSE − MAE is {_span(*rests[k - 1], show)} instead of {_span(*gap, show)}; check "
                          "those samples' "
                          "inputs and labels (this shows concentration, not what causes it)"), "supported", None
