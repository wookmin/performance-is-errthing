"""Properties of the regression cause, checked on random decimal errors against an independent Decimal computation:
the same errors give the same verdict in any unit and with every error or only the exact sums; a count settled from
part of the evidence is the count of the errors themselves; and totals no errors can have give no cause."""

from __future__ import annotations

import math
import random
import re
from decimal import Decimal, localcontext
from typing import Any

import pytest
from regression_evidence import error_cause, exact_relation

SEEDS = range(40)


def _reference(errors: list[Decimal]) -> int:
    """The halving count of the errors, in 60-digit Decimal arithmetic."""
    with localcontext() as context:
        context.prec = 60
        ordered = sorted(errors, reverse=True)
        n = len(ordered)
        s, q = sum(ordered), sum(e * e for e in ordered)
        half = ((q / n).sqrt() - s / n) / 2
        for k in range(1, n):
            s, q = s - ordered[k - 1], q - ordered[k - 1] ** 2
            if max((q / (n - k)).sqrt() - s / (n - k), Decimal(0)) <= half:
                return k
    return n


def _errors(rng: random.Random) -> list[Decimal]:
    n = rng.randint(3, 20)
    digits = rng.randint(0, 3)
    errors = [Decimal(rng.randint(0, 400)).scaleb(-digits) for _ in range(n)]
    if rng.random() < 0.5:
        errors[0] = Decimal(rng.randint(500, 5000)).scaleb(-digits)
    return sorted(errors, reverse=True)


SHARES = {"p50": 0.5, "p90": 0.1, "p99": 0.01, "max": 0.0}


def _quantile(descending: list[Decimal], share: float) -> Decimal:
    """A value with at least floor(share × n) errors at or above it and floor((1 − share) × n) at or below."""
    return descending[max(math.floor(share * len(descending)) - 1, 0)]


def _evidence(errors: list[Decimal], listed: int, sums: bool = False, scale: int = 0) -> dict[str, Any]:
    scaled = sorted((e.scaleb(scale) for e in errors), reverse=True)
    quantiles = {name: float(_quantile(scaled, share)) for name, share in SHARES.items()}
    n = len(scaled)
    item: dict[str, Any] = {"count": n, "quantiles": quantiles,
                            "largest": [{"sample": f"s{i}", "abs_error": float(e)} for i, e in enumerate(scaled[:listed])]}
    if sums:
        item.update(sum_abs_error=float(sum(scaled)), sum_squared_error=float(sum(e * e for e in scaled)))
    return {"abs_error": item}


def _metrics(errors: list[Decimal], scale: int = 0, places: int | None = None) -> tuple[float, float]:
    with localcontext() as context:
        context.prec = 40
        scaled = [e.scaleb(scale) for e in errors]
        n = len(scaled)
        rmse, mae = (sum(e * e for e in scaled) / n).sqrt(), sum(scaled) / n
    if places is None:
        return float(rmse), float(mae)
    return round(float(rmse), places), round(float(mae), places)


def _verdict(evidence: dict[str, Any], rmse: float, mae: float) -> tuple[str | None, int | None]:
    text, _, status, _ = error_cause(evidence, rmse, mae)
    found = re.search(r"removing the (\d+) largest first halves", text)
    return status, int(found.group(1)) if found else None


@pytest.mark.parametrize("seed", SEEDS)
def test_every_error_listed_gives_the_decimal_count(seed: int) -> None:
    errors = _errors(random.Random(seed))
    status, k = _verdict(_evidence(errors, len(errors)), *_metrics(errors))
    if errors[0] == errors[-1]:
        assert status is None
        return
    assert status in ("supported", "not_supported") and k == _reference(errors)


@pytest.mark.parametrize("seed", SEEDS)
def test_the_unit_does_not_change_the_verdict(seed: int) -> None:
    rng = random.Random(seed)
    errors = _errors(rng)
    listed = rng.randint(1, len(errors))
    verdicts = {_verdict(_evidence(errors, listed, sums=True, scale=scale), *_metrics(errors, scale))
                for scale in (-6, -3, -1, 0, 2, 5)}
    assert len(verdicts) == 1


@pytest.mark.parametrize("seed", SEEDS)
def test_exact_sums_give_what_every_error_gives(seed: int) -> None:
    rng = random.Random(seed)
    errors = _errors(rng)
    if errors[0] == errors[-1]:
        return
    listed = rng.randint(1, len(errors) - 1)
    status, k = _verdict(_evidence(errors, listed, sums=True), *_metrics(errors))
    reference = _reference(errors)
    if reference <= min(listed, len(errors) - 1):
        assert (status, k) == _verdict(_evidence(errors, len(errors)), *_metrics(errors))
    else:
        assert status == "insufficient_evidence" and k is None


@pytest.mark.parametrize("seed", SEEDS)
def test_a_count_settled_from_rounded_metrics_is_the_count_of_the_errors(seed: int) -> None:
    rng = random.Random(seed)
    errors = _errors(rng)
    listed = rng.randint(1, len(errors) - 1)
    for places in (1, 2, 3):
        status, k = _verdict(_evidence(errors, listed), *_metrics(errors, places=places))
        if status in ("supported", "not_supported"):
            assert k == _reference(errors)
            assert status == _verdict(_evidence(errors, len(errors)), *_metrics(errors))[0]


@pytest.mark.parametrize("seed", SEEDS)
def test_totals_no_errors_can_have_give_no_cause(seed: int) -> None:
    rng = random.Random(seed)
    errors = _errors(rng)
    n = len(errors)
    s = float(sum(errors)) or 1.0
    evidence = _evidence(errors, rng.randint(0, n))
    impossible = (s * s * 1.01 + 1, s * s / n * 0.99) if s else (1.0,)
    for q in impossible:
        evidence["abs_error"].update(sum_abs_error=s, sum_squared_error=q)
        status = error_cause(evidence, (q / n) ** 0.5, s / n)[2]
        assert status == "inconsistent_evidence"


@pytest.mark.parametrize("scale", [-4, -2, 0, 1, 3])
def test_a_gap_equal_to_relation_gap_is_not_observed_in_any_unit(scale: int) -> None:
    errors = [Decimal(1)] + [Decimal(0)] * 99
    evidence = _evidence(errors, 1, sums=True, scale=scale)
    rmse, mae = _metrics(errors, scale)
    gap = float(Decimal("0.09").scaleb(scale))
    record = {"evidence": evidence}
    result = exact_relation(record, rmse, mae, gap)
    assert result is not None and result[2] is False
    assert exact_relation(record, rmse, mae, float(Decimal("0.0899").scaleb(scale)))[2] is True


def _large(seed: int) -> list[Decimal]:
    rng = random.Random(seed)
    errors = [Decimal(abs(int(rng.gauss(0, 300)))).scaleb(-2) for _ in range(rng.choice([500, 2000, 10000]))]
    if seed % 2:
        errors[:3] = [Decimal(rng.randint(3000, 9000)).scaleb(-1) for _ in range(3)]
    return sorted(errors, reverse=True)


@pytest.mark.parametrize("seed", range(8))
def test_large_samples_settle_only_the_count_of_the_errors(seed: int) -> None:
    errors = _large(seed)
    status, k = _verdict(_evidence(errors, 10), *_metrics(errors, places=2))
    assert status != "inconsistent_evidence"
    if status in ("supported", "not_supported"):
        assert k == _reference(errors)


@pytest.mark.parametrize("seed", range(20))
def test_a_search_cut_short_holds_rather_than_guesses(seed: int, monkeypatch: pytest.MonkeyPatch) -> None:
    import regression_evidence

    monkeypatch.setattr(regression_evidence, "SEARCH_BUDGET", 1)
    rng = random.Random(seed)
    errors = _errors(rng) if seed < 14 else _large(seed)
    listed = min(rng.randint(1, len(errors) - 1), 20)
    status, k = _verdict(_evidence(errors, listed), *_metrics(errors, places=2))
    if status in ("supported", "not_supported"):
        assert k == _reference(errors)
