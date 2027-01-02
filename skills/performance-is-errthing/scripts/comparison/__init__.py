"""Which conditions of two evaluations agree, differ, or are not known, for the purpose that asks.

Baselines, series, saturation curves, and deployment setups all ask here, so that a condition read one way for one of them is
read that way for each. Nothing here reads files, computes scores, or words a report.
"""

from __future__ import annotations

from .evaluation import DEFAULT_BOX_TYPE, evaluation_of, split_of
from .model import record_step
from .policy import (
    check_group,
    check_series,
    check_together,
    compare_conditions,
    pair_key,
    series_key,
    setup_key,
    unheld_conditions,
)
from .runtime import SCOPE, measured_apart, one_scope_settles
from .types import Context, Decision, Evaluation, Issue, Kind, Model, Purpose, Side, Status, decide

__all__ = [
    "DEFAULT_BOX_TYPE", "SCOPE", "Context", "Decision", "Evaluation", "Issue", "Kind", "Model", "Purpose", "Side", "Status",
    "check_group", "check_series", "check_together", "compare_conditions", "decide", "evaluation_of", "measured_apart",
    "one_scope_settles", "pair_key", "record_step", "series_key", "setup_key", "split_of", "unheld_conditions",
]
