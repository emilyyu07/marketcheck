"""Shared definition of a price ratio that looks like a stock split.

CorporateActionDiscontinuity reports matching moves and SuspiciousPriceJump reports
the rest. Sharing one definition stops them double-reporting or missing a move.

Callers must only apply it between sessions, since splits never happen mid-session.
Dividends are too small to tell apart from normal price movement.
"""

from __future__ import annotations

import polars as pl

# (price ratio, label). A 2:1 split halves the price; a 1:2 reverse split doubles it.
SPLIT_SIGNATURES: tuple[tuple[float, str], ...] = (
    (1 / 20, "20:1 split"),
    (1 / 10, "10:1 split"),
    (1 / 7, "7:1 split"),
    (1 / 5, "5:1 split"),
    (1 / 4, "4:1 split"),
    (1 / 3, "3:1 split"),
    (1 / 2, "2:1 split"),
    (2 / 3, "3:2 split"),
    (3 / 4, "4:3 split"),
    (3 / 2, "2:3 reverse split"),
    (2 / 1, "1:2 reverse split"),
    (3 / 1, "1:3 reverse split"),
    (5 / 1, "1:5 reverse split"),
    (10 / 1, "1:10 reverse split"),
)


def matches_split_ratio_expr(ratio: pl.Expr, tolerance: float) -> pl.Expr:
    """Return a boolean Polars expression: does *ratio* look like a stock split?

    Args:
        ratio: Expression yielding ``close[i] / close[i-1]``.
        tolerance: Relative tolerance, e.g. 0.02 for 2%.

    Returns:
        Expression that is True where the ratio is within *tolerance* of any
        known split ratio.
    """
    return pl.any_horizontal(
        [((ratio / target) - 1).abs() <= tolerance for target, _ in SPLIT_SIGNATURES]
    )


def label_split_ratio(ratio: float | None, tolerance: float) -> str | None:
    """Return the human label for the split *ratio* matches, or None.

    Scalar counterpart to :func:`matches_split_ratio_expr`, used to label reported
    rows. Returns the closest match when several are within tolerance.
    """
    if ratio is None or ratio <= 0:
        return None
    best: tuple[float, str] | None = None
    for target, label in SPLIT_SIGNATURES:
        error = abs((ratio / target) - 1)
        if error <= tolerance and (best is None or error < best[0]):
            best = (error, label)
    return None if best is None else best[1]
