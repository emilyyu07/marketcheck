"""Bar-frequency inference shared by validators.

Uses the most common interval: the minimum is set by one odd row, the mean is skewed
by gaps, and the median fails once half the bars are missing.
"""

from __future__ import annotations

from datetime import timedelta

import polars as pl


def infer_frequency(
    deltas: pl.Series, dominance: float
) -> tuple[timedelta | None, float]:
    """Infer the dominant bar spacing from a series of consecutive deltas.

    Args:
        deltas: Duration series of consecutive timestamp differences (excluding
            overnight gaps).
        dominance: The most common delta must account for more than this fraction
            of `deltas`.

    Returns:
        `(frequency, confidence)` where `frequency` is the most common delta and
        `confidence` is the fraction of deltas it accounts for. `frequency` is
        `None` when it cannot be inferred credibly: no deltas at all, a
        non-positive delta, or confidence not above `dominance`.
    """
    clean = deltas.drop_nulls()
    if clean.len() == 0:
        return None, 0.0

    # Not Series.mode(): it returns ties in no fixed order. Ties go to the smaller delta.
    counts = (
        clean.value_counts()
        .rename({clean.name or "": "delta"})
        .sort(["count", "delta"], descending=[True, False])
    )

    winner = counts.row(0, named=True)
    frequency: timedelta = winner["delta"]
    confidence = winner["count"] / clean.len()

    # Duplicate or unsorted timestamps got through; avoid dividing by zero later.
    if frequency <= timedelta(0):
        return None, confidence

    # Strict, so a two-way tie at exactly 0.5 is rejected.
    if confidence <= dominance:
        return None, confidence

    return frequency, confidence


def format_frequency(freq: timedelta) -> str:
    """Render a bar spacing as a compact human-readable string.

    Uses the vocabulary of market-data filenames (`"1min"`, `"5min"`, `"1h"`, `"1d"`),
    with a composite form for spacings that are not a clean multiple.
    """
    total = int(freq.total_seconds())
    if total <= 0:
        return "0s"

    if total % 86400 == 0:
        return f"{total // 86400}d"
    if total % 3600 == 0:
        return f"{total // 3600}h"
    if total % 60 == 0:
        return f"{total // 60}min"
    if total < 60:
        return f"{total}s"

    minutes, seconds = divmod(total, 60)
    return f"{minutes}min{seconds}s"
