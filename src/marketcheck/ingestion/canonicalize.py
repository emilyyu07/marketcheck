"""Canonicalize raw DataFrames into CanonicalDataset instances.

Combines the data and its metadata into a single model for validation.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import polars as pl

from marketcheck.ingestion.schema import coerce_dtypes, describe_timestamp_timezone
from marketcheck.models.dataset import CanonicalDataset


def to_canonical(df: pl.DataFrame, source_path: str | Path) -> CanonicalDataset:
    """Transform a raw DataFrame into a CanonicalDataset.

    Applies dtype coercion, extracts metadata, and wraps in the canonical model.

    Args:
        df: Raw OHLCV DataFrame (already loaded from file).
        source_path: Path the data was loaded from.

    Returns:
        A CanonicalDataset ready for validation.
    """
    # Must run before coercion, which drops the timezone.
    source_timezone = describe_timestamp_timezone(df)

    df = coerce_dtypes(df)

    # Extract metadata
    row_count = len(df)
    start_time = None
    end_time = None
    if row_count > 0 and "timestamp" in df.columns:
        ts_col = df["timestamp"]
        # min()/max() are typed as a broad union; narrow to datetime.
        raw_start, raw_end = ts_col.min(), ts_col.max()
        start_time = raw_start if isinstance(raw_start, datetime) else None
        end_time = raw_end if isinstance(raw_end, datetime) else None

    # Assumes filenames like "TICKER_text.ext".
    ticker = Path(source_path).stem.split("_")[0].upper()

    return CanonicalDataset(
        df=df,
        source_path=str(source_path),
        ticker=ticker,
        row_count=row_count,
        start_time=start_time,
        end_time=end_time,
        source_timezone=source_timezone,
    )
