"""Schema definitions and dtype coercion for OHLCV data."""

from __future__ import annotations

import polars as pl
from polars._typing import PolarsDataType

# Temporal rules compare against NYSE hours, so timestamps are normalised to ET.
MARKET_TIMEZONE = "America/New_York"

# Values recorded on CanonicalDataset.source_timezone.
TZ_NAIVE = "naive"
TZ_MIXED = "mixed"
TZ_UNPARSED = "unparsed"

# Canonical column names expected in every dataset.
REQUIRED_COLUMNS: list[str] = [
    "timestamp",
    "open",
    "high",
    "low",
    "close",
    "volume",
]

# Expected Polars dtypes after coercion.
EXPECTED_DTYPES: dict[str, PolarsDataType] = {
    "timestamp": pl.Datetime("us"),
    "open": pl.Float64,
    "high": pl.Float64,
    "low": pl.Float64,
    "close": pl.Float64,
    "volume": pl.Int64,
}


def describe_timestamp_timezone(df: pl.DataFrame) -> str | None:
    """Describe what timezone information the source timestamps carried.

    Must be called before `coerce_dtypes`, which converts everything to naive ET.

    Args:
        df: Raw input DataFrame.

    Returns:
        - `None`: no timestamp column
        - a timezone name, e.g. `"UTC"`: timezone-aware timestamps
        - `"naive"`: no timezone information
        - `"mixed"`: aware and naive values in the same column
        - `"unparsed"`: no recognisable timestamps
    """
    if "timestamp" not in df.columns:
        return None

    dtype = df.schema["timestamp"]

    if isinstance(dtype, pl.Datetime):
        # Differing offsets (+00:00 and -05:00) are fine: polars resolves them to UTC.
        return dtype.time_zone if dtype.time_zone is not None else TZ_NAIVE

    if dtype == pl.String:
        # Mixed aware and naive values matter because some become null in coercion.
        values = df.get_column("timestamp").drop_nulls()
        if values.len() == 0:
            return TZ_UNPARSED

        # Ignore garbage values, which would otherwise look naive and report a false mixture.
        date_like = values.filter(values.str.contains(r"^\d{4}-\d{2}-\d{2}"))
        if date_like.len() == 0:
            return TZ_UNPARSED

        # An offset suffix (+HH:MM / -HH:MM) or a trailing Z.
        has_offset = date_like.str.contains(r"(?:[+-]\d{2}:?\d{2}|Z)$")
        offset_count = int(has_offset.sum())

        if offset_count == 0:
            return TZ_NAIVE
        if offset_count == date_like.len():
            # Matches how an already-parsed aware column is reported.
            return "UTC"
        return TZ_MIXED

    return TZ_UNPARSED


def coerce_dtypes(df: pl.DataFrame) -> pl.DataFrame:
    """Coerce DataFrame columns to expected OHLCV dtypes.

    Normalizes column names to lowercase and casts whichever expected columns are
    present. Missing columns are left for `structural.missing_columns` to report, and
    values that cannot be parsed become null.

    Args:
        df: Raw input DataFrame.

    Returns:
        DataFrame with canonical column names, and expected dtypes applied to
        whichever expected columns exist.
    """
    # Normalize column names to lowercase
    df = df.rename({col: col.strip().lower() for col in df.columns})

    # Step 1: parse text timestamps. Parse eagerly: format inference inside an expression
    # raises on offsets. Don't use cast(Datetime), where one bad value nulls the whole column.
    if "timestamp" in df.columns and df.schema["timestamp"] == pl.String:
        series = df.get_column("timestamp")
        try:
            df = df.with_columns(series.str.to_datetime(time_unit="us", strict=False))
        except Exception:
            # No recognisable format. Null the column so the other rules can still report.
            df = df.with_columns(
                pl.Series(
                    "timestamp", [None] * df.height, dtype=pl.Datetime("us")
                )
            )

    # Step 2: convert aware timestamps to ET before dropping the zone. Casting directly
    # would keep the UTC clock time.
    if "timestamp" in df.columns:
        ts_dtype = df.schema["timestamp"]
        if isinstance(ts_dtype, pl.Datetime) and ts_dtype.time_zone is not None:
            df = df.with_columns(
                pl.col("timestamp")
                .dt.convert_time_zone(MARKET_TIMEZONE)
                .dt.replace_time_zone(None)
            )

    # Step 3: cast the remaining expected columns.
    cast_exprs: list[pl.Expr] = []
    for col_name, dtype in EXPECTED_DTYPES.items():
        if col_name not in df.columns:
            continue
        if col_name == "timestamp" and df.schema["timestamp"] == dtype:
            continue
        cast_exprs.append(pl.col(col_name).cast(dtype, strict=False))

    if cast_exprs:
        df = df.with_columns(cast_exprs)

    return df
