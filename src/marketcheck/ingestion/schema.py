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

# A date with the year last: `01/16/2024`, `1-16-2024`, `16.01.2024 09:30`.
_YEAR_LAST_DATE = r"^(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})(\D.*)?$"
# Any numeric date, year first or last.
_DATE_LIKE = r"^(?:\d{4}[/-]\d{1,2}[/-]\d{1,2}|\d{1,2}[/.-]\d{1,2}[/.-]\d{4})"
# Offset (`-05:00`, `-0500`, `-05`) or `Z`, only after a time so that the year in
# `01-16-2024` doesn't match.
_OFFSET_SUFFIX = r"\d{1,2}:\d{2}.*(?:[+-]\d{2}(?::?\d{2})?|Z)$"
_NUMERIC = r"^\d+(?:\.\d*)?$"

# (smallest value, units per second). Plausible dates differ by 1000x between units,
# so magnitude identifies the unit. 1e8 seconds is 1973.
_EPOCH_UNITS: tuple[tuple[int, int], ...] = (
    (10**17, 10**9),
    (10**14, 10**6),
    (10**11, 10**3),
    (10**8, 1),
)
_EPOCH_LIMIT = 10**19
# Compact dates (`20240102`) fall below every epoch range above.
_COMPACT_DATE_RANGE = (19000101, 21001231)


def _clean_strings(series: pl.Series) -> pl.Series:
    """Strip surrounding whitespace and treat empty strings as null."""
    stripped = series.str.strip_chars()
    return stripped.set(stripped == "", None)


def _numeric_timestamps(series: pl.Series) -> pl.Series | None:
    """Return the column as numbers if it holds epochs or compact dates, else None.

    Text columns containing any dates don't count; a stray number there is invalid.
    """
    if series.dtype.is_numeric():
        return series
    if series.dtype != pl.String:
        return None
    numeric = series.str.contains(_NUMERIC)
    if not numeric.any() or series.str.contains(_DATE_LIKE).any():
        return None
    has_fraction = series.filter(numeric.fill_null(False)).str.contains(".", literal=True).any()
    return series.cast(pl.Float64 if has_fraction else pl.Int64, strict=False)


def _is_compact_date(numbers: pl.Series) -> bool:
    """Whether numeric timestamps are `YYYYMMDD` dates rather than epochs."""
    low, high = _COMPACT_DATE_RANGE
    return bool(numbers.is_between(low, high).any())


def _parse_numeric_timestamps(numbers: pl.Series) -> pl.Series:
    """Parse `YYYYMMDD` dates (naive) or epochs (UTC). Anything else becomes null."""
    if _is_compact_date(numbers):
        text = numbers.cast(pl.Int64, strict=False).cast(pl.String)
        return text.str.to_date("%Y%m%d", strict=False).cast(pl.Datetime("us"))

    value = pl.col("timestamp")
    micros = pl.lit(None, dtype=pl.Int64)
    for smallest, per_second in reversed(_EPOCH_UNITS):
        # Integers stay integers: a nanosecond epoch does not fit a Float64 exactly.
        if per_second > 10**6:
            scaled = value // (per_second // 10**6)
        else:
            scaled = value * (10**6 // per_second)
        in_unit = (value >= smallest) & (value < min(smallest * 1000, _EPOCH_LIMIT))
        micros = pl.when(in_unit).then(scaled.cast(pl.Int64, strict=False)).otherwise(micros)

    frame = numbers.alias("timestamp").to_frame()
    return frame.select(
        micros.cast(pl.Datetime("us")).dt.replace_time_zone("UTC").alias("timestamp")
    ).to_series()


def _year_last_to_iso(series: pl.Series) -> pl.Series:
    """Rewrite year-last dates as ISO, inferring day/month order from the column.

    polars assumes day-first. Here, a value above 12 settles the order.

    Raises:
        ValueError: If the order is ambiguous or contradictory.
    """
    parts = series.to_frame("raw").select(
        pl.col("raw"),
        pl.col("raw").str.extract(_YEAR_LAST_DATE, 1).cast(pl.Int64).alias("first"),
        pl.col("raw").str.extract(_YEAR_LAST_DATE, 2).cast(pl.Int64).alias("second"),
        pl.col("raw").str.extract(_YEAR_LAST_DATE, 3).alias("year"),
        pl.col("raw").str.extract(_YEAR_LAST_DATE, 4).fill_null("").alias("rest"),
    )
    year_last = parts.filter(pl.col("year").is_not_null())
    if year_last.height == 0:
        return series

    first, second = year_last["first"], year_last["second"]
    day_first = bool((first.is_between(13, 31) & second.is_between(1, 12)).any())
    month_first = bool((second.is_between(13, 31) & first.is_between(1, 12)).any())
    if day_first == month_first:
        example = year_last["raw"][0]
        problem = (
            "mix month/day and day/month order"
            if day_first
            else "could be month/day or day/month"
        )
        raise ValueError(
            f"timestamps like {example!r} {problem}; "
            "use ISO dates (YYYY-MM-DD) so they cannot be misread"
        )

    month, day = ("second", "first") if day_first else ("first", "second")
    iso = pl.concat_str(
        pl.col("year"),
        pl.lit("-"),
        pl.col(month).cast(pl.String).str.zfill(2),
        pl.lit("-"),
        pl.col(day).cast(pl.String).str.zfill(2),
        pl.col("rest"),
    )
    return parts.select(
        pl.when(pl.col("year").is_not_null()).then(iso).otherwise(pl.col("raw")).alias("raw")
    ).to_series()


def describe_timestamp_timezone(df: pl.DataFrame) -> str | None:
    """Describe what timezone information the source timestamps carried.

    Must be called before `coerce_dtypes`, which converts everything to naive ET.

    Args:
        df: Raw input DataFrame.

    Returns:
        - `None`: no timestamp column
        - a timezone name, e.g. `"UTC"`: timezone-aware timestamps, or epochs
        - `"naive"`: no timezone information
        - `"mixed"`: aware and naive values in the same column
        - `"unparsed"`: no recognisable timestamps
    """
    # Matched the way `coerce_dtypes` normalises names, so `Timestamp` works too.
    name = next((col for col in df.columns if col.strip().lower() == "timestamp"), None)
    if name is None:
        return None

    series = df.get_column(name)
    dtype = series.dtype

    if isinstance(dtype, pl.Datetime):
        # Differing offsets (+00:00 and -05:00) are fine: polars resolves them to UTC.
        return dtype.time_zone if dtype.time_zone is not None else TZ_NAIVE

    if dtype == pl.String:
        series = _clean_strings(series)

    numbers = _numeric_timestamps(series)
    if numbers is not None:
        if _is_compact_date(numbers):
            return TZ_NAIVE
        parsed = _parse_numeric_timestamps(numbers)
        return "UTC" if parsed.null_count() < parsed.len() else TZ_UNPARSED

    if dtype == pl.String:
        # Mixed aware and naive values matter because some become null in coercion.
        values = series.drop_nulls()
        if values.len() == 0:
            return TZ_UNPARSED

        # Ignore garbage values, which would otherwise look naive and report a false mixture.
        date_like = values.filter(values.str.contains(_DATE_LIKE))
        if date_like.len() == 0:
            return TZ_UNPARSED

        has_offset = date_like.str.contains(_OFFSET_SUFFIX)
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

    Raises:
        ValueError: If the day/month order of year-last dates cannot be determined.
    """
    # Normalize column names to lowercase
    df = df.rename({col: col.strip().lower() for col in df.columns})

    text_columns = [c for c in EXPECTED_DTYPES if c in df.columns and df.schema[c] == pl.String]
    df = df.with_columns([_clean_strings(df.get_column(c)) for c in text_columns])

    # Step 1: parse timestamps. Numbers first, since a plain cast reads them as microseconds.
    if "timestamp" in df.columns:
        numbers = _numeric_timestamps(df.get_column("timestamp"))
        if numbers is not None:
            df = df.with_columns(_parse_numeric_timestamps(numbers).alias("timestamp"))

    # Then text. Parse eagerly: format inference inside an expression raises on offsets.
    # Don't use cast(Datetime), where one bad value nulls the whole column.
    if "timestamp" in df.columns and df.schema["timestamp"] == pl.String:
        series = _year_last_to_iso(df.get_column("timestamp")).alias("timestamp")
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
        cast_expr = pl.col(col_name).cast(dtype, strict=False)
        if col_name == "volume" and df.schema["volume"] == pl.String:
            # Fall back to float for text like "1000.0"; trying int first keeps large values exact.
            as_float = pl.col("volume").cast(pl.Float64, strict=False)
            cast_expr = pl.coalesce(cast_expr, as_float.cast(dtype, strict=False))
        cast_exprs.append(cast_expr)

    if cast_exprs:
        df = df.with_columns(cast_exprs)

    return df
