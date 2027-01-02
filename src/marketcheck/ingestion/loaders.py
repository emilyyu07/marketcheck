"""File loaders for CSV and Parquet data sources.

Each loader raises a clear exception if the file is missing or cannot be parsed.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl


# for CSV files
def load_csv(path: str | Path) -> pl.DataFrame:
    """Load a CSV file into a Polars DataFrame, with every column as text.

    Types are converted later by `coerce_dtypes`. polars infers them from the first
    rows only, so a late `N/A` would abort the load, and it reads `01/02/2024` as
    1 February.

    Args:
        path: Path to the CSV file.

    Returns:
        Raw DataFrame of string columns, with values as-is from the file.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file cannot be parsed as CSV.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")
    try:
        return pl.read_csv(path, infer_schema=False)
    except Exception as exc:
        raise ValueError(f"Failed to parse CSV file {path}: {exc}") from exc

# for parquet files
def load_parquet(path: str | Path) -> pl.DataFrame:
    """Load a Parquet file into a Polars DataFrame.

    Args:
        path: Path to the Parquet file.

    Returns:
        Raw DataFrame with data as-is from the file.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file cannot be parsed as Parquet.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Parquet file not found: {path}")
    try:
        return pl.read_parquet(path)
    except Exception as exc:
        raise ValueError(f"Failed to parse Parquet file {path}: {exc}") from exc
