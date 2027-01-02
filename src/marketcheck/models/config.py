"""Validation configuration model"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict

from marketcheck.models.enums import Category


class ValidationConfig(BaseModel):
    """Runtime configuration for a validation run.

    Unknown keys are rejected so that typos are not silently ignored.
    """

    model_config = ConfigDict(extra="forbid")

    strict: bool = False
    """If True, treat WARNINGs as FAILs."""

    enabled_categories: list[Category] = []
    """If non-empty, only run rules in these categories. Empty = run all."""

    disabled_rules: list[str] = []
    """Rule IDs to skip."""

    max_rows_in_details: int = 50
    """Cap on how many affected rows to include in detailed output."""

    volume_anomaly_multiplier: float = 10.0
    """VolumeAnomaly: flag a bar when volume exceeds this multiple of its rolling median.

    Default 10.0 sits between genuine market events (typically 2-5x normal volume) and
    data errors such as unit confusion or decimal shifts (100x or more).
    """

    volume_anomaly_window: int = 20
    """VolumeAnomaly: centered rolling-window size, in bars, for the median baseline.

    Default 20 is about a month of daily bars, or 20 minutes of 1-minute bars.
    """

    price_jump_intraday_threshold: float = 0.20
    """SuspiciousPriceJump: fractional close-to-close move flagged WITHIN a session.

    Default 0.20 (20%). Exchange circuit breakers halt trading on 5-10% moves, so a 20%
    move between consecutive bars is well outside normal behaviour.
    """

    price_jump_overnight_threshold: float = 0.50
    """SuspiciousPriceJump: fractional close-to-close move flagged ACROSS a session boundary.

    Default 0.50 (50%), looser than the intraday threshold because overnight gaps are
    larger (earnings, news). Also applies to daily data, where every pair of bars crosses
    a session boundary.
    """

    gap_min_missing_bars: int = 1
    """GapsWithinSession: minimum missing bars for a gap to be reported.

    Default 1 reports every gap. Raise this to suppress noise on illiquid names, where
    many vendors emit no bar for a minute with no trades.
    """

    gap_frequency_dominance: float = 0.5
    """GapsWithinSession: fraction of intervals the most common bar spacing must EXCEED.

    Default 0.5 requires a strict majority. Below this the data is treated as irregular
    (e.g. tick data) and the rule skips.
    """

    split_ratio_tolerance: float = 0.02
    """Relative tolerance when matching a price ratio to a known stock-split ratio.

    Default 0.02 (2%). Normal trading also moves the price, so a 2:1 split rarely
    produces exactly 0.5.
    """

    output_format: str = "text"
    """Default output format: 'text' or 'json'."""

    output_path: Path | None = None
    """If set, write the report to this path instead of stdout."""
