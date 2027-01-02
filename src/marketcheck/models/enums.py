"""Core enumerations used across MarketCheck."""

from enum import Enum


class Severity(str, Enum):
    """How severe a validation finding is.

    Severity belongs to a rule and is static. It describes how bad a finding would be
    if it occurred:
    - critical: data is unusable
    - warning: data is usable but has potential issues
    - info: data is usable and the finding is informational
    """

    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class Status(str, Enum):
    """Outcome status for a single validation rule.

    PASS means the rule checked the data and found nothing wrong. SKIP means it could not
    evaluate the data at all, e.g. a required column is missing or the bar frequency
    cannot be inferred. SKIP never worsens the overall status, and is never counted as
    a pass.
    """

    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"
    SKIP = "skip"


class Category(str, Enum):
    """Classification category for validation rules.

    What aspect of the data they validate: shape/columns, time, numbers, or
    market-specific concepts.
    """

    STRUCTURAL = "structural"
    TEMPORAL = "temporal"
    NUMERICAL = "numerical"
    FINANCIAL = "financial"
