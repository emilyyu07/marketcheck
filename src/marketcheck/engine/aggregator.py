"""Aggregator: combines individual rule results into a DatasetSummary (result summary)"""

from __future__ import annotations

from marketcheck.models.dataset import CanonicalDataset
from marketcheck.models.enums import Status
from marketcheck.models.result import DatasetSummary, ValidationResult


def aggregate(
    results: list[ValidationResult],
    dataset: CanonicalDataset,
) -> DatasetSummary:
    """Aggregate a list of validation results into a single summary.

    Args:
        results: Individual rule results.
        dataset: The dataset that was validated (for metadata).

    Returns:
        A DatasetSummary with counts, overall status, and all results.
    """
    total_passed = sum(1 for r in results if r.status == Status.PASS)
    total_warned = sum(1 for r in results if r.status == Status.WARN)
    total_failed = sum(1 for r in results if r.status == Status.FAIL)
    total_skipped = sum(1 for r in results if r.status == Status.SKIP)

    # Skips don't worsen the outcome, but a run with no real verdicts is WARN, not PASS.
    overall_message = ""
    if total_failed > 0:
        overall = Status.FAIL
    elif total_warned > 0:
        overall = Status.WARN
    elif total_passed > 0:
        overall = Status.PASS
    elif total_skipped > 0:
        overall = Status.WARN
        overall_message = (
            "No rule produced a verdict; every rule was skipped, so nothing about "
            "this data has actually been verified."
        )
    else:
        # No rules at all, so nothing was verified: same reasoning as all-skipped.
        overall = Status.WARN
        overall_message = "No rules were run, so nothing about this data has been verified."

    # Some rules pass on an empty frame (e.g. the columns exist), so force WARN here.
    if dataset.row_count == 0 and overall != Status.FAIL:
        overall = Status.WARN
        overall_message = (
            "Dataset contains no rows, so no data could be validated."
        )

    return DatasetSummary(
        source_path=dataset.source_path,
        ticker=dataset.ticker,
        row_count=dataset.row_count,
        start_time=dataset.start_time,
        end_time=dataset.end_time,
        overall_status=overall,
        overall_message=overall_message,
        # Includes skips, so it equals the sum of the four counts.
        total_rules_run=len(results),
        total_passed=total_passed,
        total_warned=total_warned,
        total_failed=total_failed,
        total_skipped=total_skipped,
        results=results,
    )
