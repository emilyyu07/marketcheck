"""Structural validation rules (5 rules).

These rules check the structure of the dataset,
including required columns, data types, and timestamp ordering.

Rule 1: MissingColumns
Rule 2: InvalidDtypes
Rule 3: UnsortedTimestamps
Rule 4: NullValues
Rule 5: DuplicateTimestamps
"""

import polars as pl

from marketcheck.ingestion.schema import EXPECTED_DTYPES, REQUIRED_COLUMNS
from marketcheck.models.dataset import CanonicalDataset
from marketcheck.models.enums import Category, Severity, Status
from marketcheck.models.result import ValidationResult
from marketcheck.validators.base import RuleContext, ValidationRule, register

'''
Rule 1: Missing Required Columns
Checks if the dataset contains all required columns.
If any required columns are missing, the rule fails.
Produces CRITICAL severity regardless of which column(s) are missing.
'''
@register
class MissingColumns(ValidationRule):
    rule_id = "structural.missing_columns"
    rule_name = "Missing Required Columns"
    category = Category.STRUCTURAL
    default_severity = Severity.CRITICAL

    def validate(self, dataset: CanonicalDataset, context: RuleContext) -> ValidationResult:
        missing = [col for col in REQUIRED_COLUMNS if col not in dataset.df.columns]

        if not missing:
            return ValidationResult(
                rule_id=self.rule_id,
                rule_name=self.rule_name,
                category=self.category,
                severity=self.default_severity,
                status=Status.PASS,
                message="All required columns are present.",
            )

        return ValidationResult(
            rule_id=self.rule_id,
            rule_name=self.rule_name,
            category=self.category,
            severity=self.default_severity,
            status=Status.FAIL,
            message=f"{len(missing)} required column(s) missing: {missing}",
            details={"missing_columns": missing},
            affected_rows=0,
        )


'''
Rule 2: Invalid Data Types
Checks if the dataset columns have the expected data types.
If any column has an unexpected data type, the rule fails.
Produces CRITICAL severity regardless of which column(s) have unexpected data types.
'''
@register
class InvalidDtypes(ValidationRule):
    rule_id = "structural.invalid_dtypes"
    rule_name = "Invalid Data Types"
    category = Category.STRUCTURAL
    default_severity = Severity.CRITICAL

    def validate(self, dataset: CanonicalDataset, context: RuleContext) -> ValidationResult:
        df = dataset.df

        # Only columns that exist can have their dtype judged; MissingColumns owns
        # absence, so listing missing columns here would double-report.
        checked_cols = [col for col in EXPECTED_DTYPES if col in df.columns]

        # Without this guard, checking zero columns would report a pass.
        if not checked_cols:
            return ValidationResult(
                rule_id=self.rule_id,
                rule_name=self.rule_name,
                category=self.category,
                severity=self.default_severity,
                status=Status.SKIP,
                message="None of the expected columns are present; skipped.",
            )

        mismatches = {
            col: {"expected": str(EXPECTED_DTYPES[col]), "actual": str(df.schema[col])}
            for col in checked_cols
            if df.schema[col] != EXPECTED_DTYPES[col]
        }

        if not mismatches:
            # State how much was actually inspected. "All column dtypes match the
            # expected schema" would overstate a check of 1 of 6 columns.
            total_expected = len(EXPECTED_DTYPES)
            if len(checked_cols) == total_expected:
                message = f"All {total_expected} expected columns have correct dtypes."
            else:
                message = (
                    f"All {len(checked_cols)} of {total_expected} expected column(s) "
                    "present have correct dtypes."
                )
            return ValidationResult(
                rule_id=self.rule_id,
                rule_name=self.rule_name,
                category=self.category,
                severity=self.default_severity,
                status=Status.PASS,
                message=message,
            )

        return ValidationResult(
            rule_id=self.rule_id,
            rule_name=self.rule_name,
            category=self.category,
            severity=self.default_severity,
            status=Status.FAIL,
            message=f"{len(mismatches)} column(s) have unexpected dtypes: {list(mismatches)}",
            details={"mismatched_columns": mismatches},
            affected_rows=dataset.row_count,
        )


'''
Rule 3: Unsorted Timestamps
Checks if the timestamps in the dataset are in ascending order.
If any timestamp is earlier than the one before it, the rule warns.
Produces WARNING severity regardless of which row(s) are out of order.

Key notes:
- equal consecutive timestamps are not flagged here (DuplicateTimestamps owns them)
- null timestamps are not flagged here (NullValues owns them)
'''
@register
class UnsortedTimestamps(ValidationRule):
    rule_id = "structural.unsorted_timestamps"
    rule_name = "Unsorted Timestamps"
    category = Category.STRUCTURAL
    default_severity = Severity.WARNING

    def validate(self, dataset: CanonicalDataset, context: RuleContext) -> ValidationResult:
        df = dataset.df

        # MissingColumns owns absent columns; skip rather than crash or double-report.
        if "timestamp" not in df.columns:
            return ValidationResult(
                rule_id=self.rule_id,
                rule_name=self.rule_name,
                category=self.category,
                severity=self.default_severity,
                status=Status.SKIP,
                message="No timestamp column present; skipped.",
            )

        # Trivially sorted with 0 or 1 rows -- nothing to compare.
        if df.height < 2:
            return ValidationResult(
                rule_id=self.rule_id,
                rule_name=self.rule_name,
                category=self.category,
                severity=self.default_severity,
                status=Status.SKIP,
                message="Fewer than 2 rows, so sort order is not meaningful; skipped.",
            )

        # Compare each row with the previous one. Null comparisons drop out.
        violations_df = (
            df.select(
                pl.int_range(0, df.height).alias("index"),
                pl.col("timestamp").alias("current_timestamp"),
                pl.col("timestamp").shift(1).alias("previous_timestamp"),
            )
            .filter(pl.col("current_timestamp") < pl.col("previous_timestamp"))
        )

        violation_count = violations_df.height

        if violation_count == 0:
            return ValidationResult(
                rule_id=self.rule_id,
                rule_name=self.rule_name,
                category=self.category,
                severity=self.default_severity,
                status=Status.PASS,
                message="Timestamps are sorted in ascending order.",
            )

        capped = violations_df.head(context.config.max_rows_in_details)
        violations = [
            {
                "index": row["index"],
                "previous_timestamp": row["previous_timestamp"],
                "current_timestamp": row["current_timestamp"],
            }
            for row in capped.iter_rows(named=True)
        ]

        first = violations[0]
        message = (
            f"{violation_count} row(s) out of order "
            f"(first at index {first['index']}: "
            f"{first['previous_timestamp']} -> {first['current_timestamp']})."
        )

        return ValidationResult(
            rule_id=self.rule_id,
            rule_name=self.rule_name,
            category=self.category,
            severity=self.default_severity,
            status=Status.WARN,
            message=message,
            details={"violations": violations},
            affected_rows=violation_count,
        )

'''
Rule 4: Null / Missing Values
Checks if any required columns contain null or missing values.
If any required columns contain null values, the rule warns.
Produces WARNING severity regardless of which column(s) have nulls.
'''
@register
class NullValues(ValidationRule):
    rule_id = "structural.null_values"
    rule_name = "Null / Missing Values"
    category = Category.STRUCTURAL
    default_severity = Severity.WARNING

    def validate(self, dataset: CanonicalDataset, context: RuleContext) -> ValidationResult:
        df = dataset.df

        # MissingColumns owns absent columns; only check columns that exist.
        checked_cols = [col for col in REQUIRED_COLUMNS if col in df.columns]

        # Nothing to inspect, so skip rather than pass.
        if not checked_cols:
            return ValidationResult(
                rule_id=self.rule_id,
                rule_name=self.rule_name,
                category=self.category,
                severity=self.default_severity,
                status=Status.SKIP,
                message="None of the required columns are present; skipped.",
            )

        # Per-column null counts -- only columns with at least one null.
        null_counts = {
            col: count
            for col in checked_cols
            if (count := df[col].null_count()) > 0
        }

        if not null_counts:
            return ValidationResult(
                rule_id=self.rule_id,
                rule_name=self.rule_name,
                category=self.category,
                severity=self.default_severity,
                status=Status.PASS,
                message="No null values found in required columns.",
            )

        # Row-level count: rows with a null in ANY checked column, counted once
        # each (not once per affected column). Single vectorized pass.
        any_null_expr = pl.any_horizontal(
            [pl.col(col).is_null() for col in checked_cols]
        )
        affected_rows = df.select(any_null_expr.sum()).item()

        message = (
            f"{len(null_counts)} column(s) contain null values, "
            f"affecting {affected_rows} row(s): {null_counts}."
        )

        return ValidationResult(
            rule_id=self.rule_id,
            rule_name=self.rule_name,
            category=self.category,
            severity=self.default_severity,
            status=Status.WARN,
            message=message,
            details={"null_counts": null_counts},
            affected_rows=affected_rows,
        )


'''
Rule 5: Duplicate Timestamps
Checks whether any timestamp value appears on more than one row, anywhere in
the dataset. If any does, the rule fails.
Produces CRITICAL severity regardless of which row(s) are affected.

Key notes:
- null timestamps are not treated as duplicates of each other (NullValues owns them)
- affected_rows counts individual rows, not distinct duplicated values
'''
@register
class DuplicateTimestamps(ValidationRule):
    rule_id = "structural.duplicate_timestamps"
    rule_name = "Duplicate Timestamps"
    category = Category.STRUCTURAL
    default_severity = Severity.CRITICAL

    def validate(self, dataset: CanonicalDataset, context: RuleContext) -> ValidationResult:
        df = dataset.df

        # MissingColumns owns absent columns; skip rather than crash or double-report.
        if "timestamp" not in df.columns:
            return ValidationResult(
                rule_id=self.rule_id,
                rule_name=self.rule_name,
                category=self.category,
                severity=self.default_severity,
                status=Status.SKIP,
                message="No timestamp column present; skipped.",
            )

        # Trivially no duplicates possible with 0 or 1 rows.
        if df.height < 2:
            return ValidationResult(
                rule_id=self.rule_id,
                rule_name=self.rule_name,
                category=self.category,
                severity=self.default_severity,
                status=Status.SKIP,
                message="Fewer than 2 rows, so a duplicate is impossible; skipped.",
            )

        # Attach the original row index before any filtering/grouping, so
        # reported indices always refer to positions in the real dataset.
        indexed = df.select(
            pl.int_range(0, df.height).alias("index"),
            pl.col("timestamp"),
        )

        # NullValues owns nulls; exclude them so multiple nulls are never
        # treated as duplicates of each other.
        non_null = indexed.filter(pl.col("timestamp").is_not_null())

        # Group by timestamp value and count occurrences anywhere in the
        # dataset (not just adjacent rows), then keep only groups that repeat.
        dup_counts = (
            non_null.group_by("timestamp")
            .agg(pl.len().alias("count"))
            .filter(pl.col("count") > 1)
        )

        if dup_counts.height == 0:
            return ValidationResult(
                rule_id=self.rule_id,
                rule_name=self.rule_name,
                category=self.category,
                severity=self.default_severity,
                status=Status.PASS,
                message="No duplicate timestamps found.",
            )

        # Recover every row belonging to a duplicated timestamp value, in
        # original row order (group_by row order is not guaranteed stable).
        violations_df = non_null.join(dup_counts, on="timestamp", how="inner").sort("index")

        affected_rows = violations_df.height
        distinct_duplicated_values = dup_counts.height

        capped = violations_df.head(context.config.max_rows_in_details)
        violations = [
            {
                "index": row["index"],
                "timestamp": row["timestamp"],
                "count": row["count"],
            }
            for row in capped.iter_rows(named=True)
        ]

        first = violations[0]
        message = (
            f"{affected_rows} row(s) share {distinct_duplicated_values} duplicated "
            f"timestamp value(s) (first: {first['timestamp']}, "
            f"appearing {first['count']} time(s))."
        )

        return ValidationResult(
            rule_id=self.rule_id,
            rule_name=self.rule_name,
            category=self.category,
            severity=self.default_severity,
            status=Status.FAIL,
            message=message,
            details={"violations": violations},
            affected_rows=affected_rows,
        )