"""Validation runner — iterates registered rules and collects results (rule execution)"""

from __future__ import annotations

import logging

from marketcheck.models.config import ValidationConfig
from marketcheck.models.dataset import CanonicalDataset
from marketcheck.models.enums import Severity, Status
from marketcheck.models.result import ValidationResult
from marketcheck.validators.base import REGISTRY, RuleContext

logger = logging.getLogger(__name__)


def run_validation(
    dataset: CanonicalDataset,
    config: ValidationConfig | None = None,
) -> list[ValidationResult]:
    """Run all registered validation rules against *dataset*.

    Rules that cannot run, or are disabled by name, are recorded as SKIP. Rules outside
    `config.enabled_categories` are omitted.

    Args:
        dataset: The canonical dataset to validate.
        config: Optional runtime configuration.

    Returns:
        One result per rule.
    """
    if config is None:
        config = ValidationConfig()

    context = RuleContext(config=config)
    results: list[ValidationResult] = []

    for rule_cls in REGISTRY:
        rule = rule_cls()

        # Report disabled rules as skips so the reader can see what was not checked.
        if rule.rule_id in config.disabled_rules:
            logger.debug("Skipping disabled rule: %s", rule.rule_id)
            results.append(
                ValidationResult(
                    rule_id=rule.rule_id,
                    rule_name=rule.rule_name,
                    category=rule.category,
                    severity=rule.default_severity,
                    status=Status.SKIP,
                    message="Rule disabled by configuration.",
                )
            )
            continue

        # A category filter narrows the scope on purpose, so omit the rest entirely.
        if config.enabled_categories and rule.category not in config.enabled_categories:
            logger.debug("Skipping rule outside enabled categories: %s", rule.rule_id)
            continue

        try:
            result = rule.validate(dataset, context)
            results.append(result)
        except NotImplementedError as exc:
            logger.warning("Rule not yet implemented, skipping: %s (%s)", rule.rule_id, exc)
            # SKIP, not PASS: nothing was checked.
            results.append(
                ValidationResult(
                    rule_id=rule.rule_id,
                    rule_name=rule.rule_name,
                    category=rule.category,
                    severity=rule.default_severity,
                    status=Status.SKIP,
                    message=f"Rule not yet implemented: {rule.rule_id}",
                )
            )
        except Exception:
            logger.exception("Unexpected error in rule %s", rule.rule_id)
            results.append(
                ValidationResult(
                    rule_id=rule.rule_id,
                    rule_name=rule.rule_name,
                    category=rule.category,
                    severity=Severity.CRITICAL,
                    status=Status.FAIL,
                    message=f"Unexpected error running rule: {rule.rule_id}",
                )
            )

    return results
