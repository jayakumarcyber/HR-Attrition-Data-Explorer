"""Approval-gated HR data cleaning engine with strategy editing and audit reports."""

from src.cleaning.cleaner import (
    KNOWN_SYNONYMS,
    apply_cleaning_plan,
    format_cleaning_report_markdown,
    preview_normalization_mappings,
    propose_cleaning_actions,
)

__all__ = [
    "KNOWN_SYNONYMS",
    "apply_cleaning_plan",
    "format_cleaning_report_markdown",
    "preview_normalization_mappings",
    "propose_cleaning_actions",
]
