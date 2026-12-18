"""Deterministic analytics filters, metrics, Plotly charts, and evidence builder."""

from src.analytics.charts import (
    plot_age_group_attrition,
    plot_attrition_donut,
    plot_group_attrition_bar,
    plot_numeric_comparison_box,
    plot_tenure_attrition,
)
from src.analytics.evidence import build_deterministic_insight, build_evidence_bundle
from src.analytics.filters import (
    apply_filters,
    discover_filter_columns,
    get_baseline_numeric_ranges,
    summarize_active_filters,
)
from src.analytics.metrics import (
    compute_age_band_attrition,
    compute_group_attrition,
    compute_kpis,
    compute_numeric_comparison,
    compute_tenure_band_attrition,
)

__all__ = [
    "apply_filters",
    "build_deterministic_insight",
    "build_evidence_bundle",
    "compute_age_band_attrition",
    "compute_group_attrition",
    "compute_kpis",
    "compute_numeric_comparison",
    "compute_tenure_band_attrition",
    "discover_filter_columns",
    "get_baseline_numeric_ranges",
    "plot_age_group_attrition",
    "plot_attrition_donut",
    "plot_group_attrition_bar",
    "plot_numeric_comparison_box",
    "plot_tenure_attrition",
    "summarize_active_filters",
]
