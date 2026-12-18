"""Tests for Phase 4 analytics KPIs, filters, Plotly charts, and dynamic EvidenceBundle."""

from __future__ import annotations

import pandas as pd

from config import RAW_DATASET_PATH
from src.analytics.charts import (
    plot_age_group_attrition,
    plot_attrition_donut,
    plot_group_attrition_bar,
    plot_numeric_comparison_box,
    plot_tenure_attrition,
)
from src.analytics.evidence import build_deterministic_insight, build_evidence_bundle
from src.analytics.filters import apply_filters, discover_filter_columns
from src.analytics.metrics import (
    compute_age_band_attrition,
    compute_group_attrition,
    compute_kpis,
    compute_numeric_comparison,
    compute_tenure_band_attrition,
    compute_top_attrition_drivers,
    detect_resignation_reason_column,
)
from src.ingestion.loader import load_dataset_from_path
from src.schemas import FilterSpec


def test_kpis_and_group_metrics_on_raw_dataset() -> None:
    df, _ = load_dataset_from_path(RAW_DATASET_PATH, is_sample_dataset=True)
    kpis = compute_kpis(df, target_col="Attrition")
    assert kpis.total_employees == 1200
    assert kpis.employees_left == 230
    assert kpis.employees_remaining == 970
    assert kpis.attrition_rate_pct == 19.17
    assert kpis.low_sample_warning is False

    dept_df = compute_group_attrition(df, "Department", "Attrition")
    dept_rates = dict(zip(dept_df["Department"], dept_df["attrition_rate_pct"]))
    assert dept_rates["Sales"] == 21.93
    assert dept_rates["Research & Development"] == 15.63
    assert dept_rates["Human Resources"] == 11.11

    ot_df = compute_group_attrition(df, "OverTime", "Attrition")
    ot_rates = dict(zip(ot_df["OverTime"], ot_df["attrition_rate_pct"]))
    assert ot_rates["Yes"] == 27.49
    assert ot_rates["No"] == 15.85

    assert not compute_age_band_attrition(df, "Attrition").empty
    assert not compute_tenure_band_attrition(df, "Attrition").empty
    assert set(compute_numeric_comparison(df, "MonthlyIncome", "Attrition")["attrition_group"]) == {"No", "Yes"}


def test_filters_empty_state_and_charts() -> None:
    df, _ = load_dataset_from_path(RAW_DATASET_PATH, is_sample_dataset=True)
    cols = discover_filter_columns(df, target_col="Attrition", identifier_cols=["EmployeeID"])
    assert "EmployeeID" not in cols["categorical"]
    assert "Department" in cols["categorical"]
    assert "Age" in cols["numeric"]

    spec = FilterSpec(categorical_filters={"Department": ["Sales"], "OverTime": ["Yes"]})
    filtered = apply_filters(df, spec)
    expected = df[(df["Department"] == "Sales") & (df["OverTime"] == "Yes")]
    assert len(filtered) == len(expected)

    empty_df = apply_filters(df, FilterSpec(categorical_filters={"Department": []}))
    assert empty_df.empty
    empty_kpi = compute_kpis(empty_df, target_col="Attrition", baseline_df=df)
    assert empty_kpi.total_employees == 0
    assert empty_kpi.attrition_rate_pct == 0.0
    assert empty_kpi.low_sample_warning is True

    kpis = compute_kpis(filtered, target_col="Attrition", baseline_df=df)
    assert len(plot_attrition_donut(kpis).data) == 1
    assert len(plot_group_attrition_bar(compute_group_attrition(filtered, "Department"), "Department", "Dept").data) >= 1
    assert len(plot_numeric_comparison_box(filtered, "DistanceFromHome").data) >= 1
    assert len(plot_age_group_attrition(compute_age_band_attrition(empty_df)).layout.annotations) == 1
    assert len(plot_tenure_attrition(compute_tenure_band_attrition(filtered)).data) >= 1


def test_evidence_bundle_privacy_and_dynamic_custom_schema() -> None:
    # Custom CSV with non-standard column names + tiny subgroup (n=5)
    df = pd.DataFrame(
        {
            "EmpCode": [f"EMP{i:03d}" for i in range(30)],
            "Division": ["Engineering"] * 25 + ["TinyPod"] * 5,
            "AnnualBonus": [1000 + i * 50 for i in range(30)],
            "Attrition": ["Yes"] * 8 + ["No"] * 17 + ["Yes"] * 3 + ["No"] * 2,
        }
    )
    bundle = build_evidence_bundle(
        df,
        df,
        FilterSpec(),
        target_col="Attrition",
        identifier_cols=["EmpCode"],
    )
    assert "EmpCode" not in bundle.available_columns
    assert bundle.suppressed_subgroups_count >= 1
    assert not any("TinyPod" in it.group_label for it in bundle.evidence_items)
    assert any(it.category == "Division" for it in bundle.evidence_items)
    assert any(it.category == "AnnualBonus" for it in bundle.evidence_items)

    insight = build_deterministic_insight(bundle, "Why did Division quit?", fallback_reason="offline")
    assert insight.used_fallback is True
    assert any("Division" in p for p in insight.observed_patterns)
    assert any("caus" in a.lower() for a in insight.unverified_assumptions)


def test_target_column_matching_priority_dimension_does_not_crash() -> None:
    df, _ = load_dataset_from_path(RAW_DATASET_PATH, is_sample_dataset=True)

    # Selecting OverTime or Age as target_col must not produce duplicate column DataFrames
    assert compute_group_attrition(df, "OverTime", target_col="OverTime").empty
    assert compute_age_band_attrition(df, target_col="Age", age_col="Age").empty
    assert compute_tenure_band_attrition(df, target_col="YearsAtCompany", tenure_col="YearsAtCompany").empty
    assert compute_numeric_comparison(df, "MonthlyIncome", target_col="MonthlyIncome").empty

    for candidate_target in ("OverTime", "Age"):
        bundle = build_evidence_bundle(
            df,
            df,
            FilterSpec(),
            target_col=candidate_target,
            identifier_cols=["EmployeeID"],
        )
        assert bundle.filtered_rows == 1200
        assert all(item.category != candidate_target for item in bundle.evidence_items)


def test_why_leaving_factor_cards_resignation_reason_separation_and_filters() -> None:
    df, _ = load_dataset_from_path(RAW_DATASET_PATH, is_sample_dataset=True)
    discovered = discover_filter_columns(df, target_col="Attrition", identifier_cols=["EmployeeID"])

    # Full dataset: missing resignation reason column cleanly flagged, exact Pandas numbers
    full_res = compute_top_attrition_drivers(
        df,
        target_col="Attrition",
        categorical_cols=discovered["categorical"],
        numeric_cols=discovered["numeric"],
    )
    assert full_res["has_resignation_reason_col"] is False
    assert (
        full_res["resignation_reason_notice"]
        == "Actual resignation reasons are not available in this dataset. These findings show statistical patterns, not confirmed reasons for leaving."
    )
    assert "1,200 employees" in full_res["main_findings_summary"]
    assert "19.17%" in full_res["main_findings_summary"]

    ot_cards = [c for c in full_res["factor_cards"] if c["factor_name"] == "OverTime"]
    assert len(ot_cards) == 1
    assert ot_cards[0]["attrition_rate_pct"] == 27.49
    assert ot_cards[0]["sample_size"] == 342
    assert ot_cards[0]["pattern_status"] == "higher"
    assert "does not prove" in ot_cards[0]["important_note"].lower()

    # Dynamic filter change updates factor cards and main findings summary
    filtered = apply_filters(
        df,
        FilterSpec(categorical_filters={"Department": ["Sales"]}, numeric_ranges={"Age": [22, 37]}),
    )
    filt_res = compute_top_attrition_drivers(
        filtered,
        target_col="Attrition",
        categorical_cols=discovered["categorical"],
        numeric_cols=discovered["numeric"],
    )
    assert filt_res["main_findings_summary"] != full_res["main_findings_summary"]
    assert f"{len(filtered):,} employees" in filt_res["main_findings_summary"]

    # Small sample warning triggers 'insufficient' badge (< 30) on tight subgroup
    small_df = df.head(45).copy()
    small_res = compute_top_attrition_drivers(
        small_df,
        target_col="Attrition",
        categorical_cols=discovered["categorical"],
        numeric_cols=discovered["numeric"],
    )
    assert "45 employees" in small_res["main_findings_summary"]
    assert any(c["pattern_status"] == "insufficient" for c in small_res["factor_cards"])

    # Explicit resignation reason column detection when present
    with_reason = df.copy()
    with_reason["ResignationReason"] = "Compensation"
    assert detect_resignation_reason_column(with_reason.columns) == "ResignationReason"
    reason_res = compute_top_attrition_drivers(
        with_reason,
        target_col="Attrition",
        categorical_cols=discovered["categorical"],
        numeric_cols=discovered["numeric"],
    )
    assert reason_res["has_resignation_reason_col"] is True
    assert reason_res["resignation_reason_col"] == "ResignationReason"
