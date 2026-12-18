"""Tests for Phase 3 approval-gated cleaning, strategy editing, and synonyms."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import RAW_DATASET_PATH
from src.cleaning.cleaner import (
    apply_cleaning_plan,
    format_cleaning_report_markdown,
    propose_cleaning_actions,
)
from src.ingestion.loader import load_dataset_from_path
from src.ingestion.profiler import profile_dataframe


def test_cleaning_approval_and_raw_preservation(tmp_path: Path) -> None:
    raw_df, _ = load_dataset_from_path(RAW_DATASET_PATH, is_sample_dataset=True)
    raw_snapshot = raw_df.copy(deep=True)

    profile = profile_dataframe(raw_df)
    actions = propose_cleaning_actions(raw_df, profile)

    missing_cols = {a.column for a in actions if a.category == "missing_values"}
    assert {"DistanceFromHome", "EnvironmentSatisfaction", "MonthlyIncome"}.issubset(missing_cols)

    cleaned_df, report = apply_cleaning_plan(
        raw_df,
        actions,
        target_col="Attrition",
        save_dir=tmp_path,
        source_filename="hr_attrition_raw.csv",
    )

    pd.testing.assert_frame_equal(raw_df, raw_snapshot)
    assert report.raw_missing_cells == 22
    assert report.cleaned_missing_cells == 0
    assert "EmployeeID" in report.excluded_identifier_cols
    assert (tmp_path / "hr_attrition_cleaned.csv").exists()
    assert (tmp_path / "cleaning_report.json").exists()
    assert (tmp_path / "cleaning_report.md").exists()
    assert cleaned_df.isna().sum().sum() == 0
    assert "Applied Actions" in format_cleaning_report_markdown(report)


def test_cleaning_edit_strategy_synonym_and_rejection(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "EmployeeID": ["E1", "E2", "E2", "E3", "E4"],
            "Department": ["Sales", "R&D", "R&D", "HR", "Sales"],
            "MonthlyIncome": [4000.0, None, None, 6000.0, 8000.0],
            "DistanceFromHome": [5.0, 10.0, 10.0, None, 20.0],
            "Attrition": ["Yes", "No", "No", "No", None],
        }
    )
    profile = profile_dataframe(df)
    actions = propose_cleaning_actions(df, profile)

    # Target missing label action must NEVER be auto-approved
    target_action = next(a for a in actions if a.column == "Attrition")
    assert target_action.safe_to_automate is False
    assert target_action.approved is False

    # Edit MonthlyIncome strategy to mean_impute; reject DistanceFromHome
    for act in actions:
        if act.column == "MonthlyIncome":
            act.strategy = "mean_impute"
        elif act.column == "DistanceFromHome":
            act.approved = False

    cleaned, report = apply_cleaning_plan(df, actions, target_col="Attrition", save_dir=tmp_path)
    assert "Research & Development" in cleaned["Department"].values
    assert "Human Resources" in cleaned["Department"].values
    assert cleaned["MonthlyIncome"].isna().sum() == 0
    assert cleaned["DistanceFromHome"].isna().sum() == 1
    assert cleaned["Attrition"].isna().sum() == 1
    assert any(m["original"] == "R&D" for m in report.normalization_mappings)
