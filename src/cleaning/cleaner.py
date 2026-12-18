"""Controlled, approval-gated data cleaning with editable strategies and before/after reports."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from config import PROCESSED_DIR
from src.ingestion.profiler import profile_dataframe
from src.schemas import CleaningAction, CleaningReport, DatasetProfile

KNOWN_SYNONYMS: dict[str, str] = {
    "r&d": "Research & Development",
    "research and development": "Research & Development",
    "hr": "Human Resources",
    "human resource": "Human Resources",
    "sales dept": "Sales",
    "y": "Yes",
    "n": "No",
}

STRATEGY_LABELS: dict[str, str] = {
    "median_impute": "Impute with column median",
    "mean_impute": "Impute with column mean",
    "mode_impute_int": "Impute with mode (integer cast)",
    "mode_impute_str": "Impute with mode (category)",
    "drop_missing_rows": "Drop rows with missing values",
    "drop_missing_target": "Drop rows missing target label",
    "drop_duplicates": "Drop exact duplicate rows",
    "strip_whitespace": "Strip leading/trailing whitespace",
    "standardize_title_case": "Standardize letter casing",
    "normalize_synonyms": "Map abbreviated categories to standard labels",
    "fix_negative_to_median": "Replace negative values with median",
    "exclude_identifier": "Exclude identifier from analytics & AI",
    "flag_only": "Preserve values and document in report",
}


def _is_integer_like_series(series: pd.Series) -> bool:
    non_null = pd.to_numeric(series.dropna(), errors="coerce").dropna()
    if non_null.empty:
        return False
    return bool(((non_null % 1) == 0).all())


def preview_normalization_mappings(df: pd.DataFrame, columns: list[str] | None = None) -> list[dict[str, str]]:
    """Return original -> normalized mappings for whitespace, casing, or synonym normalizations."""
    mappings: list[dict[str, str]] = []
    target_cols = columns or list(df.columns)
    for col in target_cols:
        if col not in df.columns:
            continue
        series = df[col]
        if not (pd.api.types.is_string_dtype(series) or series.dtype == object):
            continue
        for raw_val in series.dropna().astype(str).unique():
            stripped = raw_val.strip()
            syn = KNOWN_SYNONYMS.get(stripped.lower())
            normalized = syn if syn is not None else stripped
            if normalized != raw_val:
                mappings.append(
                    {
                        "column": col,
                        "original": raw_val,
                        "normalized": normalized,
                    }
                )
    return mappings


def propose_cleaning_actions(
    df: pd.DataFrame,
    profile: DatasetProfile,
) -> list[CleaningAction]:
    """Generate recommended cleaning operations with editable strategies for user review."""
    actions: list[CleaningAction] = []
    idx = 1

    def next_id() -> str:
        nonlocal idx
        val = f"CLN-{idx:02d}"
        idx += 1
        return val

    if profile.duplicate_rows > 0:
        actions.append(
            CleaningAction(
                action_id=next_id(),
                column="__all__",
                category="duplicates",
                issue_summary=f"{profile.duplicate_rows} exact duplicate row(s) found.",
                proposed_operation="Drop exact duplicate rows (keep first occurrence).",
                affected_rows=profile.duplicate_rows,
                strategy="drop_duplicates",
                available_strategies=["drop_duplicates"],
                approved=True,
                safe_to_automate=True,
            )
        )

    target_col = profile.detected_target_col
    if target_col and target_col in df.columns:
        target_nulls = int(df[target_col].isna().sum())
        if target_nulls > 0:
            actions.append(
                CleaningAction(
                    action_id=next_id(),
                    column=target_col,
                    category="missing_values",
                    issue_summary=(
                        f"Target column '{target_col}' has {target_nulls} missing label(s). "
                        "Imputation is prohibited to preserve true attrition rates."
                    ),
                    proposed_operation="Drop rows with missing target label (requires explicit approval).",
                    affected_rows=target_nulls,
                    strategy="drop_missing_target",
                    available_strategies=["drop_missing_target"],
                    approved=False,
                    safe_to_automate=False,
                )
            )

    for col_prof in profile.column_profiles:
        col = col_prof.name
        series = df[col]

        if col == target_col:
            if any("whitespace" in issue.lower() for issue in col_prof.issues):
                ws_count = int(series.dropna().astype(str).ne(series.dropna().astype(str).str.strip()).sum())
                actions.append(
                    CleaningAction(
                        action_id=next_id(),
                        column=col,
                        category="whitespace_case",
                        issue_summary="Leading/trailing whitespace in target labels.",
                        proposed_operation="Strip leading/trailing whitespace in target labels.",
                        affected_rows=ws_count,
                        strategy="strip_whitespace",
                        available_strategies=["strip_whitespace"],
                        approved=True,
                        safe_to_automate=True,
                    )
                )
            continue

        if pd.api.types.is_string_dtype(series) or series.dtype == object:
            non_null = series.dropna().astype(str)
            ws_count = int((non_null != non_null.str.strip()).sum())
            if ws_count > 0:
                actions.append(
                    CleaningAction(
                        action_id=next_id(),
                        column=col,
                        category="whitespace_case",
                        issue_summary=f"{ws_count} value(s) contain leading/trailing whitespace.",
                        proposed_operation=f"Strip whitespace in '{col}'.",
                        affected_rows=ws_count,
                        strategy="strip_whitespace",
                        available_strategies=["strip_whitespace"],
                        approved=True,
                        safe_to_automate=True,
                    )
                )

            if any("synonym" in issue.lower() for issue in col_prof.issues):
                syn_count = int(non_null.str.strip().str.lower().isin(KNOWN_SYNONYMS).sum())
                actions.append(
                    CleaningAction(
                        action_id=next_id(),
                        column=col,
                        category="whitespace_case",
                        issue_summary=f"{syn_count} abbreviated/synonym category value(s) detected in '{col}'.",
                        proposed_operation=f"Map known synonyms in '{col}' to canonical labels.",
                        affected_rows=syn_count,
                        strategy="normalize_synonyms",
                        available_strategies=["normalize_synonyms"],
                        approved=True,
                        safe_to_automate=True,
                    )
                )

            if any("Inconsistent letter casing" in issue for issue in col_prof.issues):
                actions.append(
                    CleaningAction(
                        action_id=next_id(),
                        column=col,
                        category="whitespace_case",
                        issue_summary=f"Inconsistent letter casing detected in '{col}'.",
                        proposed_operation=f"Standardize '{col}' values to title case.",
                        affected_rows=int(non_null.shape[0]),
                        strategy="standardize_title_case",
                        available_strategies=["standardize_title_case", "strip_whitespace"],
                        approved=True,
                        safe_to_automate=True,
                    )
                )

        if col_prof.null_count > 0:
            if pd.api.types.is_numeric_dtype(series):
                is_ordinal_int = _is_integer_like_series(series) and col_prof.unique_count <= 10
                if is_ordinal_int:
                    mode_vals = series.dropna().mode()
                    fill_val = int(round(float(mode_vals.iloc[0]))) if not mode_vals.empty else 0
                    actions.append(
                        CleaningAction(
                            action_id=next_id(),
                            column=col,
                            category="missing_values",
                            issue_summary=f"{col_prof.null_count} missing ordinal score(s) ({col_prof.null_pct}%).",
                            proposed_operation=f"Impute missing '{col}' with mode ({fill_val}) and cast to integer.",
                            affected_rows=col_prof.null_count,
                            strategy="mode_impute_int",
                            available_strategies=["mode_impute_int", "median_impute", "drop_missing_rows"],
                            approved=True,
                            safe_to_automate=True,
                        )
                    )
                else:
                    med = float(series.dropna().median())
                    actions.append(
                        CleaningAction(
                            action_id=next_id(),
                            column=col,
                            category="missing_values",
                            issue_summary=f"{col_prof.null_count} missing numeric value(s) ({col_prof.null_pct}%).",
                            proposed_operation=f"Impute missing '{col}' with median ({med:.2f}).",
                            affected_rows=col_prof.null_count,
                            strategy="median_impute",
                            available_strategies=["median_impute", "mean_impute", "drop_missing_rows"],
                            approved=True,
                            safe_to_automate=True,
                        )
                    )
            else:
                mode_vals = series.dropna().mode()
                fill_str = str(mode_vals.iloc[0]) if not mode_vals.empty else "Unknown"
                actions.append(
                    CleaningAction(
                        action_id=next_id(),
                        column=col,
                        category="missing_values",
                        issue_summary=f"{col_prof.null_count} missing categorical value(s) ({col_prof.null_pct}%).",
                        proposed_operation=f"Impute missing '{col}' with mode ('{fill_str}').",
                        affected_rows=col_prof.null_count,
                        strategy="mode_impute_str",
                        available_strategies=["mode_impute_str", "drop_missing_rows"],
                        approved=True,
                        safe_to_automate=True,
                    )
                )

        if any("Negative values" in issue for issue in col_prof.issues):
            neg_count = int((pd.to_numeric(series, errors="coerce") < 0).sum())
            actions.append(
                CleaningAction(
                    action_id=next_id(),
                    column=col,
                    category="invalid_values",
                    issue_summary=f"{neg_count} negative value(s) detected in '{col}'.",
                    proposed_operation=f"Replace negative values in '{col}' with column median.",
                    affected_rows=neg_count,
                    strategy="fix_negative_to_median",
                    available_strategies=["fix_negative_to_median"],
                    approved=False,
                    safe_to_automate=False,
                )
            )

    for id_col in profile.identifier_cols:
        actions.append(
            CleaningAction(
                action_id=next_id(),
                column=id_col,
                category="identifier_flag",
                issue_summary=f"'{id_col}' is a unique identifier / PII-like key.",
                proposed_operation=f"Exclude '{id_col}' from analytical charts, filters, and LLM payloads.",
                affected_rows=profile.rows,
                strategy="exclude_identifier",
                available_strategies=["exclude_identifier"],
                approved=True,
                safe_to_automate=True,
            )
        )

    if {"Age", "TotalWorkingYears"}.issubset(df.columns):
        age = pd.to_numeric(df["Age"], errors="coerce")
        twy = pd.to_numeric(df["TotalWorkingYears"], errors="coerce")
        inconsistent = int((twy > (age - 14)).sum())
        if inconsistent > 0:
            actions.append(
                CleaningAction(
                    action_id=next_id(),
                    column="TotalWorkingYears",
                    category="invalid_values",
                    issue_summary=f"{inconsistent} row(s) have TotalWorkingYears > Age - 14.",
                    proposed_operation="Preserve values as-is and document anomaly in quality report (no silent cap).",
                    affected_rows=inconsistent,
                    strategy="flag_only",
                    available_strategies=["flag_only"],
                    approved=True,
                    safe_to_automate=True,
                )
            )

    return actions


def format_cleaning_report_markdown(report: CleaningReport) -> str:
    """Render a human-readable Markdown audit summary of cleaning actions."""
    lines = [
        "# HR Attrition Data Cleaning Report",
        "",
        f"- **Generated (UTC):** {report.timestamp}",
        f"- **Rows:** {report.raw_rows:,} -> {report.cleaned_rows:,}",
        f"- **Columns:** {report.raw_cols} -> {report.cleaned_cols}",
        f"- **Missing cells:** {report.raw_missing_cells} -> {report.cleaned_missing_cells}",
        f"- **Duplicate rows:** {report.raw_duplicate_rows} -> {report.cleaned_duplicate_rows}",
        f"- **Excluded identifiers:** {', '.join(report.excluded_identifier_cols) or 'None'}",
        "",
        f"## Applied Actions ({len(report.applied_actions)})",
    ]
    if report.applied_actions:
        for act in report.applied_actions:
            lines.append(
                f"- **{act.action_id}** (`{act.column}` | `{act.strategy}` | {act.affected_rows} row(s)): {act.proposed_operation}"
            )
    else:
        lines.append("- None")

    lines.extend(["", f"## Skipped / Rejected Actions ({len(report.skipped_actions)})"])
    if report.skipped_actions:
        for act in report.skipped_actions:
            lines.append(f"- **{act.action_id}** (`{act.column}` | `{act.strategy}`): {act.proposed_operation}")
    else:
        lines.append("- None")

    if report.normalization_mappings:
        lines.extend(["", "## Category Normalization Mappings"])
        for m in report.normalization_mappings:
            lines.append(f"- `{m['column']}`: `{m['original']}` -> `{m['normalized']}`")

    return "\n".join(lines) + "\n"


def apply_cleaning_plan(
    df: pd.DataFrame,
    actions: list[CleaningAction],
    *,
    target_col: str | None = None,
    save_dir: Path | None = PROCESSED_DIR,
    source_filename: str = "hr_attrition",
) -> tuple[pd.DataFrame, CleaningReport]:
    """Execute approved cleaning actions on a deep copy of raw data and persist audit reports."""
    raw_profile = profile_dataframe(df, target_col=target_col)
    cleaned = df.copy(deep=True)

    applied: list[CleaningAction] = []
    skipped: list[CleaningAction] = []
    excluded_ids: list[str] = []
    norm_mappings: list[dict[str, str]] = []

    for action in actions:
        if not action.approved:
            skipped.append(action)
            continue

        col = action.column
        strategy = action.strategy

        if strategy == "drop_duplicates":
            cleaned = cleaned.drop_duplicates(keep="first").reset_index(drop=True)
            applied.append(action)

        elif strategy == "drop_missing_target" and col in cleaned.columns:
            cleaned = cleaned.dropna(subset=[col]).reset_index(drop=True)
            applied.append(action)

        elif strategy == "drop_missing_rows" and col in cleaned.columns:
            cleaned = cleaned.dropna(subset=[col]).reset_index(drop=True)
            applied.append(action)

        elif strategy == "strip_whitespace" and col in cleaned.columns:
            mask = cleaned[col].notna()
            cleaned.loc[mask, col] = cleaned.loc[mask, col].astype(str).str.strip()
            applied.append(action)

        elif strategy == "normalize_synonyms" and col in cleaned.columns:
            norm_mappings.extend(preview_normalization_mappings(cleaned, [col]))
            mask = cleaned[col].notna()
            cleaned.loc[mask, col] = cleaned.loc[mask, col].astype(str).apply(
                lambda v: KNOWN_SYNONYMS.get(v.strip().lower(), v.strip())
            )
            applied.append(action)

        elif strategy == "standardize_title_case" and col in cleaned.columns:
            mask = cleaned[col].notna()
            cleaned.loc[mask, col] = cleaned.loc[mask, col].astype(str).str.strip().str.title()
            applied.append(action)

        elif strategy == "median_impute" and col in cleaned.columns:
            numeric_series = pd.to_numeric(cleaned[col], errors="coerce")
            if numeric_series.dropna().empty:
                skipped.append(action)
                continue
            med = float(numeric_series.dropna().median())
            filled = numeric_series.fillna(med)
            if _is_integer_like_series(numeric_series) and float(med).is_integer():
                cleaned[col] = filled.round().astype("int64")
            else:
                cleaned[col] = filled
            applied.append(action)

        elif strategy == "mean_impute" and col in cleaned.columns:
            numeric_series = pd.to_numeric(cleaned[col], errors="coerce")
            if numeric_series.dropna().empty:
                skipped.append(action)
                continue
            mean_val = round(float(numeric_series.dropna().mean()), 2)
            cleaned[col] = numeric_series.fillna(mean_val)
            applied.append(action)

        elif strategy == "mode_impute_int" and col in cleaned.columns:
            numeric_series = pd.to_numeric(cleaned[col], errors="coerce")
            mode_vals = numeric_series.dropna().mode()
            if mode_vals.empty:
                skipped.append(action)
                continue
            fill_val = int(round(float(mode_vals.iloc[0])))
            cleaned[col] = numeric_series.fillna(fill_val).round().astype("int64")
            applied.append(action)

        elif strategy == "mode_impute_str" and col in cleaned.columns:
            mode_vals = cleaned[col].dropna().mode()
            fill_str = str(mode_vals.iloc[0]) if not mode_vals.empty else "Unknown"
            cleaned[col] = cleaned[col].fillna(fill_str)
            applied.append(action)

        elif strategy == "fix_negative_to_median" and col in cleaned.columns:
            numeric_series = pd.to_numeric(cleaned[col], errors="coerce")
            numeric_series = numeric_series.mask(numeric_series < 0)
            med = float(numeric_series.dropna().median()) if not numeric_series.dropna().empty else 0.0
            cleaned[col] = numeric_series.fillna(med)
            applied.append(action)

        elif strategy == "exclude_identifier" and col in cleaned.columns:
            excluded_ids.append(col)
            applied.append(action)

        elif strategy == "flag_only":
            applied.append(action)

        else:
            skipped.append(action)

    cleaned_profile = profile_dataframe(cleaned, target_col=target_col or raw_profile.detected_target_col)

    output_path_str: str | None = None
    canonical_output_str: str | None = None
    report_path_str: str | None = None
    md_report_path_str: str | None = None
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(source_filename).stem
        out_csv = save_dir / f"{stem}_cleaned_{timestamp}.csv"
        canonical_csv = save_dir / "hr_attrition_cleaned.csv"
        cleaned.to_csv(out_csv, index=False)
        cleaned.to_csv(canonical_csv, index=False)
        output_path_str = str(out_csv)
        canonical_output_str = str(canonical_csv)

        out_report = save_dir / f"{stem}_cleaning_report_{timestamp}.json"
        canonical_report = save_dir / "cleaning_report.json"
        out_md = save_dir / "cleaning_report.md"
        report_path_str = str(out_report)
        md_report_path_str = str(out_md)

    report = CleaningReport(
        raw_rows=raw_profile.rows,
        raw_cols=raw_profile.columns,
        cleaned_rows=cleaned_profile.rows,
        cleaned_cols=cleaned_profile.columns,
        raw_missing_cells=raw_profile.total_missing_cells,
        cleaned_missing_cells=cleaned_profile.total_missing_cells,
        raw_duplicate_rows=raw_profile.duplicate_rows,
        cleaned_duplicate_rows=cleaned_profile.duplicate_rows,
        applied_actions=applied,
        skipped_actions=skipped,
        normalization_mappings=norm_mappings,
        excluded_identifier_cols=excluded_ids,
        output_path=output_path_str,
        canonical_output_path=canonical_output_str,
        report_path=report_path_str,
        markdown_report_path=md_report_path_str,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )

    if save_dir is not None and report_path_str is not None:
        json_text = report.model_dump_json(indent=2)
        Path(report_path_str).write_text(json_text, encoding="utf-8")
        (save_dir / "cleaning_report.json").write_text(json_text, encoding="utf-8")
        if md_report_path_str is not None:
            Path(md_report_path_str).write_text(format_cleaning_report_markdown(report), encoding="utf-8")

    return cleaned, report
