"""Automatic HR dataset profiling, target/PII detection, and anomaly scanning."""

from __future__ import annotations

import pandas as pd

from config import CONFIG
from src.schemas import ColumnProfile, ColumnRole, DatasetProfile

KNOWN_SYNONYM_TOKENS = {
    "r&d",
    "research and development",
    "hr",
    "human resource",
    "sales dept",
    "y",
    "n",
}


def detect_target_column(df: pd.DataFrame, preferred_col: str | None = None) -> str | None:
    """Detect the attrition target column via exact name or binary turnover values."""
    if preferred_col and preferred_col in df.columns:
        return preferred_col

    lower_map = {c.lower(): c for c in df.columns}
    for candidate in ("attrition", "turnover", "left", "status", "terminated"):
        if candidate in lower_map:
            return lower_map[candidate]

    positive_set = {v.lower() for v in CONFIG.positive_target_values}
    negative_set = {v.lower() for v in CONFIG.negative_target_values}
    for col in df.columns:
        non_null = df[col].dropna().astype(str).str.strip().str.lower().unique()
        if 1 <= len(non_null) <= 2 and set(non_null).issubset(positive_set | negative_set):
            return col
    return None


def _is_identifier_column(col_name: str, series: pd.Series, total_rows: int) -> bool:
    norm = col_name.lower().replace(" ", "").replace("_", "")
    hints = {h.replace("_", "") for h in CONFIG.identifier_column_hints}
    if any(norm == h or norm.endswith("id") or "employeeid" in norm for h in hints):
        return True
    if (pd.api.types.is_string_dtype(series) or series.dtype == object) and total_rows > 0:
        non_null = series.dropna().astype(str)
        if non_null.nunique() == total_rows and non_null.str.match(r"^[A-Za-z0-9_-]+$").all():
            avg_len = non_null.str.len().mean()
            has_digits = non_null.str.contains(r"\d").mean() > 0.8
            if has_digits and avg_len >= 4:
                return True
    return False


def _is_sensitive_column(col_name: str) -> bool:
    norm = col_name.lower().replace(" ", "").replace("_", "")
    return any(hint in norm for hint in CONFIG.sensitive_column_hints)


def _check_column_issues(col_name: str, series: pd.Series, role: ColumnRole) -> list[str]:
    issues: list[str] = []
    null_count = int(series.isna().sum())
    if null_count > 0:
        issues.append(f"{null_count} missing value(s)")

    if pd.api.types.is_string_dtype(series) or series.dtype == object:
        non_null = series.dropna().astype(str)
        if (non_null != non_null.str.strip()).any():
            issues.append("Leading/trailing whitespace detected")
        if role != "identifier":
            stripped = non_null.str.strip()
            lowered = stripped.str.lower()
            if lowered.nunique() < stripped.nunique():
                issues.append("Inconsistent letter casing across categories")
            if lowered.isin(KNOWN_SYNONYM_TOKENS).any():
                issues.append("Abbreviated/synonym category values detected")
        if non_null.str.strip().isin({"", "NA", "N/A", "null", "None", "Unknown", "?"}).any():
            issues.append("Placeholder missing tokens detected")

    if pd.api.types.is_numeric_dtype(series):
        non_null_num = pd.to_numeric(series.dropna(), errors="coerce")
        lower_name = col_name.lower()
        if any(k in lower_name for k in ("age", "years", "distance", "income", "rate", "training", "companies")):
            if (non_null_num < 0).any():
                issues.append("Negative values in non-negative numeric field")
        if "age" in lower_name and (non_null_num < 14).any():
            issues.append("Age below 14 detected")

    return issues


def profile_dataframe(
    df: pd.DataFrame,
    target_col: str | None = None,
) -> DatasetProfile:
    """Profile schema, nulls, duplicates, target balance, identifiers, and domain anomalies."""
    rows, cols = df.shape
    resolved_target = detect_target_column(df, preferred_col=target_col)

    identifier_cols: list[str] = []
    sensitive_cols: list[str] = []
    missing_summary: dict[str, int] = {}
    column_profiles: list[ColumnProfile] = []

    for col in df.columns:
        series = df[col]
        null_count = int(series.isna().sum())
        non_null_count = int(rows - null_count)
        null_pct = round((null_count / rows) * 100, 2) if rows > 0 else 0.0
        unique_count = int(series.nunique(dropna=True))

        if col == resolved_target:
            role: ColumnRole = "target"
        elif _is_identifier_column(col, series, rows):
            role = "identifier"
            identifier_cols.append(col)
        elif _is_sensitive_column(col) and not pd.api.types.is_numeric_dtype(series):
            role = "sensitive_categorical"
            sensitive_cols.append(col)
        elif pd.api.types.is_numeric_dtype(series):
            role = "numeric"
            if _is_sensitive_column(col):
                sensitive_cols.append(col)
        else:
            role = "categorical"

        if null_count > 0:
            missing_summary[col] = null_count

        sample_values = (
            ["[EXCLUDED IDENTIFIER]"]
            if role == "identifier"
            else [str(v) for v in series.dropna().unique()[:4]]
        )
        issues = _check_column_issues(col, series, role)

        column_profiles.append(
            ColumnProfile(
                name=col,
                dtype=str(series.dtype),
                non_null_count=non_null_count,
                null_count=null_count,
                null_pct=null_pct,
                unique_count=unique_count,
                role=role,
                sample_values=sample_values,
                issues=issues,
            )
        )

    duplicate_rows = int(df.duplicated().sum())
    duplicate_id_count = 0
    if identifier_cols:
        id_col = identifier_cols[0]
        duplicate_id_count = int(df[id_col].dropna().duplicated().sum())

    target_distribution: dict[str, int] = {}
    if resolved_target and resolved_target in df.columns:
        vc = df[resolved_target].fillna("<MISSING>").astype(str).value_counts()
        target_distribution = {str(k): int(v) for k, v in vc.items()}

    anomaly_notes: list[str] = []
    if duplicate_rows > 0:
        anomaly_notes.append(f"{duplicate_rows} exact duplicate row(s) detected.")
    if duplicate_id_count > 0:
        anomaly_notes.append(
            f"{duplicate_id_count} duplicate identifier value(s) detected in '{identifier_cols[0]}'."
        )
    if resolved_target and "<MISSING>" in target_distribution:
        anomaly_notes.append(
            f"Target column '{resolved_target}' has {target_distribution['<MISSING>']} missing label(s); "
            "automatic imputation is blocked."
        )

    if {"Age", "TotalWorkingYears"}.issubset(df.columns):
        age = pd.to_numeric(df["Age"], errors="coerce")
        twy = pd.to_numeric(df["TotalWorkingYears"], errors="coerce")
        inconsistent_exp = int((twy > (age - 14)).sum())
        if inconsistent_exp > 0:
            anomaly_notes.append(
                f"{inconsistent_exp} row(s) have TotalWorkingYears > (Age - 14); "
                "flagged as synthetic/historical data inconsistency for review."
            )

    if {"YearsAtCompany", "TotalWorkingYears"}.issubset(df.columns):
        yac = pd.to_numeric(df["YearsAtCompany"], errors="coerce")
        twy = pd.to_numeric(df["TotalWorkingYears"], errors="coerce")
        inconsistent_tenure = int((yac > twy).sum())
        if inconsistent_tenure > 0:
            anomaly_notes.append(
                f"{inconsistent_tenure} row(s) have YearsAtCompany > TotalWorkingYears."
            )

    return DatasetProfile(
        rows=int(rows),
        columns=int(cols),
        duplicate_rows=duplicate_rows,
        duplicate_id_count=duplicate_id_count,
        detected_target_col=resolved_target,
        target_distribution=target_distribution,
        identifier_cols=identifier_cols,
        sensitive_cols=sensitive_cols,
        missing_summary=missing_summary,
        total_missing_cells=int(df.isna().sum().sum()),
        anomaly_notes=anomaly_notes,
        column_profiles=column_profiles,
    )
