"""Dynamic HR filter discovery and NaN-safe Pandas filtering."""

from __future__ import annotations

import pandas as pd

from src.schemas import FilterSpec

PREFERRED_CATEGORICAL_ORDER = [
    "Department",
    "JobRole",
    "OverTime",
    "Gender",
    "JobSatisfaction",
    "WorkLifeBalance",
    "EnvironmentSatisfaction",
    "BusinessTravel",
    "MaritalStatus",
    "EducationField",
    "JobLevel",
]

PREFERRED_NUMERIC_ORDER = [
    "Age",
    "MonthlyIncome",
    "YearsAtCompany",
    "TotalWorkingYears",
    "DistanceFromHome",
    "PercentSalaryHike",
]


def discover_filter_columns(
    df: pd.DataFrame,
    *,
    target_col: str | None = "Attrition",
    identifier_cols: list[str] | None = None,
) -> dict[str, list[str]]:
    """Identify safe categorical/ordinal and numeric filter columns from actual dataset columns."""
    excluded = set(identifier_cols or [])
    if target_col:
        excluded.add(target_col)

    categorical_cols: list[str] = []
    numeric_cols: list[str] = []

    for col in df.columns:
        if col in excluded:
            continue
        series = df[col]
        nunique = int(series.nunique(dropna=True))
        if pd.api.types.is_numeric_dtype(series):
            if nunique <= 6 and any(
                k in col.lower()
                for k in ("satisfaction", "balance", "involvement", "level", "rating", "option", "education")
            ):
                categorical_cols.append(col)
            elif nunique > 1:
                numeric_cols.append(col)
        elif 1 <= nunique <= 30:
            categorical_cols.append(col)

    def sort_by_pref(cols: list[str], pref: list[str]) -> list[str]:
        pref_idx = {name: i for i, name in enumerate(pref)}
        return sorted(cols, key=lambda c: (pref_idx.get(c, 999), c))

    return {
        "categorical": sort_by_pref(categorical_cols, PREFERRED_CATEGORICAL_ORDER),
        "numeric": sort_by_pref(numeric_cols, PREFERRED_NUMERIC_ORDER),
    }


def get_baseline_numeric_ranges(df: pd.DataFrame, numeric_cols: list[str]) -> dict[str, tuple[float, float]]:
    """Compute min/max bounds for numeric filter sliders."""
    ranges: dict[str, tuple[float, float]] = {}
    for col in numeric_cols:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").dropna()
            if not vals.empty:
                ranges[col] = (float(vals.min()), float(vals.max()))
    return ranges


def apply_filters(df: pd.DataFrame, spec: FilterSpec) -> pd.DataFrame:
    """Apply active categorical and numeric range filters deterministically."""
    if df.empty:
        return df.copy()

    mask = pd.Series(True, index=df.index)

    for col, allowed_values in spec.categorical_filters.items():
        if col not in df.columns:
            continue
        if len(allowed_values) == 0:
            mask &= False
        else:
            str_vals = df[col].astype(str)
            mask &= str_vals.isin([str(v) for v in allowed_values])

    for col, (low, high) in spec.numeric_ranges.items():
        if col not in df.columns:
            continue
        num_series = pd.to_numeric(df[col], errors="coerce")
        mask &= num_series.between(low, high, inclusive="both")

    return df.loc[mask].copy()


def summarize_active_filters(df_full: pd.DataFrame, spec: FilterSpec) -> dict[str, str]:
    """Return a concise map of filters actively narrowing the dataset."""
    active: dict[str, str] = {}

    for col, selected in spec.categorical_filters.items():
        if col not in df_full.columns:
            continue
        all_vals = sorted(df_full[col].dropna().astype(str).unique().tolist())
        if len(selected) == 0:
            active[col] = "(None selected)"
        elif set(map(str, selected)) != set(all_vals):
            active[col] = ", ".join(map(str, selected))

    for col, (low, high) in spec.numeric_ranges.items():
        if col not in df_full.columns:
            continue
        vals = pd.to_numeric(df_full[col], errors="coerce").dropna()
        if vals.empty:
            continue
        full_min, full_max = float(vals.min()), float(vals.max())
        if low > full_min or high < full_max:
            active[col] = f"{low:g} to {high:g}"

    if not active:
        active["Scope"] = "All employees (no narrowing filters active)"

    return active
