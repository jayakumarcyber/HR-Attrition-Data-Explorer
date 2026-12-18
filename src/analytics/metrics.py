"""Deterministic Pandas calculations for HR attrition KPIs and breakdowns."""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

from config import CONFIG
from src.schemas import KPISummary

RESIGNATION_REASON_HINTS = {
    "resignation_reason",
    "leaving_reason",
    "attrition_reason",
    "exit_reason",
    "exit_interview",
    "exit_interview_notes",
    "termination_reason",
    "reason_for_leaving",
    "separation_reason",
    "departure_reason",
}


def detect_resignation_reason_column(columns: list[str] | pd.Index) -> str | None:
    """Return matching column name if the dataset captures explicit resignation reasons or exit interviews."""
    for col in columns:
        norm = re.sub(r"[^a-z0-9]+", "_", str(col).strip().lower()).strip("_")
        if norm in RESIGNATION_REASON_HINTS or (
            ("reason" in norm or "exit_interview" in norm)
            and any(k in norm for k in ("resign", "leav", "exit", "attrition", "terminat", "depart"))
        ):
            return str(col)
    return None


def is_attrition_positive(series: pd.Series) -> pd.Series:
    """Convert target labels (e.g., Yes/No, 1/0, True/False) into a boolean Series."""
    positive_tokens = {v.lower() for v in CONFIG.positive_target_values}
    return series.fillna("").astype(str).str.strip().str.lower().isin(positive_tokens)


def compute_kpis(
    df: pd.DataFrame,
    target_col: str = "Attrition",
    baseline_df: pd.DataFrame | None = None,
) -> KPISummary:
    """Compute exact headcount, attrition counts, rate (%), and baseline delta."""
    if df.empty or target_col not in df.columns:
        base_rate = 0.0
        if baseline_df is not None and not baseline_df.empty and target_col in baseline_df.columns:
            valid_base = baseline_df.dropna(subset=[target_col])
            if not valid_base.empty:
                base_rate = round(float(is_attrition_positive(valid_base[target_col]).mean() * 100), 2)
        return KPISummary(
            total_employees=0,
            employees_left=0,
            employees_remaining=0,
            attrition_rate_pct=0.0,
            baseline_attrition_rate_pct=base_rate,
            delta_vs_baseline_pct=round(0.0 - base_rate, 2),
            valid_target_rows=0,
            low_sample_warning=True,
        )

    valid_df = df.dropna(subset=[target_col])
    total = int(len(df))
    valid_n = int(len(valid_df))
    left = int(is_attrition_positive(valid_df[target_col]).sum()) if valid_n > 0 else 0
    remaining = int(valid_n - left)
    rate = round((left / valid_n) * 100, 2) if valid_n > 0 else 0.0

    if baseline_df is not None and not baseline_df.empty and target_col in baseline_df.columns:
        valid_base = baseline_df.dropna(subset=[target_col])
        base_rate = (
            round(float(is_attrition_positive(valid_base[target_col]).mean() * 100), 2)
            if not valid_base.empty
            else rate
        )
    else:
        base_rate = rate

    return KPISummary(
        total_employees=total,
        employees_left=left,
        employees_remaining=remaining,
        attrition_rate_pct=rate,
        baseline_attrition_rate_pct=base_rate,
        delta_vs_baseline_pct=round(rate - base_rate, 2),
        valid_target_rows=valid_n,
        low_sample_warning=valid_n < CONFIG.low_sample_warning_threshold,
    )


def compute_group_attrition(
    df: pd.DataFrame,
    group_col: str,
    target_col: str = "Attrition",
    *,
    min_ai_n: int = CONFIG.min_subgroup_size_ai,
    low_sample_n: int = CONFIG.low_sample_warning_threshold,
) -> pd.DataFrame:
    """Aggregate attrition counts and rates by a categorical or ordinal dimension."""
    cols = [
        group_col,
        "total_employees",
        "employees_left",
        "employees_remaining",
        "attrition_rate_pct",
        "is_low_sample",
        "suppressed_for_ai",
    ]
    if df.empty or group_col not in df.columns or target_col not in df.columns or group_col == target_col:
        return pd.DataFrame(columns=cols)

    work = df[[group_col, target_col]].dropna(subset=[target_col]).copy()
    if work.empty:
        return pd.DataFrame(columns=cols)

    work["_left"] = is_attrition_positive(work[target_col]).astype(int)
    work[group_col] = work[group_col].fillna("Missing").astype(str)

    grouped = (
        work.groupby(group_col, dropna=False)
        .agg(
            total_employees=("_left", "count"),
            employees_left=("_left", "sum"),
        )
        .reset_index()
    )
    grouped["employees_remaining"] = grouped["total_employees"] - grouped["employees_left"]
    grouped["attrition_rate_pct"] = (
        (grouped["employees_left"] / grouped["total_employees"]) * 100
    ).round(2)
    grouped["is_low_sample"] = grouped["total_employees"] < low_sample_n
    grouped["suppressed_for_ai"] = grouped["total_employees"] < min_ai_n

    grouped = grouped.sort_values(
        by=["attrition_rate_pct", "total_employees"],
        ascending=[False, False],
    ).reset_index(drop=True)
    return grouped[cols]


def compute_age_band_attrition(
    df: pd.DataFrame,
    target_col: str = "Attrition",
    age_col: str = "Age",
) -> pd.DataFrame:
    """Bin numeric age into ordered bands and compute attrition rates."""
    if df.empty or age_col not in df.columns or target_col not in df.columns or age_col == target_col:
        return pd.DataFrame()

    work = df[[age_col, target_col]].copy()
    work[age_col] = pd.to_numeric(work[age_col], errors="coerce")
    work = work.dropna(subset=[age_col, target_col])
    if work.empty:
        return pd.DataFrame()

    bins = [0, 25, 35, 45, 55, 120]
    labels = ["18-25", "26-35", "36-45", "46-55", "56+"]
    work["AgeGroup"] = pd.cut(work[age_col], bins=bins, labels=labels, right=True)
    result = compute_group_attrition(work, "AgeGroup", target_col=target_col)
    order_map = {lbl: i for i, lbl in enumerate(labels)}
    result["_ord"] = result["AgeGroup"].map(order_map).fillna(99)
    return result.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)


def compute_tenure_band_attrition(
    df: pd.DataFrame,
    target_col: str = "Attrition",
    tenure_col: str = "YearsAtCompany",
) -> pd.DataFrame:
    """Bin tenure years into ordered bands and compute attrition rates."""
    if df.empty or tenure_col not in df.columns or target_col not in df.columns or tenure_col == target_col:
        return pd.DataFrame()

    work = df[[tenure_col, target_col]].copy()
    work[tenure_col] = pd.to_numeric(work[tenure_col], errors="coerce")
    work = work.dropna(subset=[tenure_col, target_col])
    if work.empty:
        return pd.DataFrame()

    bins = [-0.1, 1, 3, 5, 10, 100]
    labels = ["0-1 yrs", "2-3 yrs", "4-5 yrs", "6-10 yrs", "11+ yrs"]
    work["TenureBand"] = pd.cut(work[tenure_col], bins=bins, labels=labels, right=True)
    result = compute_group_attrition(work, "TenureBand", target_col=target_col)
    order_map = {lbl: i for i, lbl in enumerate(labels)}
    result["_ord"] = result["TenureBand"].map(order_map).fillna(99)
    return result.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)


def compute_numeric_comparison(
    df: pd.DataFrame,
    numeric_col: str,
    target_col: str = "Attrition",
) -> pd.DataFrame:
    """Compare descriptive statistics of a numeric column across target groups."""
    cols = ["attrition_group", "count", "mean", "median", "q25", "q75", "min", "max"]
    if df.empty or numeric_col not in df.columns or target_col not in df.columns or numeric_col == target_col:
        return pd.DataFrame(columns=cols)

    work = df[[numeric_col, target_col]].copy()
    work[numeric_col] = pd.to_numeric(work[numeric_col], errors="coerce")
    work = work.dropna(subset=[numeric_col, target_col])
    if work.empty:
        return pd.DataFrame(columns=cols)

    work["attrition_group"] = work[target_col].astype(str).str.strip()
    summary = (
        work.groupby("attrition_group")[numeric_col]
        .agg(
            count="count",
            mean="mean",
            median="median",
            q25=lambda s: s.quantile(0.25),
            q75=lambda s: s.quantile(0.75),
            min="min",
            max="max",
        )
        .reset_index()
    )
    for num_c in ("mean", "median", "q25", "q75", "min", "max"):
        summary[num_c] = summary[num_c].round(2)
    return summary[cols]


def _build_categorical_factor_card(driver: dict[str, Any], overall_rate: float) -> dict[str, Any]:
    dim = driver["dimension"]
    group = driver["highest_group"]
    rate = float(driver["highest_rate_pct"])
    left_n = int(driver["highest_left"])
    total_n = int(driver["highest_total"])
    delta = float(driver["delta_vs_scope_pp"])
    is_low = bool(driver["is_low_sample"])

    direction_word = "higher" if delta > 0 else ("lower" if delta < 0 else "similar")
    if is_low:
        pattern_status = "insufficient"
    elif delta > 0:
        pattern_status = "higher"
    else:
        pattern_status = "lower"

    if dim == "OverTime":
        simple_expl = (
            f"Employees with OverTime = {group} left at a {direction_word} rate ({rate:.2f}%) in this filtered view, "
            "which may relate to workload or schedule pressure."
        )
    elif dim in ("WorkLifeBalance", "JobSatisfaction", "EnvironmentSatisfaction", "RelationshipSatisfaction"):
        simple_expl = (
            f"Employees reporting {dim} = {group} show a {direction_word} attrition rate ({rate:.2f}%) in this dataset."
        )
    elif dim in ("Department", "JobRole"):
        simple_expl = (
            f"Employees in {dim} '{group}' have a {direction_word} attrition rate ({rate:.2f}%) compared to the filtered overall rate ({overall_rate:.2f}%)."
        )
    else:
        simple_expl = (
            f"Employees with {dim} = {group} show a {direction_word} attrition rate ({rate:.2f}%) in the current selection."
        )

    abs_delta = abs(delta)
    if delta > 0:
        diff_text = f"{abs_delta:.2f} percentage points above the overall rate ({overall_rate:.2f}%)."
    elif delta < 0:
        diff_text = f"{abs_delta:.2f} percentage points below the overall rate ({overall_rate:.2f}%)."
    else:
        diff_text = f"Matches the overall rate ({overall_rate:.2f}%)."

    return {
        "factor_name": dim,
        "focus_label": f"{dim} = {group}",
        "kind": "categorical",
        "pattern_status": pattern_status,
        "attrition_rate_pct": round(rate, 2),
        "sample_size": total_n,
        "delta_vs_overall_pp": round(delta, 2),
        "observation": f"{rate:.2f}% attrition rate for {dim} = {group}.",
        "simple_explanation": simple_expl,
        "evidence_text": f"{left_n} out of {total_n} employees left (lowest comparison: {driver['lowest_group']} at {driver['lowest_rate_pct']:.2f}%).",
        "difference_text": diff_text,
        "important_note": f"Important note: This pattern does not prove that {dim} caused employees to leave; it reflects statistical association only.",
    }


def _build_numeric_factor_card(num_driver: dict[str, Any]) -> dict[str, Any]:
    feat = num_driver["feature"]
    left_med = float(num_driver["left_median"])
    rem_med = float(num_driver["remaining_median"])
    left_n = int(num_driver["left_n"])
    rem_n = int(num_driver["remaining_n"])
    diff_pct = float(num_driver["median_diff_pct"])
    total_n = left_n + rem_n
    is_low = left_n < CONFIG.low_sample_warning_threshold or rem_n < CONFIG.low_sample_warning_threshold

    if is_low:
        pattern_status = "insufficient"
    elif abs(diff_pct) > 0:
        pattern_status = "higher" if diff_pct < 0 or feat in ("DistanceFromHome", "NumCompaniesWorked") else "lower"
    else:
        pattern_status = "lower"

    cmp_word = "lower" if left_med < rem_med else ("higher" if left_med > rem_med else "equal")
    simple_expl = (
        f"Employees who left show a {cmp_word} median {feat} ({left_med:g}) than employees who stayed ({rem_med:g})."
    )
    return {
        "factor_name": feat,
        "focus_label": feat,
        "kind": "numeric",
        "pattern_status": pattern_status,
        "attrition_rate_pct": None,
        "sample_size": total_n,
        "delta_vs_overall_pp": None,
        "observation": f"Median {feat}: {left_med:g} (Left) vs {rem_med:g} (Stayed).",
        "simple_explanation": simple_expl,
        "evidence_text": f"Measured across {left_n} employees who left and {rem_n} employees who stayed.",
        "difference_text": f"{abs(diff_pct):.1f}% {cmp_word} median among employees who left.",
        "important_note": f"Important note: Differences in {feat} between groups do not by themselves prove why employees left.",
    }


def compute_top_attrition_drivers(
    df: pd.DataFrame,
    target_col: str = "Attrition",
    *,
    categorical_cols: list[str] | None = None,
    numeric_cols: list[str] | None = None,
    min_ai_n: int = CONFIG.min_subgroup_size_ai,
    low_sample_n: int = CONFIG.low_sample_warning_threshold,
    limit: int = 6,
) -> dict[str, Any]:
    """Rank top observed categorical and numeric disparities associated with target attrition."""
    reason_col = detect_resignation_reason_column(df.columns) if not df.empty else None
    has_reason_col = reason_col is not None
    reason_notice = (
        f"Dataset contains column '{reason_col}' with recorded exit/resignation notes; inspect subgroup sizes before concluding."
        if has_reason_col
        else "Actual resignation reasons are not available in this dataset. These findings show statistical patterns, not confirmed reasons for leaving."
    )

    if df.empty or target_col not in df.columns:
        return {
            "categorical_drivers": [],
            "numeric_drivers": [],
            "factor_cards": [],
            "main_findings_summary": "No employees match the active filters, so attrition patterns cannot be summarized.",
            "has_resignation_reason_col": has_reason_col,
            "resignation_reason_col": reason_col,
            "resignation_reason_notice": reason_notice,
            "suppressed_subgroups": 0,
        }

    overall = compute_kpis(df, target_col=target_col)
    cat_drivers: list[dict] = []
    suppressed_total = 0

    dims = list(dict.fromkeys([c for c in (categorical_cols or []) if c in df.columns and c != target_col]))
    breakdowns: list[tuple[str, pd.DataFrame]] = [
        (col, compute_group_attrition(df, col, target_col=target_col, min_ai_n=min_ai_n, low_sample_n=low_sample_n))
        for col in dims
    ]
    if "Age" in df.columns and target_col != "Age":
        breakdowns.append(("AgeGroup", compute_age_band_attrition(df, target_col=target_col, age_col="Age")))
    if "YearsAtCompany" in df.columns and target_col != "YearsAtCompany":
        breakdowns.append(("TenureBand", compute_tenure_band_attrition(df, target_col=target_col, tenure_col="YearsAtCompany")))

    for dim_name, gdf in breakdowns:
        if gdf.empty:
            continue
        suppressed_total += int(gdf["suppressed_for_ai"].sum())
        eligible = gdf[~gdf["suppressed_for_ai"]]
        if len(eligible) < 2:
            continue
        top_row = eligible.iloc[0]
        low_row = eligible.iloc[-1]
        top_rate = float(top_row["attrition_rate_pct"])
        low_rate = float(low_row["attrition_rate_pct"])
        spread_pp = round(top_rate - low_rate, 2)
        if spread_pp <= 0 or top_rate <= 0:
            continue
        cat_drivers.append(
            {
                "dimension": dim_name,
                "highest_group": str(top_row[dim_name]),
                "highest_rate_pct": round(top_rate, 2),
                "highest_left": int(top_row["employees_left"]),
                "highest_total": int(top_row["total_employees"]),
                "lowest_group": str(low_row[dim_name]),
                "lowest_rate_pct": round(low_rate, 2),
                "spread_pp": spread_pp,
                "delta_vs_scope_pp": round(top_rate - overall.attrition_rate_pct, 2),
                "is_low_sample": bool(top_row["is_low_sample"]),
            }
        )

    cat_drivers.sort(key=lambda d: (d["spread_pp"], d["delta_vs_scope_pp"], d["highest_total"]), reverse=True)

    num_drivers: list[dict] = []
    for num_col in [c for c in (numeric_cols or []) if c in df.columns and c != target_col][:8]:
        comp = compute_numeric_comparison(df, num_col, target_col=target_col)
        if len(comp) < 2:
            continue
        pos_mask = is_attrition_positive(comp["attrition_group"])
        left_rows = comp[pos_mask]
        rem_rows = comp[~pos_mask]
        if left_rows.empty or rem_rows.empty:
            continue
        left_row = left_rows.iloc[0]
        rem_row = rem_rows.iloc[0]
        if int(left_row["count"]) < min_ai_n or int(rem_row["count"]) < min_ai_n:
            continue
        left_med = float(left_row["median"])
        rem_med = float(rem_row["median"])
        denom = abs(rem_med) if rem_med != 0 else 1.0
        rel_diff_pct = round(((left_med - rem_med) / denom) * 100, 1)
        num_drivers.append(
            {
                "feature": num_col,
                "left_median": round(left_med, 2),
                "remaining_median": round(rem_med, 2),
                "left_mean": round(float(left_row["mean"]), 2),
                "remaining_mean": round(float(rem_row["mean"]), 2),
                "left_n": int(left_row["count"]),
                "remaining_n": int(rem_row["count"]),
                "median_diff_pct": rel_diff_pct,
            }
        )

    num_drivers.sort(key=lambda d: abs(d["median_diff_pct"]), reverse=True)

    # Build simple-language factor cards prioritizing key interpretable HR dimensions alongside top disparities
    cat_by_dim = {d["dimension"]: d for d in cat_drivers}
    priority_cat_dims = ["OverTime", "WorkLifeBalance", "JobRole", "Department", "TenureBand", "AgeGroup", "JobSatisfaction"]
    ordered_cat_dims = list(
        dict.fromkeys([c for c in priority_cat_dims if c in cat_by_dim] + [d["dimension"] for d in cat_drivers])
    )[:4]

    num_by_feat = {n["feature"]: n for n in num_drivers}
    priority_num_feats = ["MonthlyIncome", "YearsAtCompany", "DistanceFromHome", "Age"]
    ordered_num_feats = list(
        dict.fromkeys([f for f in priority_num_feats if f in num_by_feat] + [n["feature"] for n in num_drivers])
    )[:2]

    factor_cards = [_build_categorical_factor_card(cat_by_dim[dim], overall.attrition_rate_pct) for dim in ordered_cat_dims]
    factor_cards.extend(_build_numeric_factor_card(num_by_feat[feat]) for feat in ordered_num_feats)

    # Dynamic "Main Findings in Simple Words" strictly from calculated numbers
    cat_phrases = [
        f"{d['dimension']} = {d['highest_group']} ({d['highest_rate_pct']:.2f}%, {d['highest_left']}/{d['highest_total']})"
        for d in cat_drivers[:2]
    ]
    num_phrases = [
        f"{'lower' if n['left_median'] < n['remaining_median'] else 'higher'} median {n['feature']} ({n['left_median']:g} vs {n['remaining_median']:g})"
        for n in num_drivers[:2]
        if abs(n["median_diff_pct"]) > 0
    ]
    summary_parts = [
        f"In the current selection of {overall.total_employees:,} employees ({overall.attrition_rate_pct:.2f}% overall attrition; {overall.employees_left:,} left)"
    ]
    if cat_phrases:
        summary_parts.append(f"higher attrition rates appear in {', and '.join(cat_phrases)}")
    if num_phrases:
        summary_parts.append(f"employees who left also show {' and '.join(num_phrases)}")
    if not cat_phrases and not num_phrases:
        summary_parts.append(f"no subgroup with at least {min_ai_n} employees shows a clear measurable disparity")

    main_summary = ", ".join(summary_parts) + ". These are observed statistical patterns that HR should investigate further rather than confirmed causes."
    if overall.low_sample_warning:
        main_summary += f" Note: This filtered selection has only {overall.valid_target_rows} employees (< {low_sample_n}), so rates should be interpreted carefully."

    return {
        "categorical_drivers": cat_drivers[:limit],
        "numeric_drivers": num_drivers[:4],
        "factor_cards": factor_cards,
        "main_findings_summary": main_summary,
        "has_resignation_reason_col": has_reason_col,
        "resignation_reason_col": reason_col,
        "resignation_reason_notice": reason_notice,
        "suppressed_subgroups": suppressed_total,
    }
