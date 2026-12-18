"""Dynamic, privacy-safe EvidenceBundle builder and offline deterministic synthesizer."""

from __future__ import annotations

import re
from typing import Literal

import pandas as pd

from config import CONFIG
from src.analytics.filters import discover_filter_columns, summarize_active_filters
from src.analytics.metrics import (
    compute_age_band_attrition,
    compute_group_attrition,
    compute_kpis,
    compute_numeric_comparison,
    compute_tenure_band_attrition,
    detect_resignation_reason_column,
    is_attrition_positive,
)
from src.schemas import EvidenceBundle, EvidenceItem, FilterSpec, StructuredInsight

THANGLISH_MARKERS = {
    "evalo",
    "evlo",
    "ethana",
    "eththanai",
    "erukanga",
    "irukanga",
    "irukkanga",
    "erukku",
    "irukku",
    "eruka",
    "iruka",
    "irukka",
    "yen",
    "enna",
    "enda",
    "entha",
    "epdi",
    "eppadi",
    "sollu",
    "sollunga",
    "kaami",
    "paaru",
    "athigam",
    "kammi",
    "kammiya",
    "illa",
    "illai",
    "illana",
    "venum",
    "pannung",
    "pannu",
    "pandra",
    "pandranga",
    "aaguthu",
    "aakuthu",
    "nalla",
    "kudu",
    "theriyanum",
    "pengal",
    "aan",
    "sambalam",
    "vayasu",
    "velai",
    "ponanga",
    "kettalum",
    "motham",
    "mattum",
}

UNAVAILABLE_CONCEPT_HINTS: dict[str, tuple[str, ...]] = {
    "bonus / variable pay": ("bonus", "incentive", "commission", "ctc", "allowance", "stipend", "gratuity", "perk"),
    "hire / termination dates": ("hire date", "join date", "joining date", "termination date", "resignation date", "exit date"),
    "exit interview / qualitative leave reasons": ("exit interview", "feedback", "survey comment", "medical leave", "sick leave"),
    "office location / city / address": ("location", "city", "branch", "country", "address", "state", "region", "london", "bangalore", "chennai", "mumbai"),
    "attendance / exact overtime hours": ("attendance", "absenteeism", "overtime hours", "working hours", "shift"),
    "employee name / manager name": ("manager name", "supervisor name", "employee name", "ceo", "founder"),
    "financials / stock / budgets": ("stock price", "share price", "revenue", "profit", "promotion budget", "hiring budget"),
    "unrelated non-HR topics": ("weather", "temperature", "rain", "cricket", "movie", "recipe", "news", "president"),
}

MULTILINGUAL_ALIASES: dict[str, tuple[str, ...]] = {
    "female": ("female", "women", "woman", "ladies", "girl", "pengal", "pen", "பெண்", "பெண்கள்"),
    "male": ("male", "men", "man", "boys", "aan", "ஆண்", "ஆண்கள்"),
    "non-binary": ("non-binary", "nonbinary"),
    "department": ("department", "dept", "division", "துறை"),
    "jobrole": ("jobrole", "role", "designation", "velai", "வேலை"),
    "overtime": ("overtime", "ot", "ஓவர்டைம்"),
    "monthlyincome": ("salary", "income", "pay", "wage", "sambalam", "சம்பளம்"),
    "age": ("age", "vayasu", "வயசு"),
    "satisfaction": ("satisfaction", "santhosham", "திருப்தி"),
    "distancefromhome": ("distance", "dooram", "commute", "தூரம்"),
    "tenure": ("tenure", "experience", "anubavam", "அனுபவம்"),
}


def detect_query_language(question: str) -> Literal["english", "thanglish", "tamil"]:
    """Detect whether the user prompt is Tamil script, Romanized Thanglish, or English."""
    if re.search(r"[\u0B80-\u0BFF]", question):
        return "tamil"
    tokens = set(re.findall(r"[a-zA-Z]+", question.lower()))
    if tokens & THANGLISH_MARKERS:
        return "thanglish"
    if re.search(r"\b(thaan|la|ku|nu|ah)\b", question.lower()) and any(
        w in question.lower() for w in ("eruk", "iruk", "pann", "soll", "evalo", "evlo", "athigam", "kammi")
    ):
        return "thanglish"
    return "english"

PRIORITY_GROUP_COLS = [
    "Department",
    "JobRole",
    "OverTime",
    "JobSatisfaction",
    "WorkLifeBalance",
    "EnvironmentSatisfaction",
    "BusinessTravel",
    "MaritalStatus",
    "Gender",
]

PRIORITY_NUMERIC_COLS = [
    "MonthlyIncome",
    "Age",
    "YearsAtCompany",
    "DistanceFromHome",
    "TotalWorkingYears",
]


def _matches_any_alias(q_lower: str, tokens_set: set[str], hints: tuple[str, ...]) -> bool:
    """Match Tamil Unicode substrings cleanly while enforcing word boundaries on ASCII aliases."""
    for h in hints:
        if re.search(r"[\u0B80-\u0BFF]", h):
            if h in q_lower:
                return True
        elif " " in h or "-" in h:
            if re.search(rf"\b{re.escape(h)}\b", q_lower):
                return True
        elif h in tokens_set:
            return True
    return False


def build_evidence_bundle(
    filtered_df: pd.DataFrame,
    full_df: pd.DataFrame,
    filter_spec: FilterSpec,
    *,
    target_col: str = "Attrition",
    identifier_cols: list[str] | None = None,
    question: str | None = None,
    intent: str | None = None,
) -> EvidenceBundle:
    """Compute a privacy-safe, evidence-tagged statistical bundle for any HR schema."""
    excluded = set(identifier_cols or [])
    safe_cols = [c for c in filtered_df.columns if c not in excluded]
    active_filters = summarize_active_filters(full_df, filter_spec)
    query_lang = detect_query_language(question) if question else "english"

    kpis = compute_kpis(filtered_df, target_col=target_col, baseline_df=full_df)
    items: list[EvidenceItem] = []
    ev_counter = 1
    suppressed_count = 0

    def next_ev_id() -> str:
        nonlocal ev_counter
        eid = f"EV-{ev_counter:02d}"
        ev_counter += 1
        return eid

    items.append(
        EvidenceItem(
            evidence_id=next_ev_id(),
            category="overall",
            metric="Filtered attrition rate (%)",
            value=f"{kpis.attrition_rate_pct:.2f}% ({kpis.employees_left}/{kpis.valid_target_rows})",
            numeric_value=kpis.attrition_rate_pct,
            sample_size=kpis.valid_target_rows,
            group_label="Filtered Scope",
            low_sample_warning=kpis.low_sample_warning,
        )
    )
    items.append(
        EvidenceItem(
            evidence_id=next_ev_id(),
            category="overall",
            metric="Full dataset baseline attrition rate (%)",
            value=f"{kpis.baseline_attrition_rate_pct:.2f}%",
            numeric_value=kpis.baseline_attrition_rate_pct,
            sample_size=int(len(full_df)),
            group_label="Full Dataset Baseline",
            low_sample_warning=False,
        )
    )

    if filtered_df.empty or target_col not in filtered_df.columns:
        return EvidenceBundle(
            active_filters=active_filters,
            total_dataset_rows=int(len(full_df)),
            filtered_rows=0,
            overall_attrition_rate_pct=kpis.baseline_attrition_rate_pct,
            filtered_attrition_rate_pct=0.0,
            filtered_left_count=0,
            filtered_remaining_count=0,
            low_sample_scope=True,
            available_columns=safe_cols,
            missing_columns_in_scope={},
            evidence_items=items,
            suppressed_subgroups_count=0,
            dataset_caveats=["No rows match the active filter combination."],
        )

    # Combine preferred HR dimensions with any dynamically discovered columns (supports custom CSVs)
    discovered = discover_filter_columns(
        filtered_df,
        target_col=target_col,
        identifier_cols=list(excluded),
    )

    q_lower_scope = (question or "").lower()
    is_why_leaving = intent == "assumptions_check" and not any(
        w in q_lower_scope for w in ("assumption", "cannot be verified", "unverified")
    )

    include_age = True
    include_tenure = True
    scoped_num_cols = list(
        dict.fromkeys([c for c in PRIORITY_NUMERIC_COLS if c in safe_cols and c != target_col] + discovered["numeric"])
    )[:6]

    if intent == "department_comparison":
        group_cols = ["Department"] if "Department" in safe_cols and target_col != "Department" else []
        include_age = False
        include_tenure = False
        scoped_num_cols = []
    elif intent == "role_comparison":
        group_cols = ["JobRole"] if "JobRole" in safe_cols and target_col != "JobRole" else []
        include_age = False
        include_tenure = False
        scoped_num_cols = []
    elif intent == "overtime_analysis":
        group_cols = ["OverTime"] if "OverTime" in safe_cols and target_col != "OverTime" else []
        include_age = False
        include_tenure = False
        scoped_num_cols = []
    elif intent == "satisfaction_analysis":
        sat_candidates = ["WorkLifeBalance", "JobSatisfaction", "EnvironmentSatisfaction", "RelationshipSatisfaction"]
        matched_sat = [c for c in sat_candidates if c in safe_cols and c != target_col and c.lower() in q_lower_scope]
        if not matched_sat and "work-life" in q_lower_scope and "WorkLifeBalance" in safe_cols:
            matched_sat = ["WorkLifeBalance"]
        group_cols = matched_sat or [c for c in sat_candidates if c in safe_cols and c != target_col]
        include_age = False
        include_tenure = False
        scoped_num_cols = []
    elif intent == "compensation_tenure":
        group_cols = []
        include_age = bool(re.search(r"\bage\b", q_lower_scope))
        include_tenure = any(w in q_lower_scope for w in ("tenure", "experience", "years"))
        picked_nums: list[str] = []
        if any(w in q_lower_scope for w in ("salary", "salaries", "income", "pay", "sambalam", "wage", "wages", "compensation")):
            if "MonthlyIncome" in safe_cols and target_col != "MonthlyIncome":
                picked_nums.append("MonthlyIncome")
            if "monthlyrate" in q_lower_scope and "MonthlyRate" in safe_cols:
                picked_nums.append("MonthlyRate")
        if any(w in q_lower_scope for w in ("tenure", "experience", "years")):
            for tc in ("YearsAtCompany", "TotalWorkingYears"):
                if tc in safe_cols and target_col != tc:
                    picked_nums.append(tc)
        if "distance" in q_lower_scope and "DistanceFromHome" in safe_cols:
            picked_nums.append("DistanceFromHome")
        if re.search(r"\bage\b", q_lower_scope) and "Age" in safe_cols:
            picked_nums.append("Age")
        scoped_num_cols = list(dict.fromkeys(picked_nums)) or scoped_num_cols[:2]
    elif is_why_leaving:
        # Focus specifically on top attrition pattern factors dynamically from filtered_df
        preferred_why = [c for c in ("OverTime", "WorkLifeBalance", "JobRole", "Department") if c in safe_cols and c != target_col]
        extra_cats = [c for c in discovered["categorical"] if c not in preferred_why]
        group_cols = (preferred_why + extra_cats)[:4]
        include_age = False
        include_tenure = False
        scoped_num_cols = ["MonthlyIncome"] if "MonthlyIncome" in safe_cols and target_col != "MonthlyIncome" else []
    else:
        group_cols = list(
            dict.fromkeys([c for c in PRIORITY_GROUP_COLS if c in safe_cols and c != target_col] + discovered["categorical"])
        )[:12]

    for col in group_cols:
        gdf = compute_group_attrition(filtered_df, col, target_col=target_col)
        if gdf.empty:
            continue
        suppressed_count += int(gdf["suppressed_for_ai"].sum())
        eligible = gdf[~gdf["suppressed_for_ai"]]
        if eligible.empty:
            continue

        if is_why_leaving:
            # Emit only highest and lowest eligible group per key factor to prevent LLM confusion
            rows_to_emit = pd.concat([eligible.head(1), eligible.tail(1)]).drop_duplicates()
        else:
            rows_to_emit = (
                eligible
                if len(eligible) <= 4
                else pd.concat([eligible.head(2), eligible.tail(1)]).drop_duplicates()
            )
        for _, row in rows_to_emit.iterrows():
            items.append(
                EvidenceItem(
                    evidence_id=next_ev_id(),
                    category=col,
                    metric=f"Attrition rate in {col}={row[col]}",
                    value=f"{row['attrition_rate_pct']:.2f}% ({int(row['employees_left'])}/{int(row['total_employees'])})",
                    numeric_value=float(row["attrition_rate_pct"]),
                    sample_size=int(row["total_employees"]),
                    group_label=f"{col}: {row[col]}",
                    low_sample_warning=bool(row["is_low_sample"]),
                )
            )

    if include_age and "Age" in safe_cols and target_col != "Age":
        age_df = compute_age_band_attrition(filtered_df, target_col=target_col, age_col="Age")
        if not age_df.empty:
            suppressed_count += int(age_df["suppressed_for_ai"].sum())
            for _, row in age_df[~age_df["suppressed_for_ai"]].iterrows():
                items.append(
                    EvidenceItem(
                        evidence_id=next_ev_id(),
                        category="AgeGroup",
                        metric=f"Attrition rate in AgeGroup={row['AgeGroup']}",
                        value=f"{row['attrition_rate_pct']:.2f}% ({int(row['employees_left'])}/{int(row['total_employees'])})",
                        numeric_value=float(row["attrition_rate_pct"]),
                        sample_size=int(row["total_employees"]),
                        group_label=f"AgeGroup: {row['AgeGroup']}",
                        low_sample_warning=bool(row["is_low_sample"]),
                    )
                )

    if include_tenure and "YearsAtCompany" in safe_cols and target_col != "YearsAtCompany":
        ten_df = compute_tenure_band_attrition(filtered_df, target_col=target_col, tenure_col="YearsAtCompany")
        if not ten_df.empty:
            suppressed_count += int(ten_df["suppressed_for_ai"].sum())
            for _, row in ten_df[~ten_df["suppressed_for_ai"]].iterrows():
                items.append(
                    EvidenceItem(
                        evidence_id=next_ev_id(),
                        category="TenureBand",
                        metric=f"Attrition rate in TenureBand={row['TenureBand']}",
                        value=f"{row['attrition_rate_pct']:.2f}% ({int(row['employees_left'])}/{int(row['total_employees'])})",
                        numeric_value=float(row["attrition_rate_pct"]),
                        sample_size=int(row["total_employees"]),
                        group_label=f"TenureBand: {row['TenureBand']}",
                        low_sample_warning=bool(row["is_low_sample"]),
                    )
                )

    for num_col in scoped_num_cols:
        comp = compute_numeric_comparison(filtered_df, num_col, target_col=target_col)
        for _, row in comp.iterrows():
            items.append(
                EvidenceItem(
                    evidence_id=next_ev_id(),
                    category=num_col,
                    metric=f"Median {num_col} for {target_col}={row['attrition_group']}",
                    value=f"median={row['median']:.2f}, mean={row['mean']:.2f} (n={int(row['count'])})",
                    numeric_value=float(row["median"]),
                    sample_size=int(row["count"]),
                    group_label=f"{num_col} ({target_col}={row['attrition_group']})",
                    low_sample_warning=int(row["count"]) < CONFIG.low_sample_warning_threshold,
                )
            )

    missing_in_scope = {
        col: int(filtered_df[col].isna().sum())
        for col in safe_cols
        if filtered_df[col].isna().sum() > 0
    }

    caveats = [
        "Observational cross-sectional HR data supports association/pattern discovery only, not causal proof.",
        f"Subgroups smaller than n={CONFIG.min_subgroup_size_ai} are suppressed from AI evidence to protect privacy.",
    ]
    reason_col = detect_resignation_reason_column(full_df.columns)
    if reason_col is None:
        caveats.insert(
            0,
            "Actual resignation reasons are not available in this dataset. These findings show statistical patterns, not confirmed reasons for leaving.",
        )
    if kpis.low_sample_warning:
        caveats.append(
            f"Current filtered scope has only n={kpis.valid_target_rows} records (< {CONFIG.low_sample_warning_threshold}); percentages may fluctuate."
        )
    if suppressed_count > 0:
        caveats.append(
            f"{suppressed_count} subgroup(s) with fewer than {CONFIG.min_subgroup_size_ai} employees were excluded from AI detail."
        )

    insufficient_reason: str | None = None
    if question:
        q_lower = question.lower()
        safe_col_norms = {c.lower(): c for c in safe_cols}

        tokens_set = set(re.findall(r"[a-zA-Z0-9_-]+", q_lower))

        # 1. Check unavailable concept requests not backed by any column in filtered_df
        for concept_label, hints in UNAVAILABLE_CONCEPT_HINTS.items():
            if _matches_any_alias(q_lower, tokens_set, hints):
                # Verify if an actual column matches the hint
                has_matching_col = any(h in col_l for col_l in safe_col_norms for h in hints)
                if not has_matching_col:
                    insufficient_reason = (
                        f"Insufficient data to answer this question. Information about {concept_label} is not available in the current dataset."
                    )
                    break

        # 2. Direct value / headcount match (e.g. 'total female evalo erukanga', 'Sales count', etc.)
        matched_filters: list[tuple[str, str]] = []
        if _matches_any_alias(q_lower, tokens_set, MULTILINGUAL_ALIASES["female"]):
            if "Gender" in safe_cols:
                matched_filters.append(("Gender", "Female"))
        elif _matches_any_alias(q_lower, tokens_set, MULTILINGUAL_ALIASES["male"]):
            if "Gender" in safe_cols:
                matched_filters.append(("Gender", "Male"))
        elif _matches_any_alias(q_lower, tokens_set, MULTILINGUAL_ALIASES["non-binary"]):
            if "Gender" in safe_cols:
                matched_filters.append(("Gender", "Non-binary"))

        for col in discovered["categorical"]:
            if col == "Gender":
                continue
            unique_vals = filtered_df[col].dropna().astype(str).unique().tolist()
            for uval in unique_vals:
                u_low = uval.strip().lower()
                if len(u_low) >= 3 and (u_low in tokens_set or (len(u_low) >= 5 and u_low in q_lower)):
                    matched_filters.append((col, uval))

        for m_col, m_val in matched_filters[:3]:
            sub = filtered_df[filtered_df[m_col].astype(str).str.strip().str.lower() == m_val.strip().lower()]
            sub_n = int(len(sub))
            if sub_n == 0:
                insufficient_reason = (
                    f"Insufficient data to answer this question. No matching records for {m_col}={m_val} in the active filter scope."
                )
            elif sub_n < CONFIG.min_subgroup_size_ai:
                insufficient_reason = (
                    f"Insufficient data to answer this question. {m_col}={m_val} has only n={sub_n} employees (< {CONFIG.min_subgroup_size_ai})."
                )
            else:
                share_pct = round((sub_n / len(filtered_df)) * 100, 2) if len(filtered_df) > 0 else 0.0
                valid_sub = sub.dropna(subset=[target_col])
                pos_n = int(is_attrition_positive(valid_sub[target_col]).sum()) if not valid_sub.empty else 0
                rate_pct = round((pos_n / len(valid_sub)) * 100, 2) if not valid_sub.empty else 0.0
                items.insert(
                    2,
                    EvidenceItem(
                        evidence_id=next_ev_id(),
                        category="direct_match",
                        metric=f"Direct headcount & {target_col} rate for {m_col}={m_val}",
                        value=(
                            f"{sub_n} of {len(filtered_df)} ({share_pct:.2f}%), "
                            f"{target_col} positive: {pos_n}/{sub_n} ({rate_pct:.2f}%)"
                        ),
                        numeric_value=float(sub_n),
                        sample_size=sub_n,
                        group_label=f"{m_col}: {m_val}",
                        low_sample_warning=sub_n < CONFIG.low_sample_warning_threshold,
                    ),
                )

    if insufficient_reason is None and intent == "general_question" and question and not matched_filters:
        known_hr_tokens = {
            "attrition",
            "turnover",
            "employee",
            "employees",
            "staff",
            "headcount",
            "count",
            "evalo",
            "evlo",
            "ethana",
            "gender",
            "female",
            "male",
            "pengal",
            "aan",
            "age",
            "vayasu",
            "travel",
            "marital",
            "education",
            "promotion",
            "compare",
            "highest",
            "lowest",
            "rate",
            "summary",
            "overview",
            "pattern",
            "total",
        }
        col_lows = {c.lower() for c in safe_cols}
        has_known_topic = bool(tokens_set & (known_hr_tokens | col_lows)) or any(
            col_l in q_lower for col_l in col_lows
        )
        if not has_known_topic:
            insufficient_reason = (
                "Insufficient data to answer this question. The requested information is not available in the dataset."
            )

    if insufficient_reason is None and len(filtered_df) < CONFIG.min_subgroup_size_ai:
        insufficient_reason = (
            f"Insufficient data to answer this question. Active scope has only n={len(filtered_df)} employees (< {CONFIG.min_subgroup_size_ai})."
        )

    return EvidenceBundle(
        active_filters=active_filters,
        total_dataset_rows=int(len(full_df)),
        filtered_rows=int(len(filtered_df)),
        overall_attrition_rate_pct=kpis.baseline_attrition_rate_pct,
        filtered_attrition_rate_pct=kpis.attrition_rate_pct,
        filtered_left_count=kpis.employees_left,
        filtered_remaining_count=kpis.employees_remaining,
        low_sample_scope=kpis.low_sample_warning,
        available_columns=safe_cols,
        missing_columns_in_scope=missing_in_scope,
        evidence_items=items,
        suppressed_subgroups_count=suppressed_count,
        dataset_caveats=caveats,
        query_language=query_lang,
        insufficient_data_reason=insufficient_reason,
    )


def _localize_phrase(lang: Literal["english", "thanglish", "tamil"], en: str, tg: str, ta: str) -> str:
    if lang == "tamil":
        return ta
    if lang == "thanglish":
        return tg
    return en


def build_deterministic_insight(
    bundle: EvidenceBundle,
    question: str,
    *,
    fallback_reason: str | None = None,
) -> StructuredInsight:
    """Generate a deterministic, multilingual, evidence-cited insight without an external LLM."""
    lang = bundle.query_language or detect_query_language(question)

    if bundle.filtered_rows == 0:
        msg = _localize_phrase(
            lang,
            f"[EV-01] Insufficient Data: No employee records match active filters ({bundle.active_filters}).",
            f"[EV-01] Insufficient Data (Pothumanalavu data illa): Active filters-ku 0 employee records thaan irukku ({bundle.active_filters}).",
            f"[EV-01] Insufficient Data (போதிய தரவு இல்லை): Active filters-க்கு 0 ஊழியர் தரவுகளே உள்ளன ({bundle.active_filters}).",
        )
        return StructuredInsight(
            observed_patterns=[msg],
            evidence_refs=["EV-01"],
            unverified_assumptions=[
                _localize_phrase(
                    lang,
                    "No subgroup conclusions can be drawn when 0 records match.",
                    "0 records irukumpothu entha conclusion-um edukka mudiyathu.",
                    "0 தரவுகள் இருக்கும்போது எந்த முடிவும் எடுக்க முடியாது.",
                )
            ],
            limitations=[
                _localize_phrase(
                    lang,
                    "Insufficient Data: Filtered dataset is empty (n=0). Broaden or reset sidebar filters.",
                    "Insufficient Data: Filtered dataset empty-ah irukku (n=0). Sidebar filters-ah reset pannunga.",
                    "Insufficient Data: வடிகட்டிய தரவு காலியாக உள்ளது (n=0). Filters-ஐ மாற்றவும் அல்லது reset செய்யவும்.",
                )
            ],
            recommendation=[
                _localize_phrase(
                    lang,
                    "Reset or broaden active sidebar filters to explore attrition patterns.",
                    "Sidebar filters-ah reset panni check pannunga.",
                    "தரவைப் பார்க்க sidebar filters-ஐ reset செய்யவும்.",
                )
            ],
            used_fallback=fallback_reason is not None,
            fallback_reason=fallback_reason,
            insufficient_data=True,
            response_language=lang,
        )

    observed: list[str] = []
    refs: list[str] = []
    is_insufficient = bool(bundle.insufficient_data_reason)

    if bundle.insufficient_data_reason:
        base_insuff = bundle.insufficient_data_reason
        if not base_insuff.lower().startswith("insufficient data to answer this question"):
            base_insuff = f"Insufficient data to answer this question. {base_insuff}"
        observed.append(
            _localize_phrase(
                lang,
                f"[EV-01] {base_insuff}",
                f"[EV-01] Insufficient data to answer this question. {base_insuff}",
                f"[EV-01] Insufficient data to answer this question. {base_insuff}",
            )
        )
        refs.append("EV-01")

    direct_items = [it for it in bundle.evidence_items if it.category == "direct_match"]
    for dit in direct_items:
        observed.append(
            _localize_phrase(
                lang,
                f"[{dit.evidence_id}] Direct match — {dit.metric}: {dit.value}.",
                f"[{dit.evidence_id}] {dit.group_label} count & details: {dit.value}.",
                f"[{dit.evidence_id}] {dit.group_label} எண்ணிக்கை மற்றும் விவரம்: {dit.value}.",
            )
        )
        refs.append(dit.evidence_id)

    ev1 = bundle.evidence_items[0]
    q_lower = question.lower()
    is_why_leaving_q = (
        any(w in q_lower for w in ("why", "reason", "reasons", "leaving", "resign", "factors", "linked", "yen"))
        and not any(w in q_lower for w in ("assumption", "cannot be verified", "unverified"))
    )

    why_bullets_added = 0
    if is_why_leaving_q and not bundle.insufficient_data_reason:
        # Emit clean 4 top observed pattern bullets directly from bundle items (OverTime, WorkLifeBalance, JobRole, Department)
        for cat_name in ("OverTime", "WorkLifeBalance", "JobRole", "Department"):
            cat_items = [it for it in bundle.evidence_items if it.category == cat_name and it.numeric_value is not None]
            if not cat_items:
                continue
            top_it = sorted(cat_items, key=lambda x: x.numeric_value or 0.0, reverse=True)[0]
            if cat_name == "OverTime":
                observed.append(f"[{top_it.evidence_id}] Overtime ({top_it.group_label.split(': ', 1)[-1]}): {top_it.value} attrition.")
            elif cat_name == "WorkLifeBalance":
                observed.append(f"[{top_it.evidence_id}] Work-Life Balance score {top_it.group_label.split(': ', 1)[-1]}: {top_it.value} attrition.")
            elif cat_name == "JobRole":
                observed.append(f"[{top_it.evidence_id}] {top_it.group_label.split(': ', 1)[-1]}: {top_it.value} attrition.")
            elif cat_name == "Department":
                observed.append(f"[{top_it.evidence_id}] {top_it.group_label.split(': ', 1)[-1]} Department: {top_it.value} attrition.")
            refs.append(top_it.evidence_id)
            why_bullets_added += 1

    if not observed and not direct_items and not bundle.insufficient_data_reason:
        observed.append(
            _localize_phrase(
                lang,
                f"[{ev1.evidence_id}] In the active scope (n={bundle.filtered_rows} of {bundle.total_dataset_rows}), "
                f"the positive rate is {bundle.filtered_attrition_rate_pct:.2f}% "
                f"({bundle.filtered_left_count} left, {bundle.filtered_remaining_count} remaining) "
                f"vs baseline {bundle.overall_attrition_rate_pct:.2f}% [EV-02].",
                f"[{ev1.evidence_id}] Active scope-la (n={bundle.filtered_rows} / {bundle.total_dataset_rows}) "
                f"positive rate {bundle.filtered_attrition_rate_pct:.2f}% "
                f"({bundle.filtered_left_count} left, {bundle.filtered_remaining_count} remaining); "
                f"full dataset baseline {bundle.overall_attrition_rate_pct:.2f}% [EV-02].",
                f"[{ev1.evidence_id}] தற்போதைய scope-ல் (n={bundle.filtered_rows} / {bundle.total_dataset_rows}) "
                f"rate {bundle.filtered_attrition_rate_pct:.2f}% "
                f"({bundle.filtered_left_count} வெளியேறியவர்கள், {bundle.filtered_remaining_count} உள்ளவர்கள்); "
                f"baseline {bundle.overall_attrition_rate_pct:.2f}% [EV-02].",
            )
        )
        refs.extend([ev1.evidence_id, "EV-02"])

    tokens_set = set(re.findall(r"[a-zA-Z0-9_-]+", q_lower))
    priority_cats: list[str] = []
    if _matches_any_alias(q_lower, tokens_set, MULTILINGUAL_ALIASES["department"]):
        priority_cats.append("Department")
    if _matches_any_alias(q_lower, tokens_set, MULTILINGUAL_ALIASES["jobrole"]) or "job" in tokens_set:
        priority_cats.append("JobRole")
    if _matches_any_alias(q_lower, tokens_set, MULTILINGUAL_ALIASES["overtime"]):
        priority_cats.append("OverTime")
    if _matches_any_alias(q_lower, tokens_set, MULTILINGUAL_ALIASES["satisfaction"]):
        priority_cats.extend(["JobSatisfaction", "EnvironmentSatisfaction", "WorkLifeBalance"])
    if _matches_any_alias(q_lower, tokens_set, MULTILINGUAL_ALIASES["monthlyincome"]):
        priority_cats.append("MonthlyIncome")
    if _matches_any_alias(q_lower, tokens_set, MULTILINGUAL_ALIASES["distancefromhome"]):
        priority_cats.append("DistanceFromHome")
    if _matches_any_alias(q_lower, tokens_set, MULTILINGUAL_ALIASES["age"]):
        priority_cats.append("AgeGroup")
    if _matches_any_alias(q_lower, tokens_set, MULTILINGUAL_ALIASES["tenure"]) or "years" in tokens_set:
        priority_cats.extend(["TenureBand", "YearsAtCompany"])
    if _matches_any_alias(q_lower, tokens_set, MULTILINGUAL_ALIASES["female"] + MULTILINGUAL_ALIASES["male"]):
        priority_cats.append("Gender")

    if not direct_items and not bundle.insufficient_data_reason:
        all_bundle_cats = list(
            dict.fromkeys(it.category for it in bundle.evidence_items if it.category not in ("overall", "direct_match"))
        )
        for cat in all_bundle_cats:
            if cat not in priority_cats:
                priority_cats.append(cat)

    added_cats: set[str] = set()
    max_bullets = 2 if direct_items or bundle.insufficient_data_reason else 4
    for cat in ([] if why_bullets_added >= 2 else priority_cats):
        if len(observed) >= max_bullets:
            break
        cat_items = [it for it in bundle.evidence_items if it.category == cat and it.numeric_value is not None]
        if not cat_items or cat in added_cats:
            continue
        added_cats.add(cat)
        if cat in set(PRIORITY_NUMERIC_COLS) or any(f"({cat}" in it.metric for it in cat_items):
            if any("Median " in it.metric for it in cat_items):
                desc = "; ".join(f"[{it.evidence_id}] {it.metric}: {it.value}" for it in cat_items[:2])
                observed.append(
                    _localize_phrase(
                        lang,
                        f"Numeric comparison — {desc}.",
                        f"Numeric comparison — {desc}.",
                        f"எண் ஒப்பீடு — {desc}.",
                    )
                )
                refs.extend(it.evidence_id for it in cat_items[:2])
                continue
        sorted_cat = sorted(cat_items, key=lambda x: x.numeric_value or 0.0, reverse=True)
        top = sorted_cat[0]
        bottom = sorted_cat[-1]
        if top.evidence_id == bottom.evidence_id:
            observed.append(f"[{top.evidence_id}] {top.metric}: {top.value}.")
            refs.append(top.evidence_id)
        else:
            observed.append(
                _localize_phrase(
                    lang,
                    f"[{top.evidence_id}, {bottom.evidence_id}] In {cat}, highest rate is {top.group_label} ({top.value}) vs {bottom.group_label} ({bottom.value}).",
                    f"[{top.evidence_id}, {bottom.evidence_id}] {cat}-la athigam {top.group_label} ({top.value}), kammi {bottom.group_label} ({bottom.value}).",
                    f"[{top.evidence_id}, {bottom.evidence_id}] {cat}-ல் அதிகம் {top.group_label} ({top.value}), குறைவு {bottom.group_label} ({bottom.value}).",
                )
            )
            refs.extend([top.evidence_id, bottom.evidence_id])

    assumptions = [
        _localize_phrase(
            lang,
            "Observed subgroup disparities show association only and do not prove root-cause causation.",
            "Oru group-la attrition athigama irukkurathu association mattum thaan; athu thaan kaaranam nu prove aagathu.",
            "ஒரு பிரிவில் attrition அதிகம் என்பது புள்ளிவிவர தொடர்பு மட்டுமே; அதுவே நேரடி காரணம் என நிரூபிக்காது.",
        ),
        _localize_phrase(
            lang,
            "External or unmeasured factors (manager behavior, market offers, exit-interview context) are absent from this dataset.",
            "Exit interview comments, manager feedback, external job offers maari data dataset-la illa.",
            "Exit interview கருத்துகள், மேலாளர் சூழல் போன்ற தரவுகள் இந்த dataset-ல் இல்லை.",
        ),
    ]
    if any(w in q_lower for w in ("why", "cause", "because", "reason", "leaving", "leave", "yen", "ஏன்", "காரணம்")):
        assumptions.insert(
            0,
            _localize_phrase(
                lang,
                "Actual resignation reasons are not available in this dataset. These findings show statistical patterns, not confirmed reasons for leaving.",
                "Actual resignation reasons dataset-la illa; ithu statistical patterns mattum thaan, confirmed leaving reasons illa.",
                "உண்மையான வெளியேற்ற காரணங்கள் இந்த dataset-ல் இல்லை; இவை புள்ளிவிவர முறைமைகள் மட்டுமே, உறுதிசெய்யப்பட்ட காரணங்கள் அல்ல.",
            ),
        )

    limitations = list(bundle.dataset_caveats)
    if bundle.insufficient_data_reason and bundle.insufficient_data_reason not in limitations:
        limitations.insert(0, bundle.insufficient_data_reason)
    if bundle.missing_columns_in_scope:
        missing_str = ", ".join(f"{k} ({v})" for k, v in bundle.missing_columns_in_scope.items())
        limitations.append(f"Missing cells in scope: {missing_str}.")

    recommendations = [
        _localize_phrase(
            lang,
            "Verify findings against exit-interview records or upload additional HR policy documents before policy changes.",
            "Decision edukkurathukku munnadi exit interview details illa HR policy PDF-ah upload panni verify pannunga.",
            "முடிவெடுப்பதற்கு முன் exit interview விவரங்கள் அல்லது HR கொள்கை ஆவணங்களை வைத்து சரிபார்க்கவும்.",
        )
    ]

    return StructuredInsight(
        observed_patterns=observed,
        evidence_refs=list(dict.fromkeys(refs)),
        unverified_assumptions=assumptions,
        limitations=limitations,
        recommendation=recommendations,
        used_fallback=fallback_reason is not None,
        fallback_reason=fallback_reason,
        insufficient_data=is_insufficient,
        response_language=lang,
    )
