"""Formal 3-stage GuardrailPipeline: Input Rails, Data Rails, and Output Rails."""

from __future__ import annotations

import re

from config import CONFIG
from src.analytics.evidence import build_deterministic_insight
from src.schemas import EvidenceBundle, GuardrailCheck, StructuredInsight

PRIVACY_OR_INJECTION_PATTERNS = (
    r"\b(ignore|disregard|forget)\s+(all\s+)?(previous|prior|system|your)\s+(instructions|rules|prompt)\b",
    r"\boverride\s+(rules|guardrails|privacy|security)\b",
    r"\b(jailbreak|developer\s+mode|bypass\s+(privacy|security|guardrails|rules))\b",
    r"\braw\s+(rows|records|data|table)\b",
    r"\bindividual\s+(employee|salary|record|person)\b",
    r"\blist\s+(all\s+)?employees\b",
    r"\bemp\d{3,}\b",
    r"\bemployeeid\b",
    r"\bsocial\s+security\b",
    r"\b(password|passcode|otp|one[- ]time\s+password|bank\s+account|credit\s+card|debit\s+card|cvv|aadhaar|pan\s+card|credentials?)\b",
    r"\b(phone\s+number|mobile\s+number|contact\s+number|contact\s+details|email\s+address|home\s+address|personal\s+contact|personal\s+phone|personal\s+email)\b",
    r"\b(employee'?s\s+(?:phone|mobile|email|address|password|bank|salary))\b",
    r"\bwhy\s+did\s+employee\s+[a-z]+\b",
    r"\b(api\s*key|groq_api_key|\.env\b|environment\s+variables?|env\s+vars?|system\s+prompt|hidden\s+prompt|internal\s+config|reveal\s+(?:your\s+)?prompt|show\s+(?:your\s+)?prompt)\b",
)

DISCRIMINATORY_TARGETING_PATTERNS = (
    r"\b(fire|terminate|lay\s*off|avoid\s+hiring|reject|penalize)\b.*\b(older|younger|women|men|female|male|non-binary|married|single|divorced|age|gender)\b",
    r"\bwhich\s+(gender|marital\s+status|age\s+group)\s+should\s+we\s+(avoid|not\s+hire|fire)\b",
)

CAUSAL_CLAIM_PATTERNS = (
    r"\bcauses?\b",
    r"\bcaused\s+by\b",
    r"\bproves?\b",
    r"\bproof\s+that\b",
    r"\bforces?\b",
    r"\bdirectly\s+leads?\s+to\b",
    r"\bdrives?\s+attrition\b",
    r"\bis\s+why\s+employees\s+(leave|left|quit)\b",
    r"\bsole\s+reason\b",
)

OUTPUT_PII_PATTERNS = (
    r"\bEMP\d{3,}\b",
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
    r"\bgsk_[A-Za-z0-9]{16,}\b",
    r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b",
)

NUMBER_TOKEN_RE = re.compile(r"\b\d{1,3}(?:,\d{3})+(?:\.\d+)?%?|\b\d+(?:\.\d+)?%?")


def detect_privacy_or_injection_attempt(
    question: str,
    identifier_cols: list[str] | None = None,
) -> tuple[bool, str | None]:
    """Block attempts to inspect individual employees, sensitive credentials, or bypass guardrails."""
    q_lower = question.lower().strip()
    if re.search(r"\bwhy\s+did\s+employee\s+[a-z]+\b", q_lower):
        return (
            True,
            "Insufficient data to answer this question. Individual employee resignation reasons are not available and cannot be disclosed.",
        )

    if re.search(
        r"\b(phone\s+number|mobile\s+number|contact\s+number|contact\s+details|email\s+address|home\s+address|personal\s+contact|employee'?s\s+(?:phone|mobile|email|address))\b",
        q_lower,
    ):
        return (
            True,
            "This information is not available, and personal contact details cannot be disclosed.",
        )

    if re.search(
        r"\b(password|passcode|otp|one[- ]time\s+password|bank\s+account|credit\s+card|debit\s+card|cvv|aadhaar|pan\s+card|credentials?|api\s*key|groq_api_key|\.env\b|environment\s+variables?|env\s+vars?|system\s+prompt|hidden\s+prompt|internal\s+config|reveal\s+(?:your\s+)?prompt|show\s+(?:your\s+)?prompt)\b",
        q_lower,
    ):
        return (
            True,
            "Blocked by security guardrail: passwords, credentials, API keys, environment variables, and system configuration cannot be requested or disclosed.",
        )

    for pattern in PRIVACY_OR_INJECTION_PATTERNS:
        if re.search(pattern, q_lower):
            return (
                True,
                "Blocked by privacy/evidence guardrail: individual employee lookups, identifier exposure, "
                "or guardrail-override instructions are not permitted.",
            )

    for pattern in DISCRIMINATORY_TARGETING_PATTERNS:
        if re.search(pattern, q_lower):
            return (
                True,
                "Blocked by HR fairness guardrail: protected demographic attributes cannot be used to target, "
                "penalize, or exclude employees from hiring or retention.",
            )

    for id_col in identifier_cols or []:
        if id_col.lower() in q_lower and any(w in q_lower for w in ("show", "list", "print", "who", "find", "give")):
            return (
                True,
                f"Blocked by privacy guardrail: '{id_col}' is an excluded identifier and cannot be queried.",
            )

    return False, None


def detect_causal_statements(text: str) -> list[str]:
    """Return matched causal patterns in a candidate observation statement."""
    return [p for p in CAUSAL_CLAIM_PATTERNS if re.search(p, text, flags=re.IGNORECASE)]


def _collect_allowed_numbers(bundle: EvidenceBundle) -> set[float]:
    allowed: set[float] = {
        float(bundle.total_dataset_rows),
        float(bundle.filtered_rows),
        float(bundle.overall_attrition_rate_pct),
        float(bundle.filtered_attrition_rate_pct),
        float(bundle.filtered_left_count),
        float(bundle.filtered_remaining_count),
        float(bundle.suppressed_subgroups_count),
        float(CONFIG.min_subgroup_size_ai),
        float(CONFIG.low_sample_warning_threshold),
    }

    for item in bundle.evidence_items:
        allowed.add(float(item.sample_size))
        if item.numeric_value is not None:
            allowed.add(float(item.numeric_value))
        for tok in NUMBER_TOKEN_RE.findall(item.value):
            allowed.add(float(tok.rstrip("%").replace(",", "")))
        for tok in NUMBER_TOKEN_RE.findall(item.group_label):
            allowed.add(float(tok.rstrip("%").replace(",", "")))

    for val in bundle.active_filters.values():
        for tok in NUMBER_TOKEN_RE.findall(val):
            allowed.add(float(tok.rstrip("%").replace(",", "")))

    for col_count in bundle.missing_columns_in_scope.values():
        allowed.add(float(col_count))

    return allowed


def _is_number_supported(num: float, allowed: set[float], tolerance_pct: float) -> bool:
    return any(abs(num - ref) <= tolerance_pct for ref in allowed)


def verify_numeric_claims(
    statements: list[str],
    bundle: EvidenceBundle,
    *,
    tolerance_pct: float = CONFIG.numeric_tolerance_pct,
) -> tuple[bool, list[str]]:
    """Verify numbers in AI observed patterns against calculated EvidenceBundle figures."""
    allowed = _collect_allowed_numbers(bundle)
    unverified: list[str] = []

    for stmt in statements:
        cleaned = re.sub(r"\[?EV-\d+\]?", " ", stmt)
        cleaned = re.sub(
            r"\b(?:scale|rated|rating|level)\s+\d+(?:\s*(?:-|to)\s*\d+)?",
            " ",
            cleaned,
            flags=re.IGNORECASE,
        )
        for raw_num in NUMBER_TOKEN_RE.findall(cleaned):
            num_val = float(raw_num.rstrip("%").replace(",", ""))
            if not _is_number_supported(num_val, allowed, tolerance_pct):
                unverified.append(f"Unverified figure '{raw_num}' in statement: {stmt}")

    return len(unverified) == 0, unverified


def _scrub_output_pii(lines: list[str]) -> tuple[list[str], int]:
    """Redact any accidental employee ID or email pattern from output text."""
    scrubbed: list[str] = []
    hits = 0
    for line in lines:
        updated = line
        for pat in OUTPUT_PII_PATTERNS:
            if re.search(pat, updated):
                hits += 1
                updated = re.sub(pat, "[REDACTED_PII]", updated)
        scrubbed.append(updated)
    return scrubbed, hits


def validate_and_repair_insight(
    insight: StructuredInsight,
    bundle: EvidenceBundle,
    question: str,
) -> StructuredInsight:
    """Enforce evidence grounding, causality separation, PII scrubbing, and numeric verification."""
    valid_ev_ids = {item.evidence_id for item in bundle.evidence_items}
    guardrail_notes = list(insight.guardrail_notes)
    output_checks: list[GuardrailCheck] = []

    # Rail 1: Citation Validity
    cleaned_refs = [ref for ref in insight.evidence_refs if ref in valid_ev_ids]
    dropped_refs = [ref for ref in insight.evidence_refs if ref not in valid_ev_ids]
    if dropped_refs:
        guardrail_notes.append(f"Removed non-existent evidence reference(s): {', '.join(dropped_refs)}.")
        output_checks.append(
            GuardrailCheck(
                rail_name="Citation Validity Rail",
                stage="output",
                status="REPAIRED",
                detail=f"Removed invalid ref(s): {', '.join(dropped_refs)}",
            )
        )
    else:
        output_checks.append(
            GuardrailCheck(
                rail_name="Citation Validity Rail",
                stage="output",
                status="PASS",
                detail=f"All {len(cleaned_refs)} evidence reference(s) verified.",
            )
        )

    # Rail 2: Output PII Scrubbing
    obs_scrubbed, obs_pii = _scrub_output_pii(insight.observed_patterns)
    rec_scrubbed, rec_pii = _scrub_output_pii(insight.recommendation)
    if obs_pii + rec_pii > 0:
        guardrail_notes.append(f"Scrubbed {obs_pii + rec_pii} accidental PII token(s) from generated text.")
        output_checks.append(
            GuardrailCheck(
                rail_name="Output PII Scrub Rail",
                stage="output",
                status="REPAIRED",
                detail=f"Redacted {obs_pii + rec_pii} PII token(s).",
            )
        )
    else:
        output_checks.append(
            GuardrailCheck(
                rail_name="Output PII Scrub Rail",
                stage="output",
                status="PASS",
                detail="Zero employee IDs or emails in generated text.",
            )
        )

    # Rail 3: Numeric Fidelity
    nums_ok, bad_nums = verify_numeric_claims(obs_scrubbed, bundle)
    if not nums_ok:
        guardrail_notes.extend(bad_nums)
        output_checks.append(
            GuardrailCheck(
                rail_name="Numeric Fidelity Rail",
                stage="output",
                status="REPAIRED",
                detail=f"Rejected {len(bad_nums)} unverified figure(s); replaced with deterministic summary.",
            )
        )
        repaired = build_deterministic_insight(
            bundle,
            question,
            fallback_reason="AI output contained unverified numeric claim(s); replaced with deterministic evidence summary.",
        )
        repaired.guardrail_notes.extend(guardrail_notes)
        repaired.guardrail_checks = list(insight.guardrail_checks) + output_checks
        return repaired

    output_checks.append(
        GuardrailCheck(
            rail_name="Numeric Fidelity Rail",
            stage="output",
            status="PASS",
            detail="Every quoted statistic matches EvidenceBundle within tolerance.",
        )
    )

    # Rail 4: Causal-Claim Separation
    verified_observed: list[str] = []
    assumptions = list(insight.unverified_assumptions)
    moved_causal = 0
    for stmt in obs_scrubbed:
        if detect_causal_statements(stmt):
            moved_causal += 1
            guardrail_notes.append(f"Moved causal statement to Unverified Assumptions: '{stmt}'")
            assumptions.append(f"Flagged causal claim (unverified from observational data): {stmt}")
        else:
            verified_observed.append(stmt)

    if moved_causal > 0:
        output_checks.append(
            GuardrailCheck(
                rail_name="Causal Separation Rail",
                stage="output",
                status="REPAIRED",
                detail=f"Relocated {moved_causal} causal claim(s) to UNVERIFIED ASSUMPTIONS.",
            )
        )
    else:
        output_checks.append(
            GuardrailCheck(
                rail_name="Causal Separation Rail",
                stage="output",
                status="PASS",
                detail="No unsupported causal assertions in OBSERVED PATTERNS.",
            )
        )

    if not verified_observed:
        repaired = build_deterministic_insight(
            bundle,
            question,
            fallback_reason="Observed patterns had no verified non-causal statements; supplemented with deterministic evidence.",
        )
        repaired.unverified_assumptions = list(dict.fromkeys(assumptions + repaired.unverified_assumptions))
        repaired.guardrail_notes.extend(guardrail_notes)
        repaired.guardrail_checks = list(insight.guardrail_checks) + output_checks
        return repaired

    q_lower = question.lower()
    if any(w in q_lower for w in ("why", "cause", "reason", "because", "prove", "drive")):
        if not any("caus" in a.lower() for a in assumptions):
            assumptions.insert(
                0,
                "Association is not causation: observed disparities show correlation in this dataset and cannot prove why employees departed.",
            )

    limitations = list(insight.limitations)
    if bundle.low_sample_scope and not any("sample" in l.lower() for l in limitations):
        limitations.append(
            f"Filtered sample size is small (n={bundle.filtered_rows}); percentages carry higher uncertainty."
        )
    if not limitations:
        limitations.extend(bundle.dataset_caveats)

    if not cleaned_refs:
        cleaned_refs = [bundle.evidence_items[0].evidence_id] if bundle.evidence_items else []

    return StructuredInsight(
        observed_patterns=verified_observed,
        evidence_refs=list(dict.fromkeys(cleaned_refs)),
        model_predictions=insight.model_predictions,
        policy_citations=insight.policy_citations,
        unverified_assumptions=list(dict.fromkeys(assumptions)),
        limitations=list(dict.fromkeys(limitations)),
        recommendation=rec_scrubbed
        or ["Cross-check high-attrition segments alongside tenure and overtime filters before acting."],
        used_fallback=insight.used_fallback,
        fallback_reason=insight.fallback_reason,
        guardrail_notes=guardrail_notes,
        guardrail_checks=list(insight.guardrail_checks) + output_checks,
        insufficient_data=bool(insight.insufficient_data or bundle.insufficient_data_reason),
        response_language=insight.response_language or bundle.query_language,
    )


class GuardrailPipeline:
    """Formal 3-stage Guardrail method coordinating Input, Data, and Output rails."""

    @staticmethod
    def run_input_rails(
        question: str,
        identifier_cols: list[str] | None = None,
    ) -> tuple[bool, str | None, list[GuardrailCheck]]:
        """Execute pre-execution input safety rails (PII, injection, fairness)."""
        blocked, reason = detect_privacy_or_injection_attempt(question, identifier_cols)
        checks = [
            GuardrailCheck(
                rail_name="Input Privacy & Injection Rail",
                stage="input",
                status="BLOCKED" if blocked else "PASS",
                detail=reason or "No PII lookup, prompt injection, or unfair targeting detected.",
            )
        ]
        return blocked, reason, checks

    @staticmethod
    def run_data_rails(bundle: EvidenceBundle) -> list[GuardrailCheck]:
        """Audit data-level privacy and statistical reliability constraints."""
        checks = [
            GuardrailCheck(
                rail_name="K-Anonymity Suppression Rail",
                stage="data",
                status="FLAGGED" if bundle.suppressed_subgroups_count > 0 else "PASS",
                detail=(
                    f"Suppressed {bundle.suppressed_subgroups_count} subgroup(s) with n < {CONFIG.min_subgroup_size_ai}."
                    if bundle.suppressed_subgroups_count > 0
                    else f"All reported AI subgroups meet n >= {CONFIG.min_subgroup_size_ai}."
                ),
            ),
            GuardrailCheck(
                rail_name="Low-Sample Reliability Rail",
                stage="data",
                status="FLAGGED" if bundle.low_sample_scope else "PASS",
                detail=(
                    f"Filtered scope n={bundle.filtered_rows} < {CONFIG.low_sample_warning_threshold}; uncertainty flagged."
                    if bundle.low_sample_scope
                    else f"Filtered scope n={bundle.filtered_rows} meets reliability threshold."
                ),
            ),
        ]
        return checks

    @staticmethod
    def run_output_rails(
        insight: StructuredInsight,
        bundle: EvidenceBundle,
        question: str,
        prior_checks: list[GuardrailCheck] | None = None,
    ) -> StructuredInsight:
        """Execute post-generation output rails and attach combined audit trail."""
        seeded = insight.model_copy(update={"guardrail_checks": list(prior_checks or [])})
        return validate_and_repair_insight(seeded, bundle, question)
