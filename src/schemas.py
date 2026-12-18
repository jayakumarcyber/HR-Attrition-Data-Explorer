"""Shared Pydantic contracts for all HR Attrition Data Explorer layers.

This module intentionally imports only Python stdlib and Pydantic so that
every layer in `src/` can depend on it without circular imports.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

ColumnRole = Literal[
    "identifier",
    "target",
    "sensitive_categorical",
    "categorical",
    "numeric",
]

CleaningCategory = Literal[
    "missing_values",
    "duplicates",
    "whitespace_case",
    "dtype_cast",
    "invalid_values",
    "identifier_flag",
]

QueryIntent = Literal[
    "greeting",
    "casual_chat",
    "summary",
    "department_comparison",
    "role_comparison",
    "overtime_analysis",
    "satisfaction_analysis",
    "compensation_tenure",
    "assumptions_check",
    "ml_query",
    "policy_rag",
    "follow_up",
    "data_analytics",
    "privacy_blocked",
    "general_question",
]

ConversationIntent = Literal[
    "GREETING",
    "CASUAL_CHAT",
    "GENERAL_QUESTION",
    "DATA_ANALYTICS",
    "ML_QUERY",
    "POLICY_RAG",
    "FOLLOW_UP",
    "PRIVACY_BLOCKED",
]


class DatasetMetadata(BaseModel):
    """Metadata describing an uploaded or bundled HR dataset."""

    filename: str
    file_type: str
    file_size_bytes: int
    file_size_kb: float
    rows: int
    columns: int
    source_path: str
    loaded_at: str
    is_sample_dataset: bool = False


class ColumnProfile(BaseModel):
    """Inspection summary for a single column."""

    name: str
    dtype: str
    non_null_count: int
    null_count: int
    null_pct: float
    unique_count: int
    role: ColumnRole
    sample_values: list[str]
    issues: list[str]


class DatasetProfile(BaseModel):
    """Complete dataset quality and schema profile."""

    rows: int
    columns: int
    duplicate_rows: int
    duplicate_id_count: int
    detected_target_col: str | None
    target_distribution: dict[str, int]
    identifier_cols: list[str]
    sensitive_cols: list[str]
    missing_summary: dict[str, int]
    total_missing_cells: int
    anomaly_notes: list[str]
    column_profiles: list[ColumnProfile]


class CleaningAction(BaseModel):
    """Single proposed or executed cleaning action with editable strategy."""

    action_id: str
    column: str
    category: CleaningCategory
    issue_summary: str
    proposed_operation: str
    affected_rows: int
    strategy: str
    available_strategies: list[str] = Field(default_factory=list)
    approved: bool = True
    safe_to_automate: bool = True


class CleaningReport(BaseModel):
    """Before-and-after cleaning audit report."""

    raw_rows: int
    raw_cols: int
    cleaned_rows: int
    cleaned_cols: int
    raw_missing_cells: int
    cleaned_missing_cells: int
    raw_duplicate_rows: int
    cleaned_duplicate_rows: int
    applied_actions: list[CleaningAction]
    skipped_actions: list[CleaningAction]
    normalization_mappings: list[dict[str, str]] = Field(default_factory=list)
    excluded_identifier_cols: list[str] = Field(default_factory=list)
    output_path: str | None = None
    canonical_output_path: str | None = None
    report_path: str | None = None
    markdown_report_path: str | None = None
    timestamp: str


class FilterSpec(BaseModel):
    """Active categorical and numeric filter selections."""

    categorical_filters: dict[str, list[str]] = Field(default_factory=dict)
    numeric_ranges: dict[str, tuple[float, float]] = Field(default_factory=dict)


class KPISummary(BaseModel):
    """Headline turnover KPIs computed from active filtered data."""

    total_employees: int
    employees_left: int
    employees_remaining: int
    attrition_rate_pct: float
    baseline_attrition_rate_pct: float
    delta_vs_baseline_pct: float
    valid_target_rows: int
    low_sample_warning: bool


class EvidenceItem(BaseModel):
    """Single deterministic statistic calculated by Python/Pandas."""

    evidence_id: str
    category: str
    metric: str
    value: str
    numeric_value: float | None = None
    sample_size: int
    group_label: str = "All Filtered"
    low_sample_warning: bool = False
    suppressed_due_to_privacy: bool = False


class EvidenceBundle(BaseModel):
    """Aggregated, privacy-safe evidence package sent to the LLM."""

    active_filters: dict[str, str]
    total_dataset_rows: int
    filtered_rows: int
    overall_attrition_rate_pct: float
    filtered_attrition_rate_pct: float
    filtered_left_count: int
    filtered_remaining_count: int
    low_sample_scope: bool
    available_columns: list[str]
    missing_columns_in_scope: dict[str, int]
    evidence_items: list[EvidenceItem]
    suppressed_subgroups_count: int = 0
    dataset_caveats: list[str] = Field(default_factory=list)
    query_language: Literal["english", "thanglish", "tamil"] = "english"
    insufficient_data_reason: str | None = None


class GuardrailCheck(BaseModel):
    """Audit record for a single Input, Data, or Output guardrail rail."""

    rail_name: str
    stage: Literal["input", "data", "output"]
    status: Literal["PASS", "FLAGGED", "REPAIRED", "BLOCKED"]
    detail: str


class StructuredInsight(BaseModel):
    """Structured AI explanation split into observations, predictions, policy, and assumptions."""

    observed_patterns: list[str] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)
    model_predictions: list[str] = Field(default_factory=list)
    policy_citations: list[str] = Field(default_factory=list)
    unverified_assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    recommendation: list[str] = Field(default_factory=list)
    used_fallback: bool = False
    fallback_reason: str | None = None
    guardrail_notes: list[str] = Field(default_factory=list)
    guardrail_checks: list[GuardrailCheck] = Field(default_factory=list)
    insufficient_data: bool = False
    response_language: Literal["english", "thanglish", "tamil"] = "english"
    is_conversational: bool = False
    conversational_reply: str | None = None


class AgentResult(BaseModel):
    """Complete output returned by the LangGraph HR Insight Agent."""

    question: str
    intent: QueryIntent
    conversation_intent: ConversationIntent = "DATA_ANALYTICS"
    insight: StructuredInsight
    evidence_bundle: EvidenceBundle | None = None
    formatted_response: str
    thread_id: str = "default"
    turn_number: int = 1
    tasks_executed: list[str] = Field(default_factory=list)
    node_trace: list[dict[str, Any]] = Field(default_factory=list)


class FeatureImportanceItem(BaseModel):
    """Top feature driver from a trained classification model."""

    feature: str
    importance: float
    direction: str = "association"


class MLModelMetrics(BaseModel):
    """Holdout evaluation metrics for a single P2 predictive model or baseline."""

    model_name: str
    is_baseline: bool = False
    decision_threshold: float = 0.5
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    pr_auc: float = 0.0
    train_rows: int
    test_rows: int
    positive_rate_test_pct: float
    confusion_matrix: dict[str, int]
    top_features: list[FeatureImportanceItem] = Field(default_factory=list)


class MLTrainingReport(BaseModel):
    """P2 experimental predictive modeling summary strictly labeled as Model Prediction."""

    target_col: str
    excluded_cols: list[str]
    exclusion_reasons: dict[str, str] = Field(default_factory=dict)
    input_features: list[str] = Field(default_factory=list)
    imbalance_strategy: str = ""
    threshold_tuning_note: str = ""
    models: list[MLModelMetrics]
    segment_risk_summary: list[dict[str, Any]] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
    trained_at: str


class PolicyChunk(BaseModel):
    """Retrieved excerpt from an uploaded HR policy document."""

    chunk_id: str
    source_file: str
    page_number: int
    score: float
    excerpt: str


class PolicyIndexStatus(BaseModel):
    """Status of the P2 HR policy RAG index."""

    documents: list[str] = Field(default_factory=list)
    total_chunks: int = 0
    indexed_at: str | None = None
