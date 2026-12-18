"""LangGraph shared state with MemorySaver checkpointed conversation memory."""

from __future__ import annotations

from operator import add
from typing import Annotated, Any, TypedDict

from src.schemas import (
    ConversationIntent,
    EvidenceBundle,
    FilterSpec,
    GuardrailCheck,
    PolicyChunk,
    QueryIntent,
    StructuredInsight,
)


class AgentState(TypedDict, total=False):
    """Serializable state persisted across turns by LangGraph MemorySaver."""

    # Accumulated multi-turn conversation memory (persisted across invokes per thread_id)
    messages: Annotated[list[dict[str, Any]], add]
    last_focus_topic: str | None
    turn_number: int

    # Per-turn inputs & planning
    question: str
    resolved_question: str
    intent: QueryIntent
    conversation_intent: ConversationIntent
    tasks_planned: list[str]
    tasks_executed: list[str]
    privacy_blocked: bool
    privacy_reason: str | None
    use_multi_agent: bool
    filter_spec: FilterSpec
    target_col: str
    identifier_cols: list[str]

    # Per-turn specialist outputs
    evidence_bundle: EvidenceBundle | None
    ml_predictions: list[str]
    policy_chunks: list[PolicyChunk]
    guardrail_checks: list[GuardrailCheck]
    raw_insight: StructuredInsight | None
    validated_insight: StructuredInsight | None
    formatted_response: str
    node_trace: list[dict[str, Any]]
