"""Compiled multi-task LangGraph StateGraph with MemorySaver conversation memory."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

import pandas as pd
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from config import CONFIG
from src.agent.nodes import (
    conversational_node,
    data_analysis_node,
    empty_scope_node,
    final_response_node,
    insight_generator_node,
    ml_specialist_node,
    policy_rag_node,
    privacy_refusal_node,
    route_after_analysis,
    route_after_supervisor,
    supervisor_node,
    verification_guardrails_node,
)
from src.agent.state import AgentState
from src.schemas import AgentResult, FilterSpec

MEMORY_CHECKPOINTER = MemorySaver()


def build_agent_graph(checkpointer: MemorySaver | None = MEMORY_CHECKPOINTER):
    """Construct and compile the multi-task, memory-enabled LangGraph workflow."""
    graph = StateGraph(AgentState)
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("conversational", conversational_node)
    graph.add_node("data_analysis", data_analysis_node)
    graph.add_node("ml_specialist", ml_specialist_node)
    graph.add_node("policy_rag", policy_rag_node)
    graph.add_node("privacy_refusal", privacy_refusal_node)
    graph.add_node("empty_scope", empty_scope_node)
    graph.add_node("insight_generator", insight_generator_node)
    graph.add_node("verification_guardrails", verification_guardrails_node)
    graph.add_node("final_response", final_response_node)

    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges(
        "supervisor",
        route_after_supervisor,
        {
            "privacy_refusal": "privacy_refusal",
            "conversational": "conversational",
            "data_analysis": "data_analysis",
        },
    )
    graph.add_edge("conversational", "final_response")
    graph.add_conditional_edges(
        "data_analysis",
        route_after_analysis,
        {
            "privacy_refusal": "privacy_refusal",
            "empty_scope": "empty_scope",
            "ml_specialist": "ml_specialist",
        },
    )
    graph.add_edge("privacy_refusal", "final_response")
    graph.add_edge("empty_scope", "final_response")
    graph.add_edge("ml_specialist", "policy_rag")
    graph.add_edge("policy_rag", "insight_generator")
    graph.add_edge("insight_generator", "verification_guardrails")
    graph.add_edge("verification_guardrails", "final_response")
    graph.add_edge("final_response", END)

    return graph.compile(checkpointer=checkpointer)


COMPILED_AGENT_GRAPH = build_agent_graph()


def get_thread_messages(thread_id: str) -> list[dict[str, Any]]:
    """Retrieve persisted conversation turns for a LangGraph thread_id."""
    snapshot = COMPILED_AGENT_GRAPH.get_state({"configurable": {"thread_id": thread_id}})
    if not snapshot or not snapshot.values:
        return []
    return list(snapshot.values.get("messages", []))


def run_attrition_agent(
    question: str,
    *,
    filtered_df: pd.DataFrame,
    full_df: pd.DataFrame,
    filter_spec: FilterSpec | None = None,
    target_col: str = CONFIG.default_target_col,
    identifier_cols: list[str] | None = None,
    llm_client: Any = None,
    use_multi_agent: bool = False,
    ml_report: Any = None,
    policy_index: Any = None,
    thread_id: str | None = None,
) -> AgentResult:
    """Execute the multi-task LangGraph agent with persistent MemorySaver state."""
    resolved_thread = thread_id or f"ephemeral-{uuid4().hex[:10]}"

    initial_state: AgentState = {
        "question": question,
        "filter_spec": filter_spec or FilterSpec(),
        "target_col": target_col,
        "identifier_cols": identifier_cols or [],
        "use_multi_agent": use_multi_agent,
        "node_trace": [],
    }
    run_config = {
        "configurable": {
            "thread_id": resolved_thread,
            "runtime": {
                "filtered_df": filtered_df,
                "full_df": full_df,
                "llm_client": llm_client,
                "ml_report": ml_report,
                "policy_index": policy_index,
            },
        }
    }
    final_state = COMPILED_AGENT_GRAPH.invoke(initial_state, config=run_config)

    return AgentResult(
        question=question,
        intent=final_state["intent"],
        conversation_intent=final_state.get("conversation_intent", "DATA_ANALYTICS"),
        insight=final_state["validated_insight"],
        evidence_bundle=final_state.get("evidence_bundle"),
        formatted_response=final_state["formatted_response"],
        thread_id=resolved_thread,
        turn_number=int(final_state.get("turn_number", 1)),
        tasks_executed=list(final_state.get("tasks_executed", [])),
        node_trace=list(final_state.get("node_trace", [])),
    )
