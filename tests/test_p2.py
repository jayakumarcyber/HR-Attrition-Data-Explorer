"""Tests for P2 predictive ML, HR Policy RAG, and Multi-Agent LangGraph extension."""

from __future__ import annotations

from config import RAW_DATASET_PATH
from src.agent.graph import run_attrition_agent
from src.ingestion.loader import load_dataset_from_path
from src.ml.predictor import train_attrition_models
from src.rag.policy_rag import index_policy_documents, query_policy_index
from src.schemas import FilterSpec


def test_p2_ml_models_exclude_pii_and_report_holdout_metrics() -> None:
    df, _ = load_dataset_from_path(RAW_DATASET_PATH, is_sample_dataset=True)
    report = train_attrition_models(df, target_col="Attrition", identifier_cols=["EmployeeID"])

    assert len(report.models) == 3
    names = {m.model_name for m in report.models}
    assert names == {"Logistic Regression", "Random Forest", "Dummy Majority Baseline"}
    assert "EmployeeID" in report.excluded_cols
    assert "Attrition" in report.excluded_cols
    assert "Attrition" not in report.input_features
    assert "EmployeeID" not in report.input_features
    assert "Stratified" in report.imbalance_strategy
    assert "training data only" in report.threshold_tuning_note.lower()

    for m in report.models:
        assert 0.0 <= m.roc_auc <= 1.0
        assert 0.0 <= m.pr_auc <= 1.0
        assert 0.0 <= m.f1 <= 1.0
        assert 0.0 <= m.precision <= 1.0
        assert 0.0 <= m.recall <= 1.0
        assert 0.0 <= m.accuracy <= 1.0
        assert m.train_rows + m.test_rows == 1200
        assert sum(m.confusion_matrix.values()) == m.test_rows
        for feat in m.top_features:
            low = feat.feature.lower()
            assert "employeeid" not in low
            assert "attrition" not in low


def test_p2_ml_blocks_target_derived_leakage_columns() -> None:
    df, _ = load_dataset_from_path(RAW_DATASET_PATH, is_sample_dataset=True)
    # Inject synthetic target-derived & proxy leakage columns
    leaky_df = df.copy()
    leaky_df["Attrition_Yes"] = (leaky_df["Attrition"] == "Yes").astype(int)
    leaky_df["Attrition_No"] = (leaky_df["Attrition"] == "No").astype(int)
    leaky_df["mystery_proxy_copy"] = (leaky_df["Attrition"] == "Yes").astype(float)

    report = train_attrition_models(leaky_df, target_col="Attrition", identifier_cols=["EmployeeID"])

    for forbidden in ("Attrition", "Attrition_Yes", "Attrition_No", "EmployeeID", "mystery_proxy_copy"):
        assert forbidden in report.excluded_cols
        assert forbidden not in report.input_features

    for m in report.models:
        for feat in m.top_features:
            low = feat.feature.lower()
            assert "attrition" not in low
            assert "employeeid" not in low
            assert "mystery_proxy_copy" not in low

    # Even if target_col were switched, Attrition-derived columns remain blocked from model features
    switched_report = train_attrition_models(leaky_df, target_col="OverTime", identifier_cols=["EmployeeID"])
    for forbidden in ("OverTime", "Attrition", "Attrition_Yes", "Attrition_No", "EmployeeID"):
        assert forbidden in switched_report.excluded_cols
        assert forbidden not in switched_report.input_features
    for m in switched_report.models:
        for feat in m.top_features:
            low = feat.feature.lower()
            assert "attrition" not in low
            assert "overtime" not in low
            assert "employeeid" not in low


def test_p2_policy_rag_and_multi_agent_coordination() -> None:
    df, _ = load_dataset_from_path(RAW_DATASET_PATH, is_sample_dataset=True)
    ml_report = train_attrition_models(df, target_col="Attrition", identifier_cols=["EmployeeID"])

    policy_bytes = (
        b"# Overtime & Retention Policy\n"
        b"Employees working extended overtime should receive compensatory time off and quarterly manager check-ins.\n"
        b"Exit interviews are mandatory to understand voluntary turnover drivers.\n"
    )
    index = index_policy_documents([("hr_overtime_policy.md", policy_bytes)])
    chunks = query_policy_index(index, "overtime compensatory time off")
    assert len(chunks) >= 1
    assert chunks[0].source_file == "hr_overtime_policy.md"

    result = run_attrition_agent(
        "Summarize overtime attrition, model risk drivers, and policy guidance.",
        filtered_df=df,
        full_df=df,
        filter_spec=FilterSpec(),
        target_col="Attrition",
        identifier_cols=["EmployeeID"],
        llm_client=object(),  # Force deterministic fallback inside test
        use_multi_agent=True,
        ml_report=ml_report,
        policy_index=index,
    )
    trace_nodes = [n["node"] for n in result.node_trace]
    assert "ML Risk Agent" in trace_nodes
    assert "Policy RAG Agent" in trace_nodes
    assert len(result.insight.model_predictions) >= 2
    assert len(result.insight.policy_citations) >= 1
    assert "MODEL PREDICTIONS (P2):" in result.formatted_response
    assert "HR POLICY REFERENCES (P2 RAG):" in result.formatted_response
