"""Integration tests for FastAPI backend endpoints (P0 + P1 + P2)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

import api.main as api_main
from api.main import app
from api.store import STORE

client = TestClient(app)


def test_health_and_current_dataset() -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"

    cur = client.get("/api/datasets/current")
    assert cur.status_code == 200
    payload = cur.json()
    assert payload["active_profile"]["rows"] == 1200
    assert payload["masked_preview"][0]["EmployeeID"] == "[MASKED]"


def test_analytics_dashboard_with_filters() -> None:
    full_resp = client.post("/api/analytics/dashboard", json={"categorical_filters": {}, "numeric_ranges": {}})
    assert full_resp.status_code == 200
    full_data = full_resp.json()
    assert "RelationshipSatisfaction" in full_data["breakdowns"]
    assert len(full_data["top_drivers"]["categorical_drivers"]) >= 3
    assert len(full_data["top_drivers"]["numeric_drivers"]) >= 1

    sales_only = client.post(
        "/api/analytics/dashboard",
        json={"categorical_filters": {"Department": ["Sales"]}, "numeric_ranges": {}},
    )
    assert sales_only.status_code == 200
    assert sales_only.json()["kpis"]["total_employees"] == 725
    assert sales_only.json()["kpis"]["attrition_rate_pct"] == 21.93

    resp = client.post(
        "/api/analytics/dashboard",
        json={"categorical_filters": {"Department": ["Sales"]}, "numeric_ranges": {"Age": [22, 37]}},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["kpis"]["total_employees"] < full_data["kpis"]["total_employees"]
    assert data["top_drivers"]["categorical_drivers"] != full_data["top_drivers"]["categorical_drivers"]
    assert "AgeGroup" in data["breakdowns"]
    assert "DistanceFromHome" in data["numeric_comparisons"]

    # Insight report export respects updated filter slice even after prior unfiltered chat
    rep_resp = client.post(
        "/api/reports/insight-md",
        json={"categorical_filters": {"Department": ["Sales"]}, "numeric_ranges": {"Age": [22, 37]}},
    )
    assert rep_resp.status_code == 200
    assert "Sales" in rep_resp.text


def test_cleaning_apply_and_revert_via_api(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(api_main, "PROCESSED_DIR", tmp_path)

    plan_resp = client.get("/api/cleaning/plan")
    assert plan_resp.status_code == 200
    actions = plan_resp.json()["proposed_actions"]
    assert len(actions) >= 3

    apply_resp = client.post("/api/cleaning/apply", json={"actions": actions})
    assert apply_resp.status_code == 200
    assert apply_resp.json()["cleaning_report"]["cleaned_missing_cells"] == 0

    csv_resp = client.get("/api/reports/cleaned-csv")
    assert csv_resp.status_code == 200
    assert "EmployeeID" in csv_resp.text

    rev_resp = client.post("/api/cleaning/revert")
    assert rev_resp.status_code == 200
    assert rev_resp.json()["is_cleaned"] is False


def test_p2_ml_rag_and_multi_agent_endpoints(monkeypatch) -> None:
    # Train ML models
    ml_resp = client.post("/api/ml/train")
    assert ml_resp.status_code == 200
    assert len(ml_resp.json()["models"]) == 3
    assert {m["model_name"] for m in ml_resp.json()["models"]} == {
        "Logistic Regression",
        "Random Forest",
        "Dummy Majority Baseline",
    }

    # Upload HR Policy doc
    rag_up = client.post(
        "/api/rag/upload",
        files=[("files", ("policy.md", b"Overtime requires manager approval and wellness review.", "text/markdown"))],
    )
    assert rag_up.status_code == 200
    assert rag_up.json()["total_chunks"] >= 1

    # Ask multi-agent endpoint offline (without external network)
    monkeypatch.setattr(type(api_main.CONFIG), "groq_api_key", property(lambda self: None))
    ask_resp = client.post(
        "/api/agent/ask",
        json={
            "question": "Summarize overtime attrition, predictions, and policy",
            "filter_spec": {"categorical_filters": {}, "numeric_ranges": {}},
            "use_multi_agent": True,
        },
    )
    assert ask_resp.status_code == 200
    body = ask_resp.json()
    assert len(body["insight"]["model_predictions"]) >= 2
    assert len(body["insight"]["policy_citations"]) >= 1
    assert body["turn_number"] >= 1
    assert len(body["messages"]) >= 2

    hist_resp = client.get("/api/agent/history")
    assert hist_resp.status_code == 200
    assert len(hist_resp.json()["messages"]) >= 2

    reset_resp = client.post("/api/agent/reset")
    assert reset_resp.status_code == 200
    assert reset_resp.json()["messages"] == []

    # Clean up P2 state for isolation
    client.post("/api/rag/clear")
    STORE.ml_report = None
