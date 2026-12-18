"""FastAPI application for HR Attrition Data Explorer (P0 + P1 + P2)."""

from __future__ import annotations

import json
from io import BytesIO
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from api.store import STORE
from config import CONFIG, PROCESSED_DIR, RAW_DATASET_PATH, RAW_UPLOAD_DIR
from src.agent.graph import get_thread_messages, run_attrition_agent
from src.agent.nodes import format_insight_markdown
from src.analytics.evidence import build_deterministic_insight, build_evidence_bundle
from src.analytics.filters import (
    apply_filters,
    discover_filter_columns,
    get_baseline_numeric_ranges,
    summarize_active_filters,
)
from src.analytics.metrics import (
    compute_age_band_attrition,
    compute_group_attrition,
    compute_kpis,
    compute_numeric_comparison,
    compute_tenure_band_attrition,
    compute_top_attrition_drivers,
)
from src.cleaning.cleaner import (
    STRATEGY_LABELS,
    apply_cleaning_plan,
    format_cleaning_report_markdown,
    preview_normalization_mappings,
    propose_cleaning_actions,
)
from src.ingestion.loader import DatasetLoadError, load_dataset_from_path, load_uploaded_file
from src.ingestion.profiler import profile_dataframe
from src.ml.predictor import train_attrition_models
from src.rag.policy_rag import index_policy_documents, query_policy_index
from src.schemas import CleaningAction, FilterSpec, PolicyIndexStatus

app = FastAPI(title=CONFIG.app_title, version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:3001",
        "http://127.0.0.1:3001",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    """Return structured JSON on unexpected errors so CORS headers stay intact."""
    return JSONResponse(status_code=500, content={"detail": f"Internal server error: {exc}"})


class _SimpleUploadAdapter:
    """Adapter converting FastAPI UploadFile bytes into loader-compatible object."""

    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


class TargetUpdateRequest(BaseModel):
    target_col: str


class CleaningApplyRequest(BaseModel):
    actions: list[CleaningAction]


class AgentAskRequest(BaseModel):
    question: str
    filter_spec: FilterSpec = Field(default_factory=FilterSpec)
    use_multi_agent: bool = False
    thread_id: str | None = None


class PolicyQueryRequest(BaseModel):
    query: str
    top_k: int = 3


def _masked_preview(df: pd.DataFrame, identifier_cols: list[str], limit: int = 10) -> list[dict[str, Any]]:
    preview = df.head(limit).copy()
    for id_col in identifier_cols:
        if id_col in preview.columns:
            preview[id_col] = "[MASKED]"
    # Convert NaN/NaT to None for valid JSON serialization
    return json.loads(preview.to_json(orient="records"))


def _dataset_payload() -> dict[str, Any]:
    working_df, active_profile, is_cleaned = STORE.get_working()
    return {
        "metadata": STORE.dataset_meta.model_dump() if STORE.dataset_meta else None,
        "raw_profile": STORE.raw_profile.model_dump() if STORE.raw_profile else None,
        "active_profile": active_profile.model_dump(),
        "is_cleaned": is_cleaned,
        "target_col": STORE.target_col,
        "columns": list(working_df.columns),
        "masked_preview": _masked_preview(working_df, active_profile.identifier_cols),
    }


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    return {
        "status": "ok",
        "app_title": CONFIG.app_title,
        "has_groq_key": CONFIG.has_groq_key,
        "groq_model": CONFIG.groq_model,
        "dataset_loaded": STORE.raw_df is not None,
    }


@app.get("/api/datasets/current")
def get_current_dataset() -> dict[str, Any]:
    try:
        return _dataset_payload()
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/datasets/upload")
async def upload_dataset(file: UploadFile = File(...)) -> dict[str, Any]:
    content = await file.read()
    adapter = _SimpleUploadAdapter(file.filename or "uploaded.csv", content)
    try:
        df, meta = load_uploaded_file(adapter, save_dir=RAW_UPLOAD_DIR)
    except DatasetLoadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    STORE.load_raw(df, meta)
    return _dataset_payload()


@app.post("/api/datasets/reload-sample")
def reload_sample_dataset() -> dict[str, Any]:
    if not RAW_DATASET_PATH.is_file():
        raise HTTPException(status_code=404, detail=f"Bundled dataset missing at {RAW_DATASET_PATH}")
    df, meta = load_dataset_from_path(RAW_DATASET_PATH, is_sample_dataset=True)
    STORE.load_raw(df, meta)
    return _dataset_payload()


@app.post("/api/datasets/target")
def set_target_column(req: TargetUpdateRequest) -> dict[str, Any]:
    if STORE.raw_df is None or req.target_col not in STORE.raw_df.columns:
        raise HTTPException(status_code=400, detail=f"Invalid target column '{req.target_col}'.")
    STORE.target_col = req.target_col
    STORE.raw_profile = profile_dataframe(STORE.raw_df, target_col=req.target_col)
    STORE.proposed_actions = propose_cleaning_actions(STORE.raw_df, STORE.raw_profile)
    if STORE.cleaned_df is not None and req.target_col in STORE.cleaned_df.columns:
        STORE.cleaned_profile = profile_dataframe(STORE.cleaned_df, target_col=req.target_col)
    return _dataset_payload()


@app.get("/api/cleaning/plan")
def get_cleaning_plan() -> dict[str, Any]:
    if STORE.raw_df is None or STORE.raw_profile is None:
        raise HTTPException(status_code=404, detail="No dataset loaded.")
    return {
        "proposed_actions": [a.model_dump() for a in STORE.proposed_actions],
        "strategy_labels": STRATEGY_LABELS,
        "normalization_preview": preview_normalization_mappings(STORE.raw_df),
        "cleaning_report": STORE.cleaning_report.model_dump() if STORE.cleaning_report else None,
        "is_cleaned": STORE.cleaned_df is not None,
    }


@app.post("/api/cleaning/apply")
def apply_cleaning(req: CleaningApplyRequest) -> dict[str, Any]:
    if STORE.raw_df is None:
        raise HTTPException(status_code=404, detail="No raw dataset loaded.")

    cleaned_df, report = apply_cleaning_plan(
        STORE.raw_df,
        req.actions,
        target_col=STORE.target_col,
        save_dir=PROCESSED_DIR,
        source_filename=STORE.dataset_meta.filename if STORE.dataset_meta else "hr_attrition",
    )
    cleaned_profile = profile_dataframe(cleaned_df, target_col=STORE.target_col)
    STORE.proposed_actions = req.actions
    STORE.cleaned_df = cleaned_df
    STORE.cleaned_profile = cleaned_profile
    STORE.cleaning_report = report
    STORE.ml_report = None
    STORE.last_agent_result = None

    return {
        "cleaning_report": report.model_dump(),
        "cleaned_profile": cleaned_profile.model_dump(),
        "is_cleaned": True,
    }


@app.post("/api/cleaning/revert")
def revert_cleaning() -> dict[str, Any]:
    STORE.cleaned_df = None
    STORE.cleaned_profile = None
    STORE.cleaning_report = None
    STORE.ml_report = None
    STORE.last_agent_result = None
    return {"is_cleaned": False, "dataset": _dataset_payload()}


@app.post("/api/analytics/dashboard")
def get_analytics_dashboard(spec: FilterSpec) -> dict[str, Any]:
    try:
        full_df, active_profile, is_cleaned = STORE.get_working()
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    target_col = STORE.target_col
    identifier_cols = active_profile.identifier_cols
    discovered = discover_filter_columns(full_df, target_col=target_col, identifier_cols=identifier_cols)
    num_ranges_base = get_baseline_numeric_ranges(full_df, discovered["numeric"])

    filter_options = {
        "categorical": {
            col: sorted(full_df[col].dropna().astype(str).unique().tolist())
            for col in discovered["categorical"]
        },
        "numeric": {
            col: {
                "min": num_ranges_base[col][0],
                "max": num_ranges_base[col][1],
                "is_int": bool(pd.api.types.is_integer_dtype(full_df[col])),
            }
            for col in discovered["numeric"]
            if col in num_ranges_base
        },
    }

    filtered_df = apply_filters(full_df, spec)
    kpis = compute_kpis(filtered_df, target_col=target_col, baseline_df=full_df)
    active_filters = summarize_active_filters(full_df, spec)

    breakdowns: dict[str, list[dict[str, Any]]] = {}
    for col in discovered["categorical"]:
        gdf = compute_group_attrition(filtered_df, col, target_col=target_col)
        breakdowns[col] = json.loads(gdf.to_json(orient="records"))

    if "Age" in filtered_df.columns:
        age_df = compute_age_band_attrition(filtered_df, target_col=target_col)
        breakdowns["AgeGroup"] = json.loads(age_df.to_json(orient="records"))
    if "YearsAtCompany" in filtered_df.columns:
        ten_df = compute_tenure_band_attrition(filtered_df, target_col=target_col)
        breakdowns["TenureBand"] = json.loads(ten_df.to_json(orient="records"))

    numeric_comparisons: dict[str, list[dict[str, Any]]] = {}
    for num_col in discovered["numeric"][:6]:
        comp_df = compute_numeric_comparison(filtered_df, num_col, target_col=target_col)
        numeric_comparisons[num_col] = json.loads(comp_df.to_json(orient="records"))

    bundle = build_evidence_bundle(
        filtered_df,
        full_df,
        spec,
        target_col=target_col,
        identifier_cols=identifier_cols,
    )

    top_drivers = compute_top_attrition_drivers(
        filtered_df,
        target_col=target_col,
        categorical_cols=discovered["categorical"],
        numeric_cols=discovered["numeric"],
    )

    return {
        "is_cleaned": is_cleaned,
        "target_col": target_col,
        "active_filters": active_filters,
        "filter_options": filter_options,
        "kpis": kpis.model_dump(),
        "breakdowns": breakdowns,
        "numeric_comparisons": numeric_comparisons,
        "top_drivers": top_drivers,
        "evidence_bundle": bundle.model_dump(),
    }


@app.post("/api/agent/ask")
def ask_agent(req: AgentAskRequest) -> dict[str, Any]:
    try:
        full_df, active_profile, _ = STORE.get_working()
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    thread_id = req.thread_id or STORE.active_thread_id
    filtered_df = apply_filters(full_df, req.filter_spec)
    result = run_attrition_agent(
        req.question,
        filtered_df=filtered_df,
        full_df=full_df,
        filter_spec=req.filter_spec,
        target_col=STORE.target_col,
        identifier_cols=active_profile.identifier_cols,
        use_multi_agent=req.use_multi_agent,
        ml_report=STORE.ml_report,
        policy_index=STORE.policy_index,
        thread_id=thread_id,
    )
    if not result.insight.is_conversational:
        STORE.last_agent_result = result
    payload = result.model_dump()
    payload["messages"] = get_thread_messages(thread_id)
    return payload


@app.get("/api/agent/history")
def get_agent_history(thread_id: str | None = None) -> dict[str, Any]:
    tid = thread_id or STORE.active_thread_id
    return {"thread_id": tid, "messages": get_thread_messages(tid)}


@app.post("/api/agent/reset")
def reset_agent_history() -> dict[str, Any]:
    new_tid = STORE.rotate_thread()
    return {"thread_id": new_tid, "messages": []}


@app.post("/api/ml/train")
def train_ml() -> dict[str, Any]:
    try:
        full_df, active_profile, _ = STORE.get_working()
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    try:
        report = train_attrition_models(
            full_df,
            target_col=STORE.target_col,
            identifier_cols=active_profile.identifier_cols,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    STORE.ml_report = report
    return report.model_dump()


@app.get("/api/ml/status")
def ml_status() -> dict[str, Any]:
    return {"ml_report": STORE.ml_report.model_dump() if STORE.ml_report else None}


@app.post("/api/rag/upload")
async def upload_policy_docs(files: list[UploadFile] = File(...)) -> dict[str, Any]:
    payloads: list[tuple[str, bytes]] = []
    for f in files:
        content = await f.read()
        payloads.append((f.filename or "policy.txt", content))
    try:
        STORE.policy_index = index_policy_documents(payloads, existing_index=STORE.policy_index)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    status = STORE.policy_index.status() if STORE.policy_index else PolicyIndexStatus()
    return status.model_dump()


@app.post("/api/rag/query")
def query_policy(req: PolicyQueryRequest) -> dict[str, Any]:
    chunks = query_policy_index(STORE.policy_index, req.query, top_k=req.top_k)
    return {"chunks": [c.model_dump() for c in chunks]}


@app.get("/api/rag/status")
def rag_status() -> dict[str, Any]:
    status = STORE.policy_index.status() if STORE.policy_index else PolicyIndexStatus()
    return status.model_dump()


@app.post("/api/rag/clear")
def rag_clear() -> dict[str, Any]:
    STORE.policy_index = None
    return PolicyIndexStatus().model_dump()


@app.get("/api/reports/cleaned-csv")
def download_cleaned_csv() -> Response:
    if STORE.cleaned_df is None:
        raise HTTPException(status_code=400, detail="Apply cleaning first before downloading cleaned CSV.")
    csv_bytes = STORE.cleaned_df.to_csv(index=False).encode("utf-8")
    return Response(
        content=csv_bytes,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=hr_attrition_cleaned.csv"},
    )


@app.get("/api/reports/quality-json")
def download_quality_json() -> Response:
    if STORE.cleaning_report is not None:
        payload = STORE.cleaning_report.model_dump_json(indent=2)
        fname = "cleaning_report.json"
    elif STORE.raw_profile is not None:
        payload = STORE.raw_profile.model_dump_json(indent=2)
        fname = "dataset_inspection_profile.json"
    else:
        raise HTTPException(status_code=404, detail="No dataset profile available.")
    return Response(
        content=payload.encode("utf-8"),
        media_type="application/json",
        headers={"Content-Disposition": f"attachment; filename={fname}"},
    )


@app.get("/api/reports/cleaning-md")
def download_cleaning_md() -> Response:
    if STORE.cleaning_report is None:
        raise HTTPException(status_code=400, detail="Apply cleaning first to export cleaning report.")
    md = format_cleaning_report_markdown(STORE.cleaning_report)
    return Response(
        content=md.encode("utf-8"),
        media_type="text/markdown",
        headers={"Content-Disposition": "attachment; filename=cleaning_report.md"},
    )


@app.post("/api/reports/summary-md")
def download_summary_md(spec: FilterSpec) -> Response:
    try:
        full_df, _, _ = STORE.get_working()
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    filtered_df = apply_filters(full_df, spec)
    kpis = compute_kpis(filtered_df, target_col=STORE.target_col, baseline_df=full_df)
    summary_md = (
        "# HR Attrition Analytical Summary\n\n"
        f"- **Active Filters:** {summarize_active_filters(full_df, spec)}\n"
        f"- **Total Employees:** {kpis.total_employees}\n"
        f"- **Employees Who Left:** {kpis.employees_left}\n"
        f"- **Employees Remaining:** {kpis.employees_remaining}\n"
        f"- **Attrition Rate:** {kpis.attrition_rate_pct:.2f}% (Baseline: {kpis.baseline_attrition_rate_pct:.2f}%)\n\n"
    )
    if "Department" in filtered_df.columns:
        dept_df = compute_group_attrition(filtered_df, "Department", target_col=STORE.target_col)
        summary_md += "## Department Breakdown\n\n" + dept_df.to_csv(index=False)
    return Response(
        content=summary_md.encode("utf-8"),
        media_type="text/markdown",
        headers={"Content-Disposition": "attachment; filename=hr_attrition_summary.md"},
    )


@app.post("/api/reports/insight-md")
def download_insight_md(spec: FilterSpec) -> Response:
    try:
        full_df, active_profile, _ = STORE.get_working()
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    filtered_df = apply_filters(full_df, spec)
    expected_filters = summarize_active_filters(full_df, spec)
    if (
        STORE.last_agent_result is not None
        and STORE.last_agent_result.evidence_bundle is not None
        and STORE.last_agent_result.evidence_bundle.active_filters == expected_filters
        and STORE.last_agent_result.evidence_bundle.filtered_rows == len(filtered_df)
    ):
        md = STORE.last_agent_result.formatted_response
    else:
        bundle = build_evidence_bundle(
            filtered_df,
            full_df,
            spec,
            target_col=STORE.target_col,
            identifier_cols=active_profile.identifier_cols,
        )
        det = build_deterministic_insight(bundle, "Summarize current scope and flag assumptions.")
        md = format_insight_markdown(det, bundle)
    return Response(
        content=md.encode("utf-8"),
        media_type="text/markdown",
        headers={"Content-Disposition": "attachment; filename=hr_insight_and_assumptions_report.md"},
    )
