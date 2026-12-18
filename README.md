# HR Attrition Data Explorer

**Explore employee turnover data with interactive filters, approval-gated data cleaning, and a guarded LangGraph AI agent that summarizes evidence-backed patterns while flagging unverified assumptions.**

**Project Category:** AI-Powered HR Analytics & Decision Support Application

> **Core Engineering Principle:** **Python calculates. FastAPI serves. LangGraph coordinates. Groq explains. Guardrails verify. Next.js visualizes.**

---

## Table of Contents

- [Overview](#overview)
- [Problem Statement](#problem-statement)
- [Proposed Solution](#proposed-solution)
- [Key Features & Implementation Status](#key-features--implementation-status)
- [Application Views (Next.js UI)](#application-views-nextjs-ui)
- [End-to-End System Workflow](#end-to-end-system-workflow)
- [System & Agent Architecture](#system--agent-architecture)
- [Dataset Overview](#dataset-overview)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Testing & Verification](#testing--verification)
- [Security, Privacy & Guardrails](#security-privacy--guardrails)
- [Limitations & Future Enhancements](#limitations--future-enhancements)

---

## Overview

**HR Attrition Data Explorer** is a full-stack workforce analytics application designed for HR Business Partners, People Analytics teams, department managers, and data governance reviewers.

Instead of letting a generative AI model inspect raw employee spreadsheets or fabricate metrics, the application enforces a strict separation of responsibilities:

1. **Deterministic Computation:** All headcounts, turnover rates, subgroup comparisons, quartile distributions, and ML evaluation metrics are computed locally in Python using Pandas, NumPy, and Scikit-learn.
2. **Evidence-Grounded Explanation:** A LangGraph workflow packages aggregated, privacy-safe statistics into an `EvidenceBundle` (`EV-01`..`EV-NN`) and asks a Groq-hosted LLM (`openai/gpt-oss-120b`, with automatic fallback models and an offline deterministic synthesizer) to explain the findings in plain language.
3. **Epistemic Transparency:** Every AI output separates **Observed Patterns** (traceable to computed evidence) from **Model Predictions** (optional Scikit-learn baselines), **HR Policy References** (optional document RAG), **Unverified Assumptions** (causal leaps or unmeasured external factors), and **Limitations**.

---

## Problem Statement

Traditional spreadsheet-based HR turnover analysis suffers from several practical and analytical pitfalls:

- **Manual Friction:** Filtering static Excel files across departments, job roles, overtime, tenure bands, and satisfaction scores is slow during live reviews.
- **Hidden Pattern Blindness:** Raw employee tables do not immediately surface subgroup disparities or distribution differences between departed and retained staff.
- **Causation Fallacy:** Observational rate differences (e.g., higher attrition among overtime workers) are easily misinterpreted as proof of root cause rather than correlation.
- **Small-Sample Distortion:** Percentage spikes in tiny subgroups (`n < 30` or `n < 10`) can mislead decisions when denominators are omitted.
- **LLM Privacy & Hallucination Risks:** Pasting raw HR records into general-purpose chatbots risks exposing employee identifiers/PII and receiving plausible-sounding but fabricated numbers.

---

## Proposed Solution

The application solves these issues through an end-to-end controlled workflow:

1. **Dataset Upload:** Ingest `.csv`, `.xlsx`, or `.xls` HR files with strict validation while preserving read-only raw copies under `data/raw/uploads/`.
2. **Automatic Data Inspection:** Profile schema, data types, missing values, duplicates, target class balance, identifiers, and domain anomalies automatically.
3. **Approval-Gated Data Cleaning:** Present proposed cleaning actions with affected row counts, allowing users to **approve, edit strategies (`median`, `mean`, `mode`, `drop`), or skip** each step—while blocking automatic imputation of missing `Attrition` target labels.
4. **Interactive HR Dashboard:** Render dynamic KPIs and Recharts visualizations backed by live FastAPI + Pandas filter calculations.
5. **Deep-Dive Attrition Analytics:** Compare attrition across organization, demographics, compensation/distance/overtime, satisfaction, and tenure dimensions.
6. **Guarded AI Insight Assistant:** Coordinate query screening, evidence extraction, Groq explanation, and post-generation verification via LangGraph.
7. **Evidence Verification & Assumption Detection:** Cross-check numeric figures (`±0.25` tolerance), strip invalid citations, block individual employee lookups, and relocate causal assertions into `UNVERIFIED ASSUMPTIONS`.
8. **Predictive ML & HR Policy RAG (P2):** Train holdout-evaluated Logistic Regression & Random Forest baselines and retrieve page-cited excerpts from uploaded HR policy documents.
9. **Report Generation:** Export cleaned CSVs, JSON quality audits, Markdown cleaning logs, analytical summaries, and AI insight reports.

---

## Key Features & Implementation Status

| Feature | Capability Summary | Status | Source Module(s) |
|---|---|---|---|
| **CSV / Excel Upload** | Supports `.csv`, `.xlsx`, `.xls` (`<= 25 MB`), raw backup preservation | Implemented | `src/ingestion/loader.py`, `api/main.py` |
| **Automatic Dataset Profiling** | Profiles rows, cols, dtypes, nulls, duplicates, target balance, anomalies | Implemented | `src/ingestion/profiler.py` |
| **Identifier Masking & Exclusion** | Detects `EmployeeID`/PII, masks previews as `[MASKED]`, strips from AI & ML | Implemented | `src/ingestion/profiler.py`, `api/main.py` |
| **Approve / Edit / Skip Cleaning** | Per-action approval checkboxes + strategy selector (`median`/`mean`/`mode`/`drop`) | Implemented | `src/cleaning/cleaner.py`, `CleaningTab.tsx` |
| **Category Synonym Normalization** | Maps variants (`R&D`, `HR`, casing/whitespace) with mapping preview | Implemented | `src/cleaning/cleaner.py` |
| **Target Non-Imputation Guard** | Blocks auto-imputation of missing `Attrition` labels; saves separate cleaned files | Implemented | `src/cleaning/cleaner.py` |
| **Interactive KPI Strip & Filters** | Total, Left, Remaining, Attrition % + baseline pp delta; `NaN`-safe dynamic filters | Implemented | `src/analytics/filters.py`, `metrics.py` |
| **Attrition Analytics Visualizations** | Dept, JobRole, Donut, AgeGroup, OverTime, MonthlyIncome, DistanceFromHome, Satisfaction, Tenure | Implemented | `OverviewTab.tsx`, `AnalyticsTab.tsx` |
| **Low-Sample & Empty-State Guards** | Amber warning for `n < 30`, AI suppression for `n < 10`, safe `n = 0` handling | Implemented | `src/analytics/metrics.py`, `evidence.py` |
| **Dynamic Custom-CSV Evidence** | Auto-discovers valid categorical & numeric fields on arbitrary HR CSV schemas | Implemented | `src/analytics/evidence.py` |
| **Conditional LangGraph Agent** | 5-node workflow with conditional routing skipping LLM on privacy blocks & `n = 0` | Implemented | `src/agent/graph.py`, `nodes.py` |
| **Groq LLM + Deterministic Fallback** | Uses `openai/gpt-oss-120b` (with fallback model cache) + offline template synthesizer | Implemented | `src/agent/nodes.py`, `evidence.py` |
| **Privacy, Causal & Numeric Guardrails** | Blocks PII/prompt injection, verifies numbers, moves causal claims to assumptions | Implemented | `src/guardrails/validator.py` |
| **P2 Predictive ML Baselines** | Logistic Regression & Random Forest (`80/20` holdout ROC-AUC, F1, drivers, segment risk) | Implemented | `src/ml/predictor.py` |
| **P2 HR Policy Document RAG** | Page-cited TF-IDF retrieval over uploaded `.pdf`, `.md`, `.txt` policy files | Implemented | `src/rag/policy_rag.py` |
| **P2 Multi-Agent Coordination** | Combines Pandas evidence, ML predictions, and Policy citations under strict separation | Implemented | `src/agent/nodes.py`, `AssistantTab.tsx` |
| **Downloadable Reports** | Exports Cleaned CSV, Quality JSON, Cleaning MD, Summary MD, Insight MD | Implemented | `api/main.py`, `ReportsTab.tsx` |
| **Multi-User Database Persistence** | Single in-memory `WorkspaceState` (`api/store.py`) used for MVP; persistent DB storage deferred | Planned (Future) | `api/store.py` |

---

## Application Views (Next.js UI)

The frontend (`frontend/app/page.tsx`) provides a persistent navigation and filter sidebar across **7 views**:

### 1. Overview Dashboard (`frontend/components/OverviewTab.tsx`)
- **Status Banner:** Shows active dataset filename, raw vs. cleaned state, active filter scope, synthetic dataset badge, and Groq/Fallback status.
- **KPI Strip:** Displays **Total Employees**, **Employees Who Left**, **Employees Remaining**, and **Overall Attrition Rate** (with percentage-point delta vs. full-dataset baseline).
- **Core Visuals:** Department-wise attrition bar chart, **Overall Attrition Distribution** donut chart, OverTime comparison chart, and `MonthlyIncome` quartile table.
- **Quick AI Insights:** One-click button generating **Verified Observations** alongside **Unverified Assumptions Flagged** for the active filter slice.

### 2. Dataset Upload (`frontend/components/UploadTab.tsx`)
- **CSV & Excel Upload:** Validates `.csv`, `.xlsx`, and `.xls` files and stores raw copies safely under `data/raw/uploads/`.
- **Bundled Dataset Reload:** One-click reset to `data/raw/hr_attrition_raw.csv`.
- **Metadata Cards:** Displays filename, format, file size (KB), dimensions, detected target, and excluded identifier columns.
- **Privacy-Safe Preview:** Renders the first 10 rows with identifier columns masked as `[MASKED]`.

### 3. Inspection & Cleaning (`frontend/components/CleaningTab.tsx`)
- **Inspection Summary:** Reports total rows, columns, missing cells, duplicate rows, target column selector, domain anomaly warnings, and a 30-column role/null/issue table.
- **Approve / Edit / Skip Workflow:** Displays category normalization mappings (`R&D -> Research & Development`, etc.) and lets users toggle approval or edit cleaning strategies (`median_impute`, `mean_impute`, `mode_impute_int`, `drop_missing_rows`) before saving separate outputs in `data/processed/`.
- **Before-and-After Audit:** Compares raw vs. cleaned row, missing-cell, and duplicate counts.

### 4. Attrition Analytics (`frontend/components/AnalyticsTab.tsx`)
Organizes interactive Recharts visualizations and sample-tagged breakdown tables across 5 sub-tabs:
- **Department & Role:** `Department` and `JobRole` attrition rates with `n < 30` low-sample indicators.
- **Age & Demographics:** Ordered `AgeGroup` bands (`18-25`, `26-35`, `36-45`, `46-55`, `56+`) and `Gender` breakdowns.
- **Salary, Distance & OverTime:** Quartile statistics (`min`, `Q25`, `median`, `mean`, `Q75`, `max`) for `MonthlyIncome` and `DistanceFromHome`, plus `OverTime` comparison.
- **Satisfaction & Balance:** Dimension switcher for `JobSatisfaction`, `EnvironmentSatisfaction`, `WorkLifeBalance`, and `RelationshipSatisfaction`.
- **Experience & Tenure:** `TenureBand` (`0-1 yrs` to `11+ yrs`) attrition chart and `TotalWorkingYears` comparison.

### 5. AI Insight Assistant (`frontend/components/AssistantTab.tsx`)
- **Multi-Turn LangGraph Memory (`MemorySaver`):** Persists conversation history per `thread_id`, resolves follow-up context (`"What about that earlier comparison?"`), and provides a **New Chat** reset control (`GET /api/agent/history`, `POST /api/agent/reset`).
- **Multi-Task Planning & Presets:** Coordinates `data_analytics`, `ml_prediction`, `policy_rag`, `assumption_audit`, `memory_recall`, and `guardrail_verification` tasks based on query intent and the **Multi-Task Mode** toggle.
- **Structured Output:** Separates **OBSERVED PATTERNS**, **EVIDENCE** (`EV-XX` table with `n`), **MODEL PREDICTIONS (P2)**, **HR POLICY REFERENCES (P2 RAG)**, **UNVERIFIED ASSUMPTIONS**, and **LIMITATIONS & RECOMMENDATION**.
- **Transparency:** Displays task pills, guardrail intervention alerts, and an expandable **LangGraph Trace** per turn.

### 6. ML & Policy RAG (P2) (`frontend/components/PredictivePolicyTab.tsx`)
- **Predictive Modeling:** Trains **Logistic Regression** and **Random Forest** (`80/20` stratified holdout) excluding `EmployeeID`, displaying ROC-AUC, F1, Precision, Recall, top associative feature drivers, and aggregate segment risk under explicit `MODEL PREDICTION` caveats.
- **HR Policy Document RAG:** Uploads `.pdf`, `.md`, or `.txt` policy documents, tracks indexed chunk counts, and searches excerpts with exact source filenames, page numbers, and cosine scores.

### 7. Evidence & Reports (`frontend/components/ReportsTab.tsx`)
- **5 Export Downloads:** Cleaned CSV (`hr_attrition_cleaned.csv`), Quality JSON (`cleaning_report.json` / `dataset_inspection_profile.json`), Cleaning Audit Markdown (`cleaning_report.md`), Filtered Analytical Summary Markdown (`hr_attrition_summary.md`), and AI Insight & Assumptions Markdown (`hr_insight_and_assumptions_report.md`).
- **Evidence Inspector:** Displays the complete privacy-safe `EvidenceBundle` table and formatted report preview.

---

## End-to-End System Workflow

The application follows a strict **5-stage evidence-first pipeline** so raw employee data is never modified or exposed to external LLMs, and every insight is verified before display:

![End-to-End System Workflow](docs/diagrams/01_end_to_end_workflow.png)

<details>
<summary>View Mermaid Source — End-to-End System Workflow</summary>

```mermaid
flowchart TD
    subgraph S1["1. Ingestion and Inspection"]
        direction LR
        U["CSV / Excel Upload"] --> V["Validate and Save Raw Copy"]
        V --> P["Auto Profiler and PII Masking"]
    end

    subgraph S2["2. Controlled Cleaning"]
        direction LR
        CP["Propose Cleaning Plan"] --> UA{"Approve / Edit / Skip"}
        UA --> CD["Save Cleaned CSV and Audit Report"]
    end

    subgraph S3["3. Interactive Analytics"]
        direction LR
        FL["Sidebar Filters"] --> PD["Pandas KPIs and Charts"]
        PD --> EB["Build Privacy-Safe EvidenceBundle"]
    end

    subgraph S4["4. Agentic AI and P2 Intelligence"]
        direction LR
        LG["LangGraph Supervisor + MemorySaver"] --> ML["P2 Scikit-learn ML"]
        LG --> RAG["P2 Policy PDF RAG"]
        LG --> LLM["Groq LLM / Offline Fallback"]
        ML --> GD["Guardrails Verifier"]
        RAG --> GD
        LLM --> GD
    end

    subgraph S5["5. Verified Output and Exports"]
        direction LR
        OUT["Observed Patterns, Predictions, Policy and Assumptions"] --> EXP["Download CSV, JSON and MD Reports"]
    end

    S1 --> S2 --> S3 --> S4 --> S5
```

</details>

### Real-Time Interaction Flow (Next.js ↔ FastAPI ↔ LangGraph)

![Real-Time Interaction Flow](docs/diagrams/02_realtime_sequence.png)

<details>
<summary>View Mermaid Source — Real-Time Interaction Flow</summary>

```mermaid
sequenceDiagram
    actor HR as HR User
    participant UI as Next.js UI (frontend/)
    participant API as FastAPI (api/main.py)
    participant LG as LangGraph + MemorySaver
    participant PY as Pandas / ML / RAG Tools
    participant LLM as Groq LLM (or Fallback)
    participant GRD as Guardrails Validator

    HR->>UI: Apply filters & ask question (thread_id)
    UI->>API: POST /api/agent/ask (question, FilterSpec, thread_id)
    API->>LG: Invoke compiled StateGraph with thread_id
    LG->>LG: Load prior turns from MemorySaver & screen PII/injection
    LG->>PY: Run Pandas EvidenceBundle (+ P2 ML / Policy RAG if needed)
    PY-->>LG: Aggregated EvidenceBundle (EmployeeID stripped, n<10 suppressed)
    alt Privacy Blocked or n == 0
        LG-->>API: Short-circuit safe refusal / empty scope (LLM skipped)
    else Valid Filtered Scope
        LG->>LLM: Send EvidenceBundle + recent memory (no raw rows)
        LLM-->>LG: Structured JSON insight
        LG->>GRD: Verify numbers (+-0.25), EV-XX refs & causal claims
        GRD-->>LG: Verified insight (causal claims moved to Assumptions)
    end
    LG->>LG: Persist user + assistant turn in MemorySaver
    LG-->>API: AgentResult + node_trace + messages
    API-->>UI: Render chat bubble, Evidence table, Assumptions & Trace
```

</details>

---

## System & Agent Architecture

### Component Layer Architecture

![Component Layer Architecture](docs/diagrams/03_component_architecture.png)

<details>
<summary>View Mermaid Source — Component Layer Architecture</summary>

```mermaid
flowchart LR
    UI["Next.js + React UI (frontend/)"] -->|"REST JSON & File Uploads"| API["FastAPI Backend (api/main.py)"]
    API --> ING["Ingestion & Profiling (src/ingestion/)"]
    API --> CLN["Approval Cleaning (src/cleaning/)"]
    API --> ANA["Analytics & Evidence (src/analytics/)"]
    API --> ML["P2 Scikit-learn ML (src/ml/)"]
    API --> RAG["P2 Policy PDF RAG (src/rag/)"]
    API --> AGT["LangGraph Agent (src/agent/)"]
    AGT --> MEM["MemorySaver Checkpointer"]
    AGT --> GRD["Guardrails Validator (src/guardrails/)"]
    AGT -->|"Aggregated EvidenceBundle Only"| LLM["Groq LLM (openai/gpt-oss-120b)"]
    AGT -.->|"API Key Missing / Error"| FB["Deterministic Fallback Synthesizer"]
```

</details>

### Conditional & Multi-Task LangGraph Workflow

![Conditional and Multi-Task LangGraph Workflow](docs/diagrams/04_langgraph_workflow.png)

<details>
<summary>View Mermaid Source — Conditional & Multi-Task LangGraph Workflow</summary>

```mermaid
flowchart TD
    S(["Start"]) --> SUP["Node 1: supervisor (MemorySaver, Privacy Gate & Task Planner)"]
    SUP --> DA["Node 2: data_analysis (Pandas EvidenceBundle)"]
    DA --> RT{"route_after_analysis"}
    RT -->|"privacy_blocked == True"| PR["privacy_refusal (LLM Skipped)"]
    RT -->|"filtered_rows == 0"| ES["empty_scope (LLM Skipped)"]
    RT -->|"filtered_rows > 0"| ML["ml_specialist (P2 Scikit-learn)"]
    ML --> RAG["policy_rag (P2 Policy PDFs)"]
    RAG --> IG["Node 3: insight_generator (Groq + Memory / Fallback)"]
    IG --> VG["Node 4: verification_guardrails (Numeric, Citation & Causal Check)"]
    PR --> FR["Node 5: final_response (Persist Turn in MemorySaver)"]
    ES --> FR
    VG --> FR
    FR --> E(["End"])
```

</details>

---

## Dataset Overview

The bundled dataset (`data/raw/hr_attrition_raw.csv`, documented in `data/raw/data_dictionary.csv`) is a **synthetic HR turnover dataset** for demonstration and learning:

- **Rows × Columns:** `1,200` × `30` (`0` exact duplicate rows; `0` duplicate `EmployeeID` values)
- **Target Variable (`Attrition`):** `No` = `970` (`80.83%`), `Yes` = `230` (`19.17%`), `0` missing
- **Missing Values (`22` cells across `21` rows):**
  - `DistanceFromHome`: `9` missing (`float64`)
  - `EnvironmentSatisfaction`: `7` missing (`float64`)
  - `MonthlyIncome`: `6` missing (`float64`)
- **Observed Segment Rates (Raw CSV):**
  - **Department:** `Sales` `21.93%` (`159/725`), `Research & Development` `15.63%` (`63/403`), `Human Resources` `11.11%` (`8/72`)
  - **OverTime:** `Yes` `27.49%` (`94/342`), `No` `15.85%` (`136/858`)
- **Excluded Identifier:** `EmployeeID` (`EMP0001`–`EMP1200`)
- **Data Quality & Scope Limitations:**
  - `111` rows have `TotalWorkingYears > (Age - 14)`; surfaced as an inspection warning without silent alteration.
  - `MonthlyIncome` and `MonthlyRate` use unspecified synthetic currency units.
  - No hire or termination dates are present, so historical time-series attrition trends cannot be computed.

---

## Technology Stack

| Layer | Technologies |
|---|---|
| **Frontend** | Next.js `16.5.1`, React `19.3.1`, TypeScript, Tailwind CSS `4.3.3`, Recharts `^3.11.3`, Lucide React `^1.91.0` |
| **Backend API** | FastAPI `0.141.1`, Uvicorn `0.52.4`, `python-multipart` |
| **Data & Analytics** | Python `3.12.10`, Pandas, NumPy, OpenPyXL, Pydantic |
| **AI & Agent Orchestration** | LangGraph, Groq Python SDK (`openai/gpt-oss-120b` + fallback models), deterministic template fallback |
| **P2 ML & Document RAG** | Scikit-learn (`LogisticRegression`, `RandomForestClassifier`, `TfidfVectorizer`), `pypdf` |
| **Testing** | Pytest, FastAPI `TestClient`, Next.js TypeScript & production build (`next build`) |

---

## Project Structure

```text
hr-attrition/
├── config.py                       # Thresholds, paths, .env settings
├── requirements.txt                # Python dependencies
├── .env.example                    # Safe environment variable template
├── .gitignore
├── api/
│   ├── store.py                    # In-memory WorkspaceState (raw, cleaned, ML, RAG)
│   └── main.py                     # FastAPI REST endpoints & file exports
├── src/
│   ├── schemas.py                  # Shared Pydantic v2 contracts
│   ├── ingestion/
│   │   ├── loader.py               # CSV/XLSX validation & raw upload backup
│   │   └── profiler.py             # Schema, null, duplicate, PII & anomaly profiling
│   ├── cleaning/
│   │   └── cleaner.py              # Approve/Edit/Skip cleaner, synonyms & reports
│   ├── analytics/
│   │   ├── filters.py              # Dynamic filter discovery & NaN-safe filtering
│   │   ├── metrics.py              # KPIs, group rates, Age/Tenure bands, quartiles
│   │   ├── charts.py               # Plotly chart builders (Python utility module)
│   │   └── evidence.py             # Dynamic EvidenceBundle (EV-XX) & offline synthesizer
│   ├── ml/
│   │   └── predictor.py            # P2 Logistic Regression & Random Forest pipelines
│   ├── rag/
│   │   └── policy_rag.py           # P2 page-cited TF-IDF HR Policy RAG
│   ├── guardrails/
│   │   └── validator.py            # Privacy gate, numeric verifier, causal detector
│   └── agent/
│       ├── state.py                # LangGraph AgentState TypedDict
│       ├── prompts.py              # Evidence-grounded JSON system/user prompts
│       ├── nodes.py                # Graph nodes, Groq caller, P2 attachments
│       └── graph.py                # Conditional StateGraph compiler & runner
├── frontend/
│   ├── app/
│   │   ├── layout.tsx              # Root layout & metadata
│   │   ├── globals.css             # Tailwind styling
│   │   └── page.tsx                # 7-view SPA shell & sidebar navigation
│   ├── components/                 # Overview, Upload, Cleaning, Analytics, Assistant, P2, Reports
│   └── lib/                        # TypeScript types & typed FastAPI client
├── data/
│   ├── raw/                        # hr_attrition_raw.csv, data_dictionary.csv, uploads/
│   └── processed/                  # Cleaned CSVs & JSON/MD cleaning audit reports
├── docs/
│   ├── architecture.md
│   ├── dataset_profile.md
│   └── implementation_plan.md
└── tests/
    ├── test_ingestion.py
    ├── test_cleaning.py
    ├── test_analytics.py
    ├── test_guardrails.py
    ├── test_agent.py
    ├── test_p2.py
    └── test_api.py
```

---

## Getting Started

### Prerequisites

- Python `3.12+`
- Node.js `20+` and `npm`

### 1. Backend Setup

```powershell
cd D:\hr-attrition
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` to configure your Groq API key (optional—if omitted or unavailable, the app automatically switches to deterministic evidence synthesis):

```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-120b
```

Start the FastAPI backend (`http://localhost:8000`):

```powershell
uvicorn api.main:app --reload --port 8000
```

### 2. Frontend Setup

In a second terminal, install frontend dependencies and launch Next.js (`http://localhost:3000`):

```powershell
cd D:\hr-attrition\frontend
npm install
npm run dev
```

Open **`http://localhost:3000`** in your browser.

---

## Testing & Verification

Run the automated Python test suite (covers ingestion, cleaning, analytics, guardrails, conditional LangGraph routing, P2 ML/RAG, and FastAPI endpoints):

```powershell
cd D:\hr-attrition
pytest -v
```

Verify the Next.js TypeScript compilation and production build:

```powershell
cd D:\hr-attrition\frontend
npm run build
```

---

## Security, Privacy & Guardrails

- **No Raw Row Exposure to LLM:** `EmployeeID` and detected identifier columns are masked in UI previews (`[MASKED]`), excluded from ML features, and stripped before constructing `EvidenceBundle`.
- **Small-Subgroup Protection:** Subgroups with `n < 10` (`min_subgroup_size_ai`) are suppressed from AI evidence; groups with `n < 30` (`low_sample_warning_threshold`) trigger visual reliability warnings.
- **Prompt-Injection & Lookup Blocking:** Queries attempting to override rules (`"ignore previous instructions"`) or retrieve individual records (`"EMP0001"`, `"list employees"`) are blocked in `query_analyzer` before reaching any LLM.
- **Numeric Fidelity & Causal Separation:** `verify_numeric_claims()` validates cited numbers against `EvidenceBundle` values (`±0.25` tolerance) and triggers deterministic replacement on mismatch; `detect_causal_statements()` relocates causal assertions into `UNVERIFIED ASSUMPTIONS`.
- **Secret Hygiene:** `.env` is excluded via `.gitignore`; `.env.example` contains placeholders only.

---

## Limitations & Future Enhancements

- **Observational & Synthetic Data:** Cross-sectional HR snapshots demonstrate statistical associations, not causal proof of why employees leave.
- **In-Memory Session Store:** `WorkspaceState` (`api/store.py`) is an in-memory single-workspace store suitable for demos and local exploration; multi-user database persistence (e.g., PostgreSQL) is deferred for multi-tenant deployments.
- **Lightweight Policy Retrieval:** P2 HR Policy RAG uses local TF-IDF cosine similarity (`TfidfVectorizer`) rather than a dedicated vector database (`FAISS`/`pgvector`), which keeps dependencies minimal for policy PDFs while leaving semantic dense-embedding upgrades optional.
