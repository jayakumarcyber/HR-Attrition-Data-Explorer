# HR Attrition Data Explorer — Complete Ground-Level Implementation Plan (Next.js + FastAPI + P0/P1/P2)

> **Core Architectural Principle:** **Python calculates. FastAPI serves. LangGraph coordinates. Groq explains. Guardrails verify. Next.js visualizes.**

---

## 1. Project Overview & Problem Statement

- **Project Name:** HR Attrition Data Explorer
- **Problem Statement:** Explore employee turnover data with interactive filters and an AI agent that summarizes key patterns while flagging unverified assumptions.
- **Target Users:** HR Business Partners, People Analytics Teams, Department Managers, and Data Governance Reviewers.
- **Core Problems Solved:**
  1. Eliminates slow manual Excel slicing across departments, job roles, overtime, salary, satisfaction, and tenure.
  2. Prevents observational percentages from being misread as causal proof.
  3. Protects employee privacy (`EmployeeID` exclusion, `k`-anonymity subgroup suppression `n < 10`, low-sample warnings `n < 30`).
  4. Bridges descriptive analytics (**P0/P1**) with holdout-evaluated predictive modeling and HR policy PDF citations (**P2**) under strict epistemic separation.

---

## 2. How the Project Works (End-to-End Working Flow)

1. **Startup & Auto-Load:** FastAPI initializes `WorkspaceState` (`api/store.py`) with `data/raw/hr_attrition_raw.csv` (`1,200` rows × `30` columns) and profiles it automatically. Next.js (`http://localhost:3000`) fetches health, dataset profile, cleaning plan, and initial dashboard metrics.
2. **Dataset Upload (`UploadTab` -> `POST /api/datasets/upload` -> `loader.py`):** User uploads `.csv`, `.xlsx`, or `.xls`. Backend validates extension, non-empty content, and size (`<= 25 MB`), saves a read-only copy under `data/raw/uploads/`, masks `EmployeeID`, and returns metadata + 10-row preview.
3. **Automatic Inspection & Cleaning (`CleaningTab` -> `POST /api/cleaning/apply` -> `profiler.py` & `cleaner.py`):**
   - Profiler reports missingness (`22` cells across `DistanceFromHome`, `EnvironmentSatisfaction`, `MonthlyIncome`), duplicates (`0`), target split (`230 Yes / 970 No`), and anomalies (`111` rows `TotalWorkingYears > Age - 14`).
   - User **Approves, Edits Strategy (`median`, `mean`, `mode`, `drop`), or Skips** each action. Missing target labels cannot be auto-imputed.
   - Backend applies approved actions on a deep copy, saves canonical + timestamped CSV/JSON/MD outputs in `data/processed/`, and keeps raw files untouched.
4. **Interactive Filtering & Dashboard (`FilterSidebar` + `OverviewTab` + `AnalyticsTab` -> `POST /api/analytics/dashboard`):**
   - Selecting categorical chips or numeric min/max bounds sends `FilterSpec` to FastAPI.
   - `filters.py` + `metrics.py` recalculate KPIs, baseline deltas, `AgeGroup`/`TenureBand`, `MonthlyIncome`/`DistanceFromHome` quartiles, and Recharts visualizations (`n < 30` flagged in amber; `n = 0` shows safe empty state).
5. **Conditional & Multi-Agent LangGraph AI (`AssistantTab` -> `POST /api/agent/ask` -> `src/agent/graph.py`):**
   - **Node 1 (`query_analyzer`):** Screens for PII lookups (`EMP0001`, `"list employees"`) or prompt injection (`"ignore previous instructions"`) and classifies intent.
   - **Node 2 (`data_analysis`):** Computes deterministic `EvidenceBundle` (`EV-01..EV-NN`), stripping `EmployeeID` and suppressing subgroups `< 10`.
   - **Conditional Router (`route_after_analysis`):** Skips external LLM completely if `privacy_blocked` or `filtered_rows == 0`.
   - **Node 3 (`insight_generator`):** Sends *only* aggregated `EvidenceBundle` JSON to Groq (`openai/gpt-oss-120b` with fallback model caching) or switches automatically to deterministic offline synthesis. In Multi-Agent mode, also attaches P2 `ML Risk Agent` and `Policy RAG Agent` outputs.
   - **Node 4 (`verification_guardrails`):** Verifies numeric claims (`±0.25` tolerance), strips invalid `EV-XX` citations, and relocates causal claims (`causes`, `proves`, `drives`) into `UNVERIFIED ASSUMPTIONS`.
   - **Node 5 (`final_response`):** Outputs separated sections (`OBSERVED PATTERNS`, `EVIDENCE`, `MODEL PREDICTIONS (P2)`, `HR POLICY REFERENCES (P2 RAG)`, `UNVERIFIED ASSUMPTIONS`, `LIMITATIONS`, `RECOMMENDATION`).
6. **P2 ML & HR Policy RAG (`PredictivePolicyTab` -> `/api/ml/train` & `/api/rag/*`):**
   - Trains **Logistic Regression** and **Random Forest** (`80/20` stratified holdout, `EmployeeID` excluded) returning ROC-AUC, F1, Precision, Recall, feature drivers, and aggregate segment risk.
   - Indexes uploaded HR policy `.pdf`/`.md`/`.txt` files using `pypdf` + TF-IDF cosine retrieval with exact filename and page citations.
7. **Reports & Exports (`ReportsTab` -> `/api/reports/*`):** Exports Cleaned CSV, Quality JSON, Cleaning Audit MD, Filtered Analytical Summary MD, and AI Insight & Assumptions MD.

---

## 3. Complete Feature Matrix (P0 + P1 + P2)

| Tier | Feature | Purpose | User Input / Trigger | System Output | UI Location |
|---|---|---|---|---|---|
| **P0** | **CSV / Excel Upload & Sample Reload** | Ingest HR datasets safely without overwriting raw files | `.csv`, `.xlsx`, `.xls` file or Reload button | Validated metadata + masked 10-row preview + raw backup in `data/raw/uploads/` | `Dataset Upload` |
| **P0** | **Automatic Data Inspection** | Audit schema, nulls, duplicates, target split, PII & anomalies | Auto-runs on load or target change | 4 summary metrics, anomaly alerts, 30-column role/issue table | `Inspection & Cleaning` |
| **P0** | **Approval-Gated Cleaning** | Clean missing/duplicate/format issues safely | Checkboxes + Apply / Revert buttons | Separate cleaned CSV + JSON/MD report; raw data unchanged; target non-imputation guard | `Inspection & Cleaning` |
| **P0** | **Executive KPI Strip & Core Charts** | Monitor filtered turnover health vs. baseline | Sidebar filter changes | 4 KPIs (`1,200 / 230 / 970 / 19.17%` + pp delta), Dept bar, Donut, OverTime bar, Income table | `Overview Dashboard` |
| **P0** | **Interactive Sidebar Filters** | Slice workforce dynamically across dimensions | Categorical chip toggles & numeric min/max inputs | Filtered KPIs/charts, active filter count badge, Reset button, `n < 30` & `n = 0` guards | Left Sidebar |
| **P0** | **Evidence-Grounded AI Assistant** | Answer natural-language HR questions safely | 6 preset chips or custom question | 5-section structured insight + `EV-XX` Evidence table + offline fallback | `AI Insight Assistant` |
| **P0** | **Safety & Epistemic Guardrails** | Stop hallucinations, causal leaps, and PII leaks | Every AI request | Numeric check, causal claim relocation, PII/injection block, `n < 10` suppression | `src/guardrails/validator.py` |
| **P0** | **Export & Report Center** | Download audit and stakeholder briefs | Export button clicks | Cleaned CSV, Quality JSON, Summary MD, Insight & Assumptions MD | `Evidence & Reports` |
| **P1** | **Editable Cleaning Strategies** | Let analysts pick imputation/drop behavior | Per-action strategy dropdown (`median`, `mean`, `mode`, `drop`) | Customized cleaning execution & audit log | `Inspection & Cleaning` |
| **P1** | **Category Synonym Mapping** | Normalize variants (`R&D`, `HR`, whitespace/case) | Automatic detection + approval | Original-to-normalized preview & recorded mapping list | `Inspection & Cleaning` |
| **P1** | **Dynamic Custom-CSV Evidence** | Support arbitrary uploaded HR CSV column names | Any valid tabular HR file | Auto-discovered categorical/numeric metrics in `EvidenceBundle` | `src/analytics/evidence.py` |
| **P1** | **5-Tab Deep-Dive Analytics** | Inspect org, demographics, pay/distance, satisfaction, tenure | Tab & dimension switchers | Recharts bar charts + quartile tables (`MonthlyIncome`, `DistanceFromHome`, `TotalWorkingYears`) | `Attrition Analytics` |
| **P1** | **LangGraph Execution Trace & Audit** | Inspect step-by-step agent routing & guardrails | "Show LangGraph Trace" toggle | JSON trace of executed nodes (`Query Analyzer` -> `Data Analysis` -> router -> `Final Response`) | `AI Insight Assistant` |
| **P2** | **Predictive ML Baselines** | Benchmark Logistic Regression & Random Forest risk | "Train & Evaluate Models" click | Holdout ROC-AUC, F1, Precision, Recall, feature drivers, segment risk (`MODEL PREDICTION` tagged) | `ML & Policy RAG (P2)` |
| **P2** | **HR Policy Document RAG** | Ground policy questions in official HR docs | Upload `.pdf`/`.md`/`.txt` + search query | Page-cited policy excerpts (`POL-XXX`, filename, page number, relevance score) | `ML & Policy RAG (P2)` |
| **P2** | **Multi-Agent LangGraph Supervisor** | Combine data evidence + ML predictions + policy citations | Multi-Agent toggle in Assistant | Coordinated `ML Risk Agent` + `Policy RAG Agent` + `Data Analysis` output under strict separation | `AI Insight Assistant` |

---

## 4. Tools, Tech Stack & Internal Agent Tools Inventory

### A. Verified Tech Stack & Packages

| Layer | Tool / Package | Verified Version | Role in Project |
|---|---|---|---|
| **Frontend Framework** | Next.js + React + TypeScript | `Next.js 16.5.1`, `React 19.3.1` | 7-view SPA (`frontend/app/page.tsx`) |
| **Styling & Icons** | Tailwind CSS + Lucide React | `Tailwind 4.3.3`, `lucide-react ^1.91.0` | Responsive SaaS layout, epistemic badges, icons |
| **Charts** | Recharts | `recharts ^3.11.3` | Bar, Donut, and horizontal feature-driver charts |
| **Backend API** | FastAPI + Uvicorn + `python-multipart` | `FastAPI 0.141.1`, `Uvicorn 0.52.4` | REST endpoints, CORS, multipart uploads, blob exports |
| **Data Processing** | Python + Pandas + NumPy + OpenPyXL | `Python 3.12.10`, `Pandas 3.0.5`, `NumPy 2.5.1`, `OpenPyXL 3.1.5` | CSV/XLSX parsing, cleaning, filtering, aggregations |
| **Validation** | Pydantic v2 | `Pydantic 2.13.4` | Strict schemas (`src/schemas.py`) |
| **Agent & LLM** | LangGraph + Groq Python SDK | `LangGraph 1.2.9`, `Groq 0.37.1` | Conditional/multi-agent state graph + `openai/gpt-oss-120b` JSON calls |
| **P2 ML & PDF RAG** | Scikit-learn + `pypdf` | `scikit-learn 1.9.0`, `pypdf 6.14.2` | `LogisticRegression`, `RandomForestClassifier`, `TfidfVectorizer`, PDF text extraction |
| **Testing & QA** | Pytest + FastAPI `TestClient` + `next build` | `Pytest 9.1.1` | Unit, guardrail, agent, API, and TypeScript/production build checks |

### B. Internal Python / Agent Analytical Tools (`src/`)

| Tool Function | Module | Responsibility |
|---|---|---|
| `load_uploaded_file` / `load_dataset_from_path` | `src/ingestion/loader.py` | Validate `.csv`/`.xlsx`/`.xls` uploads and preserve raw files read-only |
| `profile_dataframe` | `src/ingestion/profiler.py` | Inspect schema, missingness, duplicates, target variable, PII, and anomalies |
| `propose_cleaning_actions` / `apply_cleaning_plan` | `src/cleaning/cleaner.py` | Generate editable cleaning plan, apply approved actions, save CSV/JSON/MD reports |
| `discover_filter_columns` / `apply_filters` | `src/analytics/filters.py` | Discover filterable dimensions and apply `NaN`-safe Pandas boolean masks |
| `compute_kpis` / `compute_group_attrition` / `compute_numeric_comparison` | `src/analytics/metrics.py` | Calculate exact attrition rates, `AgeGroup`/`TenureBand` splits, and quartile stats |
| `build_evidence_bundle` / `build_deterministic_insight` | `src/analytics/evidence.py` | Produce privacy-safe `EV-01..EV-NN` bundles (`n < 10` suppressed) and offline fallback |
| `detect_privacy_or_injection_attempt` / `verify_numeric_claims` / `detect_causal_statements` | `src/guardrails/validator.py` | Enforce privacy gate, numeric fidelity, citation validity, and causal-claim relocation |
| `train_attrition_models` | `src/ml/predictor.py` | Train & evaluate Logistic Regression + Random Forest excluding PII |
| `index_policy_documents` / `query_policy_index` | `src/rag/policy_rag.py` | Index HR policy PDFs/Markdown/Text and retrieve page-cited excerpts |
| `run_attrition_agent` | `src/agent/graph.py` | Orchestrate conditional single/multi-agent LangGraph execution |

---

## 5. Verified Dataset Profile (`data/raw/hr_attrition_raw.csv`)

- **Rows × Columns:** `1,200` × `30` (`0` exact duplicate rows; `0` duplicate `EmployeeID` values)
- **Target Variable (`Attrition`):** `No` = `970` (`80.83%`), `Yes` = `230` (`19.17%`), `0` missing
- **Missing Values (`22` cells across `21` rows):** `DistanceFromHome` (`9`), `EnvironmentSatisfaction` (`7`), `MonthlyIncome` (`6`)
- **Excluded Identifier / PII Column:** `EmployeeID` (`1,200` unique IDs `EMP0001`–`EMP1200`)
- **Verified Segment Rates:**
  - `Department`: `Sales` `21.93%` (`159/725`), `Research & Development` `15.63%` (`63/403`), `Human Resources` `11.11%` (`8/72`)
  - `OverTime`: `Yes` `27.49%` (`94/342`), `No` `15.85%` (`136/858`)
- **Observed Anomaly & Limitations:** `111` rows have `TotalWorkingYears > (Age - 14)` (flagged in quality reports without silent modification); `MonthlyIncome` and `MonthlyRate` use synthetic units; no hire or termination dates exist for time-series attrition trends.

---

## 6. Ground-Level Build Phases & Verification Status

| Phase | Scope | Key Modules | Verification Criteria | Status |
|---|---|---|---|---|
| **Phase 0** | **Foundation & Config** | `config.py`, `requirements.txt`, `.env.example`, `.gitignore`, `src/schemas.py` | Centralized thresholds (`k=10`, `low_n=30`, `tol=0.25`, `max_mb=25`) and acyclic Pydantic schemas | **Done** |
| **Phase 1** | **P0 Ingestion & Profiler** | `src/ingestion/loader.py`, `profiler.py` | `tests/test_ingestion.py` (`3 passed`) | **Done** |
| **Phase 2** | **P0+P1 Approval Cleaning** | `src/cleaning/cleaner.py` | `tests/test_cleaning.py` (`2 passed`) | **Done** |
| **Phase 3** | **P0+P1 Analytics & Dynamic Evidence** | `src/analytics/filters.py`, `metrics.py`, `evidence.py` | `tests/test_analytics.py` (`3 passed`) | **Done** |
| **Phase 4** | **P0 Guardrails** | `src/guardrails/validator.py` | `tests/test_guardrails.py` (`3 passed`) | **Done** |
| **Phase 5** | **P0+P2 Conditional Multi-Agent LangGraph** | `src/agent/state.py`, `prompts.py`, `nodes.py`, `graph.py` | `tests/test_agent.py` (`3 passed`) + live Groq check | **Done** |
| **Phase 6** | **P2 ML & Policy RAG** | `src/ml/predictor.py`, `src/rag/policy_rag.py` | `tests/test_p2.py` (`2 passed`) | **Done** |
| **Phase 7** | **FastAPI Backend** | `api/store.py`, `api/main.py` | `tests/test_api.py` (`4 passed`) | **Done** |
| **Phase 8** | **Next.js + React Frontend** | `frontend/app/*`, `frontend/components/*`, `frontend/lib/*` | `npm run build` (`0` errors) + live HTTP `200 OK` | **Done** |

---

## 7. Startup & QA Commands

- **Backend Tests:** `pytest -v` (`20 passed in 10.29s`)
- **Frontend Production Check:** `cd frontend` -> `npm run build` (`0` TypeScript/build errors)
- **Start FastAPI (`http://localhost:8000`):** `uvicorn api.main:app --reload --port 8000`
- **Start Next.js (`http://localhost:3000`):** `cd frontend` -> `npm run dev`
