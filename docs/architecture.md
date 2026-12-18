# System Architecture — HR Attrition Data Explorer (Next.js + FastAPI)

## Layered Dependency Pyramid

```text
config.py
  └── src/schemas.py          (All Pydantic v2 models; zero src imports)
        ├── src/ingestion/    (loader.py, profiler.py)
        ├── src/cleaning/     (cleaner.py)
        ├── src/analytics/    (filters.py, metrics.py, evidence.py)
        ├── src/ml/           (predictor.py — P2 LogReg & Random Forest)
        ├── src/rag/          (policy_rag.py — P2 HR Policy PDF RAG)
        ├── src/guardrails/   (validator.py)
        └── src/agent/        (state.py, prompts.py, nodes.py, graph.py)
              └── api/        (store.py, main.py — FastAPI REST endpoints)
                    └── frontend/  (Next.js + React + Tailwind + Recharts)
```

## Multi-Task & Memory-Enabled LangGraph Flow (`MemorySaver`)

1. `supervisor` -> loads `messages` memory for `thread_id`, resolves follow-up context, blocks PII/prompt injections, classifies intent, and plans tasks (`data_analytics`, `ml_prediction`, `policy_rag`, `assumption_audit`, `memory_recall`, `guardrail_verification`).
2. `data_analysis` -> builds privacy-safe `EvidenceBundle` (`EV-01..EV-NN`, `EmployeeID` excluded, `n < 10` suppressed).
3. `route_after_analysis`:
   - `privacy_blocked == True` -> `privacy_refusal` -> `final_response` (LLM skipped)
   - `filtered_rows == 0` -> `empty_scope` -> `final_response` (LLM skipped)
   - Normal scope -> `ml_specialist` -> `policy_rag` -> `insight_generator` (calls Groq with `EvidenceBundle` + conversation memory, or deterministic fallback) -> `verification_guardrails` -> `final_response` (persists user + assistant turns into `MemorySaver`).
4. Epistemic separation is enforced across `OBSERVED PATTERNS`, `EVIDENCE`, `MODEL PREDICTIONS (P2)`, `HR POLICY REFERENCES (P2 RAG)`, `UNVERIFIED ASSUMPTIONS`, `LIMITATIONS`, and `RECOMMENDATION`.
