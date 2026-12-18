import type {
  AgentHistoryPayload,
  AgentResult,
  CleaningAction,
  CleaningPlanPayload,
  CleaningReport,
  DashboardPayload,
  DatasetPayload,
  DatasetProfile,
  FilterSpec,
  HealthPayload,
  MLTrainingReport,
  PolicyChunk,
  PolicyIndexStatus,
} from "./types";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

async function apiFetch<T>(path: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers: {
      ...(options?.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
      ...(options?.headers || {}),
    },
  });
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const err = await res.json();
      msg = err.detail || msg;
    } catch {
      // ignore json parse errors
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => apiFetch<HealthPayload>("/api/health"),
  currentDataset: () => apiFetch<DatasetPayload>("/api/datasets/current"),
  uploadDataset: (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return apiFetch<DatasetPayload>("/api/datasets/upload", { method: "POST", body: fd });
  },
  reloadSample: () => apiFetch<DatasetPayload>("/api/datasets/reload-sample", { method: "POST" }),
  setTargetColumn: (target_col: string) =>
    apiFetch<DatasetPayload>("/api/datasets/target", {
      method: "POST",
      body: JSON.stringify({ target_col }),
    }),
  cleaningPlan: () => apiFetch<CleaningPlanPayload>("/api/cleaning/plan"),
  applyCleaning: (actions: CleaningAction[]) =>
    apiFetch<{ cleaning_report: CleaningReport; cleaned_profile: DatasetProfile; is_cleaned: boolean }>(
      "/api/cleaning/apply",
      {
        method: "POST",
        body: JSON.stringify({ actions }),
      }
    ),
  revertCleaning: () =>
    apiFetch<{ is_cleaned: boolean; dataset: DatasetPayload }>("/api/cleaning/revert", {
      method: "POST",
    }),
  dashboard: (spec: FilterSpec) =>
    apiFetch<DashboardPayload>("/api/analytics/dashboard", {
      method: "POST",
      body: JSON.stringify(spec),
    }),
  askAgent: (
    question: string,
    filter_spec: FilterSpec,
    use_multi_agent: boolean,
    thread_id?: string
  ) =>
    apiFetch<AgentResult>("/api/agent/ask", {
      method: "POST",
      body: JSON.stringify({ question, filter_spec, use_multi_agent, thread_id }),
    }),
  agentHistory: (thread_id?: string) =>
    apiFetch<AgentHistoryPayload>(
      thread_id ? `/api/agent/history?thread_id=${encodeURIComponent(thread_id)}` : "/api/agent/history"
    ),
  resetAgentHistory: () =>
    apiFetch<AgentHistoryPayload>("/api/agent/reset", { method: "POST" }),
  trainML: () => apiFetch<MLTrainingReport>("/api/ml/train", { method: "POST" }),
  mlStatus: () => apiFetch<{ ml_report: MLTrainingReport | null }>("/api/ml/status"),
  uploadPolicyDocs: (files: File[]) => {
    const fd = new FormData();
    files.forEach((f) => fd.append("files", f));
    return apiFetch<PolicyIndexStatus>("/api/rag/upload", { method: "POST", body: fd });
  },
  queryPolicy: (query: string, top_k = 3) =>
    apiFetch<{ chunks: PolicyChunk[] }>("/api/rag/query", {
      method: "POST",
      body: JSON.stringify({ query, top_k }),
    }),
  ragStatus: () => apiFetch<PolicyIndexStatus>("/api/rag/status"),
  clearRag: () => apiFetch<PolicyIndexStatus>("/api/rag/clear", { method: "POST" }),

  async downloadReport(path: string, filename: string, body?: FilterSpec): Promise<void> {
    const res = await fetch(`${API_BASE}${path}`, {
      method: body ? "POST" : "GET",
      headers: body ? { "Content-Type": "application/json" } : undefined,
      body: body ? JSON.stringify(body) : undefined,
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Download failed (${res.status})`);
    }
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  },
};
