"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  BarChart3,
  Bot,
  Cpu,
  FileText,
  LayoutDashboard,
  SlidersHorizontal,
  Sparkles,
  Upload,
} from "lucide-react";
import { AnalyticsTab } from "@/components/AnalyticsTab";
import { AssistantTab } from "@/components/AssistantTab";
import { CleaningTab } from "@/components/CleaningTab";
import { FilterSidebar } from "@/components/FilterSidebar";
import { OverviewTab } from "@/components/OverviewTab";
import { PredictivePolicyTab } from "@/components/PredictivePolicyTab";
import { ReportsTab } from "@/components/ReportsTab";
import { UploadTab } from "@/components/UploadTab";
import { api } from "@/lib/api";
import type {
  AgentResult,
  ChatMessage,
  CleaningAction,
  CleaningPlanPayload,
  DashboardPayload,
  DatasetPayload,
  FilterSpec,
  HealthPayload,
  MLTrainingReport,
  PolicyIndexStatus,
} from "@/lib/types";

export type NavPage =
  | "overview"
  | "upload"
  | "cleaning"
  | "analytics"
  | "assistant"
  | "p2"
  | "reports";

const NAV_ITEMS: { id: NavPage; label: string; icon: React.ComponentType<{ className?: string }> }[] = [
  { id: "overview", label: "Overview Dashboard", icon: LayoutDashboard },
  { id: "upload", label: "Dataset Upload", icon: Upload },
  { id: "cleaning", label: "Inspection & Cleaning", icon: Sparkles },
  { id: "analytics", label: "Attrition Analytics", icon: BarChart3 },
  { id: "assistant", label: "AI Insight Assistant", icon: Bot },
  { id: "p2", label: "ML & Policy RAG (P2)", icon: Cpu },
  { id: "reports", label: "Evidence & Reports", icon: FileText },
];

const EMPTY_FILTER: FilterSpec = { categorical_filters: {}, numeric_ranges: {} };

export default function HomePage() {
  const [activePage, setActivePage] = useState<NavPage>("overview");
  const [health, setHealth] = useState<HealthPayload | null>(null);
  const [dataset, setDataset] = useState<DatasetPayload | null>(null);
  const [cleaningPlan, setCleaningPlan] = useState<CleaningPlanPayload | null>(null);
  const [dashboard, setDashboard] = useState<DashboardPayload | null>(null);
  const [filterSpec, setFilterSpec] = useState<FilterSpec>(EMPTY_FILTER);
  const [lastResult, setLastResult] = useState<AgentResult | null>(null);
  const [threadId, setThreadId] = useState<string>("default");
  const [chatMessages, setChatMessages] = useState<ChatMessage[]>([]);
  const [mlReport, setMlReport] = useState<MLTrainingReport | null>(null);
  const [ragStatus, setRagStatus] = useState<PolicyIndexStatus | null>(null);
  const [loadingInsight, setLoadingInsight] = useState(false);
  const [initError, setInitError] = useState<string | null>(null);
  const [showMobileFilters, setShowMobileFilters] = useState(false);

  const dashSeqRef = useRef(0);

  const refreshDashboard = useCallback(async (spec: FilterSpec) => {
    const seq = ++dashSeqRef.current;
    try {
      const dash = await api.dashboard(spec);
      if (seq === dashSeqRef.current) {
        setDashboard(dash);
        setInitError(null);
      }
    } catch (e) {
      if (seq === dashSeqRef.current) {
        setInitError(e instanceof Error ? e.message : "Failed to refresh dashboard metrics.");
      }
    }
  }, []);

  const refreshAll = useCallback(async () => {
    try {
      setInitError(null);
      const [h, ds, cp, ml, rag, hist] = await Promise.all([
        api.health(),
        api.currentDataset(),
        api.cleaningPlan(),
        api.mlStatus(),
        api.ragStatus(),
        api.agentHistory(),
      ]);
      setHealth(h);
      setDataset(ds);
      setCleaningPlan(cp);
      setMlReport(ml.ml_report);
      setRagStatus(rag);
      setThreadId(hist.thread_id);
      setChatMessages(hist.messages);
      await refreshDashboard(EMPTY_FILTER);
      setFilterSpec(EMPTY_FILTER);
    } catch (e) {
      setInitError(
        e instanceof Error
          ? `${e.message} (Ensure FastAPI backend is running on http://localhost:8000)`
          : "Failed to connect to backend."
      );
    }
  }, [refreshDashboard]);

  useEffect(() => {
    refreshAll();
  }, [refreshAll]);

  const handleFilterChange = async (next: FilterSpec) => {
    setFilterSpec(next);
    await refreshDashboard(next);
  };

  const handleResetFilters = async () => {
    setFilterSpec(EMPTY_FILTER);
    await refreshDashboard(EMPTY_FILTER);
  };

  const handleUploadFile = async (file: File) => {
    await api.uploadDataset(file);
    setLastResult(null);
    await refreshAll();
  };

  const handleReloadSample = async () => {
    await api.reloadSample();
    setLastResult(null);
    await refreshAll();
  };

  const handleChangeTarget = async (col: string) => {
    const ds = await api.setTargetColumn(col);
    setDataset(ds);
    const cp = await api.cleaningPlan();
    setCleaningPlan(cp);
    await refreshDashboard(filterSpec);
  };

  const handleApplyCleaning = async (actions: CleaningAction[]) => {
    await api.applyCleaning(actions);
    const [ds, cp] = await Promise.all([api.currentDataset(), api.cleaningPlan()]);
    setDataset(ds);
    setCleaningPlan(cp);
    setFilterSpec(EMPTY_FILTER);
    await refreshDashboard(EMPTY_FILTER);
  };

  const handleRevertCleaning = async () => {
    await api.revertCleaning();
    const [ds, cp] = await Promise.all([api.currentDataset(), api.cleaningPlan()]);
    setDataset(ds);
    setCleaningPlan(cp);
    setFilterSpec(EMPTY_FILTER);
    await refreshDashboard(EMPTY_FILTER);
  };

  const handleAskAgent = async (question: string, useMultiAgent: boolean) => {
    const res = await api.askAgent(question, filterSpec, useMultiAgent, threadId);
    setLastResult(res);
    setThreadId(res.thread_id);
    if (res.messages) {
      setChatMessages(res.messages);
    }
  };

  const handleResetChat = async () => {
    const reset = await api.resetAgentHistory();
    setThreadId(reset.thread_id);
    setChatMessages([]);
    setLastResult(null);
  };

  const handleQuickSummary = async () => {
    setLoadingInsight(true);
    try {
      const res = await api.askAgent("Summarize the current dashboard.", filterSpec, false, threadId);
      setLastResult(res);
      setThreadId(res.thread_id);
      if (res.messages) {
        setChatMessages(res.messages);
      }
    } finally {
      setLoadingInsight(false);
    }
  };

  const handleTrainML = async () => {
    const report = await api.trainML();
    setMlReport(report);
  };

  const handleUploadPolicies = async (files: File[]) => {
    const status = await api.uploadPolicyDocs(files);
    setRagStatus(status);
  };

  const handleClearPolicies = async () => {
    const status = await api.clearRag();
    setRagStatus(status);
  };

  const hasFilterSidebar =
    activePage === "overview" ||
    activePage === "analytics" ||
    activePage === "assistant" ||
    activePage === "reports";

  const activeFilterCount =
    Object.keys(filterSpec.categorical_filters).length + Object.keys(filterSpec.numeric_ranges).length;

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      {/* Clean Top Bar (Desktop + Mobile) */}
      <header className="sticky top-0 z-20 border-b border-slate-200 bg-white/95 backdrop-blur-xs">
        <div className="mx-auto flex h-14 max-w-7xl items-center justify-between gap-3 px-4 sm:px-6">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-blue-600 text-white shadow-xs">
              <BarChart3 className="h-4 w-4" />
            </div>
            <div>
              <h1 className="text-sm font-bold leading-tight text-slate-900">HR Attrition Data Explorer</h1>
              <p className="hidden text-[11px] text-slate-500 sm:block">
                Explore employee turnover patterns and insights
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            {dashboard && (
              <span className="hidden rounded-full border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-700 md:inline-flex">
                {dashboard.kpis.total_employees.toLocaleString()} employees •{" "}
                {dashboard.kpis.attrition_rate_pct.toFixed(2)}% attrition
              </span>
            )}
            {dataset && (
              <span
                className={`rounded-full px-2.5 py-1 text-[11px] font-semibold ${
                  dashboard?.is_cleaned
                    ? "bg-emerald-50 text-emerald-700"
                    : "bg-slate-100 text-slate-700"
                }`}
              >
                {dashboard?.is_cleaned ? "Cleaned" : "Raw CSV"}
              </span>
            )}
            {hasFilterSidebar && (
              <button
                type="button"
                onClick={() => setShowMobileFilters((v) => !v)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50 lg:hidden"
              >
                <SlidersHorizontal className="h-3.5 w-3.5" />
                <span>Filters{activeFilterCount > 0 ? ` (${activeFilterCount})` : ""}</span>
              </button>
            )}
          </div>
        </div>

        {/* Mobile Quick Navigation Strip */}
        <div className="flex gap-1.5 overflow-x-auto border-t border-slate-100 px-4 py-2 lg:hidden">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activePage === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActivePage(item.id)}
                className={`inline-flex shrink-0 items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                  active
                    ? "bg-blue-600 text-white shadow-xs"
                    : "bg-slate-100 text-slate-600 hover:bg-slate-200"
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </div>
      </header>

      <div className="mx-auto flex max-w-7xl flex-col lg:flex-row">
        {/* Desktop Sidebar Navigation & Filters */}
        <aside
          className={`${
            showMobileFilters ? "block" : "hidden"
          } w-full shrink-0 border-b border-slate-200 bg-white p-4 lg:block lg:w-72 lg:border-b-0 lg:border-r lg:bg-transparent`}
        >
          <nav className="hidden space-y-1 lg:block">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const active = activePage === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActivePage(item.id)}
                  className={`flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-left text-xs font-semibold transition ${
                    active
                      ? "bg-blue-600 text-white shadow-xs"
                      : "text-slate-600 hover:bg-white hover:text-slate-900"
                  }`}
                >
                  <Icon className="h-4 w-4 shrink-0" />
                  <span>{item.label}</span>
                </button>
              );
            })}
          </nav>

          {hasFilterSidebar && (
            <FilterSidebar
              dashboard={dashboard}
              filterSpec={filterSpec}
              onChange={handleFilterChange}
              onReset={handleResetFilters}
            />
          )}
        </aside>

        {/* Main Content */}
        <main className="min-w-0 flex-1 p-4 sm:p-6">
          <div className="mb-5 flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-lg font-bold tracking-tight text-slate-900 sm:text-xl">
              {NAV_ITEMS.find((n) => n.id === activePage)?.label}
            </h2>
            {dashboard && Object.keys(dashboard.active_filters).length > 0 && (
              <div className="text-xs text-slate-500">
                {Object.entries(dashboard.active_filters)
                  .map(([k, v]) => `${k}: ${v}`)
                  .join(" • ")}
              </div>
            )}
          </div>

          {initError && (
            <div className="mb-4 rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-800">
              {initError}
            </div>
          )}

          {!initError && (!dataset || !dashboard) && (
            <div className="rounded-xl border border-slate-200 bg-white p-8 text-center text-sm text-slate-500 shadow-xs">
              Loading HR Attrition Data Explorer...
            </div>
          )}

          {dataset && dashboard && (
            <>
              {activePage === "overview" && (
                <OverviewTab
                  dataset={dataset}
                  dashboard={dashboard}
                  health={health}
                  quickInsight={lastResult}
                  loadingInsight={loadingInsight}
                  onGenerateQuickInsight={handleQuickSummary}
                  onNavigate={setActivePage}
                />
              )}

              {activePage === "upload" && (
                <UploadTab
                  dataset={dataset}
                  onUploadFile={handleUploadFile}
                  onReloadSample={handleReloadSample}
                />
              )}

              {activePage === "cleaning" && (
                <CleaningTab
                  dataset={dataset}
                  plan={cleaningPlan}
                  onChangeTarget={handleChangeTarget}
                  onApplyCleaning={handleApplyCleaning}
                  onRevertCleaning={handleRevertCleaning}
                />
              )}

              {activePage === "analytics" && <AnalyticsTab dashboard={dashboard} />}

              {activePage === "assistant" && (
                <AssistantTab
                  health={health}
                  filteredRows={dashboard.kpis.total_employees}
                  totalRows={dataset.active_profile.rows}
                  targetCol={dashboard.target_col}
                  threadId={threadId}
                  messages={chatMessages}
                  hasML={Boolean(mlReport)}
                  hasPolicyDocs={Boolean(ragStatus && ragStatus.total_chunks > 0)}
                  onAsk={handleAskAgent}
                  onResetChat={handleResetChat}
                />
              )}

              {activePage === "p2" && (
                <PredictivePolicyTab
                  mlReport={mlReport}
                  ragStatus={ragStatus}
                  onTrainML={handleTrainML}
                  onUploadPolicies={handleUploadPolicies}
                  onQueryPolicy={async (q) => (await api.queryPolicy(q)).chunks}
                  onClearPolicy={handleClearPolicies}
                />
              )}

              {activePage === "reports" && (
                <ReportsTab dashboard={dashboard} filterSpec={filterSpec} lastResult={lastResult} />
              )}
            </>
          )}
        </main>
      </div>
    </div>
  );
}
