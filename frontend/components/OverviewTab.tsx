"use client";

import {
  AlertTriangle,
  ArrowRight,
  BarChart3,
  Bot,
  Cpu,
  FileText,
  Sparkles,
  Upload,
} from "lucide-react";
import { Cell, Pie, PieChart, ResponsiveContainer, Tooltip } from "recharts";
import { AttritionBarChart } from "./AttritionBarChart";
import { WhyLeavingSection } from "./WhyLeavingSection";
import { formatSimpleAgentResult } from "@/lib/formatSimpleAnswer";
import type { NavPage } from "@/app/page";
import type { AgentResult, DashboardPayload, DatasetPayload, HealthPayload } from "@/lib/types";

interface OverviewTabProps {
  dataset: DatasetPayload;
  dashboard: DashboardPayload;
  health: HealthPayload | null;
  quickInsight: AgentResult | null;
  loadingInsight: boolean;
  onGenerateQuickInsight: () => void;
  onNavigate?: (page: NavPage) => void;
}

const FEATURE_CARDS: {
  id: NavPage;
  title: string;
  desc: string;
  icon: React.ComponentType<{ className?: string }>;
  accent: string;
}[] = [
  {
    id: "upload",
    title: "Dataset Upload",
    desc: "Upload CSV or Excel files with raw backup and ID masking.",
    icon: Upload,
    accent: "bg-sky-50 text-sky-600",
  },
  {
    id: "cleaning",
    title: "Inspection & Cleaning",
    desc: "Review missing values and approve, edit, or skip fixes.",
    icon: Sparkles,
    accent: "bg-amber-50 text-amber-600",
  },
  {
    id: "analytics",
    title: "Attrition Analytics",
    desc: "Compare turnover by department, role, pay, and tenure.",
    icon: BarChart3,
    accent: "bg-blue-50 text-blue-600",
  },
  {
    id: "assistant",
    title: "AI Insight Assistant",
    desc: "Ask in English, Thanglish, or Tamil with evidence checks.",
    icon: Bot,
    accent: "bg-emerald-50 text-emerald-600",
  },
  {
    id: "p2",
    title: "ML & Policy RAG",
    desc: "Train experimental baselines and search HR policy docs.",
    icon: Cpu,
    accent: "bg-indigo-50 text-indigo-600",
  },
  {
    id: "reports",
    title: "Evidence & Reports",
    desc: "Inspect computed metrics and download CSV or Markdown.",
    icon: FileText,
    accent: "bg-slate-100 text-slate-700",
  },
];

export function OverviewTab({
  dataset,
  dashboard,
  quickInsight,
  loadingInsight,
  onGenerateQuickInsight,
  onNavigate,
}: OverviewTabProps) {
  const { kpis, active_filters, breakdowns, numeric_comparisons } = dashboard;
  const quickInsightStale =
    quickInsight !== null &&
    quickInsight.evidence_bundle != null &&
    (quickInsight.evidence_bundle.filtered_rows !== kpis.total_employees ||
      JSON.stringify(quickInsight.evidence_bundle.active_filters) !== JSON.stringify(active_filters));
  const donutData = [
    { name: "Remaining", value: kpis.employees_remaining, color: "#16a34a" },
    { name: "Left", value: kpis.employees_left, color: "#dc2626" },
  ];

  const primaryGroupKey = breakdowns.Department
    ? "Department"
    : Object.keys(breakdowns).find((k) => k !== "AgeGroup" && k !== "TenureBand") || "";

  const incomeRows = numeric_comparisons.MonthlyIncome || [];

  return (
    <div className="space-y-5">
      {/* Clean Dataset Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-200 bg-white px-4 py-2.5 shadow-xs">
        <div className="text-xs text-slate-600">
          <span className="font-semibold text-slate-900">Dataset:</span>{" "}
          <span>{dataset.metadata?.filename}</span>
          {dashboard.target_col !== "Attrition" && (
            <span className="ml-2 text-slate-500">• Target: {dashboard.target_col}</span>
          )}
        </div>
        {!dashboard.is_cleaned && dataset.active_profile.total_missing_cells > 0 && (
          <button
            type="button"
            onClick={() => onNavigate?.("cleaning")}
            className="inline-flex items-center gap-1 rounded-full bg-amber-50 px-2.5 py-0.5 text-[11px] font-medium text-amber-800 hover:bg-amber-100"
          >
            {dataset.active_profile.total_missing_cells} missing values • Clean data →
          </button>
        )}
      </div>

      {/* Clear Feature Cards */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-3">
        {FEATURE_CARDS.map((fc) => {
          const Icon = fc.icon;
          return (
            <button
              key={fc.id}
              type="button"
              onClick={() => onNavigate?.(fc.id)}
              className="group flex items-start gap-3 rounded-xl border border-slate-200 bg-white p-3.5 text-left shadow-xs transition hover:-translate-y-0.5 hover:border-blue-300 hover:shadow-sm"
            >
              <div className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-lg ${fc.accent}`}>
                <Icon className="h-4 w-4" />
              </div>
              <div className="min-w-0 flex-1">
                <div className="flex items-center justify-between gap-1 text-sm font-semibold text-slate-900">
                  <span className="truncate">{fc.title}</span>
                  <ArrowRight className="h-3.5 w-3.5 shrink-0 text-slate-400 transition group-hover:translate-x-0.5 group-hover:text-blue-600" />
                </div>
                <p className="mt-0.5 text-xs leading-snug text-slate-500">{fc.desc}</p>
              </div>
            </button>
          );
        })}
      </div>

      {kpis.low_sample_warning && (
        <div className="flex items-center gap-2 rounded-xl border border-amber-200 bg-amber-50 px-4 py-2.5 text-xs text-amber-900">
          <AlertTriangle className="h-4 w-4 shrink-0 text-amber-600" />
          <span>
            Low sample warning: only <strong>{kpis.valid_target_rows}</strong> employees match this filter
            selection (&lt; 30).
          </span>
        </div>
      )}

      {/* KPI Cards */}
      <div className="grid grid-cols-2 gap-3.5 xl:grid-cols-4">
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs transition hover:shadow-sm">
          <div className="text-xs font-medium text-slate-500">Total Employees</div>
          <div className="mt-1 text-2xl font-bold text-slate-900">{kpis.total_employees.toLocaleString()}</div>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs transition hover:shadow-sm">
          <div className="text-xs font-medium text-slate-500">Employees Who Left</div>
          <div className="mt-1 text-2xl font-bold text-red-600">{kpis.employees_left.toLocaleString()}</div>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs transition hover:shadow-sm">
          <div className="text-xs font-medium text-slate-500">Employees Remaining</div>
          <div className="mt-1 text-2xl font-bold text-emerald-600">
            {kpis.employees_remaining.toLocaleString()}
          </div>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs transition hover:shadow-sm">
          <div className="text-xs font-medium text-slate-500">Overall Attrition Rate</div>
          <div className="mt-1 flex flex-wrap items-baseline gap-2">
            <span className="text-2xl font-bold text-slate-900">{kpis.attrition_rate_pct.toFixed(2)}%</span>
            <span
              className={`text-xs font-semibold ${
                kpis.delta_vs_baseline_pct > 0 ? "text-red-600" : "text-emerald-600"
              }`}
            >
              {kpis.delta_vs_baseline_pct >= 0 ? "+" : ""}
              {kpis.delta_vs_baseline_pct.toFixed(2)} pp
            </span>
          </div>
        </div>
      </div>

      {/* Why Are Employees Leaving? */}
      <WhyLeavingSection dashboard={dashboard} />

      {/* Primary Charts */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        {primaryGroupKey && (
          <AttritionBarChart
            data={breakdowns[primaryGroupKey] || []}
            labelKey={primaryGroupKey}
            title={`Attrition Rate by ${primaryGroupKey}`}
          />
        )}

        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <h3 className="mb-2 text-sm font-semibold text-slate-800">Overall Attrition Distribution</h3>
          <div className="h-[270px] w-full">
            <ResponsiveContainer>
              <PieChart>
                <Pie
                  data={donutData}
                  dataKey="value"
                  nameKey="name"
                  cx="50%"
                  cy="50%"
                  innerRadius={62}
                  outerRadius={95}
                  paddingAngle={3}
                  label={({ name, value }) => `${name}: ${value}`}
                >
                  {donutData.map((entry) => (
                    <Cell key={entry.name} fill={entry.color} />
                  ))}
                </Pie>
                <Tooltip />
              </PieChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Secondary Charts */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        {breakdowns.OverTime && (
          <AttritionBarChart
            data={breakdowns.OverTime}
            labelKey="OverTime"
            title="Attrition Rate by OverTime"
          />
        )}

        {incomeRows.length > 0 && (() => {
          const stayedRow = incomeRows.find((r) =>
            ["no", "0", "false", "stayed"].includes(r.attrition_group.trim().toLowerCase())
          );
          const leftRow = incomeRows.find((r) =>
            ["yes", "1", "true", "left"].includes(r.attrition_group.trim().toLowerCase())
          );

          let keyFinding = "Not enough data to compare monthly income across both groups.";
          if (stayedRow && leftRow) {
            if (leftRow.median < stayedRow.median) {
              keyFinding =
                "Employees who left had a lower median monthly income than employees who stayed.";
            } else if (leftRow.median > stayedRow.median) {
              keyFinding =
                "Employees who left had a higher median monthly income than employees who stayed.";
            } else {
              keyFinding =
                "Employees who left and employees who stayed had the same median monthly income.";
            }
          }

          return (
            <div className="flex flex-col justify-between rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  MonthlyIncome Distribution by Attrition (Synthetic Units)
                </h3>
                <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2">
                  {stayedRow && (
                    <div className="rounded-lg border border-emerald-200 bg-emerald-50/50 p-3.5">
                      <div className="text-xs font-medium text-emerald-800">
                        Employees who stayed
                      </div>
                      <div className="mt-1 text-[11px] text-slate-500">Median monthly income</div>
                      <div className="mt-0.5 text-xl font-bold text-slate-900">
                        {stayedRow.median.toLocaleString()}
                      </div>
                    </div>
                  )}
                  {leftRow && (
                    <div className="rounded-lg border border-rose-200 bg-rose-50/50 p-3.5">
                      <div className="text-xs font-medium text-rose-800">
                        Employees who left
                      </div>
                      <div className="mt-1 text-[11px] text-slate-500">Median monthly income</div>
                      <div className="mt-0.5 text-xl font-bold text-slate-900">
                        {leftRow.median.toLocaleString()}
                      </div>
                    </div>
                  )}
                </div>
              </div>

              <div className="mt-3 rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2.5">
                <div className="text-[11px] font-bold uppercase tracking-wide text-slate-600">
                  Key Finding
                </div>
                <p className="mt-0.5 text-xs leading-snug text-slate-800">• {keyFinding}</p>
              </div>
            </div>
          );
        })()}
      </div>

      {/* Quick Summary */}
      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-base font-semibold text-slate-900">Quick Summary</h3>
            <p className="text-xs text-slate-500">
              Get a short, plain-English answer for the current filtered view.
            </p>
          </div>
          <button
            type="button"
            disabled={loadingInsight}
            onClick={onGenerateQuickInsight}
            className="inline-flex items-center gap-2 rounded-lg bg-blue-600 px-4 py-2 text-sm font-medium text-white shadow-xs transition hover:bg-blue-700 disabled:opacity-50"
          >
            <Sparkles className="h-4 w-4" />
            {loadingInsight ? "Summarizing..." : "Summarize View"}
          </button>
        </div>

        {quickInsightStale && (
          <div className="mt-3 flex items-center gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-900">
            <AlertTriangle className="h-4 w-4 shrink-0 text-amber-600" />
            <span>Filters changed. Click Summarize View to update.</span>
          </div>
        )}

        {quickInsight && (() => {
          const simple = formatSimpleAgentResult(quickInsight);
          return (
            <div className="mt-4 rounded-lg border border-slate-200 bg-slate-50 p-4">
              <p className="text-sm leading-relaxed text-slate-900">{simple.mainText}</p>
              {simple.noteText && (
                <p className="mt-1.5 text-xs text-slate-500">Note: {simple.noteText}</p>
              )}
            </div>
          );
        })()}
      </div>
    </div>
  );
}
