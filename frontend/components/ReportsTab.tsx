"use client";

import { useState } from "react";
import { Download } from "lucide-react";
import { api } from "@/lib/api";
import type { AgentResult, DashboardPayload, FilterSpec } from "@/lib/types";

interface ReportsTabProps {
  dashboard: DashboardPayload;
  filterSpec: FilterSpec;
  lastResult: AgentResult | null;
}

export function ReportsTab({ dashboard, filterSpec, lastResult }: ReportsTabProps) {
  const [err, setErr] = useState<string | null>(null);

  const runDownload = async (path: string, filename: string, body?: FilterSpec) => {
    setErr(null);
    try {
      await api.downloadReport(path, filename, body);
    } catch (e) {
      setErr(e instanceof Error ? e.message : "Download failed.");
    }
  };

  return (
    <div className="space-y-5">
      {err && <div className="rounded-lg bg-red-50 px-4 py-2 text-xs text-red-700">{err}</div>}

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="text-xs font-semibold text-slate-900">1. Cleaned Dataset</div>
          <p className="mt-1 text-[11px] text-slate-500">Approved cleaned records as CSV.</p>
          <button
            type="button"
            disabled={!dashboard.is_cleaned}
            onClick={() => runDownload("/api/reports/cleaned-csv", "hr_attrition_cleaned.csv")}
            className="mt-3 inline-flex w-full items-center justify-center gap-1.5 rounded-lg bg-blue-600 px-3 py-2 text-xs font-medium text-white hover:bg-blue-700 disabled:opacity-40"
          >
            <Download className="h-3.5 w-3.5" /> Cleaned CSV
          </button>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="text-xs font-semibold text-slate-900">2. Quality Profile</div>
          <p className="mt-1 text-[11px] text-slate-500">Inspection / cleaning JSON audit.</p>
          <button
            type="button"
            onClick={() => runDownload("/api/reports/quality-json", "quality_report.json")}
            className="mt-3 inline-flex w-full items-center justify-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-800 hover:bg-slate-50"
          >
            <Download className="h-3.5 w-3.5" /> Quality JSON
          </button>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="text-xs font-semibold text-slate-900">3. Cleaning Audit</div>
          <p className="mt-1 text-[11px] text-slate-500">Applied/skipped actions in Markdown.</p>
          <button
            type="button"
            disabled={!dashboard.is_cleaned}
            onClick={() => runDownload("/api/reports/cleaning-md", "cleaning_report.md")}
            className="mt-3 inline-flex w-full items-center justify-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-800 hover:bg-slate-50 disabled:opacity-40"
          >
            <Download className="h-3.5 w-3.5" /> Cleaning MD
          </button>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="text-xs font-semibold text-slate-900">4. Analytical Summary</div>
          <p className="mt-1 text-[11px] text-slate-500">Filtered KPIs &amp; Department CSV.</p>
          <button
            type="button"
            onClick={() =>
              runDownload("/api/reports/summary-md", "hr_attrition_summary.md", filterSpec)
            }
            className="mt-3 inline-flex w-full items-center justify-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-800 hover:bg-slate-50"
          >
            <Download className="h-3.5 w-3.5" /> Summary MD
          </button>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="text-xs font-semibold text-slate-900">5. Insight &amp; Assumptions</div>
          <p className="mt-1 text-[11px] text-slate-500">Evidence + unverified claims brief.</p>
          <button
            type="button"
            onClick={() =>
              runDownload(
                "/api/reports/insight-md",
                "hr_insight_and_assumptions_report.md",
                filterSpec
              )
            }
            className="mt-3 inline-flex w-full items-center justify-center gap-1.5 rounded-lg bg-slate-900 px-3 py-2 text-xs font-medium text-white hover:bg-slate-800"
          >
            <Download className="h-3.5 w-3.5" /> Insight MD
          </button>
        </div>
      </div>

      {/* Evidence Bundle Table */}
      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <h3 className="mb-3 text-sm font-semibold text-slate-900">
          Privacy-Safe Evidence Bundle ({dashboard.evidence_bundle.evidence_items.length} Computed Items)
        </h3>
        <div className="max-h-72 overflow-y-auto rounded-lg border border-slate-200">
          <table className="w-full text-left text-xs">
            <thead className="sticky top-0 bg-slate-50 text-slate-600">
              <tr>
                <th className="px-3 py-2">ID</th>
                <th className="px-3 py-2">Category</th>
                <th className="px-3 py-2">Metric</th>
                <th className="px-3 py-2">Value</th>
                <th className="px-3 py-2">n</th>
              </tr>
            </thead>
            <tbody>
              {dashboard.evidence_bundle.evidence_items.map((it) => (
                <tr key={it.evidence_id} className="border-t border-slate-100">
                  <td className="px-3 py-1.5 font-mono font-bold text-blue-700">{it.evidence_id}</td>
                  <td className="px-3 py-1.5 text-slate-600">{it.category}</td>
                  <td className="px-3 py-1.5 text-slate-800">{it.metric}</td>
                  <td className="px-3 py-1.5 font-semibold">{it.value}</td>
                  <td className="px-3 py-1.5">{it.sample_size}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {lastResult && (
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <h3 className="mb-2 text-sm font-semibold text-slate-900">Latest AI Insight Report Preview</h3>
          <pre className="overflow-x-auto whitespace-pre-wrap rounded-lg bg-slate-900 p-4 text-xs text-slate-100">
            {lastResult.formatted_response}
          </pre>
        </div>
      )}
    </div>
  );
}
