"use client";

import { useEffect, useState } from "react";
import { AlertTriangle, CheckCircle2, RotateCcw } from "lucide-react";
import type { CleaningAction, CleaningPlanPayload, DatasetPayload } from "@/lib/types";

interface CleaningTabProps {
  dataset: DatasetPayload;
  plan: CleaningPlanPayload | null;
  onChangeTarget: (col: string) => Promise<void>;
  onApplyCleaning: (actions: CleaningAction[]) => Promise<void>;
  onRevertCleaning: () => Promise<void>;
}

export function CleaningTab({
  dataset,
  plan,
  onChangeTarget,
  onApplyCleaning,
  onRevertCleaning,
}: CleaningTabProps) {
  const [actions, setActions] = useState<CleaningAction[]>([]);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    if (plan?.proposed_actions) {
      setActions(plan.proposed_actions);
    }
  }, [plan]);

  const rawProfile = dataset.raw_profile || dataset.active_profile;
  const strategyLabels = plan?.strategy_labels || {};

  const toggleApproval = (actionId: string) => {
    setActions((prev) =>
      prev.map((a) => (a.action_id === actionId ? { ...a, approved: !a.approved } : a))
    );
  };

  const changeStrategy = (actionId: string, strategy: string) => {
    setActions((prev) => prev.map((a) => (a.action_id === actionId ? { ...a, strategy } : a)));
  };

  const handleTargetChange = async (col: string) => {
    setBusy(true);
    setMsg(null);
    setErr(null);
    try {
      await onChangeTarget(col);
    } catch (e) {
      setErr(e instanceof Error ? e.message : "Failed to update target column.");
    } finally {
      setBusy(false);
    }
  };

  const handleApply = async () => {
    setBusy(true);
    setMsg(null);
    setErr(null);
    try {
      await onApplyCleaning(actions);
      setMsg("Cleaning applied! Cleaned dataset and audit reports saved under data/processed/.");
    } catch (e) {
      setErr(e instanceof Error ? e.message : "Failed to apply cleaning plan.");
    } finally {
      setBusy(false);
    }
  };

  const handleRevert = async () => {
    setBusy(true);
    setMsg(null);
    setErr(null);
    try {
      await onRevertCleaning();
      setMsg("Dashboard reverted to raw dataset.");
    } catch (e) {
      setErr(e instanceof Error ? e.message : "Failed to revert cleaning.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-5">
      {/* Inspection Summary */}
      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h3 className="text-base font-semibold text-slate-900">Automatic Data Inspection Report</h3>
          <div className="flex items-center gap-2">
            <label className="text-xs font-medium text-slate-600">Target Column:</label>
            <select
              value={dataset.target_col}
              disabled={busy}
              onChange={(e) => void handleTargetChange(e.target.value)}
              className="rounded-lg border border-slate-300 bg-slate-50 px-2.5 py-1.5 text-xs font-medium text-slate-800 disabled:opacity-60"
            >
              {dataset.columns.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
          </div>
        </div>

        {err && (
          <p className="mt-3 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">
            {err}
          </p>
        )}

        <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
          <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
            <div className="text-xs text-slate-500">Rows</div>
            <div className="text-lg font-bold text-slate-900">{rawProfile.rows.toLocaleString()}</div>
          </div>
          <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
            <div className="text-xs text-slate-500">Columns</div>
            <div className="text-lg font-bold text-slate-900">{rawProfile.columns}</div>
          </div>
          <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
            <div className="text-xs text-slate-500">Missing Cells</div>
            <div className="text-lg font-bold text-amber-600">{rawProfile.total_missing_cells}</div>
          </div>
          <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
            <div className="text-xs text-slate-500">Duplicate Rows</div>
            <div className="text-lg font-bold text-slate-900">{rawProfile.duplicate_rows}</div>
          </div>
        </div>

        {rawProfile.anomaly_notes.length > 0 && (
          <div className="mt-4 space-y-2">
            {rawProfile.anomaly_notes.map((note, idx) => (
              <div
                key={idx}
                className="flex items-center gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-900"
              >
                <AlertTriangle className="h-4 w-4 shrink-0 text-amber-600" />
                <span>{note}</span>
              </div>
            ))}
          </div>
        )}

        <div className="mt-4 max-h-72 overflow-y-auto rounded-lg border border-slate-200">
          <table className="w-full text-left text-xs">
            <thead className="sticky top-0 bg-slate-100 text-slate-700">
              <tr>
                <th className="px-3 py-2">Column</th>
                <th className="px-3 py-2">Role</th>
                <th className="px-3 py-2">Dtype</th>
                <th className="px-3 py-2">Nulls</th>
                <th className="px-3 py-2">Unique</th>
                <th className="px-3 py-2">Issues</th>
              </tr>
            </thead>
            <tbody>
              {rawProfile.column_profiles.map((col) => (
                <tr key={col.name} className="border-t border-slate-100">
                  <td className="px-3 py-1.5 font-mono font-semibold text-slate-800">{col.name}</td>
                  <td className="px-3 py-1.5 text-slate-600">{col.role}</td>
                  <td className="px-3 py-1.5 text-slate-500">{col.dtype}</td>
                  <td className="px-3 py-1.5">
                    {col.null_count > 0 ? (
                      <span className="rounded bg-amber-100 px-1.5 py-0.5 font-semibold text-amber-800">
                        {col.null_count} ({col.null_pct}%)
                      </span>
                    ) : (
                      "0"
                    )}
                  </td>
                  <td className="px-3 py-1.5">{col.unique_count}</td>
                  <td className="px-3 py-1.5 text-slate-600">
                    {col.issues.length > 0 ? col.issues.join("; ") : "OK"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Approve / Edit / Skip Cleaning Controls */}
      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <h3 className="text-base font-semibold text-slate-900">
          Proposed Cleaning Operations (Approve, Edit Strategy, or Skip)
        </h3>
        <p className="mt-1 text-xs text-slate-500">
          Raw data is never modified. Missing target labels are blocked from automatic imputation.
        </p>

        {plan?.normalization_preview && plan.normalization_preview.length > 0 && (
          <div className="mt-3 rounded-lg border border-blue-200 bg-blue-50 p-3 text-xs">
            <div className="font-semibold text-blue-900">Category Normalization Preview:</div>
            <ul className="mt-1 space-y-0.5 text-blue-800">
              {plan.normalization_preview.map((m, i) => (
                <li key={i}>
                  <code>{m.column}</code>: <code>{m.original}</code> → <code>{m.normalized}</code>
                </li>
              ))}
            </ul>
          </div>
        )}

        <div className="mt-4 space-y-2.5">
          {actions.map((act) => (
            <div
              key={act.action_id}
              className="grid grid-cols-1 items-center gap-3 rounded-lg border border-slate-200 bg-slate-50/60 p-3 md:grid-cols-12"
            >
              <label className="flex items-center gap-2 text-xs font-semibold text-slate-800 md:col-span-2">
                <input
                  type="checkbox"
                  checked={act.approved}
                  onChange={() => toggleApproval(act.action_id)}
                  className="h-4 w-4 rounded border-slate-300 text-blue-600"
                />
                <span>{act.action_id}</span>
              </label>

              <div className="md:col-span-6">
                <div className="text-xs font-semibold text-slate-900">
                  <code>{act.column}</code> ({act.category} • {act.affected_rows} rows)
                  {!act.safe_to_automate && (
                    <span className="ml-2 rounded bg-amber-100 px-1.5 py-0.5 text-[10px] text-amber-800">
                      Manual Review
                    </span>
                  )}
                </div>
                <div className="mt-0.5 text-xs text-slate-600">{act.issue_summary}</div>
              </div>

              <div className="md:col-span-4">
                {act.available_strategies.length > 1 ? (
                  <select
                    value={act.strategy}
                    onChange={(e) => changeStrategy(act.action_id, e.target.value)}
                    className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-800"
                  >
                    {act.available_strategies.map((s) => (
                      <option key={s} value={s}>
                        {strategyLabels[s] || s}
                      </option>
                    ))}
                  </select>
                ) : (
                  <span className="text-xs text-slate-500">
                    {strategyLabels[act.strategy] || act.strategy}
                  </span>
                )}
              </div>
            </div>
          ))}
        </div>

        <div className="mt-4 flex flex-wrap items-center gap-3">
          <button
            type="button"
            disabled={busy}
            onClick={handleApply}
            className="inline-flex items-center gap-2 rounded-lg bg-blue-600 px-4 py-2 text-sm font-medium text-white hover:bg-blue-700 disabled:opacity-50"
          >
            <CheckCircle2 className="h-4 w-4" />
            Apply Approved Cleaning Actions
          </button>
          <button
            type="button"
            disabled={busy || !plan?.is_cleaned}
            onClick={handleRevert}
            className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
          >
            <RotateCcw className="h-4 w-4" />
            Revert to Raw Dataset
          </button>
        </div>
        {msg && <p className="mt-3 rounded-lg bg-emerald-50 px-3 py-2 text-xs text-emerald-700">{msg}</p>}
        {err && <p className="mt-3 rounded-lg bg-red-50 px-3 py-2 text-xs text-red-700">{err}</p>}
      </div>

      {/* Before / After Summary */}
      {plan?.cleaning_report && (
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <h3 className="mb-3 text-base font-semibold text-slate-900">Before-and-After Quality Summary</h3>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500">
                  <th className="py-2 pr-4">Metric</th>
                  <th className="py-2 pr-4">Raw</th>
                  <th className="py-2">Cleaned</th>
                </tr>
              </thead>
              <tbody>
                <tr className="border-b border-slate-100">
                  <td className="py-2 pr-4 font-medium">Rows</td>
                  <td className="py-2 pr-4">{plan.cleaning_report.raw_rows.toLocaleString()}</td>
                  <td className="py-2 font-semibold text-emerald-700">
                    {plan.cleaning_report.cleaned_rows.toLocaleString()}
                  </td>
                </tr>
                <tr className="border-b border-slate-100">
                  <td className="py-2 pr-4 font-medium">Missing Cells</td>
                  <td className="py-2 pr-4">{plan.cleaning_report.raw_missing_cells}</td>
                  <td className="py-2 font-semibold text-emerald-700">
                    {plan.cleaning_report.cleaned_missing_cells}
                  </td>
                </tr>
                <tr>
                  <td className="py-2 pr-4 font-medium">Duplicate Rows</td>
                  <td className="py-2 pr-4">{plan.cleaning_report.raw_duplicate_rows}</td>
                  <td className="py-2 font-semibold text-emerald-700">
                    {plan.cleaning_report.cleaned_duplicate_rows}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
