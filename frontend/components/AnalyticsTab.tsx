"use client";

import { useState } from "react";
import { AttritionBarChart } from "./AttritionBarChart";
import { WhyLeavingSection } from "./WhyLeavingSection";
import type { DashboardPayload, GroupBreakdownRow, NumericComparisonRow } from "@/lib/types";

interface AnalyticsTabProps {
  dashboard: DashboardPayload;
}

const SUB_TABS = [
  { id: "org", label: "Department & Role" },
  { id: "demo", label: "Age & Demographics" },
  { id: "comp", label: "Salary, Distance & OverTime" },
  { id: "sat", label: "Satisfaction & Balance" },
  { id: "tenure", label: "Experience & Tenure" },
] as const;

function BreakdownTable({ rows, dimKey }: { rows: GroupBreakdownRow[]; dimKey: string }) {
  if (!rows || rows.length === 0) return null;
  return (
    <div className="mt-3 overflow-x-auto rounded-lg border border-slate-200 bg-white">
      <table className="w-full text-left text-xs">
        <thead className="bg-slate-50 text-slate-600">
          <tr>
            <th className="px-3 py-2">{dimKey}</th>
            <th className="px-3 py-2">Total (n)</th>
            <th className="px-3 py-2">Left</th>
            <th className="px-3 py-2">Remaining</th>
            <th className="px-3 py-2">Attrition %</th>
            <th className="px-3 py-2">Sample Status</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i} className="border-t border-slate-100">
              <td className="px-3 py-1.5 font-medium text-slate-800">{String(r[dimKey])}</td>
              <td className="px-3 py-1.5">{r.total_employees}</td>
              <td className="px-3 py-1.5 text-red-600">{r.employees_left}</td>
              <td className="px-3 py-1.5 text-emerald-700">{r.employees_remaining}</td>
              <td className="px-3 py-1.5 font-semibold">{Number(r.attrition_rate_pct).toFixed(2)}%</td>
              <td className="px-3 py-1.5">
                {r.is_low_sample ? (
                  <span className="rounded bg-amber-100 px-1.5 py-0.5 text-[10px] font-medium text-amber-800">
                    Low n (&lt; 30)
                  </span>
                ) : (
                  <span className="rounded bg-emerald-50 px-1.5 py-0.5 text-[10px] font-medium text-emerald-700">
                    Adequate
                  </span>
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function NumericStatsCard({ title, rows }: { title: string; rows: NumericComparisonRow[] }) {
  if (!rows || rows.length === 0) return null;
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
      <h3 className="mb-3 text-sm font-semibold text-slate-800">{title}</h3>
      <div className="overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead>
            <tr className="border-b border-slate-200 text-slate-500">
              <th className="py-2 pr-3">Attrition</th>
              <th className="py-2 pr-3">n</th>
              <th className="py-2 pr-3">Min</th>
              <th className="py-2 pr-3">Q25</th>
              <th className="py-2 pr-3">Median</th>
              <th className="py-2 pr-3">Mean</th>
              <th className="py-2 pr-3">Q75</th>
              <th className="py-2">Max</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.attrition_group} className="border-b border-slate-100">
                <td className="py-2 pr-3 font-semibold text-slate-800">{r.attrition_group}</td>
                <td className="py-2 pr-3">{r.count}</td>
                <td className="py-2 pr-3">{r.min.toLocaleString()}</td>
                <td className="py-2 pr-3">{r.q25.toLocaleString()}</td>
                <td className="py-2 pr-3 font-semibold text-blue-700">{r.median.toLocaleString()}</td>
                <td className="py-2 pr-3">{r.mean.toLocaleString()}</td>
                <td className="py-2 pr-3">{r.q75.toLocaleString()}</td>
                <td className="py-2">{r.max.toLocaleString()}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function AnalyticsTab({ dashboard }: AnalyticsTabProps) {
  const [subTab, setSubTab] = useState<(typeof SUB_TABS)[number]["id"]>("org");
  const { breakdowns, numeric_comparisons } = dashboard;

  const satOptions = [
    "JobSatisfaction",
    "EnvironmentSatisfaction",
    "WorkLifeBalance",
    "RelationshipSatisfaction",
  ].filter((c) => Boolean(breakdowns[c]));
  const [selectedSat, setSelectedSat] = useState<string>(satOptions[0] || "JobSatisfaction");

  return (
    <div className="space-y-5">
      <WhyLeavingSection dashboard={dashboard} />

      <div className="flex flex-wrap gap-2 rounded-xl border border-slate-200 bg-white p-2 shadow-sm">
        {SUB_TABS.map((t) => (
          <button
            key={t.id}
            type="button"
            onClick={() => setSubTab(t.id)}
            className={`rounded-lg px-3.5 py-2 text-xs font-semibold transition ${
              subTab === t.id
                ? "bg-blue-600 text-white"
                : "text-slate-600 hover:bg-slate-100 hover:text-slate-900"
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {subTab === "org" && (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          <div>
            <AttritionBarChart
              data={breakdowns.Department || []}
              labelKey="Department"
              title="Department-wise Attrition"
            />
            <BreakdownTable rows={breakdowns.Department || []} dimKey="Department" />
          </div>
          <div>
            <AttritionBarChart
              data={breakdowns.JobRole || []}
              labelKey="JobRole"
              title="Job-Role-wise Attrition"
            />
            <BreakdownTable rows={breakdowns.JobRole || []} dimKey="JobRole" />
          </div>
        </div>
      )}

      {subTab === "demo" && (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          <div>
            <AttritionBarChart
              data={breakdowns.AgeGroup || []}
              labelKey="AgeGroup"
              title="Attrition by Age Band"
            />
            <BreakdownTable rows={breakdowns.AgeGroup || []} dimKey="AgeGroup" />
          </div>
          <div>
            <AttritionBarChart
              data={breakdowns.Gender || []}
              labelKey="Gender"
              title="Attrition by Gender"
            />
            <BreakdownTable rows={breakdowns.Gender || []} dimKey="Gender" />
          </div>
        </div>
      )}

      {subTab === "comp" && (
        <div className="space-y-5">
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
            <NumericStatsCard
              title="MonthlyIncome by Attrition (Synthetic Units)"
              rows={numeric_comparisons.MonthlyIncome || []}
            />
            <NumericStatsCard
              title="DistanceFromHome by Attrition (Synthetic Units)"
              rows={numeric_comparisons.DistanceFromHome || []}
            />
          </div>
          {breakdowns.OverTime && (
            <div>
              <AttritionBarChart
                data={breakdowns.OverTime}
                labelKey="OverTime"
                title="OverTime vs Attrition"
              />
              <BreakdownTable rows={breakdowns.OverTime} dimKey="OverTime" />
            </div>
          )}
        </div>
      )}

      {subTab === "sat" && (
        <div className="space-y-4">
          {satOptions.length > 0 ? (
            <>
              <div className="flex flex-wrap gap-2">
                {satOptions.map((col) => (
                  <button
                    key={col}
                    type="button"
                    onClick={() => setSelectedSat(col)}
                    className={`rounded-full px-3 py-1.5 text-xs font-semibold transition ${
                      selectedSat === col
                        ? "bg-slate-900 text-white"
                        : "border border-slate-300 bg-white text-slate-700 hover:bg-slate-100"
                    }`}
                  >
                    {col}
                  </button>
                ))}
              </div>
              <AttritionBarChart
                data={breakdowns[selectedSat] || []}
                labelKey={selectedSat}
                title={`Attrition Rate by ${selectedSat}`}
              />
              <BreakdownTable rows={breakdowns[selectedSat] || []} dimKey={selectedSat} />
            </>
          ) : (
            <div className="rounded-xl border border-slate-200 bg-white p-6 text-sm text-slate-500">
              No satisfaction columns detected in this dataset.
            </div>
          )}
        </div>
      )}

      {subTab === "tenure" && (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          <div>
            <AttritionBarChart
              data={breakdowns.TenureBand || []}
              labelKey="TenureBand"
              title="Attrition by Company Tenure Band"
            />
            <BreakdownTable rows={breakdowns.TenureBand || []} dimKey="TenureBand" />
          </div>
          <NumericStatsCard
            title="TotalWorkingYears by Attrition"
            rows={numeric_comparisons.TotalWorkingYears || []}
          />
        </div>
      )}
    </div>
  );
}
