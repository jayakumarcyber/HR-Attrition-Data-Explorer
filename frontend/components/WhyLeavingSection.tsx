"use client";

import type { CategoricalDriverItem, DashboardPayload, GroupBreakdownRow } from "@/lib/types";

interface WhyLeavingSectionProps {
  dashboard: DashboardPayload;
}

const PRIORITY_FACTORS = ["OverTime", "Department", "JobRole", "WorkLifeBalance"] as const;

interface FindingBullet {
  label: string;
  text: string;
}

function formatDriverBullet(driver: CategoricalDriverItem): FindingBullet {
  const rate = `${driver.highest_rate_pct.toFixed(2)}%`;
  const lowNote = driver.is_low_sample ? ` (${driver.highest_total} employees)` : "";

  if (driver.dimension === "OverTime") {
    return {
      label: "Overtime",
      text:
        driver.highest_group.toLowerCase() === "yes"
          ? `Employees working overtime have ${rate} attrition${lowNote}.`
          : `Employees with overtime '${driver.highest_group}' have ${rate} attrition${lowNote}.`,
    };
  }
  if (driver.dimension === "Department") {
    return {
      label: "Department",
      text: `${driver.highest_group} has the highest attrition at ${rate}${lowNote}.`,
    };
  }
  if (driver.dimension === "JobRole") {
    return {
      label: "Job Role",
      text: `${driver.highest_group} has ${rate} attrition${lowNote}.`,
    };
  }
  if (driver.dimension === "WorkLifeBalance") {
    return {
      label: "Work-Life Balance",
      text: `Employees with a score of ${driver.highest_group} have ${rate} attrition${lowNote}.`,
    };
  }
  return {
    label: driver.dimension,
    text: `${driver.highest_group} has ${rate} attrition${lowNote}.`,
  };
}

function buildDriverFromBreakdown(
  dim: string,
  rows: GroupBreakdownRow[] | undefined,
  overallRate: number
): CategoricalDriverItem | null {
  if (!rows || rows.length === 0) return null;
  const eligible = rows.filter((r) => !r.suppressed_for_ai);
  if (eligible.length < 2) return null;
  const top = eligible[0];
  const low = eligible[eligible.length - 1];
  const topRate = Number(top.attrition_rate_pct);
  const lowRate = Number(low.attrition_rate_pct);
  if (topRate <= 0 || topRate - lowRate <= 0) return null;
  return {
    dimension: dim,
    highest_group: String(top[dim]),
    highest_rate_pct: topRate,
    highest_left: Number(top.employees_left),
    highest_total: Number(top.total_employees),
    lowest_group: String(low[dim]),
    lowest_rate_pct: lowRate,
    spread_pp: Number((topRate - lowRate).toFixed(2)),
    delta_vs_scope_pp: Number((topRate - overallRate).toFixed(2)),
    is_low_sample: Boolean(top.is_low_sample),
  };
}

export function WhyLeavingSection({ dashboard }: WhyLeavingSectionProps) {
  const { kpis, breakdowns, top_drivers } = dashboard;
  const allDrivers = top_drivers?.categorical_drivers || [];
  const hasReasonCol = Boolean(top_drivers?.has_resignation_reason_col);

  // Pick up to the 4 clearest findings dynamically from active filtered data
  const driverMap = new Map<string, CategoricalDriverItem>(
    allDrivers.map((d) => [d.dimension, d])
  );
  for (const dim of PRIORITY_FACTORS) {
    if (!driverMap.has(dim)) {
      const fallback = buildDriverFromBreakdown(dim, breakdowns[dim], kpis.attrition_rate_pct);
      if (fallback) driverMap.set(dim, fallback);
    }
  }

  const orderedDims = Array.from(
    new Set([
      ...PRIORITY_FACTORS.filter((d) => driverMap.has(d)),
      ...allDrivers.map((d) => d.dimension),
    ])
  ).slice(0, 4);

  const keyFindings = orderedDims.map((dim) => formatDriverBullet(driverMap.get(dim)!));

  // Build concise plain-English explanation bullets from active findings
  const explanationBullets: string[] = [];
  const otDriver = driverMap.get("OverTime");
  if (otDriver && otDriver.highest_group.toLowerCase() === "yes" && otDriver.delta_vs_scope_pp > 0) {
    explanationBullets.push("Employees working overtime show higher attrition.");
  }
  const wlbDriver = driverMap.get("WorkLifeBalance");
  if (wlbDriver && (wlbDriver.highest_group === "1" || wlbDriver.highest_group === "2") && wlbDriver.delta_vs_scope_pp > 0) {
    explanationBullets.push("Poor work-life balance is linked to higher attrition.");
  }
  if (explanationBullets.length === 0 && orderedDims.length > 0) {
    const topDim = driverMap.get(orderedDims[0])!;
    explanationBullets.push(
      `${topDim.dimension} (${topDim.highest_group}) shows the highest attrition rate in this view.`
    );
  }
  if (!hasReasonCol) {
    explanationBullets.push("These are observed patterns, not confirmed reasons for leaving.");
  }

  return (
    <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h3 className="text-base font-bold text-slate-900">Why Are Employees Leaving?</h3>
        <span className="text-xs text-slate-500">
          {kpis.total_employees.toLocaleString()} employees • {kpis.attrition_rate_pct.toFixed(2)}% attrition
        </span>
      </div>

      {kpis.total_employees === 0 ? (
        <p className="mt-3 text-xs text-slate-500">No employees match the selected filters.</p>
      ) : keyFindings.length === 0 ? (
        <p className="mt-3 text-xs text-slate-500">
          Not enough data in this selection to highlight group differences.
        </p>
      ) : (
        <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2">
          {/* 4 Most Important Findings */}
          <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-4">
            <h4 className="text-xs font-bold uppercase tracking-wide text-slate-700">Key Findings</h4>
            <ul className="mt-2.5 space-y-2 text-sm text-slate-800">
              {keyFindings.map((item) => (
                <li key={item.label} className="leading-snug">
                  <strong className="text-slate-900">{item.label}:</strong> {item.text}
                </li>
              ))}
            </ul>
          </div>

          {/* Simple Explanation & Note */}
          <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-4">
            <h4 className="text-xs font-bold uppercase tracking-wide text-slate-700">
              Main Reason / Explanation
            </h4>
            <ul className="mt-2.5 space-y-2 text-sm text-slate-800">
              {explanationBullets.map((line, i) => (
                <li key={i} className="leading-snug">
                  • {line}
                </li>
              ))}
            </ul>
          </div>
        </div>
      )}
    </section>
  );
}
