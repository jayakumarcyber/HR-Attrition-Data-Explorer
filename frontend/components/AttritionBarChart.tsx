"use client";

import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { GroupBreakdownRow } from "@/lib/types";

interface AttritionBarChartProps {
  data: GroupBreakdownRow[];
  labelKey: string;
  title: string;
  height?: number;
}

export function AttritionBarChart({ data, labelKey, title, height = 270 }: AttritionBarChartProps) {
  if (!data || data.length === 0) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
        <h3 className="mb-2 text-sm font-semibold text-slate-800">{title}</h3>
        <div className="flex h-52 items-center justify-center text-sm text-slate-400">
          No matching records for current filter scope.
        </div>
      </div>
    );
  }

  const chartData = data.map((row) => ({
    label: String(row[labelKey] ?? "Unknown"),
    rate: Number(row.attrition_rate_pct),
    total: Number(row.total_employees),
    left: Number(row.employees_left),
    lowSample: Boolean(row.is_low_sample),
  }));

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
      <div className="mb-3 flex items-center justify-between">
        <h3 className="text-sm font-semibold text-slate-800">{title}</h3>
        <div className="flex items-center gap-3 text-[11px] text-slate-500">
          <span className="inline-flex items-center gap-1">
            <span className="h-2.5 w-2.5 rounded-sm bg-blue-600" /> n ≥ 30
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="h-2.5 w-2.5 rounded-sm bg-amber-500" /> Low sample (n &lt; 30)
          </span>
        </div>
      </div>
      <div style={{ width: "100%", height }}>
        <ResponsiveContainer>
          <BarChart data={chartData} margin={{ top: 10, right: 16, left: 0, bottom: 20 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
            <XAxis
              dataKey="label"
              tick={{ fontSize: 11, fill: "#475569" }}
              interval={0}
              angle={chartData.length > 5 ? -18 : 0}
              textAnchor={chartData.length > 5 ? "end" : "middle"}
            />
            <YAxis unit="%" tick={{ fontSize: 11, fill: "#475569" }} />
            <Tooltip
              formatter={(value, _name, item) => [
                `${value}% (${item.payload.left}/${item.payload.total} employees)`,
                "Attrition Rate",
              ]}
            />
            <Bar dataKey="rate" radius={[6, 6, 0, 0]}>
              {chartData.map((entry, idx) => (
                <Cell key={`${entry.label}-${idx}`} fill={entry.lowSample ? "#f59e0b" : "#2563eb"} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
