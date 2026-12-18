"use client";

import { useEffect, useState } from "react";
import { RotateCcw, SlidersHorizontal } from "lucide-react";
import type { DashboardPayload, FilterSpec } from "@/lib/types";

interface FilterSidebarProps {
  dashboard: DashboardPayload | null;
  filterSpec: FilterSpec;
  onChange: (next: FilterSpec) => void;
  onReset: () => void;
}

export function FilterSidebar({ dashboard, filterSpec, onChange, onReset }: FilterSidebarProps) {
  const [draftNums, setDraftNums] = useState<Record<string, [string, string]>>({});

  useEffect(() => {
    setDraftNums({});
  }, [filterSpec.numeric_ranges]);

  if (!dashboard) return null;

  const catEntries = Object.entries(dashboard.filter_options.categorical).slice(0, 6);
  const numEntries = Object.entries(dashboard.filter_options.numeric).slice(0, 3);

  const toggleCatValue = (col: string, option: string, allOptions: string[]) => {
    const current = filterSpec.categorical_filters[col] ?? allOptions;
    const exists = current.includes(option);
    const nextVals = exists ? current.filter((v) => v !== option) : [...current, option];
    const nextCat = { ...filterSpec.categorical_filters };
    if (nextVals.length === allOptions.length) {
      delete nextCat[col];
    } else {
      nextCat[col] = nextVals;
    }
    onChange({ ...filterSpec, categorical_filters: nextCat });
  };

  const updateNumBound = (col: string, idx: 0 | 1, rawVal: string, baseMin: number, baseMax: number) => {
    const current = filterSpec.numeric_ranges[col] ?? [baseMin, baseMax];
    const currentDraft: [string, string] = draftNums[col] ?? [String(current[0]), String(current[1])];
    const nextDraft: [string, string] = idx === 0 ? [rawVal, currentDraft[1]] : [currentDraft[0], rawVal];
    setDraftNums((prev) => ({ ...prev, [col]: nextDraft }));

    if (rawVal.trim() === "") return;
    const parsed = Number(rawVal);
    if (Number.isNaN(parsed)) return;

    const nextRange: [number, number] = idx === 0 ? [parsed, current[1]] : [current[0], parsed];
    if (nextRange[0] > nextRange[1]) return;

    const nextNum = { ...filterSpec.numeric_ranges };
    if (nextRange[0] <= baseMin && nextRange[1] >= baseMax) {
      delete nextNum[col];
    } else {
      nextNum[col] = nextRange;
    }
    onChange({ ...filterSpec, numeric_ranges: nextNum });
  };

  const activeCount =
    Object.keys(filterSpec.categorical_filters).length + Object.keys(filterSpec.numeric_ranges).length;

  return (
    <div className="mt-5 border-t border-slate-200 pt-4">
      <div className="mb-3 flex items-center justify-between">
        <div className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-600">
          <SlidersHorizontal className="h-3.5 w-3.5" />
          <span>Filters</span>
          {activeCount > 0 && (
            <span className="rounded-full bg-blue-100 px-1.5 py-0.5 text-[10px] font-bold text-blue-700">
              {activeCount}
            </span>
          )}
        </div>
        <button
          type="button"
          onClick={onReset}
          className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs font-medium text-slate-600 hover:bg-slate-100 hover:text-slate-900"
        >
          <RotateCcw className="h-3 w-3" />
          Reset
        </button>
      </div>

      <div className="space-y-2.5">
        {catEntries.map(([col, options]) => {
          const selected = filterSpec.categorical_filters[col] ?? options;
          return (
            <div key={col} className="rounded-xl border border-slate-200 bg-white p-2.5 shadow-2xs">
              <div className="mb-1.5 flex items-center justify-between">
                <span className="text-xs font-semibold text-slate-700">{col}</span>
                <span className="text-[11px] text-slate-500">
                  {selected.length}/{options.length}
                </span>
              </div>
              <div className="flex max-h-28 flex-wrap gap-1 overflow-y-auto">
                {options.map((opt) => {
                  const active = selected.includes(opt);
                  return (
                    <button
                      key={opt}
                      type="button"
                      onClick={() => toggleCatValue(col, opt, options)}
                      className={`rounded px-2 py-0.5 text-[11px] font-medium transition ${
                        active
                          ? "bg-blue-600 text-white"
                          : "border border-slate-300 bg-white text-slate-600 hover:bg-slate-100"
                      }`}
                    >
                      {opt}
                    </button>
                  );
                })}
              </div>
            </div>
          );
        })}

        {numEntries.map(([col, bounds]) => {
          const current = filterSpec.numeric_ranges[col] ?? [bounds.min, bounds.max];
          const draft = draftNums[col] ?? [String(current[0]), String(current[1])];
          return (
            <div key={col} className="rounded-xl border border-slate-200 bg-white p-2.5 shadow-2xs">
              <div className="mb-1.5 text-xs font-semibold text-slate-700">{col}</div>
              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="block text-[10px] text-slate-500">Min ({bounds.min})</label>
                  <input
                    type="number"
                    value={draft[0]}
                    min={bounds.min}
                    max={bounds.max}
                    onChange={(e) => updateNumBound(col, 0, e.target.value, bounds.min, bounds.max)}
                    onBlur={() => setDraftNums((prev) => { const copy = { ...prev }; delete copy[col]; return copy; })}
                    className="mt-0.5 w-full rounded border border-slate-300 bg-white px-2 py-1 text-xs text-slate-800"
                  />
                </div>
                <div>
                  <label className="block text-[10px] text-slate-500">Max ({bounds.max})</label>
                  <input
                    type="number"
                    value={draft[1]}
                    min={bounds.min}
                    max={bounds.max}
                    onChange={(e) => updateNumBound(col, 1, e.target.value, bounds.min, bounds.max)}
                    onBlur={() => setDraftNums((prev) => { const copy = { ...prev }; delete copy[col]; return copy; })}
                    className="mt-0.5 w-full rounded border border-slate-300 bg-white px-2 py-1 text-xs text-slate-800"
                  />
                </div>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
