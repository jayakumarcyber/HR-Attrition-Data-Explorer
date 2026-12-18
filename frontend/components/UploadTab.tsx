"use client";

import { useState } from "react";
import { Database, FileSpreadsheet, UploadCloud } from "lucide-react";
import type { DatasetPayload } from "@/lib/types";

interface UploadTabProps {
  dataset: DatasetPayload;
  onUploadFile: (file: File) => Promise<void>;
  onReloadSample: () => Promise<void>;
}

export function UploadTab({ dataset, onUploadFile, onReloadSample }: UploadTabProps) {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);

  const handleUpload = async () => {
    if (!selectedFile) return;
    setBusy(true);
    setError(null);
    setStatusMsg(null);
    try {
      await onUploadFile(selectedFile);
      setStatusMsg(`Loaded '${selectedFile.name}' successfully (raw copy saved in data/raw/uploads/).`);
      setSelectedFile(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Upload failed.");
    } finally {
      setBusy(false);
    }
  };

  const handleReload = async () => {
    setBusy(true);
    setError(null);
    setStatusMsg(null);
    try {
      await onReloadSample();
      setStatusMsg("Reloaded bundled synthetic dataset (hr_attrition_raw.csv).");
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to reload sample dataset.");
    } finally {
      setBusy(false);
    }
  };

  const previewCols = dataset.masked_preview.length > 0 ? Object.keys(dataset.masked_preview[0]) : [];

  return (
    <div className="space-y-5">
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm lg:col-span-2">
          <h3 className="flex items-center gap-2 text-base font-semibold text-slate-900">
            <UploadCloud className="h-5 w-5 text-blue-600" />
            Upload HR Dataset (CSV or Excel)
          </h3>
          <p className="mt-1 text-xs text-slate-500">
            Uploaded files are validated and preserved read-only under <code>data/raw/uploads/</code>. Original
            raw files are never overwritten.
          </p>
          <div className="mt-4 flex flex-wrap items-center gap-3">
            <input
              type="file"
              accept=".csv,.xlsx,.xls"
              onChange={(e) => setSelectedFile(e.target.files?.[0] ?? null)}
              className="block rounded-lg border border-slate-300 bg-slate-50 px-3 py-2 text-xs text-slate-700"
            />
            <button
              type="button"
              disabled={!selectedFile || busy}
              onClick={handleUpload}
              className="rounded-lg bg-blue-600 px-4 py-2 text-sm font-medium text-white hover:bg-blue-700 disabled:opacity-50"
            >
              {busy ? "Validating..." : "Validate & Load File"}
            </button>
          </div>
          {error && <p className="mt-3 rounded-lg bg-red-50 px-3 py-2 text-xs text-red-700">{error}</p>}
          {statusMsg && (
            <p className="mt-3 rounded-lg bg-emerald-50 px-3 py-2 text-xs text-emerald-700">{statusMsg}</p>
          )}
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <h3 className="flex items-center gap-2 text-base font-semibold text-slate-900">
            <Database className="h-5 w-5 text-slate-700" />
            Bundled Dataset
          </h3>
          <p className="mt-1 text-xs text-slate-500">
            Reset to the verified 1,200-row synthetic HR turnover dataset at any time.
          </p>
          <button
            type="button"
            disabled={busy}
            onClick={handleReload}
            className="mt-4 w-full rounded-lg border border-slate-300 bg-slate-50 px-4 py-2 text-sm font-medium text-slate-800 hover:bg-slate-100 disabled:opacity-50"
          >
            Reload Bundled Dataset
          </button>
        </div>
      </div>

      {/* Metadata Strip */}
      <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="text-xs text-slate-500">Filename</div>
          <div className="mt-1 truncate font-mono text-sm font-semibold text-slate-900">
            {dataset.metadata?.filename}
          </div>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="text-xs text-slate-500">Format</div>
          <div className="mt-1 text-sm font-semibold text-slate-900">{dataset.metadata?.file_type}</div>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="text-xs text-slate-500">File Size</div>
          <div className="mt-1 text-sm font-semibold text-slate-900">
            {dataset.metadata?.file_size_kb.toFixed(1)} KB
          </div>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="text-xs text-slate-500">Dimensions</div>
          <div className="mt-1 text-sm font-semibold text-slate-900">
            {dataset.active_profile.rows.toLocaleString()} × {dataset.active_profile.columns}
          </div>
        </div>
      </div>

      {/* Masked Preview */}
      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-900">
            <FileSpreadsheet className="h-4 w-4 text-blue-600" />
            Privacy-Safe Preview (Identifiers Masked)
          </h3>
          <span className="text-xs text-slate-500">
            Target: <code>{dataset.target_col}</code> • Excluded IDs:{" "}
            <code>{dataset.active_profile.identifier_cols.join(", ") || "None"}</code>
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                {previewCols.slice(0, 10).map((col) => (
                  <th key={col} className="whitespace-nowrap px-3 py-2 font-semibold">
                    {col}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {dataset.masked_preview.map((row, idx) => (
                <tr key={idx} className="border-b border-slate-100">
                  {previewCols.slice(0, 10).map((col) => (
                    <td key={col} className="whitespace-nowrap px-3 py-2 text-slate-700">
                      {row[col] === null || row[col] === undefined ? (
                        <span className="rounded bg-amber-100 px-1.5 py-0.5 text-[10px] text-amber-800">
                          NULL
                        </span>
                      ) : (
                        String(row[col])
                      )}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
