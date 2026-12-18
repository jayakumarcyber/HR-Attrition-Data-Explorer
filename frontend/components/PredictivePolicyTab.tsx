"use client";

import { useState } from "react";
import { BookOpen, Cpu, Search, Trash2, UploadCloud } from "lucide-react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { MLTrainingReport, PolicyChunk, PolicyIndexStatus } from "@/lib/types";

interface PredictivePolicyTabProps {
  mlReport: MLTrainingReport | null;
  ragStatus: PolicyIndexStatus | null;
  onTrainML: () => Promise<void>;
  onUploadPolicies: (files: File[]) => Promise<void>;
  onQueryPolicy: (query: string) => Promise<PolicyChunk[]>;
  onClearPolicy: () => Promise<void>;
}

export function PredictivePolicyTab({
  mlReport,
  ragStatus,
  onTrainML,
  onUploadPolicies,
  onQueryPolicy,
  onClearPolicy,
}: PredictivePolicyTabProps) {
  const [training, setTraining] = useState(false);
  const [mlErr, setMlErr] = useState<string | null>(null);
  const [featureChartModel, setFeatureChartModel] = useState<"lr" | "rf">("lr");

  const [policyFiles, setPolicyFiles] = useState<File[]>([]);
  const [ragBusy, setRagBusy] = useState(false);
  const [ragQuery, setRagQuery] = useState("");
  const [ragHits, setRagHits] = useState<PolicyChunk[]>([]);
  const [ragErr, setRagErr] = useState<string | null>(null);

  const handleTrain = async () => {
    setTraining(true);
    setMlErr(null);
    try {
      await onTrainML();
    } catch (e) {
      setMlErr(e instanceof Error ? e.message : "ML training failed.");
    } finally {
      setTraining(false);
    }
  };

  const handlePolicyUpload = async () => {
    if (policyFiles.length === 0) return;
    setRagBusy(true);
    setRagErr(null);
    try {
      await onUploadPolicies(policyFiles);
      setPolicyFiles([]);
    } catch (e) {
      setRagErr(e instanceof Error ? e.message : "Policy upload failed.");
    } finally {
      setRagBusy(false);
    }
  };

  const handlePolicySearch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!ragQuery.trim()) return;
    setRagBusy(true);
    setRagErr(null);
    try {
      const hits = await onQueryPolicy(ragQuery.trim());
      setRagHits(hits);
    } catch (e2) {
      setRagErr(e2 instanceof Error ? e2.message : "Policy query failed.");
    } finally {
      setRagBusy(false);
    }
  };

  const lrFeatures = mlReport?.models.find((m) => m.model_name === "Logistic Regression")?.top_features || [];
  const rfFeatures = mlReport?.models.find((m) => m.model_name === "Random Forest")?.top_features || [];
  const activeFeatures = featureChartModel === "rf" && rfFeatures.length > 0 ? rfFeatures : lrFeatures;

  return (
    <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
      {/* P2 ML Section */}
      <div className="space-y-4 rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="flex items-center gap-2 text-base font-semibold text-slate-900">
              <Cpu className="h-5 w-5 text-indigo-600" />
              P2 Experimental Models (Logistic Regression, Random Forest &amp; Baseline)
            </h3>
            <p className="mt-0.5 text-xs text-slate-500">
              Experimental predictions on synthetic data. Stratified 80/20 split, train-only preprocessing &amp; threshold tuning, zero target/ID leakage.
            </p>
          </div>
          <button
            type="button"
            disabled={training}
            onClick={handleTrain}
            className="rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
          >
            {training ? "Training..." : "Train & Evaluate Models"}
          </button>
        </div>

        {mlErr && <p className="rounded-lg bg-red-50 px-3 py-2 text-xs text-red-700">{mlErr}</p>}

        {mlReport ? (
          <div className="space-y-4">
            <div className="rounded-lg border border-amber-200 bg-amber-50/70 p-3 text-xs text-amber-950 space-y-1">
              <div className="font-semibold">
                Experimental Model Predictions (Synthetic Data • Associative Only, Non-Causal)
              </div>
              {mlReport.caveats.map((c, i) => (
                <div key={i}>• {c}</div>
              ))}
              {mlReport.imbalance_strategy && (
                <div className="pt-1 text-[11px] text-amber-900">
                  <strong>Imbalance Strategy:</strong> {mlReport.imbalance_strategy}
                </div>
              )}
              {mlReport.threshold_tuning_note && (
                <div className="text-[11px] text-amber-900">
                  <strong>Threshold Tuning:</strong> {mlReport.threshold_tuning_note}
                </div>
              )}
              <div className="text-[11px] text-amber-900">
                <strong>Excluded from Features ({mlReport.excluded_cols.length}):</strong>{" "}
                {mlReport.excluded_cols.join(", ")}
              </div>
            </div>

            <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
              {mlReport.models.map((m) => (
                <div
                  key={m.model_name}
                  className={`rounded-lg border p-3.5 ${
                    m.is_baseline
                      ? "border-slate-300 bg-slate-100/80"
                      : "border-slate-200 bg-slate-50"
                  }`}
                >
                  <div className="flex items-center justify-between gap-1">
                    <div className="text-xs font-bold text-slate-900">{m.model_name}</div>
                    <span className="rounded bg-white px-1.5 py-0.5 text-[10px] font-medium text-slate-600 border border-slate-200">
                      thr {(m.decision_threshold ?? 0.5).toFixed(2)}
                    </span>
                  </div>
                  <div className="mt-2 grid grid-cols-2 gap-1.5 text-[11px]">
                    <div>
                      ROC-AUC: <strong className="text-indigo-700">{m.roc_auc.toFixed(3)}</strong>
                    </div>
                    <div>
                      PR-AUC: <strong className="text-indigo-700">{(m.pr_auc ?? 0).toFixed(3)}</strong>
                    </div>
                    <div>
                      F1 Score: <strong>{m.f1.toFixed(3)}</strong>
                    </div>
                    <div>
                      Accuracy: <strong>{(m.accuracy * 100).toFixed(1)}%</strong>
                    </div>
                    <div>
                      Precision: <strong>{m.precision.toFixed(3)}</strong>
                    </div>
                    <div>
                      Recall: <strong>{m.recall.toFixed(3)}</strong>
                    </div>
                  </div>
                  <div className="mt-2.5 rounded border border-slate-200 bg-white px-2 py-1.5 text-[10px] text-slate-600">
                    <div className="font-semibold text-slate-700">Confusion Matrix (n={m.test_rows})</div>
                    <div className="mt-0.5 grid grid-cols-2 gap-x-2">
                      <span>TP: <strong>{m.confusion_matrix.tp ?? 0}</strong></span>
                      <span>FP: <strong>{m.confusion_matrix.fp ?? 0}</strong></span>
                      <span>FN: <strong>{m.confusion_matrix.fn ?? 0}</strong></span>
                      <span>TN: <strong>{m.confusion_matrix.tn ?? 0}</strong></span>
                    </div>
                  </div>
                </div>
              ))}
            </div>

            {activeFeatures.length > 0 && (
              <div>
                <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                  <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-600">
                    Valid Input Feature Associations (Non-Causal)
                  </h4>
                  <div className="inline-flex rounded-lg border border-slate-200 bg-slate-100 p-0.5 text-[11px]">
                    <button
                      type="button"
                      onClick={() => setFeatureChartModel("lr")}
                      className={`rounded-md px-2 py-0.5 font-medium ${
                        featureChartModel === "lr" ? "bg-white text-indigo-700 shadow-xs" : "text-slate-600"
                      }`}
                    >
                      Logistic Regression
                    </button>
                    <button
                      type="button"
                      onClick={() => setFeatureChartModel("rf")}
                      className={`rounded-md px-2 py-0.5 font-medium ${
                        featureChartModel === "rf" ? "bg-white text-indigo-700 shadow-xs" : "text-slate-600"
                      }`}
                    >
                      Random Forest
                    </button>
                  </div>
                </div>
                <div className="h-60 w-full">
                  <ResponsiveContainer>
                    <BarChart
                      data={activeFeatures}
                      layout="vertical"
                      margin={{ top: 5, right: 20, left: 20, bottom: 5 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis type="number" tick={{ fontSize: 11 }} />
                      <YAxis dataKey="feature" type="category" width={160} tick={{ fontSize: 10 }} />
                      <Tooltip />
                      <Bar dataKey="importance" fill="#4f46e5" radius={[0, 4, 4, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            )}

            {mlReport.segment_risk_summary.length > 0 && (
              <div className="overflow-x-auto rounded-lg border border-slate-200">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-50 text-slate-600">
                    <tr>
                      <th className="px-3 py-2">Holdout Segment</th>
                      <th className="px-3 py-2">Test n</th>
                      <th className="px-3 py-2">Actual %</th>
                      <th className="px-3 py-2">LogReg Risk %</th>
                      <th className="px-3 py-2">RF Risk %</th>
                    </tr>
                  </thead>
                  <tbody>
                    {mlReport.segment_risk_summary.map((s) => (
                      <tr key={s.segment} className="border-t border-slate-100">
                        <td className="px-3 py-1.5 font-medium">{s.segment}</td>
                        <td className="px-3 py-1.5">{s.test_n}</td>
                        <td className="px-3 py-1.5">{s.actual_rate_pct}%</td>
                        <td className="px-3 py-1.5 text-indigo-700">{s.lr_pred_risk_pct}%</td>
                        <td className="px-3 py-1.5 text-indigo-700">{s.rf_pred_risk_pct}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        ) : (
          <div className="rounded-lg border border-dashed border-slate-300 p-8 text-center text-xs text-slate-500">
            Click <strong>Train &amp; Evaluate Models</strong> to build Logistic Regression &amp; Random Forest
            baselines on the active dataset.
          </div>
        )}
      </div>

      {/* P2 HR Policy RAG Section */}
      <div className="space-y-4 rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="flex items-center gap-2 text-base font-semibold text-slate-900">
              <BookOpen className="h-5 w-5 text-sky-600" />
              P2 HR Policy Document RAG
            </h3>
            <p className="mt-0.5 text-xs text-slate-500">
              Used strictly for HR policy PDFs/Markdown/Text (never replaces Pandas for CSV math).
            </p>
          </div>
          {ragStatus && ragStatus.total_chunks > 0 && (
            <button
              type="button"
              onClick={onClearPolicy}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-300 px-3 py-1.5 text-xs text-slate-700 hover:bg-slate-50"
            >
              <Trash2 className="h-3.5 w-3.5" /> Clear Index
            </button>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2 rounded-lg border border-slate-200 bg-slate-50 p-3">
          <input
            type="file"
            multiple
            accept=".pdf,.md,.txt"
            onChange={(e) => setPolicyFiles(Array.from(e.target.files || []))}
            className="flex-1 text-xs text-slate-700"
          />
          <button
            type="button"
            disabled={ragBusy || policyFiles.length === 0}
            onClick={handlePolicyUpload}
            className="inline-flex items-center gap-1.5 rounded-lg bg-sky-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-sky-700 disabled:opacity-50"
          >
            <UploadCloud className="h-4 w-4" />
            Index Policy Docs
          </button>
        </div>

        {ragStatus && (
          <div className="text-xs text-slate-600">
            Indexed Documents:{" "}
            <strong>{ragStatus.documents.length > 0 ? ragStatus.documents.join(", ") : "None"}</strong> (
            {ragStatus.total_chunks} chunks)
          </div>
        )}

        <form onSubmit={handlePolicySearch} className="flex gap-2">
          <input
            type="text"
            value={ragQuery}
            onChange={(e) => setRagQuery(e.target.value)}
            placeholder="Search indexed HR policies (e.g., overtime compensation, exit interview)..."
            className="flex-1 rounded-lg border border-slate-300 px-3 py-2 text-xs text-slate-900"
          />
          <button
            type="submit"
            disabled={ragBusy || !ragQuery.trim()}
            className="inline-flex items-center gap-1 rounded-lg bg-slate-900 px-3 py-2 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-50"
          >
            <Search className="h-3.5 w-3.5" /> Search
          </button>
        </form>
        {ragErr && <p className="text-xs text-red-600">{ragErr}</p>}

        {ragHits.length > 0 && (
          <div className="space-y-2">
            {ragHits.map((hit) => (
              <div key={hit.chunk_id} className="rounded-lg border border-sky-200 bg-sky-50/50 p-3 text-xs">
                <div className="mb-1 font-semibold text-sky-900">
                  {hit.chunk_id} • {hit.source_file} (p.{hit.page_number}) • score={hit.score.toFixed(2)}
                </div>
                <p className="text-slate-700">{hit.excerpt}</p>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
