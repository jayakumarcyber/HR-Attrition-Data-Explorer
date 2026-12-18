"use client";

import { useState } from "react";
import { Bot, RotateCcw, Send, User } from "lucide-react";
import { formatSimpleChatMessage } from "@/lib/formatSimpleAnswer";
import type { ChatMessage, HealthPayload } from "@/lib/types";

interface AssistantTabProps {
  health: HealthPayload | null;
  filteredRows: number;
  totalRows: number;
  targetCol: string;
  threadId: string;
  messages: ChatMessage[];
  hasML: boolean;
  hasPolicyDocs: boolean;
  onAsk: (question: string, useMultiAgent: boolean) => Promise<void>;
  onResetChat: () => Promise<void>;
}

const PRESET_QUESTIONS = [
  "Which department has the highest attrition?",
  "How does overtime relate to attrition?",
  "Why are employees leaving?",
  "Compare salary for employees who left vs stayed",
];

export function AssistantTab({
  filteredRows,
  totalRows,
  targetCol,
  messages,
  onAsk,
  onResetChat,
}: AssistantTabProps) {
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const submitQuestion = async (q: string) => {
    if (!q.trim()) return;
    setBusy(true);
    setErr(null);
    try {
      await onAsk(q.trim(), true);
      setQuestion("");
    } catch (e) {
      setErr(e instanceof Error ? e.message : "Could not get an answer. Please try again.");
    } finally {
      setBusy(false);
    }
  };

  const handleReset = async () => {
    setBusy(true);
    setErr(null);
    try {
      await onResetChat();
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-4">
      {/* Clean Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white px-4 py-3 shadow-xs">
        <div>
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-900">
            <Bot className="h-4 w-4 text-blue-600" />
            <span>AI Insight Assistant</span>
          </div>
          <p className="mt-0.5 text-xs text-slate-500">
            Showing answers for <strong>{filteredRows.toLocaleString()}</strong> of{" "}
            {totalRows.toLocaleString()} employees
            {targetCol !== "Attrition" ? ` • Target: ${targetCol}` : ""}
          </p>
        </div>

        <button
          type="button"
          disabled={busy}
          onClick={handleReset}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-50 disabled:opacity-50"
        >
          <RotateCcw className="h-3.5 w-3.5" />
          New Chat
        </button>
      </div>

      {/* Simple Chat Window */}
      <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
        {messages.length === 0 ? (
          <div className="rounded-lg border border-dashed border-slate-200 bg-slate-50/60 p-8 text-center">
            <Bot className="mx-auto mb-2 h-6 w-6 text-blue-600" />
            <p className="text-sm font-medium text-slate-800">
              Ask a question about your HR data in simple words
            </p>
            <p className="mt-1 text-xs text-slate-500">
              Supports English, Thanglish, and Tamil. Answers stay short, clear, and based on your dataset.
            </p>
          </div>
        ) : (
          <div className="max-h-[520px] space-y-4 overflow-y-auto pr-1">
            {messages.map((msg, idx) => {
              if (msg.role === "user") {
                return (
                  <div key={idx} className="flex justify-end">
                    <div className="max-w-xl rounded-2xl rounded-tr-sm bg-blue-600 px-4 py-2.5 text-sm text-white shadow-xs">
                      <div className="mb-0.5 flex items-center gap-1 text-[10px] font-medium text-blue-100">
                        <User className="h-3 w-3" /> You
                      </div>
                      <p className="leading-relaxed">{msg.content}</p>
                    </div>
                  </div>
                );
              }

              const prevUserMsg =
                idx > 0 && messages[idx - 1]?.role === "user" ? messages[idx - 1].content : "";
              const { mainText, bullets, explanationText, noteText } = formatSimpleChatMessage(
                msg,
                prevUserMsg
              );

              return (
                <div key={idx} className="flex justify-start">
                  <div className="max-w-2xl space-y-2 rounded-2xl rounded-tl-sm border border-slate-200 bg-slate-50 px-4 py-3">
                    <div className="flex items-center gap-1.5 text-[11px] font-semibold text-slate-500">
                      <Bot className="h-3.5 w-3.5 text-blue-600" />
                      <span>Assistant</span>
                    </div>
                    <p
                      className={`leading-relaxed text-slate-900 ${
                        bullets && bullets.length > 0 ? "text-xs font-bold uppercase tracking-wide text-slate-700" : "text-sm"
                      }`}
                    >
                      {mainText}
                    </p>
                    {bullets && bullets.length > 0 && (
                      <ul className="space-y-1 text-sm text-slate-800">
                        {bullets.map((b, bi) => (
                          <li key={bi}>• {b}</li>
                        ))}
                      </ul>
                    )}
                    {explanationText && (
                      <p className="text-xs leading-relaxed text-slate-700">
                        <strong className="text-slate-900">Simple Explanation:</strong> {explanationText}
                      </p>
                    )}
                    {noteText && (
                      <p className="text-xs leading-relaxed text-slate-500">
                        <strong className="text-slate-600">Important:</strong> {noteText}
                      </p>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}

        {/* Quick Questions & Input */}
        <div className="mt-4 border-t border-slate-100 pt-3">
          <div className="mb-2.5 flex flex-wrap gap-1.5">
            {PRESET_QUESTIONS.map((pq) => (
              <button
                key={pq}
                type="button"
                disabled={busy}
                onClick={() => submitQuestion(pq)}
                className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-700 transition hover:border-blue-300 hover:bg-blue-50 disabled:opacity-50"
              >
                {pq}
              </button>
            ))}
          </div>

          <form
            onSubmit={(e) => {
              e.preventDefault();
              submitQuestion(question);
            }}
            className="flex gap-2"
          >
            <input
              type="text"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="Ask a question..."
              className="flex-1 rounded-xl border border-slate-300 bg-white px-3.5 py-2.5 text-sm text-slate-900 focus:border-blue-500 focus:outline-none"
            />
            <button
              type="submit"
              disabled={busy || !question.trim()}
              className="inline-flex items-center gap-1.5 rounded-xl bg-blue-600 px-5 py-2.5 text-sm font-medium text-white transition hover:bg-blue-700 disabled:opacity-50"
            >
              <Send className="h-4 w-4" />
              {busy ? "Sending..." : "Send"}
            </button>
          </form>
          {err && <p className="mt-2 text-xs text-red-600">{err}</p>}
        </div>
      </div>
    </div>
  );
}
