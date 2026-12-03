"use client";

import { useState } from "react";

import { ImageDropzone } from "@/components/ImageDropzone";
import { ModelStatusBadge } from "@/components/ModelStatusBadge";
import { PredictionPanel } from "@/components/PredictionPanel";
import { ApiError, inspectRgbCondition, type RGBConditionResponse } from "@/lib/api";

export default function InspectRgbPage() {
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [explain, setExplain] = useState(true);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<RGBConditionResponse | null>(null);
  const [error, setError] = useState<ApiError | null>(null);

  function choose(next: File) {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setFile(next);
    setPreviewUrl(URL.createObjectURL(next));
    setResult(null);
    setError(null);
  }

  async function analyze() {
    if (!file) return;
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      setResult(await inspectRgbCondition(file, explain));
    } catch (e) {
      setError(e instanceof ApiError ? e : new ApiError(-1, "Something went wrong. Please try again."));
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="space-y-8">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-3xl font-semibold tracking-tight">Inspect a panel photo</h1>
          <p className="mt-1 text-slate-600">Model 1 · RGB condition classifier</p>
        </div>
        <ModelStatusBadge />
      </div>

      <div className="grid gap-8 md:grid-cols-2">
        <section aria-label="Upload" className="space-y-4 rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
          <ImageDropzone previewUrl={previewUrl} onFile={choose} disabled={loading} />
          {file && <p className="truncate text-sm text-slate-600">{file.name}</p>}
          <label className="flex items-center gap-2 text-sm text-slate-700">
            <input
              type="checkbox"
              checked={explain}
              onChange={(e) => setExplain(e.target.checked)}
              className="h-4 w-4 accent-amber-500"
            />
            Explain (heatmap)
          </label>
          <button
            type="button"
            onClick={analyze}
            disabled={!file || loading}
            className="w-full rounded-lg bg-slate-900 px-5 py-2.5 text-sm font-medium text-white hover:bg-slate-700 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-500 disabled:cursor-not-allowed disabled:bg-slate-300"
          >
            {loading ? "Analyzing…" : "Analyze"}
          </button>
        </section>

        <section aria-live="polite" className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
          {error ? (
            <div
              role="alert"
              className={`rounded-lg p-4 text-sm ring-1 ${
                error.status === 503 ? "bg-amber-50 text-amber-900 ring-amber-200" : "bg-rose-50 text-rose-900 ring-rose-200"
              }`}
            >
              <p className="font-semibold">{error.status === 503 ? "Model not ready" : "Could not analyze this image"}</p>
              <p className="mt-1">{error.detail}</p>
            </div>
          ) : result && previewUrl ? (
            <PredictionPanel result={result} imageUrl={previewUrl} />
          ) : (
            <p className="py-16 text-center text-sm text-slate-500">
              {loading ? "Analyzing the photo…" : "Choose a photo and press Analyze. Results appear here."}
            </p>
          )}
        </section>
      </div>
    </div>
  );
}
