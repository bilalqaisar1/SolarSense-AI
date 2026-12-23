import { HeatmapOverlay } from "@/components/HeatmapOverlay";
import { ProbabilityBars } from "@/components/ProbabilityBars";
import type { RGBConditionResponse } from "@/lib/api";

const TONE: Record<string, string> = {
  clean: "bg-emerald-50 text-emerald-800 ring-emerald-200",
  healthy_panel: "bg-emerald-50 text-emerald-800 ring-emerald-200",
  physical_damage: "bg-rose-50 text-rose-800 ring-rose-200",
  electrical_damage: "bg-rose-50 text-rose-800 ring-rose-200",
};

type Props = {
  result: RGBConditionResponse & { prediction: { description?: string } };
  imageUrl: string;
  heading?: string;
  imageAlt?: string;
  heatmapNote?: string;
  compact?: boolean; // small thermal crops: fixed height, crisp pixels
};

export function PredictionPanel({ result, imageUrl, heading = "Panel condition", imageAlt, heatmapNote, compact }: Props) {
  const { prediction, probabilities, heatmap_png, notes, model, inference_ms } = result;
  const tone = TONE[prediction.label] ?? "bg-amber-50 text-amber-800 ring-amber-200";

  return (
    <section aria-label="Inspection result" className="space-y-6">
      <div className={`rounded-xl p-5 ring-1 ${tone}`}>
        <p className="text-sm font-medium opacity-80">{heading}</p>
        <p className="mt-1 text-2xl font-semibold">{prediction.display_name}</p>
        <p className="mt-1 text-sm">{(prediction.confidence * 100).toFixed(1)}% confidence</p>
        {prediction.description && <p className="mt-3 text-sm opacity-90">{prediction.description}</p>}
      </div>

      <div>
        <h3 className="mb-3 text-sm font-semibold text-slate-900">All classes</h3>
        <ProbabilityBars probabilities={probabilities} />
      </div>

      {heatmap_png && (
        <div>
          <h3 className="mb-3 text-sm font-semibold text-slate-900">Where the model looked</h3>
          <HeatmapOverlay
            imageUrl={imageUrl}
            heatmapUrl={heatmap_png}
            imageAlt={imageAlt}
            note={heatmapNote}
            compact={compact}
          />
        </div>
      )}

      {notes.length > 0 && (
        <ul className="space-y-1 rounded-lg bg-slate-50 p-4 text-sm text-slate-600">
          {notes.map((n) => (
            <li key={n}>ⓘ {n}</li>
          ))}
        </ul>
      )}

      <p className="text-xs text-slate-500">
        Model {model.backbone} · version {model.version} · {inference_ms} ms
      </p>
    </section>
  );
}
