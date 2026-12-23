"use client";

import { InspectWorkspace } from "@/components/InspectWorkspace";
import { PredictionPanel } from "@/components/PredictionPanel";
import { inspectRgbCondition } from "@/lib/api";

export default function InspectRgbPage() {
  return (
    <InspectWorkspace
      title="Inspect a panel photo"
      subtitle="Model 1 · RGB condition classifier"
      task="rgb_condition"
      inspect={inspectRgbCondition}
      renderResult={(result, previewUrl) => <PredictionPanel result={result} imageUrl={previewUrl} />}
      idleText="Choose a photo and press Analyze. Results appear here."
      loadingText="Analyzing the photo…"
    />
  );
}
