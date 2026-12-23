"use client";

import { InspectWorkspace } from "@/components/InspectWorkspace";
import { PredictionPanel } from "@/components/PredictionPanel";
import { inspectThermalFault } from "@/lib/api";

const THERMAL_HEATMAP_NOTE =
  "Red areas influenced the prediction most (Grad-CAM). The model saw the whole crop in grayscale, so there is no " +
  "cropped margin. Use it to check the model looked at the module's warm areas, not the background.";

export default function InspectThermalPage() {
  return (
    <InspectWorkspace
      title="Inspect a thermal module crop"
      subtitle="Model 5 · Thermal fault classifier"
      task="thermal_fault"
      inspect={inspectThermalFault}
      renderResult={(result) => (
        <PredictionPanel
          result={result}
          imageUrl={result.input_png}
          heading="Thermal pattern"
          imageAlt="Grayscale thermal crop the model analysed"
          heatmapNote={THERMAL_HEATMAP_NOTE}
          compact
        />
      )}
      idleText="Choose a thermal crop of one module and press Analyze. Results appear here."
      loadingText="Analyzing the thermal crop…"
      accept="image/jpeg,image/png,image/webp,image/bmp,image/tiff,.tif,.tiff"
      dropTitle="Drop a thermal crop of one module here, or click to choose"
      dropHint="JPEG, PNG, TIFF (8 or 16-bit), WEBP or BMP · up to 10 MB"
    />
  );
}
