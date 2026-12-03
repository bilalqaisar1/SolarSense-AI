"use client";

import { useId, useState } from "react";

export function HeatmapOverlay({ imageUrl, heatmapUrl }: { imageUrl: string; heatmapUrl: string }) {
  const [opacity, setOpacity] = useState(80);
  const sliderId = useId();

  return (
    <div>
      <div className="relative overflow-hidden rounded-lg border border-slate-200">
        {/* eslint-disable-next-line @next/next/no-img-element -- blob:/data: URLs, nothing to optimise */}
        <img src={imageUrl} alt="Uploaded panel photo" className="block w-full" />
        {/* eslint-disable-next-line @next/next/no-img-element -- same size as the upload, stacked on top */}
        <img
          src={heatmapUrl}
          alt="Heatmap of the regions that drove the prediction"
          className="absolute inset-0 h-full w-full"
          style={{ opacity: opacity / 100 }}
        />
      </div>
      <div className="mt-3 flex items-center gap-3 text-sm text-slate-600">
        <label htmlFor={sliderId}>Heatmap opacity</label>
        <input
          id={sliderId}
          type="range"
          min={0}
          max={100}
          value={opacity}
          onChange={(e) => setOpacity(Number(e.target.value))}
          className="flex-1 accent-amber-500"
        />
        <span className="w-10 text-right tabular-nums">{opacity}%</span>
      </div>
      <p className="mt-2 text-xs text-slate-500">
        Red areas influenced the prediction most (Grad-CAM). Darkened edges were cropped off and not seen by the
        model. Use it to check the model looked at the panel, not the background.
      </p>
    </div>
  );
}
