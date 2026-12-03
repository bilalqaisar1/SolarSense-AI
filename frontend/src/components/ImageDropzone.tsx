"use client";

import { useState } from "react";

type Props = {
  previewUrl: string | null;
  onFile: (file: File) => void;
  disabled?: boolean;
};

export function ImageDropzone({ previewUrl, onFile, disabled }: Props) {
  const [dragging, setDragging] = useState(false);

  function pick(files: FileList | null) {
    const file = files?.[0];
    if (file) onFile(file);
  }

  return (
    <label
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        if (!disabled) pick(e.dataTransfer.files);
      }}
      className={`relative flex min-h-64 cursor-pointer flex-col items-center justify-center overflow-hidden rounded-xl border-2 border-dashed text-center transition focus-within:ring-2 focus-within:ring-amber-400 ${
        dragging ? "border-amber-400 bg-amber-50" : "border-slate-300 bg-slate-50 hover:border-slate-400"
      }`}
    >
      <input
        type="file"
        accept="image/jpeg,image/png,image/webp,image/bmp"
        className="sr-only"
        disabled={disabled}
        onChange={(e) => pick(e.target.files)}
      />
      {previewUrl ? (
        // eslint-disable-next-line @next/next/no-img-element -- local blob: preview, nothing to optimise
        <img src={previewUrl} alt="Selected panel photo" className="max-h-80 w-full object-contain" />
      ) : (
        <div className="px-6 py-10 text-slate-600">
          <p className="font-medium text-slate-900">Drop a panel photo here, or click to choose</p>
          <p className="mt-1 text-sm">JPEG, PNG, WEBP or BMP · up to 10 MB</p>
        </div>
      )}
    </label>
  );
}
