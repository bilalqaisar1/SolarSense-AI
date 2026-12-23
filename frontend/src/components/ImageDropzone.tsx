"use client";

import { useState } from "react";

type Props = {
  previewUrl: string | null;
  onFile: (file: File) => void;
  disabled?: boolean;
  accept?: string;
  title?: string;
  hint?: string;
};

export function ImageDropzone({
  previewUrl,
  onFile,
  disabled,
  accept = "image/jpeg,image/png,image/webp,image/bmp",
  title = "Drop a panel photo here, or click to choose",
  hint = "JPEG, PNG, WEBP or BMP · up to 10 MB",
}: Props) {
  const [dragging, setDragging] = useState(false);
  const [unpreviewable, setUnpreviewable] = useState<string | null>(null); // the preview URL the browser could not draw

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
        accept={accept}
        className="sr-only"
        disabled={disabled}
        onChange={(e) => pick(e.target.files)}
      />
      {previewUrl && unpreviewable === previewUrl ? (
        <div className="px-6 py-10 text-slate-600">
          <p className="font-medium text-slate-900">Image selected</p>
          <p className="mt-1 text-sm">This browser cannot preview this format. The analysed image appears with the result.</p>
        </div>
      ) : previewUrl ? (
        // eslint-disable-next-line @next/next/no-img-element -- local blob: preview, nothing to optimise
        <img
          src={previewUrl}
          alt="Selected panel photo"
          className="max-h-80 w-full object-contain"
          onError={() => setUnpreviewable(previewUrl)}
        />
      ) : (
        <div className="px-6 py-10 text-slate-600">
          <p className="font-medium text-slate-900">{title}</p>
          <p className="mt-1 text-sm">{hint}</p>
        </div>
      )}
    </label>
  );
}
