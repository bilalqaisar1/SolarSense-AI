"use client";

import { useEffect, useState } from "react";

import { getHealth, type ModelStatus } from "@/lib/api";

type State = { kind: "loading" } | { kind: "offline" } | ({ kind: "status" } & ModelStatus);

export function ModelStatusBadge({ task = "rgb_condition" }: { task?: string }) {
  const [state, setState] = useState<State>({ kind: "loading" });

  useEffect(() => {
    let active = true;
    getHealth()
      .then((h) => active && setState({ kind: "status", ...(h.models[task] ?? { available: false, version: null }) }))
      .catch(() => active && setState({ kind: "offline" }));
    return () => {
      active = false;
    };
  }, [task]);

  const [dot, text] =
    state.kind === "loading"
      ? ["bg-slate-300", "Checking API…"]
      : state.kind === "offline"
        ? ["bg-rose-500", "API offline"]
        : state.available
          ? ["bg-emerald-500", `Model ready · ${state.version}`]
          : ["bg-amber-500", "Model not trained yet"];

  return (
    <span
      role="status"
      className="inline-flex items-center gap-2 rounded-full border border-slate-200 bg-white px-3 py-1 text-xs font-medium text-slate-700"
    >
      <span aria-hidden className={`h-2 w-2 rounded-full ${dot}`} />
      {text}
    </span>
  );
}
