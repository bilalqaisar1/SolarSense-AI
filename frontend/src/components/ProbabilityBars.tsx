import type { ClassProbability } from "@/lib/api";

export function ProbabilityBars({ probabilities }: { probabilities: ClassProbability[] }) {
  return (
    <ul className="space-y-2">
      {probabilities.map((p, i) => {
        const pct = p.probability * 100;
        return (
          <li key={p.label}>
            <div className="flex justify-between text-sm">
              <span className={i === 0 ? "font-semibold text-slate-900" : "text-slate-600"}>{p.display_name}</span>
              <span className="tabular-nums text-slate-600">{pct.toFixed(1)}%</span>
            </div>
            <div
              className="mt-1 h-2 rounded-full bg-slate-100"
              role="meter"
              aria-label={p.display_name}
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={Math.round(pct)}
            >
              <div
                className={`h-2 rounded-full ${i === 0 ? "bg-amber-500" : "bg-slate-300"}`}
                style={{ width: `${Math.max(pct, 0.5)}%` }}
              />
            </div>
          </li>
        );
      })}
    </ul>
  );
}
