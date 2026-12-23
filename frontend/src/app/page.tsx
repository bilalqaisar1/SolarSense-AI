import Link from "next/link";

import { ModelStatusBadge } from "@/components/ModelStatusBadge";

type ModelCard = { n: number; title: string; input: string; text: string; href?: string };

const MODELS: ModelCard[] = [
  {
    n: 1,
    title: "Panel condition from a photo",
    input: "RGB photo",
    text: "Clean, dusty, bird droppings, snow, physical damage or visible electrical damage, with a heatmap of where the model looked.",
    href: "/inspect/rgb",
  },
  { n: 2, title: "Visible defect detector", input: "RGB photo", text: "Boxes around droppings, cracks, broken glass and burn marks." },
  { n: 3, title: "Panel outline and coverage", input: "RGB photo", text: "Outlines each panel and measures how much of it is covered by snow, dust or droppings." },
  { n: 4, title: "Thermal panel finder", input: "Drone thermal image", text: "Finds every module in a thermal image of a solar farm." },
  {
    n: 5,
    title: "Thermal fault classifier",
    input: "Thermal module crop",
    text: "Names 10 thermal patterns, from hot cells and substring faults to dirt and shadows, with a heatmap of where the model looked.",
    href: "/inspect/thermal",
  },
  { n: 6, title: "EL crack detector", input: "Electroluminescence image", text: "Finds cell cracks and inactive areas that neither RGB nor thermal can see." },
  { n: 7, title: "RGB + thermal fusion", input: "Paired RGB + thermal", text: "Combines both views of the same scene for more reliable defect boxes." },
];

export default function Home() {
  return (
    <div className="space-y-12">
      <section className="space-y-4">
        <ModelStatusBadge />
        <h1 className="max-w-3xl text-4xl font-semibold tracking-tight">
          Inspect solar panels from photos, thermal and EL images.
        </h1>
        <p className="max-w-2xl text-lg text-slate-600">
          Upload an image, get the panel&apos;s condition with honest confidence scores and a heatmap showing what the
          model based its answer on.
        </p>
        <Link
          href="/inspect/rgb"
          className="inline-flex rounded-lg bg-slate-900 px-5 py-2.5 text-sm font-medium text-white hover:bg-slate-700 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-500"
        >
          Inspect a photo
        </Link>
      </section>

      <section aria-labelledby="models-heading">
        <h2 id="models-heading" className="mb-4 text-lg font-semibold">
          Models
        </h2>
        <ul className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {MODELS.map((m) => {
            const body = (
              <>
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium text-slate-500">
                    Model {m.n} · {m.input}
                  </span>
                  {m.href ? (
                    <span className="rounded-full bg-emerald-50 px-2 py-0.5 font-medium text-emerald-700">Available</span>
                  ) : (
                    <span className="rounded-full bg-slate-100 px-2 py-0.5 font-medium text-slate-500">Coming soon</span>
                  )}
                </div>
                <h3 className="mt-3 font-semibold">{m.title}</h3>
                <p className="mt-1 text-sm text-slate-600">{m.text}</p>
              </>
            );
            return (
              <li key={m.n}>
                {m.href ? (
                  <Link
                    href={m.href}
                    className="block h-full rounded-xl border border-slate-200 bg-white p-5 shadow-sm transition hover:border-amber-400 hover:shadow focus-visible:outline-2 focus-visible:outline-amber-500"
                  >
                    {body}
                  </Link>
                ) : (
                  <div className="h-full rounded-xl border border-slate-200 bg-white/60 p-5 opacity-70">{body}</div>
                )}
              </li>
            );
          })}
        </ul>
      </section>
    </div>
  );
}
