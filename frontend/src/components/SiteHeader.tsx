import Link from "next/link";

import { API_BASE } from "@/lib/api";

export function SiteHeader() {
  return (
    <header className="border-b border-slate-200 bg-white/80 backdrop-blur">
      <div className="mx-auto flex h-16 max-w-6xl items-center justify-between px-6">
        <Link href="/" className="flex items-center gap-2 font-semibold text-slate-900">
          <span aria-hidden className="grid h-8 w-8 place-items-center rounded-lg bg-amber-400 text-lg">
            ☀
          </span>
          SolarSense AI
        </Link>
        <nav className="flex items-center gap-6 text-sm text-slate-600">
          <Link href="/" className="hover:text-slate-900">
            Models
          </Link>
          <Link href="/inspect/rgb" className="hover:text-slate-900">
            Inspect photo
          </Link>
          <Link href="/inspect/thermal" className="hover:text-slate-900">
            Inspect thermal
          </Link>
          <a href={`${API_BASE}/docs`} target="_blank" rel="noreferrer" className="hover:text-slate-900">
            API docs
          </a>
        </nav>
      </div>
    </header>
  );
}
