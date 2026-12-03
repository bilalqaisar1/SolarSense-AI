# SolarSense AI frontend

Next.js (App Router, TypeScript, Tailwind) web app for SolarSense AI. Setup, running and the full project guide are in the [root README](../README.md).

```bash
npm install
cp .env.example .env.local   # optional: point at a different API URL
npm run dev                  # http://localhost:3000 (the API must run on http://localhost:8000)
npm run lint && npm run build
```

- `src/lib/api.ts`: typed client for the FastAPI backend (types mirror `backend/app/schemas/inspection.py`).
- `src/components/`: header, upload dropzone, prediction panel, probability bars, heatmap overlay, model status badge.
- `src/app/inspect/rgb/page.tsx`: the Model 1 inspection page.
