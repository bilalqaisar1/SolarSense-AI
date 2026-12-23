// Typed client for the SolarSense FastAPI backend. Types mirror backend/app/schemas/inspection.py.

export const API_BASE = process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000";

export type ModelStatus = { available: boolean; version: string | null };
export type Health = { status: string; models: Record<string, ModelStatus> };

export type ClassProbability = { label: string; display_name: string; probability: number };

export type RGBConditionResponse = {
  model: { task: string; version: string; backbone: string };
  prediction: { label: string; display_name: string; confidence: number };
  probabilities: ClassProbability[]; // most likely first
  heatmap_png: string | null; // data URL of a transparent PNG, same aspect ratio as the upload
  notes: string[];
  inference_ms: number;
};

export type ThermalFaultResponse = RGBConditionResponse & {
  prediction: RGBConditionResponse["prediction"] & { description: string }; // typical look of the pattern
  input_png: string; // data URL of the grayscale crop the model saw (browsers cannot show TIFF uploads)
};

export class ApiError extends Error {
  status: number; // 0 = backend unreachable
  detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, init);
  } catch {
    throw new ApiError(0, `Cannot reach the SolarSense API at ${API_BASE}. Is the backend running?`);
  }
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    const detail = typeof body?.detail === "string" ? body.detail : `Request failed (HTTP ${res.status}).`;
    throw new ApiError(res.status, detail);
  }
  return (await res.json()) as T;
}

export function getHealth(): Promise<Health> {
  return request<Health>("/api/v1/health", { cache: "no-store" });
}

export function inspectRgbCondition(file: File, explain: boolean): Promise<RGBConditionResponse> {
  const form = new FormData();
  form.append("file", file);
  return request<RGBConditionResponse>(`/api/v1/inspections/rgb-condition?explain=${explain}`, {
    method: "POST",
    body: form,
  });
}

export function inspectThermalFault(file: File, explain: boolean): Promise<ThermalFaultResponse> {
  const form = new FormData();
  form.append("file", file);
  return request<ThermalFaultResponse>(`/api/v1/inspections/thermal-fault?explain=${explain}`, {
    method: "POST",
    body: form,
  });
}
