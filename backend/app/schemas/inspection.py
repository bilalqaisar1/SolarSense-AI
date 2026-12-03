"""Response bodies of the inspection and health endpoints (mirrored in frontend/src/lib/api.ts)."""
from pydantic import BaseModel


class ModelInfo(BaseModel):
    task: str
    version: str
    backbone: str


class Prediction(BaseModel):
    label: str
    display_name: str
    confidence: float


class ClassProbabilityOut(BaseModel):
    label: str
    display_name: str
    probability: float


class RGBConditionResponse(BaseModel):
    model: ModelInfo
    prediction: Prediction
    probabilities: list[ClassProbabilityOut]  # most likely first
    heatmap_png: str | None  # data:image/png;base64,... RGBA overlay, same aspect ratio as the upload
    notes: list[str]
    inference_ms: int


class ModelStatus(BaseModel):
    available: bool
    version: str | None


class HealthResponse(BaseModel):
    status: str
    models: dict[str, ModelStatus]
