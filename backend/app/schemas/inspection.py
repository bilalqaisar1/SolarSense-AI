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


class ThermalPrediction(Prediction):
    description: str  # what the predicted pattern typically looks like; general guidance, not a diagnosis


class ThermalFaultResponse(RGBConditionResponse):
    prediction: ThermalPrediction
    input_png: str  # data:image/png;base64,... the grayscale crop the model saw, at upload size (max side 1024)


class ModelStatus(BaseModel):
    available: bool
    version: str | None


class HealthResponse(BaseModel):
    status: str
    models: dict[str, ModelStatus]
