import base64
import time

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from PIL import Image

from app.api.deps import get_registry, get_settings
from app.core.config import Settings
from app.schemas.inspection import RGBConditionResponse, ThermalFaultResponse
from app.services.image_io import (ALLOWED_FORMATS, PHOTO_HINT, THERMAL_FORMATS, THERMAL_HINT, CorruptImageError,
                                   ImageTooLargeError, UnsupportedImageError, model_view_png, read_image)
from app.services.model_registry import ModelRegistry, ModelUnavailableError
from solarsense_ml.inference.classifier import ClassificationResult
from solarsense_ml.inference.heatmap import heatmap_overlay_png
from solarsense_ml.tasks import thermal_fault

router = APIRouter(prefix="/inspections", tags=["inspections"])

_STATUS = {ImageTooLargeError: 413, UnsupportedImageError: 415, CorruptImageError: 422}


def _png_url(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode()


def _inspect(task: str, file: UploadFile, explain: bool, registry: ModelRegistry, settings: Settings,
             formats: set[str], hint: str) -> tuple[dict, Image.Image, ClassificationResult]:
    """Shared by every image endpoint: load the task's model, validate the upload, predict, build the body."""
    try:
        classifier = registry.get(task)
    except ModelUnavailableError as e:
        raise HTTPException(503, str(e)) from e
    max_bytes = settings.max_upload_mb * 1024 * 1024
    # shortcut: the upload is fully received before this size check; put a body-size limit in the proxy for prod
    data = file.file.read(max_bytes + 1)
    try:
        image = read_image(data, max_bytes, formats, hint)
    except tuple(_STATUS) as e:
        raise HTTPException(_STATUS[type(e)], str(e)) from e

    start = time.perf_counter()
    result = classifier.predict(image, explain=explain)
    heatmap = None
    if result.heatmap is not None:
        heatmap = _png_url(heatmap_overlay_png(result.heatmap, image.size, result.heatmap_box))
    card = classifier.card
    body = {
        "model": {"task": card.task, "version": card.version, "backbone": card.backbone},
        "prediction": {"label": result.label, "display_name": result.display_name, "confidence": result.confidence},
        "probabilities": [vars(p) for p in result.probabilities],
        "heatmap_png": heatmap,
        "notes": card.notes,
        "inference_ms": round((time.perf_counter() - start) * 1000),
    }
    return body, image, result


@router.post("/rgb-condition", response_model=RGBConditionResponse)
def inspect_rgb_condition(file: UploadFile = File(..., description="RGB photo of a solar panel"),
                          explain: bool = False,
                          registry: ModelRegistry = Depends(get_registry),
                          settings: Settings = Depends(get_settings)) -> dict:
    """Classify the visible condition of a panel photo. Sync on purpose: FastAPI runs it in a worker thread."""
    return _inspect("rgb_condition", file, explain, registry, settings, ALLOWED_FORMATS, PHOTO_HINT)[0]


@router.post("/thermal-fault", response_model=ThermalFaultResponse)
def inspect_thermal_fault(file: UploadFile = File(..., description="Thermal (IR) image of one PV module"),
                          explain: bool = False,
                          registry: ModelRegistry = Depends(get_registry),
                          settings: Settings = Depends(get_settings)) -> dict:
    """Classify the thermal fault pattern of one module crop (Model 5). Accepts TIFF, including 16-bit."""
    body, image, result = _inspect("thermal_fault", file, explain, registry, settings, THERMAL_FORMATS,
                                   THERMAL_HINT)
    body["prediction"]["description"] = thermal_fault.DESCRIPTIONS.get(result.label, "")
    body["input_png"] = _png_url(model_view_png(image))
    return body
