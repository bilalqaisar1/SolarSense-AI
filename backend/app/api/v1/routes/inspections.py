import base64
import time

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from app.api.deps import get_registry, get_settings
from app.core.config import Settings
from app.schemas.inspection import RGBConditionResponse
from app.services.image_io import CorruptImageError, ImageTooLargeError, UnsupportedImageError, read_image
from app.services.model_registry import ModelRegistry, ModelUnavailableError
from solarsense_ml.inference.heatmap import heatmap_overlay_png

router = APIRouter(prefix="/inspections", tags=["inspections"])

_STATUS = {ImageTooLargeError: 413, UnsupportedImageError: 415, CorruptImageError: 422}


@router.post("/rgb-condition", response_model=RGBConditionResponse)
def inspect_rgb_condition(file: UploadFile = File(..., description="RGB photo of a solar panel"),
                          explain: bool = False,
                          registry: ModelRegistry = Depends(get_registry),
                          settings: Settings = Depends(get_settings)) -> dict:
    """Classify the visible condition of a panel photo. Sync on purpose: FastAPI runs it in a worker thread."""
    try:
        classifier = registry.get("rgb_condition")
    except ModelUnavailableError as e:
        raise HTTPException(503, str(e)) from e
    max_bytes = settings.max_upload_mb * 1024 * 1024
    # shortcut: the upload is fully received before this size check; put a body-size limit in the proxy for prod
    data = file.file.read(max_bytes + 1)
    try:
        image = read_image(data, max_bytes)
    except tuple(_STATUS) as e:
        raise HTTPException(_STATUS[type(e)], str(e)) from e

    start = time.perf_counter()
    result = classifier.predict(image, explain=explain)
    heatmap = None
    if result.heatmap is not None:
        heatmap = "data:image/png;base64," + base64.b64encode(heatmap_overlay_png(result.heatmap, image.size, result.heatmap_box)).decode()
    card = classifier.card
    return {
        "model": {"task": card.task, "version": card.version, "backbone": card.backbone},
        "prediction": {"label": result.label, "display_name": result.display_name, "confidence": result.confidence},
        "probabilities": [vars(p) for p in result.probabilities],
        "heatmap_png": heatmap,
        "notes": card.notes,
        "inference_ms": round((time.perf_counter() - start) * 1000),
    }
