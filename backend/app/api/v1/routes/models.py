from fastapi import APIRouter, Depends

from app.api.deps import get_registry
from app.services.model_registry import ModelRegistry

router = APIRouter(tags=["system"])


@router.get("/models")
def list_models(registry: ModelRegistry = Depends(get_registry)) -> list[dict]:
    """Model cards of the loaded models: classes, version, metrics (training details omitted)."""
    return registry.cards()
