from fastapi import APIRouter, Depends

from app.api.deps import get_registry
from app.schemas.inspection import HealthResponse
from app.services.model_registry import ModelRegistry

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthResponse)
def health(registry: ModelRegistry = Depends(get_registry)) -> dict:
    return {"status": "ok", "models": registry.status()}
