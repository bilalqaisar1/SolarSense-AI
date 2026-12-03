from fastapi import APIRouter

from app.api.v1.routes import health, inspections, models

api_router = APIRouter()
for module in (health, models, inspections):
    api_router.include_router(module.router)
