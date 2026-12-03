"""FastAPI app factory. Run: uv run uvicorn app.main:app --app-dir backend --reload"""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.router import api_router
from app.core.config import Settings
from app.services.model_registry import ModelRegistry


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        registry = ModelRegistry()
        registry.load(settings)
        app.state.registry = registry
        yield

    app = FastAPI(title="SolarSense AI API", version="0.1.0", lifespan=lifespan,
                  description="Solar panel inspection: upload a photo, get the panel condition and an explanation.")
    app.state.settings = settings
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["*"], allow_headers=["*"])
    app.include_router(api_router, prefix="/api/v1")
    return app


app = create_app()
