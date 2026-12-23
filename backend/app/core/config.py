"""Runtime settings, read from SOLARSENSE_* environment variables or backend/.env."""
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SOLARSENSE_", env_file=REPO_ROOT / "backend" / ".env",
                                      extra="ignore")

    models_dir: Path = REPO_ROOT / "models"
    rgb_condition_version: str | None = None  # pin a version folder; default = best group-CV score
    thermal_fault_version: str | None = None
    cors_origins: list[str] = ["http://localhost:3000"]
    max_upload_mb: int = 10
    device: str = "cpu"
