"""Helpers shared by the API tests (kept out of conftest.py: ml/tests has a conftest too)."""
import io

from fastapi.testclient import TestClient
from PIL import Image

from app.core.config import Settings
from app.main import create_app

VERSION = "20260101-0000-resnet18"


def image_bytes(mode: str = "RGB", fmt: str = "JPEG", size: tuple[int, int] = (120, 80)) -> bytes:
    img = Image.linear_gradient("L").resize(size).convert(mode)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def make_client(models_dir, **overrides) -> TestClient:
    return TestClient(create_app(Settings(models_dir=models_dir, _env_file=None, **overrides)))
