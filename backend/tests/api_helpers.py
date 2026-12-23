"""Helpers shared by the API tests (kept out of conftest.py: ml/tests has a conftest too)."""
import io

from fastapi.testclient import TestClient
from PIL import Image

import torch

from app.core.config import Settings
from app.main import create_app
from solarsense_ml.inference.artifact import ModelCard, save_artifact
from solarsense_ml.models.factory import create_classifier
from solarsense_ml.tasks import rgb_condition, thermal_fault

VERSION = "20260101-0000-resnet18"


def image_bytes(mode: str = "RGB", fmt: str = "JPEG", size: tuple[int, int] = (120, 80)) -> bytes:
    img = Image.linear_gradient("L").resize(size).convert(mode)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def make_client(models_dir, **overrides) -> TestClient:
    return TestClient(create_app(Settings(models_dir=models_dir, _env_file=None, **overrides)))


def save_tiny_artifact(models_dir, version: str = VERSION, cv_macro_f1: float | None = None,
                       backbone: str = "resnet18"):
    """A random 6-class artifact (resnet18, or a ViT); cv_macro_f1 is written where the pipelines put it."""
    torch.manual_seed(0)
    names = rgb_condition.CLASS_NAMES
    metrics = {"group_cv": {"mean": {"macro_f1": cv_macro_f1}}} if cv_macro_f1 is not None else {}
    kwargs = {"img_size": 64} if backbone.startswith("vit") else {}
    card = ModelCard(task=rgb_condition.TASK, version=version, backbone=backbone, class_names=names,
                     display_names=rgb_condition.DISPLAY_NAMES, img_size=64, mean=[0.485, 0.456, 0.406],
                     std=[0.229, 0.224, 0.225], metrics=metrics, training={"epochs": 1}, notes=rgb_condition.NOTES,
                     model_kwargs=kwargs)
    return save_artifact(create_classifier(backbone, len(names), pretrained=False, **kwargs), card,
                         models_dir / "rgb_condition" / version)


THERMAL_VERSION = "20260101-0000-dinov2_thermal_probe"


def save_tiny_thermal_artifact(models_dir, version: str = THERMAL_VERSION):
    """A random 10-class thermal artifact: tiny ViT, letterboxed grayscale input like the real Model 5."""
    torch.manual_seed(0)
    names = thermal_fault.CLASS_NAMES
    card = ModelCard(task=thermal_fault.TASK, version=version, backbone="vit_tiny_patch16_224", class_names=names,
                     display_names=thermal_fault.DISPLAY_NAMES, img_size=64, mean=[0.485, 0.456, 0.406],
                     std=[0.229, 0.224, 0.225], metrics={"group_cv": {"mean": {"macro_f1": 0.5}}},
                     training={"method": "test"}, notes=thermal_fault.NOTES, model_kwargs={"img_size": 64},
                     preprocessing="thermal_gray_letterbox")
    model = create_classifier("vit_tiny_patch16_224", len(names), pretrained=False, img_size=64)
    return save_artifact(model, card, models_dir / "thermal_fault" / version)
