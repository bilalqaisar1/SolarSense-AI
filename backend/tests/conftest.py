import pytest
import torch

from api_helpers import VERSION, make_client
from solarsense_ml.inference.artifact import ModelCard, save_artifact
from solarsense_ml.models.factory import create_classifier
from solarsense_ml.tasks import rgb_condition


@pytest.fixture
def artifact_models_dir(tmp_path):
    torch.manual_seed(0)
    names = rgb_condition.CLASS_NAMES
    card = ModelCard(task=rgb_condition.TASK, version=VERSION, backbone="resnet18", class_names=names,
                     display_names=rgb_condition.DISPLAY_NAMES, img_size=64, mean=[0.485, 0.456, 0.406],
                     std=[0.229, 0.224, 0.225], training={"epochs": 1}, notes=rgb_condition.NOTES)
    models = tmp_path / "models"
    save_artifact(create_classifier("resnet18", len(names), pretrained=False), card, models / "rgb_condition" / VERSION)
    return models


@pytest.fixture
def client(artifact_models_dir):
    with make_client(artifact_models_dir) as c:  # `with` runs the lifespan, which loads the models
        yield c


@pytest.fixture
def client_no_model(tmp_path):
    with make_client(tmp_path / "empty_models") as c:
        yield c
