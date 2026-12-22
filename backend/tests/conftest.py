import pytest

from api_helpers import make_client, save_tiny_artifact


@pytest.fixture
def artifact_models_dir(tmp_path):
    save_tiny_artifact(tmp_path / "models")
    return tmp_path / "models"


@pytest.fixture
def client(artifact_models_dir):
    with make_client(artifact_models_dir) as c:  # `with` runs the lifespan, which loads the models
        yield c


@pytest.fixture
def client_no_model(tmp_path):
    with make_client(tmp_path / "empty_models") as c:
        yield c
