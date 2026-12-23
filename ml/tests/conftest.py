"""Shared ML test fixtures."""
from pathlib import Path

import pytest

from synthetic import make_synthetic_dataset, make_synthetic_pvf10, make_synthetic_suas_ir


@pytest.fixture
def synthetic_dataset(tmp_path: Path) -> Path:
    return make_synthetic_dataset(tmp_path / "dataset")


@pytest.fixture
def synthetic_pvf10(tmp_path: Path) -> Path:
    return make_synthetic_pvf10(tmp_path / "pvf10")


@pytest.fixture
def synthetic_suas_ir(tmp_path: Path) -> Path:
    return make_synthetic_suas_ir(tmp_path / "suas_ir")
