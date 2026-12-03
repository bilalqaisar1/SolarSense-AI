"""Shared ML test fixtures."""
from pathlib import Path

import pytest

from synthetic import make_synthetic_dataset


@pytest.fixture
def synthetic_dataset(tmp_path: Path) -> Path:
    return make_synthetic_dataset(tmp_path / "dataset")
