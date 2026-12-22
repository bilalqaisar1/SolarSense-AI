import hashlib
import zipfile

import pytest

from solarsense_ml.bundle import make_colab_bundle
from solarsense_ml.cli import main


@pytest.fixture
def fake_repo(tmp_path):
    repo = tmp_path / "repo"
    files = {
        "ml/pyproject.toml": "[project]\nname='x'\n",
        "ml/src/solarsense_ml/__init__.py": "",
        "ml/src/solarsense_ml/__pycache__/__init__.cpython-312.pyc": "junk",
        "ml/configs/rgb_condition/efficientnet_b0.yaml": "backbone: efficientnet_b0\n",
        "ml/tests/test_x.py": "",
        "data/processed/rgb_condition/manifest.csv": "path,label\n",
        "data/processed/rgb_condition/gold_review.csv": "path,label\n",
        "data/processed/other_task/manifest.csv": "",
        "ml/gpu_kit/TRAINING_PROMPT.md": "train it",
    }
    for rel, text in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text)
    return repo


def test_bundle_contains_code_manifest_and_images_only(fake_repo, synthetic_dataset, tmp_path):
    out = make_colab_bundle(fake_repo, "rgb_condition", synthetic_dataset, tmp_path / "bundle.zip")
    names = set(zipfile.ZipFile(out).namelist())
    assert {"solarsense/ml/pyproject.toml", "solarsense/ml/src/solarsense_ml/__init__.py",
            "solarsense/ml/configs/rgb_condition/efficientnet_b0.yaml",
            "solarsense/data/processed/rgb_condition/manifest.csv",
            "solarsense/data/processed/rgb_condition/gold_review.csv",
            "solarsense/dataset/Clean/copy_of_0.jpg", "solarsense/dataset/Bird-drop/New/0.JPG"} <= names
    assert not any("__pycache__" in n or n.endswith("desktop.ini") for n in names)
    assert not any(n.startswith(("solarsense/ml/tests", "solarsense/data/processed/other_task")) for n in names)
    assert all(n.startswith(("solarsense/ml/", "solarsense/data/", "solarsense/dataset/"))
               for n in names if n.count("/") > 1)


def test_bundle_puts_gpu_kit_at_root_with_data_checksums(fake_repo, synthetic_dataset, tmp_path):
    zf = zipfile.ZipFile(make_colab_bundle(fake_repo, "rgb_condition", synthetic_dataset, tmp_path / "b.zip"))
    assert zf.read("solarsense/TRAINING_PROMPT.md") == b"train it"
    assert "solarsense/ml/gpu_kit/TRAINING_PROMPT.md" not in zf.namelist()
    sums = zf.read("solarsense/SHA256SUMS_data.txt").decode().splitlines()
    gold = "data/processed/rgb_condition/gold_review.csv"
    assert f"{hashlib.sha256((fake_repo / gold).read_bytes()).hexdigest()}  {gold}" in sums
    assert len(sums) == 2  # only this task's prepared files, not code or images


def test_bundle_requires_prepared_data(tmp_path, synthetic_dataset):
    (tmp_path / "repo" / "ml").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="prepare-data"):
        make_colab_bundle(tmp_path / "repo", "rgb_condition", synthetic_dataset, tmp_path / "b.zip")


def test_bundle_cli(fake_repo, synthetic_dataset, tmp_path, capsys):
    out = tmp_path / "cli.zip"
    main(["bundle", "--task", "rgb_condition", "--repo-root", str(fake_repo),
          "--data-root", str(synthetic_dataset), "--out", str(out)])
    assert out.exists() and "upload" in capsys.readouterr().out.lower()
