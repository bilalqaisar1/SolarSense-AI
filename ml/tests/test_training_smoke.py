import json
from pathlib import Path

import pytest

from solarsense_ml.data.manifest import build_manifest
from solarsense_ml.data.splits import assign_splits
from solarsense_ml.inference.artifact import read_card
from solarsense_ml.tasks import rgb_condition
from solarsense_ml.training.config import TrainConfig, load_config
from solarsense_ml.training.engine import train_model
from solarsense_ml.training.runner import fit_final, records_for, run_cv, run_naive_split

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "rgb_condition"
TINY = TrainConfig(backbone="resnet18", pretrained=False, img_size=64, epochs=1, batch_size=8,
                   num_workers=0, mixed_precision=False)


@pytest.fixture
def manifest(synthetic_dataset):
    df = build_manifest(synthetic_dataset, rgb_condition.CLASS_MAP)
    return assign_splits(df, test_fraction=0.2, n_folds=3)


def test_train_model_one_epoch_on_synthetic(manifest, synthetic_dataset):
    tv = manifest[manifest["split"] == "trainval"]
    train, val = tv[tv["fold"] != 0], tv[tv["fold"] == 0]
    classes = rgb_condition.CLASS_NAMES
    model, history = train_model(TINY, records_for(train, synthetic_dataset, classes),
                                 records_for(val, synthetic_dataset, classes), classes, "cpu", epochs=1)
    assert len(history["train_loss"]) == 1 and len(history["val_macro_f1"]) == 1
    assert history["best_epoch"] == 1 and not model.training


def test_run_cv_reports_every_fold(manifest, synthetic_dataset, tmp_path):
    result = run_cv(TINY, manifest, synthetic_dataset, tmp_path, "cpu")
    assert len(result["folds"]) == 3 and len(result["best_epochs"]) == 3
    assert set(result["mean"]) == {"accuracy", "macro_f1"}
    assert json.loads((tmp_path / "cv_metrics.json").read_text())["std"]["accuracy"] >= 0


def test_run_naive_split_uses_duplicates(manifest, synthetic_dataset, tmp_path):
    result = run_naive_split(TINY, manifest, synthetic_dataset, tmp_path, "cpu")
    assert result["n_images"] == int((manifest["exclude_reason"] != "unreadable").sum())
    assert (tmp_path / "naive_metrics.json").exists()


def test_fit_final_writes_artifact(manifest, synthetic_dataset, tmp_path):
    out = fit_final(TINY, manifest, synthetic_dataset, tmp_path / "models", "cpu", epochs=1)
    assert out.parent == tmp_path / "models" / "rgb_condition"
    assert (out / "weights.pt").exists()
    card = read_card(out)
    assert card.class_names == rgb_condition.CLASS_NAMES and card.img_size == 64
    assert card.training["n_train"] == int((manifest["split"] == "trainval").sum())


def test_shipped_configs_load():
    for name in ("efficientnet_b0", "convnext_tiny"):
        cfg = load_config(CONFIGS / f"{name}.yaml")
        assert cfg.backbone == name and cfg.task == "rgb_condition" and cfg.img_size == 224
