import json

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from solarsense_ml.cli import main
from solarsense_ml.data.manifest import build_manifest
from solarsense_ml.data.splits import assign_splits
from solarsense_ml.evaluation.dinov2_probe import run_dinov2_probe
from solarsense_ml.evaluation.evaluate import evaluate_artifact
from solarsense_ml.evaluation.gradcam import grad_cam
from solarsense_ml.inference.artifact import read_card
from solarsense_ml.models.factory import create_classifier
from solarsense_ml.tasks import rgb_condition
from solarsense_ml.training.config import TrainConfig
from solarsense_ml.training.runner import fit_final

TINY = TrainConfig(backbone="resnet18", pretrained=False, img_size=64, epochs=1, batch_size=8,
                   num_workers=0, mixed_precision=False)


@pytest.fixture
def manifest(synthetic_dataset):
    return assign_splits(build_manifest(synthetic_dataset, rgb_condition.CLASS_MAP), test_fraction=0.2, n_folds=3)


def test_grad_cam_shape_and_range():
    torch.manual_seed(0)
    model = create_classifier("resnet18", 6, pretrained=False).eval()
    cam = grad_cam(model, torch.randn(1, 3, 64, 64), class_idx=2)
    assert cam.ndim == 2 and cam.min() >= 0 and cam.max() <= 1


def test_evaluate_artifact_writes_metrics_and_plots(manifest, synthetic_dataset, tmp_path):
    artifact = fit_final(TINY, manifest, synthetic_dataset, tmp_path / "models", "cpu", epochs=1)
    gold = manifest.loc[manifest["split"] == "test", ["path", "label"]]
    out = tmp_path / "eval"
    metrics = evaluate_artifact(artifact, gold, synthetic_dataset, out, "cpu")
    assert metrics["n"] == len(gold)
    lo, hi = metrics["ci95"]["accuracy"]
    assert lo <= metrics["accuracy"] <= hi
    for name in ("metrics.json", "confusion_matrix.png", "gradcam_examples.png"):
        assert (out / name).exists()
    assert read_card(artifact).metrics["test"]["accuracy"] == metrics["accuracy"]


def test_dinov2_probe_with_fake_features(manifest, synthetic_dataset, tmp_path):
    def fake_features(records):
        rng = np.random.default_rng(0)
        return np.eye(6)[[y for _, y in records]] + rng.normal(0, 0.05, (len(records), 6))

    gold = manifest.loc[manifest["split"] == "test", ["path", "label"]]
    result = run_dinov2_probe(manifest, gold, synthetic_dataset, rgb_condition.CLASS_NAMES, tmp_path, "cpu",
                              feature_fn=fake_features)
    assert result["gold_test"]["macro_f1"] > 0.9 and result["group_cv"]["mean"]["macro_f1"] > 0.9
    assert (tmp_path / "dinov2_probe.json").exists()


def test_cli_train_all_writes_summary_and_artifact(synthetic_dataset, tmp_path):
    processed, runs, models = tmp_path / "processed", tmp_path / "runs", tmp_path / "models"
    main(["prepare-data", "--task", "rgb_condition", "--data-root", str(synthetic_dataset),
          "--out", str(processed), "--test-fraction", "0.2", "--folds", "3"])
    config = tmp_path / "tiny.yaml"
    config.write_text(yaml.safe_dump(vars(TINY)))
    main(["train", "--mode", "all", "--config", str(config), "--manifest", str(processed / "manifest.csv"),
          "--gold", str(processed / "gold_review.csv"), "--data-root", str(synthetic_dataset),
          "--out", str(runs), "--models-dir", str(models), "--device", "cpu"])
    summary = json.loads((runs / "summary.json").read_text())
    assert {"naive_random_split", "group_cv", "gold_test"} <= set(summary)
    card = read_card(summary["artifact"])
    assert {"naive_random_split", "group_cv", "test"} <= set(card.metrics)
    assert pd.read_csv(processed / "manifest.csv", keep_default_na=False)["exclude_reason"].isin(
        ["", "duplicate", "label_conflict", "unreadable"]).all()
