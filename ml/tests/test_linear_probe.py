import json

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from solarsense_ml.cli import main
from solarsense_ml.data.gold import load_gold
from solarsense_ml.data.manifest import read_manifest
from solarsense_ml.evaluation.dinov2_probe import _probe
from solarsense_ml.evaluation.gradcam import grad_cam
from solarsense_ml.inference.artifact import read_card
from solarsense_ml.inference.classifier import ImageClassifier
from solarsense_ml.models.factory import create_classifier
from solarsense_ml.tasks import rgb_condition
from solarsense_ml.training import linear_probe
from solarsense_ml.training.linear_probe import fold_probe_into_linear, run_probe_all

TINY_VIT = "vit_tiny_patch16_224"  # random weights in tests: no download


def _features(n=120, d=8, k=3, seed=0):
    rng = np.random.default_rng(seed)
    y = np.arange(n) % k
    x = rng.normal(size=(n, d)) * rng.uniform(0.5, 5, size=d) + rng.normal(size=d) * 3 + y[:, None] * 0.8
    return x, y


def test_folded_head_reproduces_the_probe_probabilities():
    x, y = _features()
    probe = _probe().fit(x, y)
    head = nn.Linear(8, 3)
    fold_probe_into_linear(probe, head)
    probs = torch.softmax(head(torch.tensor(x, dtype=torch.float32)), 1).detach().numpy()
    np.testing.assert_allclose(probs, probe.predict_proba(x), atol=1e-5)


def test_class_missing_from_training_never_gets_probability():
    x, y = _features(k=4)
    keep = y != 2
    probe = _probe().fit(x[keep], y[keep])
    head = nn.Linear(8, 4)
    fold_probe_into_linear(probe, head)
    probs = torch.softmax(head(torch.tensor(x, dtype=torch.float32)), 1).detach().numpy()
    assert probs[:, 2].max() < 1e-6
    np.testing.assert_allclose(probs[:, [0, 1, 3]], probe.predict_proba(x), atol=1e-5)


def test_grad_cam_on_a_vit_maps_the_patch_grid():
    torch.manual_seed(0)
    model = create_classifier(TINY_VIT, 6, pretrained=False, img_size=64).eval()
    cam = grad_cam(model, torch.randn(1, 3, 64, 64), class_idx=2)
    assert cam.shape == (4, 4) and cam.min() >= 0 and cam.max() == pytest.approx(1)


@pytest.fixture
def prepared(synthetic_dataset, tmp_path):
    processed = tmp_path / "processed"
    main(["prepare-data", "--task", "rgb_condition", "--data-root", str(synthetic_dataset),
          "--out", str(processed), "--test-fraction", "0.2", "--folds", "3"])
    return processed


def test_run_probe_all_exports_a_servable_evaluated_artifact(prepared, synthetic_dataset, tmp_path):
    runs, models = tmp_path / "runs", tmp_path / "models"
    summary = run_probe_all(read_manifest(prepared / "manifest.csv"), synthetic_dataset, prepared / "gold_review.csv",
                            runs, models, "cpu", backbone=TINY_VIT, img_size=64, pretrained=False)

    assert {"naive_random_split", "group_cv", "gold_test"} <= set(summary)
    gold = load_gold(prepared / "gold_review.csv", rgb_condition.CLASS_NAMES)
    assert summary["gold_test"]["n"] == len(gold)
    assert len(json.loads((runs / "cv_metrics.json").read_text())["folds"]) == 3
    for name in ("naive_metrics.json", "gold_test/metrics.json", "gold_test/confusion_matrix.png",
                 "gold_test/gradcam_examples.png"):
        assert (runs / name).exists(), name

    card = read_card(summary["artifact"])
    assert card.backbone == TINY_VIT and card.model_kwargs == {"img_size": 64} and card.img_size == 64
    assert {"naive_random_split", "group_cv", "test"} <= set(card.metrics)
    assert card.training["method"].startswith("linear probe")

    result = ImageClassifier.from_artifact(summary["artifact"]).predict(Image.new("RGB", (80, 60), "gray"), explain=True)
    assert result.heatmap.shape == (4, 4)
    assert sum(p.probability for p in result.probabilities) == pytest.approx(1, abs=1e-5)


def test_cli_train_probe_passes_its_arguments(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(linear_probe, "run_probe_all", lambda *a, **kw: seen.update(args=a, kwargs=kw) or {})
    monkeypatch.setattr("solarsense_ml.data.manifest.read_manifest", lambda p: f"manifest:{p.name}")
    main(["train-probe", "--manifest", "m.csv", "--gold", "g.csv", "--data-root", "d", "--out", "o",
          "--models-dir", "md", "--device", "cpu"])
    assert seen["args"][0] == "manifest:m.csv" and seen["args"][5] == "cpu"
    assert seen["kwargs"] == {"backbone": linear_probe.DINOV2, "img_size": 224}
