"""Baseline: frozen DINOv2 ViT-S/14 embeddings + logistic regression, on the same folds and gold set."""
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from solarsense_ml.data.dataset import ImageClassificationDataset
from solarsense_ml.data.transforms import build_eval_transform
from solarsense_ml.training.engine import Records
from solarsense_ml.training.metrics import bootstrap_ci, classification_metrics, macro_f1
from solarsense_ml.training.runner import records_for

DINOV2 = "vit_small_patch14_dinov2.lvd142m"


def dinov2_features(device: str, img_size: int = 224) -> Callable[[Records], np.ndarray]:
    import timm
    from timm.data import resolve_data_config

    model = timm.create_model(DINOV2, pretrained=True, num_classes=0, img_size=img_size).to(device).eval()
    cfg = resolve_data_config({}, model=model)
    transform = build_eval_transform(img_size, cfg["mean"], cfg["std"])

    def extract(records: Records) -> np.ndarray:
        loader = DataLoader(ImageClassificationDataset(records, transform), batch_size=32)
        with torch.no_grad():
            return np.concatenate([model(x.to(device)).cpu().numpy() for x, _ in loader])

    return extract


def _probe(C: float = 1.0) -> object:
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000, class_weight="balanced"))


def run_dinov2_probe(manifest: pd.DataFrame, gold: pd.DataFrame, data_root: Path, class_names: list[str],
                     out_dir: Path, device: str, feature_fn: Callable[[Records], np.ndarray] | None = None) -> dict:
    model_name = "custom-features" if feature_fn else DINOV2
    feature_fn = feature_fn or dinov2_features(device)
    tv = manifest[manifest["split"] == "trainval"].reset_index(drop=True)
    tv_records = records_for(tv, data_root, class_names)
    x_tv, y_tv = feature_fn(tv_records), np.array([y for _, y in tv_records])

    folds = []
    for k in sorted(tv["fold"].unique()):
        val = (tv["fold"] == k).to_numpy()
        probe = _probe().fit(x_tv[~val], y_tv[~val])
        probs = np.zeros((val.sum(), len(class_names)))
        probs[:, probe.classes_] = probe.predict_proba(x_tv[val])
        folds.append(classification_metrics(y_tv[val], probs, class_names))

    gold_records = records_for(gold, data_root, class_names)
    x_gold, y_gold = feature_fn(gold_records), np.array([y for _, y in gold_records])
    probe = _probe().fit(x_tv, y_tv)
    probs = np.zeros((len(y_gold), len(class_names)))
    probs[:, probe.classes_] = probe.predict_proba(x_gold)
    test = classification_metrics(y_gold, probs, class_names)
    preds = probs.argmax(1)
    test["ci95"] = {"accuracy": bootstrap_ci(y_gold, preds, accuracy_score),
                    "macro_f1": bootstrap_ci(y_gold, preds, macro_f1)}

    keys = ("accuracy", "macro_f1")
    result = {
        "model": model_name,
        "group_cv": {"mean": {m: float(np.mean([f[m] for f in folds])) for m in keys},
                     "std": {m: float(np.std([f[m] for f in folds])) for m in keys}},
        "gold_test": test,
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "dinov2_probe.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
