"""Experiment runners: group cross-validation, the naive (leaky) baseline, and the final fit."""
import hashlib
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from solarsense_ml.inference.artifact import ModelCard, make_version, save_artifact
from solarsense_ml.models.factory import data_config
from solarsense_ml.tasks import get_task
from solarsense_ml.training.config import TrainConfig
from solarsense_ml.training.engine import Records, predict_probs, train_model
from solarsense_ml.training.metrics import classification_metrics


def records_for(df: pd.DataFrame, data_root: Path, class_names: list[str]) -> Records:
    index = {name: i for i, name in enumerate(class_names)}
    return [(Path(data_root) / p, index[label]) for p, label in zip(df["path"], df["label"])]


def _write_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def run_cv(cfg: TrainConfig, manifest: pd.DataFrame, data_root: Path, out_dir: Path, device: str) -> dict:
    """Group-aware k-fold CV on the trainval split (folds come from the manifest)."""
    classes = get_task(cfg.task).CLASS_NAMES
    tv = manifest[manifest["split"] == "trainval"]
    folds, best_epochs = [], []
    for k in sorted(tv["fold"].unique()):
        print(f"[cv] fold {k}")
        train, val = tv[tv["fold"] != k], tv[tv["fold"] == k]
        val_records = records_for(val, data_root, classes)
        model, history = train_model(cfg, records_for(train, data_root, classes), val_records, classes, device, cfg.epochs)
        probs, labels = predict_probs(model, val_records, cfg, device)
        folds.append(classification_metrics(labels, probs, classes) | {"fold": int(k), "best_epoch": history["best_epoch"]})
        best_epochs.append(history["best_epoch"])
    keys = ("accuracy", "macro_f1")
    result = {
        "folds": folds,
        "mean": {m: float(np.mean([f[m] for f in folds])) for m in keys},
        "std": {m: float(np.std([f[m] for f in folds])) for m in keys},
        "best_epochs": best_epochs,
    }
    _write_json(result, Path(out_dir) / "cv_metrics.json")
    return result


def run_naive_split(cfg: TrainConfig, manifest: pd.DataFrame, data_root: Path, out_dir: Path, device: str) -> dict:
    """What most published notebooks do: one random 80/20 split over ALL readable files,
    duplicates and label conflicts included. Reported only to show how much leakage inflates scores."""
    classes = get_task(cfg.task).CLASS_NAMES
    rows = manifest[manifest["exclude_reason"] != "unreadable"]
    train, val = train_test_split(rows, test_size=0.2, stratify=rows["label"], random_state=cfg.seed)
    val_records = records_for(val, data_root, classes)
    model, _ = train_model(cfg, records_for(train, data_root, classes), val_records, classes, device, cfg.epochs)
    probs, labels = predict_probs(model, val_records, cfg, device)
    result = classification_metrics(labels, probs, classes) | {"n_images": int(len(rows))}
    _write_json(result, Path(out_dir) / "naive_metrics.json")
    return result


def fit_final(cfg: TrainConfig, manifest: pd.DataFrame, data_root: Path, models_dir: Path,
              device: str, epochs: int) -> Path:
    """Train on every trainval image for a fixed number of epochs and save a versioned artifact."""
    task = get_task(cfg.task)
    tv = manifest[manifest["split"] == "trainval"]
    model, _ = train_model(cfg, records_for(tv, data_root, task.CLASS_NAMES), None, task.CLASS_NAMES, device, epochs)
    dc = data_config(model)
    card = ModelCard(
        task=cfg.task, version=make_version(cfg.backbone), backbone=cfg.backbone,
        class_names=task.CLASS_NAMES, display_names=task.DISPLAY_NAMES,
        img_size=cfg.img_size, mean=dc["mean"], std=dc["std"],
        created_at=datetime.now().isoformat(timespec="seconds"),
        training={"config": asdict(cfg), "epochs": epochs, "n_train": int(len(tv)),
                  "train_set_md5": hashlib.md5("\n".join(sorted(tv["path"])).encode()).hexdigest()},
        notes=task.NOTES,
    )
    return save_artifact(model.cpu(), card, Path(models_dir) / cfg.task / card.version)
