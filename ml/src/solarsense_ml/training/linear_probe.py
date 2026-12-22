"""Model 1: frozen DINOv2 ViT-S/14 features + a logistic-regression head, exported as one servable model.

The probe (StandardScaler -> LogisticRegression, the same settings as the E2 baseline) is folded exactly into the
ViT's own linear head. The artifact is then an ordinary timm model: evaluation, Grad-CAM and the API serve it like
any fine-tuned backbone. Reported like every Model 1 candidate: group CV (the selection metric), the naive
random split (leakage contrast) and one evaluation of the saved artifact on the gold set."""
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader

from solarsense_ml.data.dataset import ImageClassificationDataset
from solarsense_ml.data.gold import load_gold
from solarsense_ml.data.transforms import build_eval_transform
from solarsense_ml.evaluation.dinov2_probe import DINOV2, _probe
from solarsense_ml.evaluation.evaluate import evaluate_artifact
from solarsense_ml.inference.artifact import ModelCard, make_version, read_card, save_artifact, write_card
from solarsense_ml.models.factory import create_classifier, data_config
from solarsense_ml.tasks import get_task
from solarsense_ml.training.metrics import classification_metrics
from solarsense_ml.training.runner import records_for

_HEADLINE = ("accuracy", "macro_f1")


def fold_probe_into_linear(probe, head: nn.Linear) -> None:
    """Write scaler + multinomial logistic regression into `head` so softmax(head(f)) == probe.predict_proba(f)."""
    scaler, lr = probe[0], probe[-1]
    if lr.coef_.shape[0] != len(lr.classes_):
        raise ValueError("expected a multinomial probe (3+ classes seen in training)")
    w = lr.coef_ / scaler.scale_  # (z - mean) / scale folded into the weights
    weight = np.zeros((head.out_features, w.shape[1]))
    bias = np.full(head.out_features, -1e4)  # a class absent from training can never win
    weight[lr.classes_], bias[lr.classes_] = w, lr.intercept_ - w @ scaler.mean_
    with torch.no_grad():
        head.weight.copy_(torch.as_tensor(weight, dtype=head.weight.dtype))
        head.bias.copy_(torch.as_tensor(bias, dtype=head.bias.dtype))


def _features(model: nn.Module, records, img_size: int, device: str) -> np.ndarray:
    dc = data_config(model)
    loader = DataLoader(ImageClassificationDataset(records, build_eval_transform(img_size, dc["mean"], dc["std"])),
                        batch_size=32)
    with torch.no_grad():  # the head's input: exactly what the folded probe will see at serving time
        return np.concatenate([model.forward_head(model.forward_features(x.to(device)), pre_logits=True).cpu().numpy()
                               for x, _ in loader])


def _probs(probe, x: np.ndarray, n_classes: int) -> np.ndarray:
    out = np.zeros((len(x), n_classes))
    out[:, probe.classes_] = probe.predict_proba(x)
    return out


def _summarise(folds: list[dict]) -> dict:
    return {"mean": {m: float(np.mean([f[m] for f in folds])) for m in _HEADLINE},
            "std": {m: float(np.std([f[m] for f in folds])) for m in _HEADLINE}}


def _write_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def run_probe_all(manifest: pd.DataFrame, data_root: Path, gold_csv: Path, out_dir: Path, models_dir: Path,
                  device: str, task: str = "rgb_condition", backbone: str = DINOV2, img_size: int = 224,
                  pretrained: bool = True, seed: int = 42) -> dict:
    out_dir, t = Path(out_dir), get_task(task)
    classes, k = t.CLASS_NAMES, len(t.CLASS_NAMES)
    gold = load_gold(gold_csv, classes)  # fail fast on review typos, before the slow feature pass
    model = create_classifier(backbone, k, pretrained=pretrained, img_size=img_size).to(device).eval()

    rows = manifest[manifest["exclude_reason"] != "unreadable"].reset_index(drop=True)
    print(f"[features] {backbone} on {len(rows)} images ({device})")
    feats = _features(model, records_for(rows, data_root, classes), img_size, device)
    y = rows["label"].map(classes.index).to_numpy()
    tv = (rows["split"] == "trainval").to_numpy()

    folds = []
    for f in sorted(rows.loc[tv, "fold"].unique()):
        val = tv & (rows["fold"] == f).to_numpy()
        fit = _probe().fit(feats[tv & ~val], y[tv & ~val])
        folds.append(classification_metrics(y[val], _probs(fit, feats[val], k), classes) | {"fold": int(f)})
    cv = {"folds": folds} | _summarise(folds)
    _write_json(cv, out_dir / "cv_metrics.json")

    # same 80/20 split as the fine-tuned runs (all readable files, duplicates included): leakage contrast only
    train, val = train_test_split(rows, test_size=0.2, stratify=rows["label"], random_state=seed)
    fit = _probe().fit(feats[train.index], y[train.index])
    naive = classification_metrics(y[val.index], _probs(fit, feats[val.index], k), classes) | {"n_images": len(rows)}
    _write_json(naive, out_dir / "naive_metrics.json")

    probe = _probe().fit(feats[tv], y[tv])
    head = model.get_classifier()
    fold_probe_into_linear(probe, head)
    with torch.no_grad():
        folded = torch.softmax(head(torch.as_tensor(feats[tv], dtype=torch.float32, device=device)), 1).cpu().numpy()
    gap = float(np.abs(folded - _probs(probe, feats[tv], k)).max())
    if gap > 1e-4:
        raise RuntimeError(f"folded head disagrees with the probe by {gap:.2e}")

    lr = probe[-1]
    card = ModelCard(
        task=task, version=make_version("dinov2_probe" if backbone == DINOV2 else f"{backbone}_probe"),
        backbone=backbone, class_names=classes, display_names=t.DISPLAY_NAMES, img_size=img_size,
        mean=data_config(model)["mean"], std=data_config(model)["std"],
        created_at=datetime.now().isoformat(timespec="seconds"), model_kwargs={"img_size": img_size},
        training={"method": "linear probe on frozen pretrained features (StandardScaler + LogisticRegression, "
                            "folded into the model's linear head)",
                  "probe": {"C": lr.C, "max_iter": lr.max_iter, "class_weight": lr.class_weight},
                  "feature_dim": int(feats.shape[1]), "n_train": int(tv.sum()), "fold_check_max_abs_diff": gap,
                  "train_set_md5": hashlib.md5("\n".join(sorted(rows.loc[tv, "path"])).encode()).hexdigest()},
        notes=t.NOTES,
    )
    artifact = save_artifact(model.cpu(), card, Path(models_dir) / task / card.version)
    test = evaluate_artifact(artifact, gold, data_root, out_dir / "gold_test", device)

    summary = {
        "task": task, "backbone": backbone, "method": "linear_probe", "artifact": str(artifact),
        "naive_random_split": {m: naive[m] for m in _HEADLINE},
        "group_cv": {"mean": cv["mean"], "std": cv["std"]},
        "gold_test": {m: test[m] for m in (*_HEADLINE, "ci95", "n")},
    }
    card = read_card(artifact)  # evaluate_artifact added the gold-test metrics
    card.metrics |= {"naive_random_split": summary["naive_random_split"], "group_cv": summary["group_cv"]}
    write_card(card, artifact)
    _write_json(summary, out_dir / "summary.json")

    print("\n=== Results (macro-F1) ===")
    print(f"naive random split (leaky): {naive['macro_f1']:.3f}")
    print(f"group CV (leak-free):       {cv['mean']['macro_f1']:.3f} +/- {cv['std']['macro_f1']:.3f}")
    lo, hi = test["ci95"]["macro_f1"]
    print(f"gold test:                  {test['macro_f1']:.3f}  95% CI [{lo:.3f}, {hi:.3f}]  n={test['n']}")
    print(f"artifact: {artifact}")
    return summary
