"""Evaluate an artifact on the hand-checked gold test set: metrics, 95% CIs, confusion matrix, Grad-CAM grid."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import accuracy_score  # noqa: E402
from torchvision import transforms as T  # noqa: E402

from solarsense_ml.data.dataset import load_rgb  # noqa: E402
from solarsense_ml.data.transforms import build_eval_transform  # noqa: E402
from solarsense_ml.evaluation.gradcam import grad_cam  # noqa: E402
from solarsense_ml.inference.artifact import load_artifact, write_card  # noqa: E402
from solarsense_ml.training.config import TrainConfig  # noqa: E402
from solarsense_ml.training.engine import predict_probs  # noqa: E402
from solarsense_ml.training.metrics import bootstrap_ci, classification_metrics, macro_f1  # noqa: E402
from solarsense_ml.training.runner import records_for  # noqa: E402


def _plot_confusion(cm: list[list[int]], names: list[str], path: Path, rows: list[str] | None = None) -> None:
    """`rows`: true-class names when they differ from the predicted ones (default: the same `names`)."""
    cm, rows = np.array(cm), rows or names
    fig, ax = plt.subplots(figsize=(7, 6 if len(rows) > 4 else 4.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(rows)), rows)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for i, j in np.ndindex(cm.shape):
        ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_gradcam(model, card, records, labels, preds, probs, device: str, path: Path, per_class: int = 4) -> None:
    show = T.Compose([T.Resize(int(card.img_size / 0.875)), T.CenterCrop(card.img_size)])
    to_input = build_eval_transform(card.img_size, card.mean, card.std)
    picks = [i for c in range(len(card.class_names)) for i in np.flatnonzero(labels == c)[:per_class]]
    cols = per_class
    rows = max(1, int(np.ceil(len(picks) / cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, picks):
        img = load_rgb(records[i][0])
        cam = grad_cam(model, to_input(img).unsqueeze(0).to(device), int(preds[i]))
        cam = np.asarray(Image.fromarray(np.uint8(cam * 255)).resize((card.img_size,) * 2, Image.BILINEAR)) / 255
        ax.imshow(show(img))
        ax.imshow(cam, cmap="jet", alpha=0.4)
        ok = "ok" if labels[i] == preds[i] else "WRONG"
        ax.set_title(f"{card.class_names[labels[i]]} -> {card.class_names[preds[i]]}\n"
                     f"{probs[i, preds[i]]:.2f} ({ok})", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def evaluate_artifact(artifact_dir: Path, gold: pd.DataFrame, data_root: Path, out_dir: Path, device: str) -> dict:
    model, card = load_artifact(artifact_dir, device)
    cfg = TrainConfig(task=card.task, backbone=card.backbone, img_size=card.img_size, num_workers=2)
    records = records_for(gold, data_root, card.class_names)
    probs, labels = predict_probs(model, records, cfg, device)
    preds = probs.argmax(1)
    metrics = classification_metrics(labels, probs, card.class_names)
    metrics["ci95"] = {"accuracy": bootstrap_ci(labels, preds, accuracy_score),
                       "macro_f1": bootstrap_ci(labels, preds, macro_f1)}

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _plot_confusion(metrics["confusion_matrix"], card.class_names, out_dir / "confusion_matrix.png")
    _plot_gradcam(model, card, records, labels, preds, probs, device, out_dir / "gradcam_examples.png")

    card.metrics["test"] = {k: metrics[k] for k in ("n", "accuracy", "macro_f1", "ci95")}
    write_card(card, artifact_dir)
    return metrics
