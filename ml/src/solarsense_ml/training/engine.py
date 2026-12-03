"""Training loop and batch prediction for image classifiers."""
import copy
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from solarsense_ml.data.dataset import ImageClassificationDataset
from solarsense_ml.data.transforms import build_eval_transform, build_train_transform
from solarsense_ml.models.factory import create_classifier, data_config
from solarsense_ml.training.config import TrainConfig
from solarsense_ml.training.metrics import macro_f1

Records = list[tuple[Path, int]]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(device: str) -> str:
    return ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device


def _workers(cfg: TrainConfig, device: str) -> int:
    return cfg.num_workers if device.startswith("cuda") else 0  # worker processes are slow to spawn on Windows/CPU


def _class_weights(records: Records, n_classes: int) -> torch.Tensor:
    counts = np.bincount([y for _, y in records], minlength=n_classes).astype(float)
    weights = np.where(counts > 0, counts.sum() / (n_classes * np.maximum(counts, 1)), 0.0)
    return torch.tensor(weights, dtype=torch.float32)


def predict_probs(model: nn.Module, records: Records, cfg: TrainConfig, device: str) -> tuple[np.ndarray, np.ndarray]:
    dc = data_config(model)
    ds = ImageClassificationDataset(records, build_eval_transform(cfg.img_size, dc["mean"], dc["std"]))
    loader = DataLoader(ds, batch_size=cfg.batch_size, num_workers=_workers(cfg, device))
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            probs.append(torch.softmax(model(x.to(device)), dim=1).cpu().numpy())
            labels.append(y.numpy())
    return np.concatenate(probs), np.concatenate(labels)


def train_model(cfg: TrainConfig, train_records: Records, val_records: Records | None,
                class_names: list[str], device: str, epochs: int) -> tuple[nn.Module, dict]:
    """Fine-tune a pretrained backbone. With val_records, keep the best-macro-F1 epoch and stop early."""
    seed_everything(cfg.seed)
    model = create_classifier(cfg.backbone, len(class_names), cfg.pretrained).to(device)
    dc = data_config(model)
    train_ds = ImageClassificationDataset(train_records, build_train_transform(cfg.img_size, dc["mean"], dc["std"]))
    loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=_workers(cfg, device))

    weight = _class_weights(train_records, len(class_names)).to(device) if cfg.class_weighting else None
    loss_fn = nn.CrossEntropyLoss(weight=weight, label_smoothing=cfg.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs * len(loader)))
    use_amp = cfg.mixed_precision and device.startswith("cuda")
    scaler = torch.amp.GradScaler(enabled=use_amp)

    history = {"train_loss": [], "val_macro_f1": [], "best_epoch": epochs}
    best_f1, best_state, stale = -1.0, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        total, seen = 0.0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type="cuda" if use_amp else "cpu", enabled=use_amp):
                loss = loss_fn(model(x), y)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += loss.item() * len(y)
            seen += len(y)
        history["train_loss"].append(total / max(seen, 1))

        if val_records:
            probs, labels = predict_probs(model, val_records, cfg, device)
            f1 = macro_f1(labels, probs.argmax(1))
            history["val_macro_f1"].append(f1)
            print(f"  epoch {epoch:>2}/{epochs}  loss {history['train_loss'][-1]:.4f}  val macro-F1 {f1:.4f}")
            if f1 > best_f1:
                best_f1, best_state, stale = f1, copy.deepcopy(model.state_dict()), 0
                history["best_epoch"] = epoch
            else:
                stale += 1
                if stale >= cfg.early_stopping_patience:
                    break
        else:
            print(f"  epoch {epoch:>2}/{epochs}  loss {history['train_loss'][-1]:.4f}")
    if best_state is not None:
        model.load_state_dict(best_state)
    return model.eval(), history
