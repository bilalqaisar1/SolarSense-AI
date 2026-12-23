"""Model 5: frozen DINOv2 ViT-S/14 + logistic regression on thermal crops, run exactly as ADR-M5-001 fixes it.

PVF-10 cross-validation picks one of 8 candidates (input size x augmentation x C). The winner is refit on all of
trainval, folded into the ViT's linear head and saved. Only then is the saved artifact evaluated: once on PVF-10's
test split and, after that, once on sUAS-IR (docs/model5/decisions.md). Nothing reads a test image before then."""
import hashlib
import json
from datetime import datetime
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from solarsense_ml.data.dataset import ImageClassificationDataset, load_thermal
from solarsense_ml.data.transforms import (THERMAL_PREPROCESSING, build_thermal_eval_transform,
                                           build_thermal_train_transform)
from solarsense_ml.evaluation.dinov2_probe import DINOV2, _probe
from solarsense_ml.evaluation.evaluate import _plot_confusion
from solarsense_ml.inference.artifact import ModelCard, load_artifact, make_version, save_artifact, write_card
from solarsense_ml.inference.classifier import ImageClassifier
from solarsense_ml.models.factory import create_classifier, data_config
from solarsense_ml.tasks import thermal_fault
from solarsense_ml.training.linear_probe import _probs, fold_probe_into_linear
from solarsense_ml.training.metrics import bootstrap_ci, classification_metrics, macro_f1

HEALTHY = "healthy_panel"
EXTERNAL_LABELS = ["healthy_panel", "hot_cell", "short_circuit_panel", "substring_open_circuit"]  # sUAS-IR direct
# Step 1 manifests the protocol was registered against (docs/model5/decisions.md)
PREREGISTERED_SHA256 = {
    "pvf10_manifest.csv": "b21e683a002ba54522c45e5cfa7c066a14a765bcab1da1622ae690b61f93332e",
    "suas_ir_manifest.csv": "27f4a8a32e1ab15390235ae15643fefd3795398d951ec205fa2164f9427717a9",
}


def _write_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def _embed(model, paths: list[Path], transform, device: str) -> np.ndarray:
    """Pre-logits class token, the head's input. num_workers=0 keeps augmentation draws on the seeded RNG."""
    ds = ImageClassificationDataset([(p, 0) for p in paths], transform, lambda p: load_thermal(p))  # late-bound
    with torch.no_grad():
        return np.concatenate([model.forward_head(model.forward_features(x.to(device)), pre_logits=True).cpu().numpy()
                               for x, _ in DataLoader(ds, batch_size=32)])


def _cached(path: Path, compute) -> np.ndarray:
    if path.exists():
        return np.load(path)
    x = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, x)
    return x


def _predict(artifact: Path, paths: list[Path], device: str) -> np.ndarray:
    """Class probabilities from the saved artifact, with the serving transform, in batches."""
    model, card = load_artifact(artifact, device)
    ds = ImageClassificationDataset([(p, 0) for p in paths], build_thermal_eval_transform(card.img_size, card.mean,
                                                                                         card.std),
                                    lambda p: load_thermal(p))
    with torch.no_grad():
        return np.concatenate([torch.softmax(model(x.to(device)), 1).cpu().numpy()
                               for x, _ in DataLoader(ds, batch_size=32)])


def external_test_metrics(df: pd.DataFrame, pred: np.ndarray, class_names: list[str]) -> dict:
    """ADR-M5-001 external test. df: sUAS-IR manifest rows; pred: predicted class index for each row."""
    idx, pred, df = {c: i for i, c in enumerate(class_names)}, np.asarray(pred), df.reset_index(drop=True)
    h, labels = idx[HEALTHY], [idx[c] for c in EXTERNAL_LABELS]
    d = ((df["subset"] == "direct") & (df["split"] == "external_test")).to_numpy()
    yt, yp = df.loc[d, "label"].map(idx).to_numpy(), pred[d]

    def bal_acc(t, p):
        return float(np.mean([(p[t == c] == c).mean() for c in labels if (t == c).any()]))

    def f1_4(t, p):  # a prediction into one of the other 6 classes is a miss for the true class
        return float(f1_score(t, p, labels=labels, average="macro", zero_division=0))

    recall = {}
    for c in EXTERNAL_LABELS:
        m = yt == idx[c]
        recall[c] = {"n": int(m.sum()), "recall": float((yp[m] == idx[c]).mean()),
                     "ci95": bootstrap_ci(yt[m], yp[m], accuracy_score)}
    fault = yt != h
    out = {"direct": {
        "n": int(d.sum()), "recall": recall,
        "balanced_accuracy": float(np.mean([r["recall"] for r in recall.values()])),
        "balanced_accuracy_ci95": bootstrap_ci(yt, yp, bal_acc),
        "macro_f1_4": f1_4(yt, yp), "macro_f1_4_ci95": bootstrap_ci(yt, yp, f1_4),
        "accuracy": float((yt == yp).mean()),
        "fault_detection": {"n_fault": int(fault.sum()), "fault_recall": float((yp[fault] != h).mean()),
                            "n_normal": int((~fault).sum()), "false_alarm_rate": float((yp[~fault] != h).mean())},
        "confusion_matrix": {"rows": EXTERNAL_LABELS, "columns": class_names,
                             "counts": [np.bincount(yp[yt == idx[c]], minlength=len(class_names)).tolist()
                                        for c in EXTERNAL_LABELS]},
    }}

    a = ((df["subset"] == "approximate") & (df["split"] == "external_test")).to_numpy()
    out["approximate"] = {}
    for source, g in df[a].groupby("source_name"):
        p = pred[g.index]
        out["approximate"][source] = {"n": len(g), "mapped_label": g["label"].iloc[0],
                                      "predicted_as_mapped": float((p == idx[g["label"].iloc[0]]).mean()),
                                      "predicted_as_any_fault": float((p != h).mean())}
    out["excluded_diagnostic"] = {}
    for source, g in df[(df["subset"] == "excluded").to_numpy()].groupby("source_name"):
        p = pred[g.index]
        top = pd.Series(p).map(dict(enumerate(class_names))).value_counts(normalize=True).head(3)
        out["excluded_diagnostic"][source] = {
            "n": len(g), "predicted_as_any_fault": float((p != h).mean()),
            "top_predictions": [{"label": k, "share": float(v)} for k, v in top.items()]}
    return out


def run_thermal_probe(pvf10: pd.DataFrame, suas: pd.DataFrame, pvf10_root: Path, suas_root: Path, out_dir: Path,
                      models_dir: Path, device: str, backbone: str = DINOV2, sizes=(112, 224), cs=(0.1, 1.0),
                      views: int = 3, pretrained: bool = True, seed: int = 42,
                      manifest_sha256: dict | None = None) -> dict:
    out_dir, t = Path(out_dir), thermal_fault
    classes, k = t.CLASS_NAMES, len(t.CLASS_NAMES)
    tv = pvf10[pvf10["split"] == "trainval"].reset_index(drop=True)
    paths = [Path(pvf10_root) / p for p in tv["path"]]
    y, fold = tv["label"].map(classes.index).to_numpy(), tv["fold"].to_numpy()
    key = hashlib.sha256("\n".join(tv["path"]).encode()).hexdigest()[:12]

    # 1. features of the trainval crops: plain view, and `views` augmented views (seeded once per input size)
    feats = {}
    for size in sizes:
        model = create_classifier(backbone, k, pretrained=pretrained, img_size=size).to(device).eval()
        dc = data_config(model)
        stem = out_dir / "feature_cache" / f"{backbone}_{size}_{key}"
        print(f"[features] {backbone} at {size}px on {len(paths)} trainval crops (+{views} augmented views)")
        plain = _cached(Path(f"{stem}_plain.npy"), lambda: _embed(
            model, paths, build_thermal_eval_transform(size, dc["mean"], dc["std"]), device))

        def augmented():
            torch.manual_seed(seed)
            tf = build_thermal_train_transform(size, dc["mean"], dc["std"])
            return np.stack([_embed(model, paths, tf, device) for _ in range(views)])
        feats[size] = (plain, _cached(Path(f"{stem}_aug{views}_seed{seed}.npy"), augmented))

    # 2. model selection: 5-fold CV on trainval only
    candidates, oof = [], {}
    for size, n_views, c in product(sizes, (0, views), cs):
        plain, aug = feats[size]
        folds, probs = [], np.zeros((len(y), k))
        for f in sorted(np.unique(fold)):
            va, tr = fold == f, fold != f
            x_fit = np.concatenate([plain[tr], *aug[:n_views, tr]])
            probe = _probe(c).fit(x_fit, np.tile(y[tr], n_views + 1))
            probs[va] = _probs(probe, plain[va], k)
            folds.append({"fold": int(f), "macro_f1": macro_f1(y[va], probs[va].argmax(1)),
                          "accuracy": float((y[va] == probs[va].argmax(1)).mean()),
                          "train_macro_f1": macro_f1(y[tr], _probs(probe, plain[tr], k).argmax(1))})
        cv = {s: {m: float(getattr(np, s)([f[m] for f in folds])) for m in ("macro_f1", "accuracy")}
              for s in ("mean", "std")}
        train = float(np.mean([f["train_macro_f1"] for f in folds]))
        candidates.append({"img_size": size, "views": n_views, "C": c, "cv": cv, "folds": folds,
                           "overfitting": {"train_macro_f1": train, "gap": train - cv["mean"]["macro_f1"]}})
        oof[(size, n_views, c)] = probs
        print(f"[cv] {size}px views={n_views} C={c}: macro-F1 {cv['mean']['macro_f1']:.3f} "
              f"+/- {cv['std']['macro_f1']:.3f} (train {train:.3f})")
    best = min(candidates, key=lambda c: (-c["cv"]["mean"]["macro_f1"], c["img_size"], c["views"] > 0, c["C"]))
    winner = {m: best[m] for m in ("img_size", "views", "C")}
    _write_json({"winner": winner, "candidates": candidates}, out_dir / "cv_candidates.json")
    oof_metrics = classification_metrics(y, oof[tuple(winner.values())], classes)
    _write_json(oof_metrics | {"candidate": winner}, out_dir / "cv_oof_metrics.json")
    _plot_confusion(oof_metrics["confusion_matrix"], classes, out_dir / "cv_oof_confusion_matrix.png")

    # 3. refit the winner on all of trainval, fold it into the ViT head, save
    size, n_views, c = winner.values()
    plain, aug = feats[size]
    probe = _probe(c).fit(np.concatenate([plain, *aug[:n_views]]), np.tile(y, n_views + 1))
    model = create_classifier(backbone, k, pretrained=pretrained, img_size=size).eval()
    fold_probe_into_linear(probe, model.get_classifier())
    with torch.no_grad():
        folded = torch.softmax(model.get_classifier()(torch.as_tensor(plain, dtype=torch.float32)), 1).numpy()
    gap = float(np.abs(folded - _probs(probe, plain, k)).max())
    if gap > 1e-4:
        raise RuntimeError(f"folded head disagrees with the probe by {gap:.2e}")
    dc = data_config(model)
    card = ModelCard(
        task=t.TASK, version=make_version("dinov2_thermal_probe" if backbone == DINOV2 else f"{backbone}_thermal"),
        backbone=backbone, class_names=classes, display_names=t.DISPLAY_NAMES, img_size=size, mean=dc["mean"],
        std=dc["std"], created_at=datetime.now().isoformat(timespec="seconds"), model_kwargs={"img_size": size},
        preprocessing=THERMAL_PREPROCESSING, notes=t.NOTES,
        metrics={"group_cv": best["cv"], "cv_train_macro_f1": best["overfitting"]["train_macro_f1"]},
        training={"method": "linear probe on frozen pretrained features (StandardScaler + LogisticRegression, "
                            "folded into the model's linear head); protocol docs/model5/decisions.md ADR-M5-001",
                  "probe": {"C": c, "max_iter": 2000, "class_weight": "balanced"},
                  "augmentation": {"views": n_views, "seed": seed}, "feature_dim": int(plain.shape[1]),
                  "n_train": len(y), "train_macro_f1": macro_f1(y, folded.argmax(1)),
                  "fold_check_max_abs_diff": gap, "manifest_sha256": manifest_sha256 or {},
                  "data_licence": "PVF-10: non-commercial research use only; the weights inherit that restriction"},
    )
    artifact = save_artifact(model, card, Path(models_dir) / t.TASK / card.version)
    print(f"[artifact] {artifact}  winner {winner}")

    # 4. internal test, once, through the saved artifact
    test = pvf10[pvf10["split"] == "test"].reset_index(drop=True)
    test_paths = [Path(pvf10_root) / p for p in test["path"]]
    yt, probs = test["label"].map(classes.index).to_numpy(), _predict(artifact, test_paths, device)
    serving = ImageClassifier.from_artifact(artifact, device)  # the API's own path agrees with the batch path
    served = np.array([[p.probability for p in sorted(serving.predict(load_thermal(q)).probabilities,
                                                      key=lambda p: classes.index(p.label))] for q in test_paths[:8]])
    internal = classification_metrics(yt, probs, classes) | {
        "ci95": {"accuracy": bootstrap_ci(yt, probs.argmax(1), accuracy_score),
                 "macro_f1": bootstrap_ci(yt, probs.argmax(1), macro_f1)},
        "serving_path_max_abs_diff": float(np.abs(served - probs[:8]).max())}
    _write_json(internal, out_dir / "internal_test" / "metrics.json")
    _plot_confusion(internal["confusion_matrix"], classes, out_dir / "internal_test" / "confusion_matrix.png")

    # 5. external test, once, after the internal test
    suas = suas.reset_index(drop=True)
    pred = _predict(artifact, [Path(suas_root) / p for p in suas["path"]], device).argmax(1)
    external = external_test_metrics(suas, pred, classes)
    _write_json(external, out_dir / "external_test" / "metrics.json")
    cm = external["direct"]["confusion_matrix"]
    _plot_confusion(cm["counts"], classes, out_dir / "external_test" / "confusion_matrix_direct.png", cm["rows"])

    d = external["direct"]
    card.metrics |= {"test": {m: internal[m] for m in ("n", "accuracy", "macro_f1", "ci95")},
                     "external_test": {"dataset": "sUAS-IR (CC BY 4.0)", "direct": {
                         m: d[m] for m in ("n", "balanced_accuracy", "macro_f1_4", "accuracy", "fault_detection")}}}
    write_card(card, artifact)
    summary = {"task": t.TASK, "backbone": backbone, "artifact": str(artifact), "winner": winner,
               "candidates": candidates, "group_cv": best["cv"], "internal_test": internal, "external_test": external}
    _write_json(summary, out_dir / "summary.json")

    print("\n=== Results ===")
    print(f"group CV macro-F1:    {best['cv']['mean']['macro_f1']:.3f} +/- {best['cv']['std']['macro_f1']:.3f}")
    lo, hi = internal["ci95"]["macro_f1"]
    print(f"PVF-10 test macro-F1: {internal['macro_f1']:.3f}  95% CI [{lo:.3f}, {hi:.3f}]  n={internal['n']}")
    print(f"sUAS-IR direct: balanced accuracy {d['balanced_accuracy']:.3f}, macro-F1(4) {d['macro_f1_4']:.3f}, "
          f"fault recall {d['fault_detection']['fault_recall']:.3f}, "
          f"false alarms {d['fault_detection']['false_alarm_rate']:.3f}")
    print(f"artifact: {artifact}")
    return summary
