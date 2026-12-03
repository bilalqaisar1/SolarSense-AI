"""One-command experiment: group CV -> naive split -> final fit -> gold-test evaluation -> summary.json."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from solarsense_ml.data.gold import load_gold
from solarsense_ml.evaluation.evaluate import evaluate_artifact
from solarsense_ml.inference.artifact import read_card, write_card
from solarsense_ml.tasks import get_task
from solarsense_ml.training.config import TrainConfig
from solarsense_ml.training.runner import fit_final, run_cv, run_naive_split

_HEADLINE = ("accuracy", "macro_f1")


def run_all(cfg: TrainConfig, manifest: pd.DataFrame, data_root: Path, gold_csv: Path,
            out_dir: Path, models_dir: Path, device: str) -> dict:
    out_dir = Path(out_dir)
    gold = load_gold(gold_csv, get_task(cfg.task).CLASS_NAMES)  # fail fast on review typos, before training
    cv = run_cv(cfg, manifest, data_root, out_dir, device)
    naive = run_naive_split(cfg, manifest, data_root, out_dir, device)
    epochs = max(3, int(np.median(cv["best_epochs"])))
    print(f"[final] training on all trainval images for {epochs} epochs")
    artifact = fit_final(cfg, manifest, data_root, models_dir, device, epochs)
    test = evaluate_artifact(artifact, gold, data_root, out_dir / "gold_test", device)

    summary = {
        "task": cfg.task,
        "backbone": cfg.backbone,
        "artifact": str(artifact),
        "final_epochs": epochs,
        "naive_random_split": {k: naive[k] for k in _HEADLINE},
        "group_cv": {"mean": cv["mean"], "std": cv["std"]},
        "gold_test": {k: test[k] for k in (*_HEADLINE, "ci95", "n")},
    }
    card = read_card(artifact)
    card.metrics |= {"naive_random_split": summary["naive_random_split"], "group_cv": summary["group_cv"]}
    write_card(card, artifact)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Results (macro-F1) ===")
    print(f"naive random split (leaky): {naive['macro_f1']:.3f}")
    print(f"group CV (leak-free):       {cv['mean']['macro_f1']:.3f} +/- {cv['std']['macro_f1']:.3f}")
    lo, hi = test["ci95"]["macro_f1"]
    print(f"gold test (hand-checked):   {test['macro_f1']:.3f}  95% CI [{lo:.3f}, {hi:.3f}]  n={test['n']}")
    print(f"artifact: {artifact}")
    return summary
