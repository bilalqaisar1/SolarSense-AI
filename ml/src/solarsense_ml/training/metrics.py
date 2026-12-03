"""Classification metrics with bootstrap confidence intervals."""
from collections.abc import Callable

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support


def macro_f1(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def classification_metrics(y_true: np.ndarray, y_prob: np.ndarray, class_names: list[str]) -> dict:
    labels = list(range(len(class_names)))
    y_pred = y_prob.argmax(axis=1)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": macro_f1(y_true, y_pred),
        "per_class": {name: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                             "support": int(s[i])} for i, name in enumerate(class_names)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, metric: Callable,
                 n: int = 1000, seed: int = 42) -> tuple[float, float]:
    """95% percentile interval of `metric` over test-set resamples (small test sets => wide intervals)."""
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    idx = rng.integers(0, len(y_true), (n, len(y_true)))
    scores = [metric(y_true[i], y_pred[i]) for i in idx]
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))
