import numpy as np
from sklearn.metrics import accuracy_score

from solarsense_ml.training.metrics import bootstrap_ci, classification_metrics

CLASSES = ["a", "b", "c", "d", "e", "f"]


def test_metrics_perfect_predictions():
    y = np.array([0, 1, 2, 3, 4, 5, 0])
    m = classification_metrics(y, np.eye(6)[y], CLASSES)
    assert m["accuracy"] == 1.0 and m["macro_f1"] == 1.0
    assert m["per_class"]["c"]["support"] == 1


def test_metrics_confusion_matrix_shape_with_missing_classes():
    y = np.array([0, 0, 1])
    probs = np.eye(6)[[0, 1, 1]]
    m = classification_metrics(y, probs, CLASSES)
    assert np.array(m["confusion_matrix"]).shape == (6, 6)
    assert m["confusion_matrix"][0] == [1, 1, 0, 0, 0, 0]


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 6, 200)
    y_pred = np.where(rng.random(200) < 0.7, y_true, (y_true + 1) % 6)
    lo, hi = bootstrap_ci(y_true, y_pred, accuracy_score, n=500)
    assert lo < accuracy_score(y_true, y_pred) < hi
    assert 0.5 < lo and hi < 0.9
