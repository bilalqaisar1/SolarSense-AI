"""Model 5 training run (ADR-M5-001) on synthetic crops with a tiny random ViT: no download, a few seconds."""
import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from solarsense_ml.data.transforms import THERMAL_PREPROCESSING
from solarsense_ml.inference.artifact import read_card
from solarsense_ml.inference.classifier import ImageClassifier
from solarsense_ml.tasks import thermal_fault
from solarsense_ml.training import thermal_probe
from solarsense_ml.training.thermal_probe import external_test_metrics, run_thermal_probe

CLASSES = thermal_fault.CLASS_NAMES
TINY_VIT = "vit_tiny_patch16_224"


def test_external_metrics_match_a_hand_count():
    rows = [  # (label, subset, source_name, split, predicted)
        ("healthy_panel", "direct", "Normal", "external_test", "healthy_panel"),
        ("healthy_panel", "direct", "Normal", "external_test", "healthy_panel"),
        ("healthy_panel", "direct", "Normal", "external_test", "healthy_panel"),
        ("healthy_panel", "direct", "Normal", "external_test", "shadow"),  # false alarm
        ("hot_cell", "direct", "Cell", "external_test", "hot_cell"),
        ("hot_cell", "direct", "Cell", "external_test", "break"),  # wrong class, but still a fault
        ("substring_open_circuit", "direct", "Open-Circuit Substring", "external_test", "substring_open_circuit"),
        ("short_circuit_panel", "direct", "Short Circuit", "external_test", "healthy_panel"),  # missed fault
        ("hot_cell", "approximate", "Multi-Cell", "external_test", "hot_cell"),
        ("hot_cell", "approximate", "Multi-Cell", "external_test", "debris_cover"),
        ("", "excluded", "Open-Circuit", "excluded", "healthy_panel"),
        ("", "excluded", "Open-Circuit", "excluded", "string_short_circuit"),
    ]
    df = pd.DataFrame(rows, columns=["label", "subset", "source_name", "split", "pred"])
    m = external_test_metrics(df, df["pred"].map(CLASSES.index).to_numpy(), CLASSES)

    d = m["direct"]
    assert d["n"] == 8 and d["accuracy"] == pytest.approx(5 / 8)
    assert {c: r["recall"] for c, r in d["recall"].items()} == pytest.approx(
        {"healthy_panel": 0.75, "hot_cell": 0.5, "short_circuit_panel": 0.0, "substring_open_circuit": 1.0})
    assert d["balanced_accuracy"] == pytest.approx((0.75 + 0.5 + 0 + 1) / 4)
    # F1 over the 4 labels: healthy P=3/4 R=3/4; hot_cell P=1 R=1/2; short circuit 0; substring 1 ("break" is a miss)
    assert d["macro_f1_4"] == pytest.approx((0.75 + 2 / 3 + 0 + 1) / 4)
    fd = d["fault_detection"]
    assert (fd["n_fault"], fd["n_normal"]) == (4, 4)
    assert fd["fault_recall"] == pytest.approx(3 / 4) and fd["false_alarm_rate"] == pytest.approx(1 / 4)
    cm = d["confusion_matrix"]
    assert cm["rows"] == thermal_probe.EXTERNAL_LABELS and cm["columns"] == CLASSES
    assert np.array(cm["counts"]).sum() == 8 and cm["counts"][1][CLASSES.index("break")] == 1

    a = m["approximate"]["Multi-Cell"]
    assert (a["n"], a["mapped_label"], a["predicted_as_mapped"], a["predicted_as_any_fault"]) == (
        2, "hot_cell", 0.5, 1.0)
    e = m["excluded_diagnostic"]["Open-Circuit"]
    assert e["n"] == 2 and e["predicted_as_any_fault"] == 0.5
    assert {p["label"] for p in e["top_predictions"]} == {"healthy_panel", "string_short_circuit"}


def _crop(label: str, seed: int, mode: str) -> Image.Image:
    """Tall crop with a bright band whose height depends on the class."""
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 60, (40, 24)).astype(np.uint8)
    k = CLASSES.index(label) if label in CLASSES else 3
    a[k * 4: k * 4 + 4] = 230
    img = Image.fromarray(a, "L")
    return img.convert("RGB") if mode == "RGB" else img


@pytest.fixture
def thermal_data(tmp_path):
    pvf_root, suas_root = tmp_path / "pvf", tmp_path / "suas"
    pvf, suas, seed = [], [], 0
    for label in CLASSES:
        for i in range(12):  # 10 trainval (2 per fold) + 2 test per class
            split, fold = ("trainval", i % 5) if i < 10 else ("test", -1)
            path = f"{label}/{label}_{i}.png"
            (pvf_root / label).mkdir(parents=True, exist_ok=True)
            _crop(label, seed := seed + 1, "RGB").save(pvf_root / path)
            pvf.append({"path": path, "label": label, "split": split, "fold": fold})
    for label, subset, source, split, n in [
            ("healthy_panel", "direct", "Normal", "external_test", 4), ("hot_cell", "direct", "Cell", "external_test", 3),
            ("substring_open_circuit", "direct", "Open-Circuit Substring", "external_test", 2),
            ("short_circuit_panel", "direct", "Short Circuit", "external_test", 2),
            ("hot_cell", "approximate", "Multi-Cell", "external_test", 2),
            ("", "excluded", "Open-Circuit", "excluded", 2)]:
        for i in range(n):
            path = f"{source}/{i}.jpg"
            (suas_root / source).mkdir(parents=True, exist_ok=True)
            _crop(label, seed := seed + 1, "L").save(suas_root / path)
            suas.append({"path": path, "label": label, "subset": subset, "source_name": source, "split": split})
    return pd.DataFrame(pvf), pd.DataFrame(suas), pvf_root, suas_root


def test_run_follows_the_preregistered_protocol(thermal_data, tmp_path, monkeypatch):
    pvf, suas, pvf_root, suas_root = thermal_data
    opened = []
    real_loader = thermal_probe.load_thermal
    monkeypatch.setattr(thermal_probe, "load_thermal", lambda p: opened.append(str(p)) or real_loader(p))

    s = run_thermal_probe(pvf, suas, pvf_root, suas_root, tmp_path / "run", tmp_path / "models", "cpu",
                          backbone=TINY_VIT, sizes=(32, 48), cs=(0.1, 1.0), views=2, pretrained=False)

    cands = s["candidates"]
    assert len(cands) == 8
    best = min(cands, key=lambda c: (-c["cv"]["mean"]["macro_f1"], c["img_size"], c["views"] > 0, c["C"]))
    assert s["winner"] == {k: best[k] for k in ("img_size", "views", "C")}
    assert all(c["overfitting"]["gap"] == pytest.approx(c["overfitting"]["train_macro_f1"]
                                                         - c["cv"]["mean"]["macro_f1"]) for c in cands)

    # protocol order: trainval only until the artifact exists, then PVF-10 test, then sUAS-IR
    test_paths = {str(pvf_root / p) for p in pvf.loc[pvf.split == "test", "path"]}
    first_test = min(i for i, p in enumerate(opened) if p in test_paths)
    first_suas = min(i for i, p in enumerate(opened) if p.startswith(str(suas_root)))
    assert all(p not in test_paths and not p.startswith(str(suas_root)) for p in opened[:first_test])
    assert first_test < first_suas and all(p not in test_paths for p in opened[first_suas:])

    card = read_card(s["artifact"])
    assert card.preprocessing == THERMAL_PREPROCESSING and card.task == thermal_fault.TASK
    assert card.img_size == best["img_size"] and card.model_kwargs == {"img_size": best["img_size"]}
    assert card.metrics["group_cv"]["mean"]["macro_f1"] == pytest.approx(best["cv"]["mean"]["macro_f1"])
    assert card.metrics["test"]["n"] == 20 and card.metrics["external_test"]["direct"]["n"] == 11
    assert card.training["fold_check_max_abs_diff"] < 1e-4
    assert s["internal_test"]["serving_path_max_abs_diff"] < 1e-4
    assert ImageClassifier.from_artifact(s["artifact"]).predict(_crop("shadow", 999, "RGB")).label in CLASSES

    run = tmp_path / "run"
    for f in ["cv_candidates.json", "cv_oof_metrics.json", "cv_oof_confusion_matrix.png", "summary.json",
              "internal_test/metrics.json", "internal_test/confusion_matrix.png", "external_test/metrics.json",
              "external_test/confusion_matrix_direct.png"]:
        assert (run / f).exists(), f
    oof = json.loads((run / "cv_oof_metrics.json").read_text())
    assert oof["n"] == 100 and len(oof["per_class"]) == 10


def test_cli_refuses_manifests_that_differ_from_the_preregistered_ones(tmp_path):
    from solarsense_ml.cli import main

    for name in thermal_probe.PREREGISTERED_SHA256:
        (tmp_path / name).write_text("path,label\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="pre-registered"):
        main(["train-thermal", "--manifests-dir", str(tmp_path), "--pvf10-root", str(tmp_path),
              "--suas-ir-root", str(tmp_path), "--out", str(tmp_path / "run")])
