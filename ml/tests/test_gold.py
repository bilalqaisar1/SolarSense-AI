import pandas as pd
import pytest

from solarsense_ml.cli import main
from solarsense_ml.data.gold import load_gold, write_gold_review
from solarsense_ml.tasks import rgb_condition

CLASSES = rgb_condition.CLASS_NAMES


def _write(path, rows):
    pd.DataFrame(rows, columns=["path", "label", "verified_label", "notes"]).to_csv(path, index=False)


def test_load_gold_applies_verified_label_and_drop(tmp_path):
    csv = tmp_path / "gold_review.csv"
    _write(csv, [["a.jpg", "clean", "", ""], ["b.jpg", "dusty", " bird_drop ", "mislabelled"],
                 ["c.jpg", "clean", "drop", "blurry"]])
    gold = load_gold(csv, CLASSES)
    assert gold.set_index("path")["label"].to_dict() == {"a.jpg": "clean", "b.jpg": "bird_drop"}


def test_load_gold_rejects_unknown_label(tmp_path):
    csv = tmp_path / "gold_review.csv"
    _write(csv, [["a.jpg", "clean", "dirty", ""]])
    with pytest.raises(ValueError, match="dirty"):
        load_gold(csv, CLASSES)


def test_write_gold_review_preserves_existing_verified_labels(tmp_path):
    manifest = pd.DataFrame({"path": ["Clean/a.jpg", "Dusty/b.jpg", "Dusty/c.jpg"],
                             "label": ["clean", "dusty", "dusty"],
                             "split": ["test", "test", "trainval"]})
    out = tmp_path / "out"
    csv, html = write_gold_review(manifest, tmp_path / "data", out)
    reviewed = pd.read_csv(csv, keep_default_na=False)
    assert list(reviewed["path"]) == ["Clean/a.jpg", "Dusty/b.jpg"]
    reviewed.loc[1, "verified_label"] = "bird_drop"
    reviewed.to_csv(csv, index=False)

    write_gold_review(manifest, tmp_path / "data", out)  # re-running must not wipe manual work
    again = pd.read_csv(csv, keep_default_na=False).set_index("path")
    assert again.at["Dusty/b.jpg", "verified_label"] == "bird_drop"
    assert "Clean/a.jpg" in html.read_text(encoding="utf-8")


def test_prepare_data_cli_writes_manifest_and_gold(synthetic_dataset, tmp_path, capsys):
    out = tmp_path / "processed"
    main(["prepare-data", "--task", "rgb_condition", "--data-root", str(synthetic_dataset), "--out", str(out)])
    manifest = pd.read_csv(out / "manifest.csv", keep_default_na=False)
    assert {"split", "fold", "group_id", "exclude_reason"} <= set(manifest.columns)
    assert (out / "gold_review.csv").exists() and (out / "gold_review.html").exists()
    assert "group-disjoint: OK" in capsys.readouterr().out
