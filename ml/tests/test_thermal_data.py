"""Model 5 data preparation: PVF-10 (training + internal test) and sUAS-IR (external test) manifests."""
import hashlib
import json
import shutil
from datetime import datetime, timedelta

import pytest

from synthetic import PVF10_FIRST_FRAME, PVF10_LABELS, PVF10_TEST_FOLDERS, PVF10_TRAIN_FOLDERS
from solarsense_ml.cli import main
from solarsense_ml.data.splits import assign_splits
from solarsense_ml.data.thermal import (SUAS_IR_CLASSES, build_pvf10_manifest, build_suas_ir_manifest,
                                        check_pvf10_split, flight_segments, prepare_thermal, pvf10_class)
from solarsense_ml.tasks import thermal_fault

F0 = PVF10_FIRST_FRAME


def _split(root):
    return assign_splits(build_pvf10_manifest(root), test_fraction=0.2, n_folds=5, seed=42)


def _rows(df, *stems):
    return df.set_index(df["path"].str.rsplit("/", n=1).str[-1].str.removesuffix(".tif")).loc[list(stems)]


# --- label mapping -----------------------------------------------------------------------------------------------

def test_class_names_are_the_ten_pvf10_classes():
    assert thermal_fault.CLASS_NAMES == PVF10_LABELS


def test_pvf10_class_matches_folder_names_not_numeric_prefixes():
    assert pvf10_class("01bottom dirt") == "bottom_dirt"
    assert pvf10_class("01substring open circuit") == "substring_open_circuit"
    assert pvf10_class("03Debris cover") == pvf10_class("04Debris cover") == "debris_cover"


def test_unknown_pvf10_class_folder_fails_loudly():
    with pytest.raises(ValueError, match="11mystery"):
        pvf10_class("11mystery")


def test_every_pvf10_crop_gets_the_label_of_its_folder_name(synthetic_pvf10):
    df = build_pvf10_manifest(synthetic_pvf10)
    expected = {v: k for k, v in PVF10_TRAIN_FOLDERS.items()} | {v: k for k, v in PVF10_TEST_FOLDERS.items()}
    assert (df["path"].str.split("/").str[1].map(expected) == df["label"]).all()
    assert sorted(df["label"].unique()) == PVF10_LABELS


def test_pvf10_wrong_root_or_file_name_fails_loudly(synthetic_pvf10, tmp_path):
    with pytest.raises(ValueError, match="not a PVF-10 crop"):
        build_pvf10_manifest(tmp_path)  # one level too high
    (synthetic_pvf10 / "train" / "02break" / "IMG_0001.tif").write_bytes(b"x")
    with pytest.raises(ValueError, match="IMG_0001"):
        build_pvf10_manifest(synthetic_pvf10)


# --- duplicates --------------------------------------------------------------------------------------------------

def test_crop_saved_twice_keeps_one_representative(synthetic_pvf10):
    a, b = _rows(build_pvf10_manifest(synthetic_pvf10), f"{F0}_000002", f"{F0}_000011").itertuples()
    assert a.dup_cluster == b.dup_cluster
    assert {a.exclude_reason, b.exclude_reason} == {"", "duplicate"}
    assert sorted([a.is_representative, b.is_representative]) == [False, True]


def test_copy_across_official_split_is_deduplicated(synthetic_pvf10):
    rows = _rows(build_pvf10_manifest(synthetic_pvf10), f"{F0}_000003", f"{F0}_000012")
    assert set(rows["source_split"]) == {"train", "test"}
    assert sorted(rows["exclude_reason"]) == ["", "duplicate"]


def test_crop_under_two_classes_is_excluded_as_label_conflict(synthetic_pvf10):
    rows = _rows(build_pvf10_manifest(synthetic_pvf10), f"{F0}_000004", f"{F0}_000013")
    assert set(rows["label"]) == {"healthy_panel", "hot_cell"}
    assert set(rows["exclude_reason"]) == {"label_conflict"}


def test_unreadable_crop_is_excluded_and_non_images_are_skipped(synthetic_pvf10):
    df = build_pvf10_manifest(synthetic_pvf10)
    assert _rows(df, f"{F0}_000014")["exclude_reason"].item() == "unreadable"
    assert not df["path"].str.endswith(".db").any()


# --- flight segments and splits ----------------------------------------------------------------------------------

def test_flight_segment_starts_after_a_gap_longer_than_the_limit():
    t = datetime(2023, 2, 22, 13, 0, 0)
    times = [t, t + timedelta(seconds=120), t + timedelta(seconds=241), t + timedelta(days=1), t]
    assert flight_segments(times, gap_s=120) == [0, 0, 1, 2, 0]


def test_all_crops_of_a_frame_share_one_flight_segment(synthetic_pvf10):
    df = build_pvf10_manifest(synthetic_pvf10)
    assert (df.groupby("frame")["group_id"].nunique() == 1).all()
    assert df["group_id"].nunique() == 30


def test_split_follows_flight_segments_not_pvf10_official_split(synthetic_pvf10):
    df = _split(synthetic_pvf10)
    assert check_pvf10_split(df) == []
    used = df[df["split"] != "excluded"]
    # PVF-10's own test/ crops end up on both sides: its split is ignored
    assert set(used.loc[used["source_split"] == "test", "split"]) == {"test", "trainval"}
    # frames that PVF-10 split between its train/ and test/ stay on one side of ours
    mixed = used.groupby("frame")["source_split"].nunique().loc[lambda s: s > 1].index
    assert len(mixed) > 0
    assert (used[used["frame"].isin(mixed)].groupby("frame")["split"].nunique() == 1).all()


def test_about_20_percent_test_and_5_folds_with_every_class(synthetic_pvf10):
    used = _split(synthetic_pvf10).query("split != 'excluded'")
    assert 0.12 <= (used["split"] == "test").mean() <= 0.28
    assert set(used.loc[used["split"] == "trainval", "fold"]) == {0, 1, 2, 3, 4}
    assert set(used.loc[used["split"] == "test", "label"]) == set(PVF10_LABELS)
    for k in range(5):
        assert set(used.loc[used["fold"] == k, "label"]) == set(PVF10_LABELS)


def test_check_reports_a_leaked_segment_and_a_class_missing_from_test(synthetic_pvf10):
    df = _split(synthetic_pvf10)
    leaked = df.copy()
    leaked.loc[leaked.index[leaked["split"] == "test"][0], ["split", "fold"]] = ["trainval", 0]
    assert any("flight segment" in p for p in check_pvf10_split(leaked))
    no_break = df[~((df["split"] == "test") & (df["label"] == "break"))]
    assert any("test set" in p and "break" in p for p in check_pvf10_split(no_break))


# --- sUAS-IR -----------------------------------------------------------------------------------------------------

def test_suas_ir_mapping_is_the_approved_one():
    assert {k: (v[1], v[2]) for k, v in SUAS_IR_CLASSES.items()} == {
        "1": ("hot_cell", "direct"),
        "2": ("hot_cell", "approximate"),
        "3": ("substring_open_circuit", "direct"),
        "4": ("", "excluded"),
        "5": ("substring_open_circuit", "approximate"),
        "6": ("", "excluded"),
        "7": ("short_circuit_panel", "direct"),
        "8": ("healthy_panel", "direct"),
    }
    assert {v[1] for v in SUAS_IR_CLASSES.values()} - {""} <= set(thermal_fault.CLASS_NAMES)


def test_suas_ir_manifest_applies_the_mapping(synthetic_suas_ir):
    df = build_suas_ir_manifest(synthetic_suas_ir).set_index("path")
    assert set(df["split"]) == {"external_test", "excluded"}  # never trainval or test: it can't leak into training
    assert set(df.loc[df["source_class"].isin(["4", "6"]), "split"]) == {"excluded"}
    assert set(df.loc[df["source_class"] == "4", "exclude_reason"]) == {"no_pvf10_class"}
    assert set(df.loc[df["source_class"] == "6", "exclude_reason"]) == {"ambiguous_label"}
    assert df.at["5/5_1.jpg", "subset"] == "approximate" and df.at["5/5_1.jpg", "split"] == "external_test"
    assert df.at["7/7_1.jpg", "label"] == "short_circuit_panel" and df.at["7/7_1.jpg", "subset"] == "direct"


def test_suas_ir_duplicates_and_cross_class_copies(synthetic_suas_ir):
    df = build_suas_ir_manifest(synthetic_suas_ir).set_index("path")
    assert sorted(df.loc[["8/8_1.jpg", "8/8_99.jpg"], "exclude_reason"]) == ["", "duplicate"]
    # Cell and Multi-Cell both map to hot_cell, but a crop filed under both is still a labelling conflict
    assert set(df.loc[["1/1_1.jpg", "2/2_99.jpg"], "exclude_reason"]) == {"label_conflict"}


def test_unknown_suas_ir_folder_fails_loudly(synthetic_suas_ir):
    (synthetic_suas_ir / "9").mkdir()
    shutil.copy(synthetic_suas_ir / "8" / "8_1.jpg", synthetic_suas_ir / "9" / "9_1.jpg")
    with pytest.raises(ValueError, match="9/9_1.jpg"):
        build_suas_ir_manifest(synthetic_suas_ir)


# --- isolation and outputs ---------------------------------------------------------------------------------------

def _snapshot(root):
    return {p.relative_to(root).as_posix(): hashlib.md5(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}


def test_cli_writes_only_its_outputs_and_never_touches_the_datasets(synthetic_pvf10, synthetic_suas_ir, tmp_path):
    before = _snapshot(tmp_path)
    out = tmp_path / "prepared"
    main(["prepare-thermal", "--pvf10-root", str(synthetic_pvf10), "--suas-ir-root", str(synthetic_suas_ir),
          "--out", str(out)])
    after = _snapshot(tmp_path)
    assert {k: v for k, v in after.items() if not k.startswith("prepared/")} == before
    assert {p.name for p in out.iterdir()} == {"SHA256SUMS.txt", "pvf10_manifest.csv", "summary.json",
                                               "suas_ir_manifest.csv"}
    sums = dict(line.split("  ")[::-1] for line in (out / "SHA256SUMS.txt").read_text().splitlines())
    assert sums == {n: hashlib.sha256((out / n).read_bytes()).hexdigest() for n in ("pvf10_manifest.csv",
                                                                                    "suas_ir_manifest.csv")}


def test_an_image_in_both_datasets_is_rejected_before_anything_is_written(synthetic_pvf10, synthetic_suas_ir, tmp_path):
    shutil.copy(synthetic_pvf10 / "train" / "02break" / f"{F0}_000002.tif", synthetic_suas_ir / "8" / "8_50.tif")
    with pytest.raises(ValueError, match="both"):
        prepare_thermal(synthetic_pvf10, synthetic_suas_ir, tmp_path / "prepared")
    assert not (tmp_path / "prepared").exists()


def test_summary_records_counts_parameters_and_licences(synthetic_pvf10, synthetic_suas_ir, tmp_path):
    summary = prepare_thermal(synthetic_pvf10, synthetic_suas_ir, tmp_path / "prepared")
    assert summary == json.loads((tmp_path / "prepared" / "summary.json").read_text())
    assert summary["parameters"] == {"segment_gap_s": 120, "test_fraction": 0.2, "folds": 5, "seed": 42}
    assert summary["pvf10"]["flight_segments"] == 30
    assert summary["pvf10"]["exclusions"] == {"duplicate": 2, "label_conflict": 2, "unreadable": 1}
    assert summary["suas_ir"]["external_test"] == {"approximate": 6, "direct": 11}
    assert "non-commercial" in summary["sources"]["pvf10"]["licence"]
    assert summary["sources"]["suas_ir"]["licence"] == "CC BY 4.0"
