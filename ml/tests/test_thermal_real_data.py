"""Checks on the real, prepared Model 5 manifests. They are git-ignored, so these tests skip on a fresh clone.

Create them with `solarsense-ml prepare-thermal` (see docs/model5/dataset_preparation.md).
"""
import hashlib
from pathlib import Path

import pytest

from solarsense_ml.data.manifest import read_manifest
from solarsense_ml.data.thermal import check_pvf10_split
from solarsense_ml.tasks import thermal_fault

PREP = Path(__file__).resolve().parents[2] / "data" / "processed" / "thermal_fault"
pytestmark = pytest.mark.skipif(not (PREP / "pvf10_manifest.csv").exists(),
                                reason="needs the prepared PVF-10 and sUAS-IR manifests (git-ignored)")


@pytest.fixture(scope="module")
def pvf():
    return read_manifest(PREP / "pvf10_manifest.csv")


@pytest.fixture(scope="module")
def suas():
    return read_manifest(PREP / "suas_ir_manifest.csv")


def test_pvf10_manifest_matches_the_dataset_inspection(pvf):
    assert len(pvf) == 5579
    assert pvf["exclude_reason"].value_counts().to_dict() == {"": 5572, "duplicate": 7}
    assert sorted(pvf["label"].unique()) == thermal_fault.CLASS_NAMES
    assert pvf["source_split"].value_counts().to_dict() == {"train": 5025, "test": 554}
    assert pvf["frame"].nunique() == 1236
    assert pvf["group_id"].nunique() == 287


def test_pvf10_split_is_leak_free_with_every_class_everywhere(pvf):
    assert check_pvf10_split(pvf) == []
    used = pvf[pvf["split"] != "excluded"]
    assert 0.17 <= (used["split"] == "test").mean() <= 0.23
    assert sorted(used.loc[used["split"] == "trainval", "fold"].unique()) == [0, 1, 2, 3, 4]


def test_suas_ir_manifest_applies_the_approved_mapping(suas):
    assert len(suas) == 3675
    assert suas["subset"].value_counts().to_dict() == {"direct": 3131, "excluded": 446, "approximate": 98}
    assert suas["exclude_reason"].value_counts().to_dict() == {"": 3229, "no_pvf10_class": 431, "ambiguous_label": 15}
    assert set(suas["split"]) == {"external_test", "excluded"}


def test_no_image_is_in_both_datasets(pvf, suas):
    assert not set(pvf["md5"]) & set(suas["md5"])


def test_manifests_are_unchanged_since_preparation():
    for line in (PREP / "SHA256SUMS.txt").read_text().splitlines():
        digest, name = line.split("  ")
        assert hashlib.sha256((PREP / name).read_bytes()).hexdigest() == digest, name
