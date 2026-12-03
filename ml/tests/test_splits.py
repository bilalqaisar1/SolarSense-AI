import numpy as np
import pandas as pd
import pytest

from solarsense_ml.data.splits import assign_splits

LABELS = ["bird_drop", "clean", "dusty", "electrical_damage", "physical_damage", "snow_covered"]


@pytest.fixture
def manifest() -> pd.DataFrame:
    """120 usable rows (20 per class) in groups of 1-3, plus 10 excluded duplicates."""
    rng = np.random.default_rng(0)
    rows, group = [], 0
    for label in LABELS:
        left = 20
        while left:
            size = min(left, int(rng.integers(1, 4)))
            for _ in range(size):
                rows.append({"path": f"{label}/{len(rows)}.jpg", "label": label, "group_id": group,
                             "exclude_reason": "", "is_representative": True})
            left -= size
            group += 1
    for i in range(10):
        rows.append({"path": f"dup/{i}.jpg", "label": LABELS[i % 6], "group_id": rows[i]["group_id"],
                     "exclude_reason": "duplicate", "is_representative": False})
    return pd.DataFrame(rows)


def test_groups_never_cross_splits_or_folds(manifest):
    df = assign_splits(manifest)
    used = df[df["split"] != "excluded"]
    assert (used.groupby("group_id")["split"].nunique() == 1).all()
    assert (used.groupby("group_id")["fold"].nunique() == 1).all()


def test_excluded_rows_get_split_excluded(manifest):
    df = assign_splits(manifest)
    excluded = df[df["exclude_reason"] != ""]
    assert set(excluded["split"]) == {"excluded"}
    assert set(excluded["fold"]) == {-1}


def test_test_fraction_and_fold_numbers(manifest):
    df = assign_splits(manifest, test_fraction=0.15, n_folds=5)
    n_test = (df["split"] == "test").sum()
    assert 0.08 * 120 <= n_test <= 0.25 * 120
    assert set(df.loc[df["split"] == "test", "fold"]) == {-1}
    assert set(df.loc[df["split"] == "trainval", "fold"]) == {0, 1, 2, 3, 4}


def test_every_class_present_in_test(manifest):
    df = assign_splits(manifest)
    assert set(df.loc[df["split"] == "test", "label"]) == set(LABELS)


def test_split_is_deterministic_for_seed(manifest):
    a, b = assign_splits(manifest, seed=7), assign_splits(manifest, seed=7)
    pd.testing.assert_frame_equal(a, b)


def test_default_gold_fraction_gives_spec_sized_gold_set():
    # spec 6.6: hand-check a gold test set of 150-250 photos; ~705 usable images -> 25% ~ 176
    from solarsense_ml.cli import build_parser
    args = build_parser().parse_args(["prepare-data", "--task", "rgb_condition", "--data-root", "x", "--out", "y"])
    assert args.test_fraction == 0.25
    assert 150 <= round(705 * args.test_fraction) <= 250
