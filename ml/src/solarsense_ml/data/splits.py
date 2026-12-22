"""Leak-free splits: a held-out gold test set plus cross-validation folds, both group-aware."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def assign_splits(manifest: pd.DataFrame, test_fraction: float = 0.25,
                  n_folds: int = 5, seed: int = 42) -> pd.DataFrame:
    """Add `split` ("trainval" | "test" | "excluded") and `fold` (0..n_folds-1, else -1).

    Only rows with an empty exclude_reason take part. Rows sharing a group_id always land
    in the same split and fold, so near-duplicates can never leak between train and test.
    """
    df = manifest.copy()
    df["split"] = "excluded"
    df["fold"] = -1
    use = df.index[df["exclude_reason"] == ""]

    outer = StratifiedGroupKFold(n_splits=max(2, round(1 / test_fraction)), shuffle=True, random_state=seed)
    trainval_pos, test_pos = next(outer.split(np.zeros(len(use)), df.loc[use, "label"], df.loc[use, "group_id"]))
    df.loc[use[test_pos], "split"] = "test"
    trainval = use[trainval_pos]
    df.loc[trainval, "split"] = "trainval"

    inner = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = inner.split(np.zeros(len(trainval)), df.loc[trainval, "label"], df.loc[trainval, "group_id"])
    for k, (_, val_pos) in enumerate(folds):
        df.loc[trainval[val_pos], "fold"] = k
    return df


def is_group_disjoint(df: pd.DataFrame) -> bool:
    used = df[df["split"] != "excluded"]
    return bool((used.groupby("group_id")["split"].nunique() == 1).all()
                and (used.groupby("group_id")["fold"].nunique() == 1).all())
