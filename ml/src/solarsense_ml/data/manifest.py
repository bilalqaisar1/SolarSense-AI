"""Build a per-image manifest with duplicate clusters, leakage groups and exclusion reasons.

The dataset on disk is only read, never modified.
"""
from pathlib import Path

import pandas as pd
from PIL import Image

from solarsense_ml.data.hashing import dhash, hamming, md5_file

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
COLUMNS = ["path", "label", "md5", "dhash", "width", "height",
           "dup_cluster", "group_id", "is_representative", "exclude_reason"]


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        self.parent[self.find(a)] = self.find(b)

    def dense_ids(self) -> list[int]:
        roots: dict[int, int] = {}
        return [roots.setdefault(self.find(i), len(roots)) for i in range(len(self.parent))]


def _scan(data_root: Path, class_map: dict[str, str]) -> list[dict]:
    rows = []
    for path in sorted(data_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
            continue
        rel = path.relative_to(data_root)
        if len(rel.parts) < 2 or rel.parts[0] not in class_map:
            continue
        row = {"path": rel.as_posix(), "label": class_map[rel.parts[0]], "md5": md5_file(path),
               "dhash": "", "width": 0, "height": 0, "exclude_reason": ""}
        try:
            with Image.open(path) as im:
                im.load()
                row.update(width=im.width, height=im.height, dhash=f"{dhash(im):016x}")
        except Exception:  # any decode failure means the file cannot be used
            row["exclude_reason"] = "unreadable"
        rows.append(row)
    return rows


def build_manifest(data_root: Path, class_map: dict[str, str],
                   near_dup_threshold: int = 6, group_threshold: int = 10) -> pd.DataFrame:
    """One row per image file.

    dup_cluster: exact copies (same bytes) and near copies (dHash distance <= near_dup_threshold).
    group_id: looser clusters (<= group_threshold) that must stay on one side of every split.
    exclude_reason: "" (usable), "duplicate" (non-representative copy), "label_conflict"
    (cluster filed under more than one class), "unreadable".
    """
    if near_dup_threshold > group_threshold:
        raise ValueError("near_dup_threshold must be <= group_threshold")
    df = pd.DataFrame(_scan(Path(data_root), class_map))
    if df.empty:
        raise ValueError(f"no images found under {data_root} for classes {sorted(class_map)}")

    readable = [i for i in range(len(df)) if df.at[i, "exclude_reason"] == ""]
    hashes = {i: int(df.at[i, "dhash"], 16) for i in readable}
    dup, grp = _UnionFind(len(df)), _UnionFind(len(df))
    for n, i in enumerate(readable):
        for j in readable[n + 1:]:
            d = hamming(hashes[i], hashes[j])
            if d <= group_threshold:
                grp.union(i, j)
                if d <= near_dup_threshold:  # identical bytes give d == 0, so exact copies land here too
                    dup.union(i, j)
    df["dup_cluster"] = dup.dense_ids()
    df["group_id"] = grp.dense_ids()
    return resolve_duplicates(df)[COLUMNS]


def resolve_duplicates(df: pd.DataFrame, label_col: str = "label") -> pd.DataFrame:
    """Within each dup_cluster: exclude every copy if the copies disagree on `label_col` ("label_conflict"),
    otherwise keep the largest image (then first path) and mark the rest "duplicate". Rows already excluded
    take no part. Modifies and returns `df`."""
    ok = df["exclude_reason"] == ""
    n_labels = df[ok].groupby("dup_cluster")[label_col].nunique()
    conflicts = n_labels[n_labels > 1].index
    df.loc[ok & df["dup_cluster"].isin(conflicts), "exclude_reason"] = "label_conflict"

    df["is_representative"] = False
    usable = df[df["exclude_reason"] == ""].assign(area=lambda d: d["width"] * d["height"])
    reps = usable.sort_values(["area", "path"], ascending=[False, True]).groupby("dup_cluster").head(1).index
    df.loc[reps, "is_representative"] = True
    df.loc[(df["exclude_reason"] == "") & ~df["is_representative"], "exclude_reason"] = "duplicate"
    return df


def read_manifest(path: Path) -> pd.DataFrame:
    """Read a manifest CSV keeping empty strings (an empty exclude_reason means "usable")."""
    return pd.read_csv(path, keep_default_na=False)
