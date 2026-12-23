"""Model 5 data preparation: PVF-10 manifest with a flight-segment group split, and the sUAS-IR external test.

Both datasets are only read, never modified. See docs/model5/dataset_preparation.md for the method.
"""
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from solarsense_ml.data.hashing import md5_file
from solarsense_ml.data.manifest import IMAGE_EXTS, resolve_duplicates
from solarsense_ml.data.splits import assign_splits, is_group_disjoint
from solarsense_ml.tasks.thermal_fault import CLASS_MAP

SOURCES = {
    "pvf10": {
        "name": "PVF-10",
        "url": "https://github.com/wangbobby1026/PVF-Dataset",
        "licence": "Free for non-commercial research only. Commercial use, including training, evaluating or "
                   "deploying models for commercial software or services, needs a paid written licence from the "
                   "rights holder. Do not redistribute the images.",
        "citation": "Wang, B. et al. (2024). PVF-10: A high-resolution unmanned aerial vehicle thermal infrared image "
                    "dataset for fine-grained photovoltaic fault classification. Applied Energy 376, 124187. "
                    "https://doi.org/10.1016/j.apenergy.2024.124187",
        "archive": "PVF-10.zip, sha256 5bbedd95fd99b98198fcea84017c9243af8d4e8aeef307a3bd77200919195189",
    },
    "suas_ir": {
        "name": "sUAS Infrared Image Dataset for Photovoltaic Module Fault Classification",
        "url": "https://zenodo.org/records/20860870",
        "licence": "CC BY 4.0",
        "citation": "Schaefer, C. (2026). sUAS Infrared Image Dataset for Photovoltaic Module Fault Classification. "
                    "Zenodo. https://doi.org/10.5281/zenodo.20860870",
        "archive": "PV_Fault_Classification_Dataset.zip, md5 9f8a4dc88a5e1474cdd30697079286bf",
    },
}

SEGMENT_GAP_S = 120
_CROP_NAME = re.compile(r"^(DJI_(\d{14})_\d{4}_T)_\d+$")  # DJI_<YYYYMMDDhhmmss>_<frame no.>_T_<crop no.>
PVF10_COLUMNS = ["path", "label", "source_split", "frame", "md5", "width", "height",
                 "dup_cluster", "group_id", "is_representative", "exclude_reason"]

# sUAS-IR folder -> (class name in the Zenodo record, PVF-10 label, subset, exclude_reason). Approved mapping:
# "approximate" rows are reported separately from the headline "direct" ones.
SUAS_IR_CLASSES: dict[str, tuple[str, str, str, str]] = {
    "1": ("Cell", "hot_cell", "direct", ""),
    "2": ("Multi-Cell", "hot_cell", "approximate", ""),
    "3": ("Open-Circuit Substring", "substring_open_circuit", "direct", ""),
    "4": ("Open-Circuit", "", "excluded", "no_pvf10_class"),  # whole module heated; per-crop scaling hides it
    "5": ("Open-Circuit Multi-Substring", "substring_open_circuit", "approximate", ""),
    "6": ("Short-Circuit Substring", "", "excluded", "ambiguous_label"),  # named a substring fault, looks like hot spots
    "7": ("Short Circuit", "short_circuit_panel", "direct", ""),
    "8": ("Normal", "healthy_panel", "direct", ""),
}
SUAS_IR_COLUMNS = ["path", "source_class", "source_name", "label", "subset", "md5", "width", "height",
                   "dup_cluster", "is_representative", "exclude_reason", "split"]


def pvf10_class(folder: str) -> str:
    """'05hot cell' -> 'hot_cell', matched by name: PVF-10's numeric prefixes differ between train/ and test/."""
    name = re.sub(r"^\d+", "", folder).strip().lower()
    if name not in CLASS_MAP:
        raise ValueError(f"unknown PVF-10 class folder {folder!r}")
    return CLASS_MAP[name]


def flight_segments(times: list[datetime], gap_s: int = SEGMENT_GAP_S) -> list[int]:
    """Segment number for each timestamp: a new segment starts after more than `gap_s` seconds without a frame."""
    ids, seg, prev = {}, -1, None
    for t in sorted(set(times)):
        if prev is None or (t - prev).total_seconds() > gap_s:
            seg += 1
        ids[t], prev = seg, t
    return [ids[t] for t in times]


def _images(root: Path):
    for path in sorted(Path(root).rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
            yield path, path.relative_to(root)


def _size(path: Path) -> tuple[int, int] | None:
    try:
        with Image.open(path) as im:
            im.load()
            return im.size
    except Exception:  # any decode failure means the file cannot be used
        return None


def build_pvf10_manifest(root: Path, gap_s: int = SEGMENT_GAP_S) -> pd.DataFrame:
    """One row per crop under `root` = PVF_10_Ori (<train|test>/<class folder>/DJI_..._T_<n>.tif).

    group_id is the flight segment, so neighbouring modules and overlapping frames never cross a split.
    PVF-10's own train/test assignment is kept only as `source_split`: it leaks frames between its halves.
    """
    rows = []
    for path, rel in _images(root):
        m = _CROP_NAME.match(path.stem)
        if len(rel.parts) != 3 or rel.parts[0] not in ("train", "test") or not m:
            raise ValueError(f"not a PVF-10 crop (expected <train|test>/<class>/DJI_<time>_<frame>_T_<n>): {rel.as_posix()}")
        size = _size(path)
        rows.append({"path": rel.as_posix(), "label": pvf10_class(rel.parts[1]), "source_split": rel.parts[0],
                     "frame": m[1], "time": datetime.strptime(m[2], "%Y%m%d%H%M%S"), "md5": md5_file(path),
                     "width": size[0] if size else 0, "height": size[1] if size else 0,
                     "exclude_reason": "" if size else "unreadable"})
    if not rows:
        raise ValueError(f"no PVF-10 crops under {root}")
    df = pd.DataFrame(rows)
    df["group_id"] = flight_segments(list(df["time"]), gap_s)
    df["dup_cluster"] = df.groupby("md5").ngroup()  # exact copies only: dHash cannot tell thermal crops apart
    return resolve_duplicates(df)[PVF10_COLUMNS]


def build_suas_ir_manifest(root: Path) -> pd.DataFrame:
    """One row per crop under `root` = PV_Fault_Classification_Dataset (<1-8>/<n>.jpg), mapped to PVF-10 labels.

    Usable rows get split "external_test"; nothing from sUAS-IR can ever be "trainval" or "test".
    """
    rows = []
    for path, rel in _images(root):
        if len(rel.parts) != 2 or rel.parts[0] not in SUAS_IR_CLASSES:
            raise ValueError(f"not an sUAS-IR crop (expected <1-8>/<file>): {rel.as_posix()}")
        name, label, subset, reason = SUAS_IR_CLASSES[rel.parts[0]]
        size = _size(path)
        rows.append({"path": rel.as_posix(), "source_class": rel.parts[0], "source_name": name, "label": label,
                     "subset": subset, "md5": md5_file(path), "width": size[0] if size else 0,
                     "height": size[1] if size else 0, "exclude_reason": reason if size else "unreadable"})
    if not rows:
        raise ValueError(f"no sUAS-IR crops under {root}")
    df = pd.DataFrame(rows)
    df["dup_cluster"] = df.groupby("md5").ngroup()
    df = resolve_duplicates(df, label_col="source_class")  # Cell vs Multi-Cell copies conflict despite one label
    df["split"] = df["exclude_reason"].map(lambda r: "external_test" if r == "" else "excluded")
    return df[SUAS_IR_COLUMNS]


PALETTE_SPREAD_LIMIT = 15.0  # ADR-M5-001: mean RGB distance of a brightness bin's colours to their mean


def luminance_palette_check(pixels, bins: int = 32, min_pixels: int = 20) -> dict:
    """Is brightness a one-to-one function of the palette colour, so grayscale keeps the colour order?

    Pixels (N x 3 RGB) are binned by the luminance ThermalGray uses. In a one-to-one palette each bin holds one
    colour, so its colours barely spread; two different colours with one brightness give a large spread.
    """
    px = np.asarray(pixels, dtype=np.float64).reshape(-1, 3)
    idx = np.minimum((px @ np.array([0.299, 0.587, 0.114]) * bins / 256).astype(int), bins - 1)
    rows = []
    for b in np.unique(idx):
        p = px[idx == b]
        if len(p) >= min_pixels:
            rows.append({"bin": int(b), "pixels": int(len(p)), "mean_rgb": [round(float(v), 1) for v in p.mean(0)],
                         "spread": round(float(np.linalg.norm(p - p.mean(0), axis=1).mean()), 2)})
    weighted = sum(r["pixels"] * r["spread"] for r in rows) / sum(r["pixels"] for r in rows)
    worst = max(rows, key=lambda r: r["spread"])
    return {"weighted_spread": round(weighted, 2), "worst_bin": worst, "limit": PALETTE_SPREAD_LIMIT,
            "ok": weighted <= PALETTE_SPREAD_LIMIT, "bins": rows}


def check_pvf10_split(df: pd.DataFrame) -> list[str]:
    """Problems with a split PVF-10 manifest; an empty list means it is leak-free and every class is everywhere."""
    used = df[df["split"] != "excluded"]
    problems = []
    if not is_group_disjoint(df):
        problems.append("a flight segment spans the test set or more than one fold")
    for col in ("frame", "md5"):
        if (used.groupby(col)[["split", "fold"]].nunique() > 1).any().any():
            problems.append(f"a {col} appears on both sides of a split")
    classes = set(used["label"])
    if missing := classes - set(used.loc[used["split"] == "test", "label"]):
        problems.append(f"classes missing from the test set: {sorted(missing)}")
    for k in sorted(used.loc[used["split"] == "trainval", "fold"].unique()):
        if missing := classes - set(used.loc[used["fold"] == k, "label"]):
            problems.append(f"classes missing from fold {k}: {sorted(missing)}")
    return problems


def _summary(pvf: pd.DataFrame, suas: pd.DataFrame, parameters: dict) -> dict:
    used = pvf[pvf["split"] != "excluded"]
    part = used["split"].where(used["split"] == "test", "fold_" + used["fold"].astype(str))
    ext = suas[suas["split"] == "external_test"]
    return {
        "parameters": parameters,
        "pvf10": {
            "images": len(pvf), "usable": len(used),
            "exclusions": pvf.loc[pvf["exclude_reason"] != "", "exclude_reason"].value_counts().sort_index().to_dict(),
            "frames": pvf["frame"].nunique(), "flight_segments": pvf["group_id"].nunique(),
            "test_share": round(float((used["split"] == "test").mean()), 3),
            "counts": pd.crosstab(used["label"], part).to_dict(orient="index"),
        },
        "suas_ir": {
            "images": len(suas),
            "external_test": ext["subset"].value_counts().sort_index().to_dict(),
            "exclusions": suas.loc[suas["exclude_reason"] != "", "exclude_reason"].value_counts().sort_index().to_dict(),
            "by_source_class": {k: {"name": n, "label": lab, "subset": sub, "images": int((suas["source_class"] == k).sum()),
                                    "external_test": int((ext["source_class"] == k).sum())}
                                for k, (n, lab, sub, _) in SUAS_IR_CLASSES.items()},
        },
        "sources": SOURCES,
    }


def prepare_thermal(pvf10_root: Path, suas_ir_root: Path, out: Path, gap_s: int = SEGMENT_GAP_S,
                    test_fraction: float = 0.2, n_folds: int = 5, seed: int = 42) -> dict:
    """Build, split and check both manifests; write them with checksums and a summary into `out` only."""
    pvf = assign_splits(build_pvf10_manifest(pvf10_root, gap_s), test_fraction, n_folds, seed)
    suas = build_suas_ir_manifest(suas_ir_root)
    if problems := check_pvf10_split(pvf):
        raise ValueError("PVF-10 split failed its checks: " + "; ".join(problems))
    if shared := set(pvf["md5"]) & set(suas["md5"]):
        raise ValueError(f"{len(shared)} image(s) appear in both PVF-10 and sUAS-IR")

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifests = {"pvf10_manifest.csv": pvf, "suas_ir_manifest.csv": suas}
    for name, df in manifests.items():
        df.to_csv(out / name, index=False)
    (out / "SHA256SUMS.txt").write_text(
        "".join(f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  {n}\n" for n in manifests), encoding="utf-8")
    summary = _summary(pvf, suas, {"segment_gap_s": gap_s, "test_fraction": test_fraction, "folds": n_folds,
                                   "seed": seed})
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=int), encoding="utf-8")
    return json.loads(json.dumps(summary, default=int))  # plain Python types, exactly as written
