"""Gold test set: the held-out images a human re-checks before they are used for final metrics."""
import html
from pathlib import Path

import pandas as pd

REVIEW_COLUMNS = ["path", "label", "verified_label", "notes"]


def write_gold_review(manifest: pd.DataFrame, data_root: Path, out_dir: Path) -> tuple[Path, Path]:
    """Write gold_review.csv (to fill in) and gold_review.html (to look at) for all test rows.

    An existing CSV is merged, never overwritten, so manual review work survives re-runs.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path, html_path = out_dir / "gold_review.csv", out_dir / "gold_review.html"
    review = manifest.loc[manifest["split"] == "test", ["path", "label"]].sort_values("path").reset_index(drop=True)
    review["verified_label"], review["notes"] = "", ""
    if csv_path.exists():
        old = pd.read_csv(csv_path, keep_default_na=False, dtype=str).set_index("path")
        for col in ("verified_label", "notes"):
            review[col] = review["path"].map(old[col]).fillna("")
    review[REVIEW_COLUMNS].to_csv(csv_path, index=False)

    cards = "\n".join(
        f'<figure><img src="{(Path(data_root) / r.path).resolve().as_uri()}" loading="lazy">'
        f"<figcaption><b>{html.escape(r.label)}</b><br>{html.escape(r.path)}</figcaption></figure>"
        for r in review.itertuples()
    )
    html_path.write_text(
        "<!doctype html><meta charset='utf-8'><title>Gold test review</title>"
        "<style>body{font-family:sans-serif;margin:16px}main{display:grid;"
        "grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:12px}"
        "img{width:100%;height:180px;object-fit:cover}figure{margin:0}figcaption{font-size:12px}</style>"
        f"<h1>Gold test review ({len(review)} images)</h1>"
        "<p>If a label is wrong, put the correct label in <code>verified_label</code> in gold_review.csv; "
        "write <code>drop</code> for unusable images. Leave it empty when the label is right.</p>"
        f"<main>{cards}</main>",
        encoding="utf-8",
    )
    return csv_path, html_path


def load_gold(csv_path: Path, class_names: list[str]) -> pd.DataFrame:
    """Return path,label for the gold set: verified_label overrides label, "drop" removes the row."""
    df = pd.read_csv(csv_path, keep_default_na=False, dtype=str)
    verified = df["verified_label"].str.strip()
    df["label"] = verified.where(verified != "", df["label"].str.strip())
    df = df[df["label"] != "drop"]
    unknown = sorted(set(df["label"]) - set(class_names))
    if unknown:
        raise ValueError(f"unknown labels in {csv_path}: {unknown} (allowed: {class_names} or 'drop')")
    return df[["path", "label"]].reset_index(drop=True)
