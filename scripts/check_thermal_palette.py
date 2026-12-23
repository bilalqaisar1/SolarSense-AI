"""ADR-M5-001 preprocessing check: does grayscale keep PVF-10's palette order? Reads training crops only.

uv run python scripts/check_thermal_palette.py   -> runs/thermal_fault/palette_check/{report.json,palette.png}
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from solarsense_ml.data.manifest import read_manifest
from solarsense_ml.data.thermal import luminance_palette_check

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/external/thermal/pvf10/PVF-10/PVF_10_Ori"
OUT = ROOT / "runs/thermal_fault/palette_check"


def main(n_images: int = 500, per_image: int = 400, seed: int = 42) -> dict:
    m = read_manifest(ROOT / "data/processed/thermal_fault/pvf10_manifest.csv")
    rows = m[m["split"] == "trainval"].sample(n_images, random_state=seed)
    rng, px = np.random.default_rng(seed), []
    for path in rows["path"]:
        a = np.asarray(Image.open(DATA / path).convert("RGB")).reshape(-1, 3)
        a = a[a.max(1) >= 10]  # drop the black background around rotated modules
        px.append(a[rng.choice(len(a), min(per_image, len(a)), replace=False)])
    report = luminance_palette_check(np.concatenate(px))
    report |= {"images": n_images, "pixels": int(sum(len(p) for p in px)), "split": "trainval", "seed": seed}

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    strip = Image.new("RGB", (32 * 24, 80), "white")  # top: bin colour, bottom: the gray the model sees
    draw = ImageDraw.Draw(strip)
    for b in report["bins"]:
        colour = tuple(int(v) for v in b["mean_rgb"])
        gray = int(round(np.dot(colour, [0.299, 0.587, 0.114])))
        draw.rectangle([b["bin"] * 24, 0, b["bin"] * 24 + 23, 39], fill=colour)
        draw.rectangle([b["bin"] * 24, 40, b["bin"] * 24 + 23, 79], fill=(gray,) * 3)
    strip.save(OUT / "palette.png")
    print(f"weighted spread {report['weighted_spread']} (limit {report['limit']}), worst bin "
          f"{report['worst_bin']['bin']} spread {report['worst_bin']['spread']}: {'OK' if report['ok'] else 'FAILED'}")
    return report


if __name__ == "__main__":
    main()
