"""Read-only dataset audit for SolarSense AI.

Never writes inside the dataset. Prints a report and writes reports/dataset_audit/audit_report.csv.
Usage: uv run python scripts/audit_dataset.py [dataset_dir]
"""
import csv
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ExifTags

from solarsense_ml.data.hashing import dhash, hamming

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else REPO / "Faulty_solar_panel")
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
ANN_EXT = {".xml", ".json", ".txt", ".csv", ".yaml", ".yml", ".npy", ".mat"}
TINY = 128          # shorter side below this = too small for detection/localization
NEAR_DUP = 6        # dHash Hamming distance (of 64 bits) treated as near-duplicate
THERMAL_TAGS = ("flir", "thermal", "xt2", "h20t", "m2ea", "m30t", "infiray", "seek", "hikmicro", "radiometric")


def colour_profile(img):
    """Return (looks_grayscale, false_colour_fraction) on a small thumbnail."""
    rgb = np.asarray(img.convert("RGB").resize((128, 128)), dtype=np.int16)
    gray = np.abs(rgb[..., 0] - rgb[..., 1]).mean() < 4 and np.abs(rgb[..., 1] - rgb[..., 2]).mean() < 4
    hsv = np.asarray(img.convert("RGB").resize((128, 128)).convert("HSV"), dtype=np.float32)  # int16 overflows on H*360
    h, s, v = hsv[..., 0] * 360 / 255, hsv[..., 1], hsv[..., 2]
    # Ironbow/rainbow thermal palettes: saturated magenta-red-orange-yellow. PV cells sit at blue-violet (200-290 deg), so start at 300.
    hot = ((h >= 300) | (h <= 60)) & (s > 110) & (v > 60)
    return gray, float(hot.mean())


def exif_camera(img):
    try:
        ex = img.getexif()
        tags = {ExifTags.TAGS.get(k, k): v for k, v in ex.items()}
        return f"{tags.get('Make', '')} {tags.get('Model', '')}".strip()
    except Exception:
        return ""


def _selftest():
    x = np.tile(np.arange(256, dtype=np.uint8), (256, 1))
    a = Image.fromarray(np.stack([x, x.T, 255 - x], -1))
    assert hamming(dhash(a), dhash(a.resize((97, 61)))) <= 2, "dHash should survive resizing"
    assert hamming(dhash(a), dhash(a.transpose(Image.FLIP_LEFT_RIGHT))) > 20, "dHash should change on flip"
    assert colour_profile(a.convert("L"))[0], "grayscale detection"
    assert colour_profile(Image.new("RGB", (64, 64), (40, 90, 160)))[1] == 0.0, "PV blue must not count as thermal"
    assert colour_profile(Image.new("RGB", (64, 64), (230, 120, 20)))[1] == 1.0, "ironbow orange must count as thermal"


def main():
    _selftest()
    assert ROOT.is_dir(), f"not a directory: {ROOT}"
    rows, ext_counts, other_files = [], Counter(), []
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        ext_counts[p.suffix] += 1
        if ext not in IMG_EXT:
            other_files.append(p)
            continue
        rel = p.relative_to(ROOT)
        r = {"path": str(rel), "class": rel.parts[0], "subfolder": "/".join(rel.parts[1:-1]),
             "ext": p.suffix, "bytes": p.stat().st_size, "ok": True, "error": ""}
        data = p.read_bytes()
        r["md5"] = hashlib.md5(data).hexdigest()
        try:
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im:
                im.load()
                r.update(fmt=im.format, mode=im.mode, w=im.width, h=im.height, camera=exif_camera(im))
                r["grayscale"], r["false_colour_frac"] = colour_profile(im)
                r["dhash"] = dhash(im)
        except Exception as e:
            r.update(ok=False, error=f"{type(e).__name__}: {e}")
        rows.append(r)

    good = [r for r in rows if r["ok"]]
    classes = sorted({r["class"] for r in rows})

    print(f"\n=== DATASET: {ROOT}")
    print(f"files by extension: {dict(ext_counts)}")
    ann = [p for p in other_files if p.suffix.lower() in ANN_EXT]
    print(f"annotation-like files (.xml/.json/.txt/.csv/...): {len(ann)}")
    for p in ann[:20]:
        print("   ", p.relative_to(ROOT))
    junk = [p for p in other_files if p.suffix.lower() not in ANN_EXT]
    print(f"other non-image files: {[str(p.relative_to(ROOT)) for p in junk]}")
    mask_like = [r for r in rows if any(k in r["path"].lower() for k in ("mask", "label", "annot", "gt"))]
    print(f"mask/label-named images: {len(mask_like)}")

    print("\n=== PER CLASS")
    print(f"{'class':22}{'n':>5}{'subdirs':>9}{'minWH':>12}{'medWH':>12}{'maxWH':>12}{'<'+str(TINY)+'px':>8}{'gray':>6}{'thermal?':>9}")
    for c in classes:
        cr = [r for r in good if r["class"] == c]
        if not cr:
            continue
        ws, hs = np.array([r["w"] for r in cr]), np.array([r["h"] for r in cr])
        sub = sum(1 for r in cr if r["subfolder"])
        tiny = sum(1 for r in cr if min(r["w"], r["h"]) < TINY)
        gray = sum(1 for r in cr if r["grayscale"])
        therm = sum(1 for r in cr if r["false_colour_frac"] > 0.35)
        print(f"{c:22}{len(cr):>5}{sub:>9}{f'{ws.min()}x{hs.min()}':>12}{f'{int(np.median(ws))}x{int(np.median(hs))}':>12}"
              f"{f'{ws.max()}x{hs.max()}':>12}{tiny:>8}{gray:>6}{therm:>9}")
    counts = Counter(r["class"] for r in good)
    print(f"imbalance ratio (max/min): {max(counts.values()) / min(counts.values()):.2f}  total images: {len(good)}")

    print("\n=== FORMAT / MODE / CAMERA")
    print("formats:", dict(Counter(r["fmt"] for r in good)))
    print("modes:", dict(Counter(r["mode"] for r in good)))
    cams = Counter(r["camera"] for r in good if r["camera"])
    print(f"images with EXIF camera: {sum(cams.values())}/{len(good)}  top: {cams.most_common(8)}")
    thermal_cams = [r["path"] for r in good if any(t in r["camera"].lower() for t in THERMAL_TAGS)]
    print(f"thermal camera in EXIF: {len(thermal_cams)} {thermal_cams[:10]}")
    sizes = np.array([r["w"] * r["h"] for r in good])
    print(f"megapixels: min {sizes.min()/1e6:.3f}  median {np.median(sizes)/1e6:.3f}  max {sizes.max()/1e6:.2f}")
    ar = np.array([r["w"] / r["h"] for r in good])
    print(f"aspect w/h: min {ar.min():.2f}  median {np.median(ar):.2f}  max {ar.max():.2f}")

    print("\n=== POSSIBLE THERMAL / FALSE-COLOUR IMAGES (heuristic, eyeball these)")
    sus = sorted((r for r in good if r["false_colour_frac"] > 0.35 or r["grayscale"]), key=lambda r: -r["false_colour_frac"])
    for r in sus[:40]:
        print(f"  {r['false_colour_frac']:.2f} gray={r['grayscale']!s:5} {r['path']}")
    print(f"  total flagged: {len(sus)}")

    print("\n=== CORRUPT / UNREADABLE")
    bad = [r for r in rows if not r["ok"]]
    for r in bad:
        print(f"  {r['path']}: {r['error']}")
    print(f"  total: {len(bad)}")

    print(f"\n=== TINY (shorter side < {TINY}px)")
    tiny = sorted((r for r in good if min(r["w"], r["h"]) < TINY), key=lambda r: min(r["w"], r["h"]))
    for r in tiny[:30]:
        print(f"  {r['w']}x{r['h']} {r['path']}")
    print(f"  total: {len(tiny)}")

    print("\n=== EXACT DUPLICATES (same bytes)")
    by_md5 = defaultdict(list)
    for r in rows:
        by_md5[r["md5"]].append(r)
    exact = [g for g in by_md5.values() if len(g) > 1]
    cross = [g for g in exact if len({r["class"] for r in g}) > 1]
    for g in exact[:25]:
        print("  ", " == ".join(r["path"] for r in g))
    print(f"  groups: {len(exact)}  extra copies: {sum(len(g) - 1 for g in exact)}  CROSS-CLASS groups: {len(cross)}")

    print(f"\n=== NEAR DUPLICATES (dHash distance <= {NEAR_DUP}, not byte-identical)")
    pairs = []
    for i in range(len(good)):
        for j in range(i + 1, len(good)):
            a, b = good[i], good[j]
            if a["md5"] != b["md5"] and (d := hamming(a["dhash"], b["dhash"])) <= NEAR_DUP:
                pairs.append((d, a, b))
    pairs.sort(key=lambda t: (t[1]["class"] == t[2]["class"], t[0]))  # cross-class first: those are label conflicts
    xc = [p for p in pairs if p[1]["class"] != p[2]["class"]]
    for d, a, b in pairs[:40]:
        flag = "  <-- CROSS-CLASS" if a["class"] != b["class"] else ""
        print(f"  d={d} {a['path']} ~ {b['path']} ({a['w']}x{a['h']} vs {b['w']}x{b['h']}){flag}")
    print(f"  pairs: {len(pairs)}  cross-class pairs: {len(xc)}")
    # union-find: how many images collapse once near/exact dups are grouped (what a leak-free split must respect)
    parent = {r["path"]: r["path"] for r in good}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for g in exact:
        for r in g[1:]:
            parent[find(r["path"])] = find(g[0]["path"])
    for _, a, b in pairs:
        parent[find(a["path"])] = find(b["path"])
    groups = Counter(find(r["path"]) for r in good)
    print(f"  unique visual groups: {len(groups)} of {len(good)} images (largest group: {max(groups.values())})")

    print("\n=== SUBFOLDER images vs their parent class (e.g. Bird-drop/New vs Bird-drop)")
    for n in (r for r in good if r["subfolder"]):
        base = [b for b in good if b["class"] == n["class"] and not b["subfolder"]]
        best = min(base, key=lambda b: hamming(n["dhash"], b["dhash"]), default=None)
        if best:
            print(f"  {n['path']} closest: {best['path']} d={hamming(n['dhash'], best['dhash'])}")

    out = REPO / "reports" / "dataset_audit" / "audit_report.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    keys = ["path", "class", "subfolder", "ext", "bytes", "ok", "error", "fmt", "mode", "w", "h", "camera",
            "grayscale", "false_colour_frac", "md5", "dhash"]
    with open(out, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            wr.writerow({**r, "dhash": f"{r.get('dhash', 0):016x}"})
    print(f"\nper-image table written to {out}")


if __name__ == "__main__":
    main()
