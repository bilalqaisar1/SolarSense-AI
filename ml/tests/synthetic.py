"""Synthetic test data that mimics the real dataset layout and its hygiene problems."""
import shutil
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from PIL import Image

CLASS_FOLDERS = ["Bird-drop", "Clean", "Dusty", "Electrical-damage", "Physical-Damage", "Snow-Covered"]


def smooth_image(seed: int, size: int = 96, mode: str = "RGB") -> Image.Image:
    """Random low-frequency colour pattern: distinct per seed, stable under resizing (good for dHash)."""
    rng = np.random.default_rng(seed)
    grid = rng.integers(0, 256, (6, 6, 3), dtype=np.uint8)
    img = Image.fromarray(grid).resize((size, size), Image.BICUBIC)
    return img.convert(mode)


def make_synthetic_dataset(root: Path) -> Path:
    seed = 0
    for folder in CLASS_FOLDERS:
        (root / folder).mkdir(parents=True)
        for i in range(6):
            smooth_image(seed).save(root / folder / f"img_{i}.jpg", quality=95)
            seed += 1
    (root / "Bird-drop" / "New").mkdir()
    for i in range(2):
        smooth_image(seed).save(root / "Bird-drop" / "New" / f"{i}.JPG", quality=95)
        seed += 1
    # exact byte copy inside one class
    shutil.copy(root / "Clean" / "img_0.jpg", root / "Clean" / "copy_of_0.jpg")
    # resized copy inside one class
    Image.open(root / "Dusty" / "img_0.jpg").resize((64, 64)).save(root / "Dusty" / "small_0.jpg", quality=95)
    # same image filed under two classes
    conflict = smooth_image(seed)
    seed += 1
    conflict.save(root / "Clean" / "conflict.jpg", quality=95)
    shutil.copy(root / "Clean" / "conflict.jpg", root / "Dusty" / "conflict.jpg")
    # PNG with alpha but a .jpg name
    smooth_image(seed, mode="RGBA").save(root / "Snow-Covered" / "rgba.jpg", format="PNG")
    seed += 1
    # corrupt file and junk
    (root / "Physical-Damage" / "broken.jpg").write_bytes(np.random.default_rng(1).bytes(500))
    (root / "Clean" / "desktop.ini").write_text("[LocalizedFileNames]")
    # a folder that is not a class
    (root / "Unknown").mkdir()
    smooth_image(seed).save(root / "Unknown" / "x.jpg")
    return root


# PVF-10's real folder names. The numeric prefixes differ between train/ and test/ (e.g. "01bottom dirt" vs
# "01substring open circuit"), so a loader that trusts prefixes or sorted order scrambles the labels.
PVF10_TRAIN_FOLDERS = {
    "bottom_dirt": "01bottom dirt", "break": "02break", "debris_cover": "03Debris cover",
    "junction_box_heat": "04junction box heat", "hot_cell": "05hot cell", "shadow": "06shadow",
    "short_circuit_panel": "07short circuit panel", "string_short_circuit": "08string short circuit",
    "substring_open_circuit": "09substring open circuit", "healthy_panel": "10healthy panel",
}
PVF10_TEST_FOLDERS = {
    "substring_open_circuit": "01substring open circuit", "short_circuit_panel": "02short circuit panel",
    "string_short_circuit": "03string short circuit", "debris_cover": "04Debris cover", "shadow": "05shadow",
    "bottom_dirt": "06bottom dirt", "break": "07break", "junction_box_heat": "08junction box heat",
    "hot_cell": "09hot cell", "healthy_panel": "10healthy panel",
}
PVF10_LABELS = sorted(PVF10_TRAIN_FOLDERS)
PVF10_FIRST_FRAME = "DJI_20230222130000_0001_T"


def make_synthetic_pvf10(root: Path) -> Path:
    """PVF-10 layout: 30 flight segments (10 min apart) x 2 frames (5 s apart) x 4 crops, 24 crops per class.

    Like the real data, PVF-10's own test/ folder shares frames with train/, and some crops are saved twice.
    """
    start, seed, seq = datetime(2023, 2, 22, 13, 0, 0), 1000, 0
    for s in range(30):
        for f in range(2):
            t, seq = start + timedelta(minutes=10 * s, seconds=5 * f), seq + 1
            for k in range(4):
                label = PVF10_LABELS[(3 * s + 2 * f + k) % 10]
                split, folders = ("test", PVF10_TEST_FOLDERS) if (s + f + k) % 6 == 0 else ("train", PVF10_TRAIN_FOLDERS)
                folder = root / split / folders[label]
                folder.mkdir(parents=True, exist_ok=True)
                smooth_image(seed, size=24).save(folder / f"DJI_{t:%Y%m%d%H%M%S}_{seq:04d}_T_{k + 1:06d}.tif")
                seed += 1
    f0, train = PVF10_FIRST_FRAME, root / "train"
    # a crop saved twice in its frame (real: frames ..._0290 and ..._0638)
    shutil.copy(train / "02break" / f"{f0}_000002.tif", train / "02break" / f"{f0}_000011.tif")
    # the same crop on both sides of PVF-10's official split
    (root / "test" / "04Debris cover").mkdir(parents=True, exist_ok=True)
    shutil.copy(train / "03Debris cover" / f"{f0}_000003.tif", root / "test" / "04Debris cover" / f"{f0}_000012.tif")
    # one crop filed under two classes
    shutil.copy(train / "10healthy panel" / f"{f0}_000004.tif", train / "05hot cell" / f"{f0}_000013.tif")
    # an unreadable crop and a non-image file
    (train / "06shadow" / f"{f0}_000014.tif").write_bytes(b"not a tiff")
    (train / "06shadow" / "Thumbs.db").write_bytes(b"junk")
    return root


def make_synthetic_suas_ir(root: Path) -> Path:
    """sUAS-IR layout (folders 1-8, grayscale crops), plus a duplicate and a crop filed under two classes."""
    seed = 5000
    for folder in map(str, range(1, 9)):
        (root / folder).mkdir(parents=True)
        for i in range(3):
            smooth_image(seed, size=36, mode="L").save(root / folder / f"{folder}_{i + 1}.jpg", quality=95)
            seed += 1
    shutil.copy(root / "8" / "8_1.jpg", root / "8" / "8_99.jpg")
    shutil.copy(root / "1" / "1_1.jpg", root / "2" / "2_99.jpg")  # Cell and Multi-Cell: same PVF-10 label, still a conflict
    return root
