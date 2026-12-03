"""Synthetic test data that mimics the real dataset layout and its hygiene problems."""
import shutil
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
