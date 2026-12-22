"""File and perceptual hashes used to find exact and near-duplicate images."""
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image


def md5_file(path: Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def dhash(img: Image.Image, size: int = 8) -> int:
    """64-bit difference hash: robust to resizing and recompression, sensitive to flips and crops."""
    g = np.asarray(img.convert("L").resize((size + 1, size), Image.LANCZOS), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()
