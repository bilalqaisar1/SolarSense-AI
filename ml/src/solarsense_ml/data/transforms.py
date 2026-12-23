"""Image transforms. Augmentation is applied only to training batches, after splitting."""
from collections.abc import Sequence

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

# ModelCard.preprocessing values: how the served model turns an upload into its input
RGB_PREPROCESSING = "rgb_center_crop"  # Model 1 (and every card written before the field existed)
THERMAL_PREPROCESSING = "thermal_gray_letterbox"  # Model 5


def build_train_transform(img_size: int, mean: Sequence[float], std: Sequence[float]):
    return T.Compose([
        T.RandomResizedCrop(img_size, scale=(0.6, 1.0)),
        T.RandomHorizontalFlip(),
        T.RandomRotation(10),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])


def build_eval_transform(img_size: int, mean: Sequence[float], std: Sequence[float]):
    return T.Compose([
        T.Resize(int(img_size / 0.875)),
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])


def eval_crop_box(size: tuple[int, int], img_size: int) -> tuple[int, int, int, int]:
    """(left, top, right, bottom) in original pixels of the centre crop `build_eval_transform` feeds the model.

    Mirrors torchvision Resize(short side) + CenterCrop, so a Grad-CAM map can be drawn where the model looked.
    """
    w, h = size
    s = int(img_size / 0.875)
    new_w, new_h = (s, int(s * h / w)) if w <= h else (int(s * w / h), s)
    left, top = int(round((new_w - img_size) / 2.0)), int(round((new_h - img_size) / 2.0))
    sx, sy = w / new_w, h / new_h
    return (round(left * sx), round(top * sy), round((left + img_size) * sx), round((top + img_size) * sy))


# --- Model 5: thermal crops -----------------------------------------------------------------------------------------

class ThermalGray:
    """Any thermal image -> relative brightness stretched to 0-255 per crop, as 3 identical channels.

    False-colour palettes (PVF-10) become luminance, grayscale (sUAS-IR) stays grayscale, and 16-bit or float
    (radiometric) images are min-max scaled. The model therefore sees patterns, never absolute temperatures.
    """

    def __call__(self, img: Image.Image) -> Image.Image:
        radiometric = img.mode in ("I", "I;16", "I;16B", "I;16L", "I;16N", "F")
        a = np.asarray(img if radiometric else img.convert("L"), dtype=np.float64)
        lo, hi = a.min(), a.max()
        scaled = np.round((a - lo) / (hi - lo) * 255) if hi > lo else np.zeros(a.shape)
        return Image.fromarray(scaled.astype(np.uint8), "L").convert("RGB")


def letterbox_box(size: tuple[int, int], img_size: int) -> tuple[int, int, int, int]:
    """(left, top, right, bottom) of an image of `size` (W, H) inside the square input made by Letterbox."""
    w, h = size
    k = img_size / max(w, h)
    nw, nh = max(1, round(w * k)), max(1, round(h * k))
    left, top = (img_size - nw) // 2, (img_size - nh) // 2
    return left, top, left + nw, top + nh


class Letterbox:
    """Resize the longest side to `size` keeping the aspect ratio, then pad to a square with black.

    Unlike a centre crop, nothing is cut off: junction boxes and dirt sit at a module's short ends."""

    def __init__(self, size: int):
        self.size = size

    def __call__(self, img: Image.Image) -> Image.Image:
        left, top, right, bottom = letterbox_box(img.size, self.size)
        canvas = Image.new(img.mode, (self.size, self.size))
        canvas.paste(img.resize((right - left, bottom - top), Image.BICUBIC), (left, top))
        return canvas


class RandomRot90:
    """Rotate by a random multiple of 90 degrees: crops show modules in either orientation."""

    def __call__(self, img: Image.Image) -> Image.Image:
        return img.rotate(90 * int(torch.randint(4, (1,))), expand=True)


class RandomLowRes:
    """With probability p, shrink so the short side is 24-48 px and scale back: mimics coarser drone crops
    (sUAS-IR crops are about 36 x 60 px). Crops already at or below that size are left alone."""

    def __init__(self, p: float = 0.5, short_side: tuple[int, int] = (24, 48)):
        self.p, self.short_side = p, short_side

    def __call__(self, img: Image.Image) -> Image.Image:
        if torch.rand(1).item() >= self.p:
            return img
        s = int(torch.randint(self.short_side[0], self.short_side[1] + 1, (1,)))
        w, h = img.size
        if min(w, h) <= s:
            return img
        k = s / min(w, h)
        return img.resize((max(1, round(w * k)), max(1, round(h * k))), Image.BILINEAR).resize((w, h), Image.BILINEAR)


def build_thermal_eval_transform(img_size: int, mean: Sequence[float], std: Sequence[float]):
    return T.Compose([ThermalGray(), Letterbox(img_size), T.ToTensor(), T.Normalize(mean, std)])


def build_thermal_train_transform(img_size: int, mean: Sequence[float], std: Sequence[float]):
    return T.Compose([
        ThermalGray(),
        RandomRot90(),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomRotation(10, expand=True),  # black corners, like PVF-10's own rotated crops
        RandomLowRes(),
        Letterbox(img_size),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
