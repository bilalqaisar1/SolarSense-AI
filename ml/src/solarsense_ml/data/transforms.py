"""Image transforms. Augmentation is applied only to training batches, after splitting."""
from collections.abc import Sequence

from torchvision import transforms as T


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
