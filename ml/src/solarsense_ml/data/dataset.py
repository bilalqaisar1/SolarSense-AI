"""PyTorch dataset over (image path, class index) records."""
from pathlib import Path

from PIL import Image, ImageOps
from torch.utils.data import Dataset


def load_rgb(path: Path) -> Image.Image:
    """Open an image upright (EXIF rotation applied, as browsers and the API do) as 3-channel RGB."""
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")  # convert handles RGBA, palette, grayscale


def load_thermal(path: Path) -> Image.Image:
    """Open a thermal crop upright in its own mode: ThermalGray needs 16-bit radiometric data unconverted."""
    with Image.open(path) as im:
        im.load()
        return ImageOps.exif_transpose(im)


class ImageClassificationDataset(Dataset):
    def __init__(self, records: list[tuple[Path, int]], transform, loader=load_rgb):
        self.records, self.transform, self.loader = records, transform, loader

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int):
        path, label = self.records[i]
        return self.transform(self.loader(path)), label
