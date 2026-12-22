"""PyTorch dataset over (image path, class index) records."""
from pathlib import Path

from PIL import Image, ImageOps
from torch.utils.data import Dataset


def load_rgb(path: Path) -> Image.Image:
    """Open an image upright (EXIF rotation applied, as browsers and the API do) as 3-channel RGB."""
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")  # convert handles RGBA, palette, grayscale


class ImageClassificationDataset(Dataset):
    def __init__(self, records: list[tuple[Path, int]], transform):
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int):
        path, label = self.records[i]
        return self.transform(load_rgb(path)), label
