"""Training hyper-parameters, loaded from ml/configs/<task>/<backbone>.yaml. Paths are CLI arguments."""
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class TrainConfig:
    task: str = "rgb_condition"
    backbone: str = "efficientnet_b0"
    pretrained: bool = True
    img_size: int = 224
    epochs: int = 30
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 0.05
    label_smoothing: float = 0.1
    early_stopping_patience: int = 7
    num_workers: int = 2
    seed: int = 42
    mixed_precision: bool = True
    class_weighting: bool = True


def load_config(path: Path) -> TrainConfig:
    """Unknown keys raise TypeError, so typos in a YAML file fail loudly."""
    return TrainConfig(**yaml.safe_load(Path(path).read_text(encoding="utf-8")))
