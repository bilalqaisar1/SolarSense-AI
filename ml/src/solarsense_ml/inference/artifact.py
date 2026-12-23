"""Versioned model artifacts: `weights.pt` (state_dict) + `model_card.json` (everything needed to serve it)."""
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import torch
from torch import nn

from solarsense_ml.data.transforms import RGB_PREPROCESSING
from solarsense_ml.models.factory import create_classifier

WEIGHTS, CARD = "weights.pt", "model_card.json"


@dataclass
class ModelCard:
    task: str
    version: str
    backbone: str
    class_names: list[str]
    display_names: dict[str, str]
    img_size: int
    mean: list[float]
    std: list[float]
    metrics: dict = field(default_factory=dict)
    created_at: str = ""
    training: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    model_kwargs: dict = field(default_factory=dict)  # extra timm arguments to rebuild the model; absent in older cards
    preprocessing: str = RGB_PREPROCESSING  # input pipeline (data/transforms.py); absent in older cards


def make_version(backbone: str) -> str:
    return f"{datetime.now():%Y%m%d-%H%M}-{backbone}"


def save_artifact(model: nn.Module, card: ModelCard, out_dir: Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / WEIGHTS)
    write_card(card, out_dir)
    return out_dir


def write_card(card: ModelCard, artifact_dir: Path) -> None:
    (Path(artifact_dir) / CARD).write_text(json.dumps(asdict(card), indent=2), encoding="utf-8")


def read_card(artifact_dir: Path) -> ModelCard:
    return ModelCard(**json.loads((Path(artifact_dir) / CARD).read_text(encoding="utf-8")))


def load_artifact(artifact_dir: Path, device: str = "cpu") -> tuple[nn.Module, ModelCard]:
    card = read_card(artifact_dir)
    model = create_classifier(card.backbone, len(card.class_names), pretrained=False, **card.model_kwargs)
    state = torch.load(Path(artifact_dir) / WEIGHTS, map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval(), card
