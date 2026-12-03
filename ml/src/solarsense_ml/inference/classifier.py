"""Single-image predictor used by the API: artifact in, sorted class probabilities (+ optional Grad-CAM) out."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from solarsense_ml.data.transforms import build_eval_transform, eval_crop_box
from solarsense_ml.evaluation.gradcam import grad_cam
from solarsense_ml.inference.artifact import ModelCard, load_artifact


@dataclass
class ClassProbability:
    label: str
    display_name: str
    probability: float


@dataclass
class ClassificationResult:
    label: str
    display_name: str
    confidence: float
    probabilities: list[ClassProbability]  # sorted, most likely first
    heatmap: np.ndarray | None  # Grad-CAM in [0, 1] for the predicted class, when explain=True
    heatmap_box: tuple[int, int, int, int] | None = None  # where the heatmap sits in the image (pixels)


class ImageClassifier:
    def __init__(self, model: torch.nn.Module, card: ModelCard, device: str = "cpu"):
        self.model, self.card, self.device = model, card, device
        self.transform = build_eval_transform(card.img_size, card.mean, card.std)

    @classmethod
    def from_artifact(cls, artifact_dir: Path, device: str = "cpu") -> "ImageClassifier":
        model, card = load_artifact(artifact_dir, device)
        return cls(model, card, device)

    def predict(self, image: Image.Image, explain: bool = False) -> ClassificationResult:
        x = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.no_grad():
            probs = torch.softmax(self.model(x), dim=1)[0].cpu().numpy()
        names = self.card.class_names
        ranked = [ClassProbability(names[i], self.card.display_names.get(names[i], names[i]), float(probs[i]))
                  for i in np.argsort(-probs)]
        top = ranked[0]
        if not explain:
            return ClassificationResult(top.label, top.display_name, top.probability, ranked, None)
        heatmap = grad_cam(self.model, x, names.index(top.label))
        box = eval_crop_box(image.size, self.card.img_size)  # the model only saw this centre crop
        return ClassificationResult(top.label, top.display_name, top.probability, ranked, heatmap, box)
