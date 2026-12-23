"""Model 5 serving path: the card picks the thermal preprocessing; old cards keep Model 1's."""
import json

import numpy as np
import pytest
import torch
from PIL import Image

from solarsense_ml.data.transforms import (RGB_PREPROCESSING, THERMAL_PREPROCESSING, build_thermal_eval_transform,
                                           letterbox_box)
from solarsense_ml.inference.artifact import CARD, ModelCard, read_card, save_artifact
from solarsense_ml.inference.classifier import ImageClassifier
from solarsense_ml.models.factory import create_classifier
from solarsense_ml.tasks import thermal_fault

TINY_VIT = "vit_tiny_patch16_224"  # random weights: no download
SIZE = 64


@pytest.fixture
def thermal(tmp_path):
    torch.manual_seed(0)
    names = thermal_fault.CLASS_NAMES
    card = ModelCard(task=thermal_fault.TASK, version="test", backbone=TINY_VIT, class_names=names,
                     display_names=thermal_fault.DISPLAY_NAMES, img_size=SIZE, mean=[0.485, 0.456, 0.406],
                     std=[0.229, 0.224, 0.225], model_kwargs={"img_size": SIZE},
                     preprocessing=THERMAL_PREPROCESSING)
    model = create_classifier(TINY_VIT, len(names), pretrained=False, img_size=SIZE)
    save_artifact(model, card, tmp_path / "artifact")
    return ImageClassifier.from_artifact(tmp_path / "artifact")


def _tall_crop(seed=0, size=(30, 60)):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8), "RGB")


def test_old_cards_without_preprocessing_keep_the_rgb_path(tmp_path):
    card = {"task": "rgb_condition", "version": "v", "backbone": "resnet18", "class_names": ["a", "b"],
            "display_names": {}, "img_size": 64, "mean": [0.5] * 3, "std": [0.5] * 3}
    (tmp_path / CARD).write_text(json.dumps(card), encoding="utf-8")
    assert read_card(tmp_path).preprocessing == RGB_PREPROCESSING


def test_thermal_card_uses_the_thermal_eval_transform(thermal):
    img = _tall_crop()
    expected = build_thermal_eval_transform(SIZE, thermal.card.mean, thermal.card.std)(img)
    assert torch.equal(thermal.transform(img), expected)
    probs = [p.probability for p in thermal.predict(img).probabilities]
    assert len(probs) == 10 and sum(probs) == pytest.approx(1.0, abs=1e-5)


def test_thermal_predict_accepts_16_bit_radiometric_images(thermal):
    a = np.linspace(20000, 30000, 40 * 30).reshape(40, 30).astype(np.uint16)
    result = thermal.predict(Image.fromarray(a))  # uint16 -> mode I;16
    assert result.label in thermal_fault.CLASS_NAMES


def test_thermal_heatmap_covers_the_whole_crop_without_the_padding(thermal):
    img = _tall_crop(1)
    result = thermal.predict(img, explain=True)
    left, top, right, bottom = letterbox_box(img.size, SIZE)
    assert result.heatmap_box is None  # the model saw the whole crop: no unseen margin
    assert result.heatmap.shape == (bottom - top, right - left)  # padding cropped away; aspect of the crop
    assert 0 <= result.heatmap.min() and result.heatmap.max() == pytest.approx(1.0)
