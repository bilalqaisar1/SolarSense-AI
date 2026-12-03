import io

import numpy as np
import pytest
import torch
from PIL import Image

from solarsense_ml.data.transforms import eval_crop_box
from solarsense_ml.inference.artifact import ModelCard, save_artifact
from solarsense_ml.inference.classifier import ImageClassifier
from solarsense_ml.inference.heatmap import heatmap_overlay_png
from solarsense_ml.models.factory import create_classifier
from solarsense_ml.tasks import rgb_condition
from synthetic import smooth_image


@pytest.fixture
def classifier(tmp_path):
    torch.manual_seed(0)
    names = rgb_condition.CLASS_NAMES
    card = ModelCard(task=rgb_condition.TASK, version="test", backbone="resnet18", class_names=names,
                     display_names=rgb_condition.DISPLAY_NAMES, img_size=64,
                     mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    save_artifact(create_classifier("resnet18", len(names), pretrained=False), card, tmp_path / "artifact")
    return ImageClassifier.from_artifact(tmp_path / "artifact")


def test_predict_probabilities_sum_to_one_and_sorted(classifier):
    result = classifier.predict(smooth_image(1))
    probs = [p.probability for p in result.probabilities]
    assert len(probs) == 6
    assert sum(probs) == pytest.approx(1.0, abs=1e-5)
    assert probs == sorted(probs, reverse=True)
    assert result.confidence == probs[0] and result.label == result.probabilities[0].label
    assert result.heatmap is None


def test_predict_label_in_class_names(classifier):
    result = classifier.predict(smooth_image(2))
    assert result.label in rgb_condition.CLASS_NAMES
    assert result.display_name == rgb_condition.DISPLAY_NAMES[result.label]
    assert classifier.card.task == rgb_condition.TASK


def test_explain_returns_heatmap_and_png_has_requested_size(classifier):
    result = classifier.predict(smooth_image(3, size=120), explain=True)
    assert result.heatmap.ndim == 2 and 0 <= result.heatmap.min() and result.heatmap.max() <= 1
    png = heatmap_overlay_png(result.heatmap, (150, 90))
    with Image.open(io.BytesIO(png)) as im:
        assert im.format == "PNG" and im.mode == "RGBA" and im.size == (150, 90)
        alpha = np.asarray(im)[..., 3]
        assert alpha.max() <= round(0.55 * 255) + 1


@pytest.mark.parametrize("mode", ["RGBA", "L"])
def test_predict_accepts_rgba_and_grayscale(classifier, mode):
    result = classifier.predict(smooth_image(4).convert(mode), explain=True)
    assert result.label in rgb_condition.CLASS_NAMES


def test_eval_crop_box_matches_eval_transform_geometry():
    # 400x300 -> resize short side to 256 (341x256) -> centre crop 224 at (58, 16) -> back to original pixels
    assert eval_crop_box((400, 300), 224) == pytest.approx((68, 19, 330, 281), abs=1)
    assert eval_crop_box((300, 300), 224) == pytest.approx((19, 19, 281, 281), abs=1)


def test_heatmap_lands_inside_the_crop_the_model_saw():
    heat = np.zeros((7, 7))
    heat[3, 0] = 1.0  # hottest cell on the left edge of what the model saw
    box = eval_crop_box((400, 300), 224)
    with Image.open(io.BytesIO(heatmap_overlay_png(heat, (400, 300), box))) as im:
        rgba = np.asarray(im)
    assert rgba.shape == (300, 400, 4)
    hot_x = int(np.argmax(rgba[150, :, 3] * (np.arange(400) >= box[0])))
    assert box[0] <= hot_x <= box[0] + (box[2] - box[0]) // 7  # not at x=0, where it was stretched before
    outside = rgba[150, : box[0] - 2, 3]
    assert outside.min() == outside.max() > 0  # unseen margin is evenly dimmed


def test_heatmap_png_is_capped_for_large_photos():
    with Image.open(io.BytesIO(heatmap_overlay_png(np.random.rand(7, 7), (4000, 3000)))) as im:
        assert im.size == (1024, 768)  # same aspect ratio; the browser stretches it over the photo


def test_explain_reports_crop_box(classifier):
    result = classifier.predict(smooth_image(5, size=120).resize((160, 120)), explain=True)
    assert result.heatmap_box == pytest.approx(eval_crop_box((160, 120), 64), abs=0)
