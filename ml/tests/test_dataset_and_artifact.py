import json

import torch

from synthetic import smooth_image
from solarsense_ml.data.dataset import ImageClassificationDataset
from solarsense_ml.data.transforms import build_eval_transform, build_train_transform
from solarsense_ml.inference.artifact import ModelCard, load_artifact, make_version, save_artifact
from solarsense_ml.models.factory import create_classifier, data_config
from solarsense_ml.tasks import rgb_condition

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def _card(model) -> ModelCard:
    cfg = data_config(model)
    return ModelCard(task="rgb_condition", version=make_version("resnet18"), backbone="resnet18",
                     class_names=rgb_condition.CLASS_NAMES, display_names=rgb_condition.DISPLAY_NAMES,
                     img_size=cfg["img_size"], mean=cfg["mean"], std=cfg["std"], metrics={},
                     created_at="2026-12-03T00:00:00", training={}, notes=rgb_condition.NOTES)


def test_dataset_returns_rgb_tensor_for_rgba_and_grayscale(tmp_path):
    smooth_image(1, mode="RGBA").save(tmp_path / "a.png")
    smooth_image(2, mode="L").save(tmp_path / "b.jpg")
    ds = ImageClassificationDataset([(tmp_path / "a.png", 0), (tmp_path / "b.jpg", 3)],
                                    build_eval_transform(64, MEAN, STD))
    for i, label in enumerate([0, 3]):
        x, y = ds[i]
        assert x.shape == (3, 64, 64) and y == label


def test_train_transform_output_size(tmp_path):
    x = build_train_transform(64, MEAN, STD)(smooth_image(3, size=150))
    assert x.shape == (3, 64, 64)


def test_artifact_roundtrip_same_logits(tmp_path):
    torch.manual_seed(0)
    model = create_classifier("resnet18", num_classes=6, pretrained=False).eval()
    out = save_artifact(model, _card(model), tmp_path / "artifact")
    loaded, card = load_artifact(out)
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(model(x), loaded(x), atol=1e-6)
    assert card.backbone == "resnet18" and not loaded.training


def test_model_card_json_has_class_names_in_order(tmp_path):
    model = create_classifier("resnet18", num_classes=6, pretrained=False)
    out = save_artifact(model, _card(model), tmp_path / "artifact")
    card = json.loads((out / "model_card.json").read_text(encoding="utf-8"))
    assert card["class_names"] == rgb_condition.CLASS_NAMES
    assert (out / "weights.pt").exists()


def test_make_version_format():
    v = make_version("efficientnet_b0")
    assert v.endswith("-efficientnet_b0") and len(v.split("-")[0]) == 8


def test_load_rgb_applies_exif_orientation_like_the_api(tmp_path):
    from PIL import Image

    from solarsense_ml.data.dataset import load_rgb
    exif = Image.Exif()
    exif[0x0112] = 6  # phone camera: "rotate 90 degrees to display"
    Image.new("RGB", (40, 20), "red").save(tmp_path / "rot.jpg", exif=exif)
    img = load_rgb(tmp_path / "rot.jpg")
    assert img.size == (20, 40) and img.mode == "RGB"


def test_cards_written_before_model_kwargs_existed_still_load(tmp_path):
    from solarsense_ml.inference.artifact import CARD, read_card
    old = {"task": "rgb_condition", "version": "v1", "backbone": "efficientnet_b0", "class_names": ["a", "b"],
           "display_names": {}, "img_size": 224, "mean": [0.5] * 3, "std": [0.2] * 3}
    (tmp_path / CARD).write_text(json.dumps(old), encoding="utf-8")
    assert read_card(tmp_path).model_kwargs == {}
