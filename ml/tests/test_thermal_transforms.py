"""Model 5 thermal preprocessing: grayscale intensity, letterbox, augmentation."""
import numpy as np
import torch
from PIL import Image

from solarsense_ml.data.transforms import (Letterbox, RandomLowRes, ThermalGray, build_thermal_eval_transform,
                                           build_thermal_train_transform, letterbox_box)

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
# an iron-style palette from cold to hot, like DJI's false colours in PVF-10
IRON = [(0, 0, 0), (40, 0, 90), (120, 0, 140), (200, 30, 80), (240, 90, 20), (255, 170, 0), (255, 230, 90),
        (255, 255, 255)]


def _iron_ramp(width: int = 160, height: int = 20) -> Image.Image:
    stops = np.array(IRON, dtype=float)
    pos = np.linspace(0, len(IRON) - 1, width)
    row = np.stack([np.interp(pos, np.arange(len(IRON)), stops[:, c]) for c in range(3)], axis=1)
    return Image.fromarray(np.uint8(np.repeat(row[None], height, axis=0)), "RGB")


def test_thermal_gray_gives_three_equal_channels_stretched_to_full_range():
    a = np.asarray(ThermalGray()(_iron_ramp().crop((20, 0, 140, 20))))
    assert a.shape[2] == 3 and (a[..., 0] == a[..., 1]).all() and (a[..., 1] == a[..., 2]).all()
    assert a.min() == 0 and a.max() == 255  # per-crop stretch


def test_iron_palette_keeps_its_cold_to_hot_order():
    row = np.asarray(ThermalGray()(_iron_ramp()))[0, :, 0].astype(int)
    assert (np.diff(row) >= 0).all()


def test_16_bit_radiometric_image_is_min_max_scaled_in_order():
    raw = np.linspace(20000, 30000, 64 * 32).reshape(32, 64).astype(np.uint16)
    a = np.asarray(ThermalGray()(Image.fromarray(raw)))[..., 0].astype(int)
    assert a.min() == 0 and a.max() == 255
    assert (np.diff(a.ravel()) >= 0).all()


def test_flat_images_do_not_crash():
    for img in (Image.new("RGB", (20, 30), (90, 40, 120)), Image.fromarray(np.full((8, 8), 500, np.uint16))):
        assert ThermalGray()(img).size == img.size


def test_letterbox_box_keeps_the_aspect_ratio_centred():
    assert letterbox_box((30, 60), 224) == (56, 0, 168, 224)
    assert letterbox_box((200, 100), 224) == (0, 56, 224, 168)
    assert letterbox_box((50, 50), 112) == (0, 0, 112, 112)


def test_letterbox_pads_with_black_and_keeps_the_whole_module():
    out = np.asarray(Letterbox(224)(Image.new("RGB", (30, 60), (255, 255, 255))))
    assert out.shape == (224, 224, 3)
    assert (out[:, :56] == 0).all() and (out[:, 168:] == 0).all()
    assert (out[:, 56:168] == 255).all()  # nothing cropped: the full height is there


def test_random_low_res_blurs_detail_but_keeps_the_size():
    checker = Image.fromarray(np.uint8((np.indices((90, 60)).sum(0) % 2) * 255), "L").convert("RGB")
    out = RandomLowRes(p=1.0)(checker)
    assert out.size == checker.size
    assert np.asarray(out, float).std() < 0.5 * np.asarray(checker, float).std()


def test_random_low_res_leaves_crops_that_are_already_small():
    small = Image.new("RGB", (20, 22), (10, 20, 30))
    assert RandomLowRes(p=1.0)(small) is small


def test_train_transform_is_seeded_and_eval_transform_is_deterministic():
    img = _iron_ramp(70, 90)
    train = build_thermal_train_transform(112, MEAN, STD)
    torch.manual_seed(0)
    a = train(img)
    torch.manual_seed(0)
    assert torch.equal(a, train(img)) and a.shape == (3, 112, 112)
    ev = build_thermal_eval_transform(112, MEAN, STD)
    assert torch.equal(ev(img), ev(img))


def test_palette_and_grayscale_versions_of_a_crop_give_the_same_model_input():
    """PVF-10 (false colour) and sUAS-IR (grayscale) crops of the same scene must look alike to the model."""
    ramp = _iron_ramp(64, 64)
    lum = ramp.convert("L")
    ev = build_thermal_eval_transform(112, MEAN, STD)
    assert torch.allclose(ev(ramp), ev(lum))


def test_palette_check_passes_an_iron_palette_and_flags_a_folded_one():
    from solarsense_ml.data.thermal import luminance_palette_check

    iron = np.asarray(_iron_ramp(256, 8)).reshape(-1, 3)
    assert luminance_palette_check(iron)["ok"]
    # two clearly different colours with the same brightness: grayscale would merge them
    folded = np.array([(200, 30, 80)] * 500 + [(0, 130, 90)] * 500)
    report = luminance_palette_check(folded)
    assert not report["ok"] and report["worst_bin"]["spread"] > 50
