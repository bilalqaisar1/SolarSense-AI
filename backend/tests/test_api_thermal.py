"""Model 5 endpoint: thermal crops (TIFF too), descriptions, the model's grayscale view; Model 1 unchanged."""
import base64
import io

import numpy as np
import pytest
from PIL import Image

from api_helpers import (THERMAL_VERSION, VERSION, image_bytes, make_client, save_tiny_artifact,
                         save_tiny_thermal_artifact)
from solarsense_ml.tasks import thermal_fault

URL = "/api/v1/inspections/thermal-fault"
PNG = "data:image/png;base64,"


@pytest.fixture
def both_dir(tmp_path):
    save_tiny_artifact(tmp_path)
    save_tiny_thermal_artifact(tmp_path)
    return tmp_path


@pytest.fixture
def client(both_dir):
    with make_client(both_dir) as c:
        yield c


def post(client, data: bytes, name="crop.tif", ctype="image/tiff", explain=False, url=URL):
    return client.post(url, params={"explain": explain}, files={"file": (name, data, ctype)})


def tiff_16bit(size=(30, 48)) -> bytes:
    a = np.linspace(21000, 26000, size[0] * size[1]).reshape(size[1], size[0]).astype(np.uint16)
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="TIFF")
    return buf.getvalue()


def decode(url: str) -> Image.Image:
    assert url.startswith(PNG)
    return Image.open(io.BytesIO(base64.b64decode(url[len(PNG):])))


def test_health_and_cards_list_both_models(client):
    models = client.get("/api/v1/health").json()["models"]
    assert models == {"rgb_condition": {"available": True, "version": VERSION},
                      "thermal_fault": {"available": True, "version": THERMAL_VERSION}}
    cards = {c["task"]: c for c in client.get("/api/v1/models").json()}
    assert cards["thermal_fault"]["preprocessing"] == "thermal_gray_letterbox"
    assert cards["rgb_condition"]["preprocessing"] == "rgb_center_crop"


def test_thermal_prediction_has_ten_classes_description_and_model_view(client):
    r = post(client, image_bytes("RGB", "TIFF", (36, 60)))
    assert r.status_code == 200, r.text
    body = r.json()
    probs = [p["probability"] for p in body["probabilities"]]
    assert len(probs) == 10 and probs == sorted(probs, reverse=True) and abs(sum(probs) - 1) < 1e-4
    assert body["model"] == {"task": "thermal_fault", "version": THERMAL_VERSION, "backbone": "vit_tiny_patch16_224"}
    label = body["prediction"]["label"]
    assert body["prediction"]["description"] == thermal_fault.DESCRIPTIONS[label]
    assert body["notes"] == thermal_fault.NOTES and body["heatmap_png"] is None
    with decode(body["input_png"]) as im:
        assert im.size == (36, 60)  # grayscale view of the whole crop, so browsers can show TIFF uploads


def test_16_bit_radiometric_tiff_is_accepted(client):
    r = post(client, tiff_16bit())
    assert r.status_code == 200, r.text
    with decode(r.json()["input_png"]) as im:
        a = np.asarray(im.convert("L"))
    assert a.min() == 0 and a.max() == 255  # stretched to the full range


def test_thermal_heatmap_covers_the_whole_crop(client):
    r = post(client, image_bytes("L", "PNG", (30, 48)), name="crop.png", ctype="image/png", explain=True)
    assert r.status_code == 200, r.text
    with decode(r.json()["heatmap_png"]) as im:
        alpha = np.asarray(im)[..., 3]
    assert im.size == (30, 48) and alpha.max() > 0
    assert alpha.min() == 0  # no flat "unseen margin" tint: the letterboxed model saw every pixel


def test_tiff_still_rejected_on_the_rgb_route(client):
    r = post(client, image_bytes("RGB", "TIFF"), url="/api/v1/inspections/rgb-condition")
    assert r.status_code == 415 and r.json()["detail"] == (
        "TIFF images are not supported. Upload a JPEG, PNG, WEBP or BMP photo.")


def test_gif_rejected_on_the_thermal_route_with_its_own_hint(client):
    r = post(client, image_bytes("RGB", "GIF"), name="x.gif", ctype="image/gif")
    assert r.status_code == 415 and "TIFF" in r.json()["detail"]


def test_missing_thermal_model_is_503_and_rgb_still_works(tmp_path):
    save_tiny_artifact(tmp_path)
    with make_client(tmp_path) as c:
        r = post(c, image_bytes("RGB", "TIFF"))
        assert r.status_code == 503 and "thermal_fault" in r.json()["detail"]
        assert post(c, image_bytes(), "p.jpg", "image/jpeg", url="/api/v1/inspections/rgb-condition").status_code == 200
