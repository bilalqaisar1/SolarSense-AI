import base64
import io

from PIL import Image

from api_helpers import VERSION, image_bytes, make_client

URL = "/api/v1/inspections/rgb-condition"


def post(client, data: bytes, name: str = "panel.jpg", ctype: str = "image/jpeg", explain: bool = False):
    return client.post(URL, params={"explain": explain}, files={"file": (name, data, ctype)})


def test_predict_returns_six_sorted_probabilities(client):
    r = post(client, image_bytes())
    assert r.status_code == 200, r.text
    body = r.json()
    probs = [p["probability"] for p in body["probabilities"]]
    assert len(probs) == 6 and probs == sorted(probs, reverse=True)
    assert abs(sum(probs) - 1) < 1e-4
    assert body["prediction"]["label"] == body["probabilities"][0]["label"]
    assert body["prediction"]["confidence"] == probs[0]
    assert body["model"] == {"task": "rgb_condition", "version": VERSION, "backbone": "resnet18"}
    assert body["heatmap_png"] is None and body["notes"] and body["inference_ms"] >= 0


def test_predict_explain_returns_png_data_url(client):
    r = post(client, image_bytes(size=(150, 90)), explain=True)
    assert r.status_code == 200, r.text
    prefix = "data:image/png;base64,"
    url = r.json()["heatmap_png"]
    assert url.startswith(prefix)
    with Image.open(io.BytesIO(base64.b64decode(url[len(prefix):]))) as im:
        assert im.size == (150, 90) and im.mode == "RGBA"  # small uploads keep their exact size


def test_rgba_png_upload_ok(client):
    r = post(client, image_bytes("RGBA", "PNG"), name="panel.png", ctype="image/png")
    assert r.status_code == 200, r.text


def test_png_named_jpg_and_grayscale_ok(client):
    assert post(client, image_bytes("L", "PNG"), name="mislabelled.jpg").status_code == 200


def test_text_file_returns_415(client):
    r = post(client, b"hello, not an image", name="notes.txt", ctype="text/plain")
    assert r.status_code == 415 and r.json()["detail"]


def test_gif_returns_415(client):
    assert post(client, image_bytes("P", "GIF"), name="a.gif", ctype="image/gif").status_code == 415


def test_decompression_bomb_returns_415(client, monkeypatch):
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)  # 120x80 = 9600 px > 2 * limit
    assert post(client, image_bytes()).status_code == 415


def test_corrupt_jpeg_returns_422(client):
    r = post(client, image_bytes()[:300])
    assert r.status_code == 422 and r.json()["detail"]


def test_oversize_returns_413(artifact_models_dir):
    with make_client(artifact_models_dir, max_upload_mb=1) as c:
        r = post(c, b"\xff\xd8" + bytes(2 * 1024 * 1024))
    assert r.status_code == 413 and "1 MB" in r.json()["detail"]


def test_no_model_returns_503_with_message(client_no_model):
    r = post(client_no_model, image_bytes())
    assert r.status_code == 503
    assert "not been trained" in r.json()["detail"]


def test_too_many_pixels_returns_415(client, monkeypatch):
    from app.services import image_io
    monkeypatch.setattr(image_io, "MAX_PIXELS", 5000)  # 120x80 = 9600 px
    r = post(client, image_bytes())
    assert r.status_code == 415 and "pixels" in r.json()["detail"]
