"""scripts/download_models.py: fetch release zips, verify SHA-256, unpack to models/<task>/<version>/."""
import hashlib
import importlib.util
import json
import zipfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "download_models.py"
spec = importlib.util.spec_from_file_location("download_models", SCRIPT)
dm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dm)


def _release(tmp_path, members: dict[str, bytes], sha: str | None = None):
    """A fake release folder with one zip, and a models.json pointing at it."""
    rel = tmp_path / "release"
    rel.mkdir()
    with zipfile.ZipFile(rel / "m.zip", "w") as z:
        for name, data in members.items():
            z.writestr(name, data)
    digest = sha or hashlib.sha256((rel / "m.zip").read_bytes()).hexdigest()
    manifest = tmp_path / "models.json"
    manifest.write_text(json.dumps({"release": "r", "repo": "o/r", "artifacts": [
        {"task": "thermal_fault", "version": "v1", "file": "m.zip", "sha256": digest}]}), encoding="utf-8")
    return manifest, rel.as_uri()


GOOD = {"thermal_fault/v1/weights.pt": b"w", "thermal_fault/v1/model_card.json": b"{}"}


def test_downloads_verifies_and_unpacks(tmp_path):
    manifest, url = _release(tmp_path, GOOD)
    models = tmp_path / "models"
    assert dm.download(manifest, models, base_url=url) == ["thermal_fault/v1"]
    assert (models / "thermal_fault/v1/weights.pt").read_bytes() == b"w"
    assert not list(models.glob("*.part")) and not list(models.glob("*.zip"))
    assert dm.download(manifest, models, base_url=url) == []  # already there: skipped


def test_checksum_mismatch_installs_nothing(tmp_path):
    manifest, url = _release(tmp_path, GOOD, sha="0" * 64)
    with pytest.raises(SystemExit, match="SHA-256"):
        dm.download(manifest, tmp_path / "models", base_url=url)
    assert not (tmp_path / "models" / "thermal_fault").exists()
    assert not list((tmp_path / "models").glob("*"))


@pytest.mark.parametrize("bad", ["../evil.txt", "rgb_condition/v1/weights.pt", "thermal_fault/v1/../../x"])
def test_zip_entries_outside_the_artifact_folder_are_refused(tmp_path, bad):
    manifest, url = _release(tmp_path, GOOD | {bad: b"x"})
    with pytest.raises(SystemExit, match="unexpected path"):
        dm.download(manifest, tmp_path / "models", base_url=url)
    assert not (tmp_path / "evil.txt").exists() and not (tmp_path / "models" / "thermal_fault").exists()


def test_repo_manifest_lists_every_task_folder_layout():
    data = json.loads((SCRIPT.parents[1] / "models" / "models.json").read_text(encoding="utf-8"))
    assert {a["task"] for a in data["artifacts"]} >= {"rgb_condition", "thermal_fault"}
    assert all(len(a["sha256"]) == 64 and a["file"].endswith(".zip") for a in data["artifacts"])
