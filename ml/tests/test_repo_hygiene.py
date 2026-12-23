import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(shutil.which("git") is None or not (REPO / ".git").exists(), reason="needs a git checkout")
def test_no_source_file_is_gitignored():
    """A loose .gitignore rule (e.g. `data/`) once hid the whole solarsense_ml.data package from the repo."""
    sources = [p.relative_to(REPO).as_posix() for top in ("ml/src", "backend/app")
               for p in (REPO / top).rglob("*.py") if "__pycache__" not in p.parts]
    ignored = subprocess.run(["git", "check-ignore", *sources], cwd=REPO, capture_output=True, text=True).stdout
    assert ignored.split() == []


@pytest.mark.skipif(shutil.which("git") is None or not (REPO / ".git").exists(), reason="needs a git checkout")
def test_thermal_datasets_and_their_outputs_are_gitignored():
    """PVF-10 is licensed for non-commercial research only; neither dataset nor anything derived may be pushed."""
    paths = ["data/external/thermal/pvf10/PVF-10.zip",
             "data/external/thermal/pvf10/PVF-10/PVF_10_Ori/train/05hot cell/DJI_20230222130057_0210_T_000004.tif",
             "data/external/thermal/suas_ir/PV_Fault_Classification_Dataset/1/1_1.jpg",
             "data/processed/thermal_fault/pvf10_manifest.csv",
             "runs/thermal_fault/run/cv_metrics.json",
             "models/thermal_fault/version/weights.pt"]
    ignored = subprocess.run(["git", "check-ignore", "--no-index", *paths], cwd=REPO, capture_output=True,
                             text=True).stdout.splitlines()
    assert ignored == paths
