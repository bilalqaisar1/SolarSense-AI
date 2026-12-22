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
