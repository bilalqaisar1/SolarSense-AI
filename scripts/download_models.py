"""Download the trained model weights from the GitHub release into models/<task>/<version>/.

    python scripts/download_models.py            # every model in models/models.json
    python scripts/download_models.py --task thermal_fault

Standard library only. Each zip is checked against the SHA-256 in models/models.json before anything is unpacked.
The weights carry their training data's licence terms: see the release notes and docs/models.md.
"""
import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]


def _fetch(url: str, dest: Path) -> str:
    """Stream url to dest; return the SHA-256 of what arrived."""
    sha = hashlib.sha256()
    with urllib.request.urlopen(url) as r, open(dest, "wb") as f:
        while chunk := r.read(1 << 20):
            sha.update(chunk)
            f.write(chunk)
    return sha.hexdigest()


def download(manifest: Path, models_dir: Path, base_url: str | None = None, task: str | None = None) -> list[str]:
    spec = json.loads(Path(manifest).read_text(encoding="utf-8"))
    base = base_url or f"https://github.com/{spec['repo']}/releases/download/{spec['release']}"
    models_dir = Path(models_dir)
    installed = []
    for a in spec["artifacts"]:
        if task and a["task"] != task:
            continue
        name = f"{a['task']}/{a['version']}"
        target = models_dir / a["task"] / a["version"]
        if (target / "weights.pt").exists() and (target / "model_card.json").exists():
            print(f"{name}: already installed")
            continue
        models_dir.mkdir(parents=True, exist_ok=True)
        part = models_dir / f"{a['file']}.part"
        try:
            print(f"{name}: downloading {a['file']}" + (f" ({a['bytes'] / 1e6:.0f} MB)" if "bytes" in a else ""))
            if _fetch(f"{base}/{a['file']}", part) != a["sha256"]:
                raise SystemExit(f"{a['file']}: SHA-256 does not match models/models.json; nothing installed")
            with zipfile.ZipFile(part) as z:
                for m in z.namelist():  # only the artifact's own folder, no absolute or .. paths
                    p = PurePosixPath(m)
                    if p.is_absolute() or ".." in p.parts or p.parts[:2] != (a["task"], a["version"]):
                        raise SystemExit(f"{a['file']}: unexpected path {m!r} in the zip; nothing installed")
                staging = models_dir / f".{a['task']}-{a['version']}.tmp"
                shutil.rmtree(staging, ignore_errors=True)
                z.extractall(staging)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.rmtree(target, ignore_errors=True)
            (staging / a["task"] / a["version"]).replace(target)
            shutil.rmtree(staging, ignore_errors=True)
        finally:
            part.unlink(missing_ok=True)
        print(f"{name}: installed in {target}")
        installed.append(name)
    return installed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", help="only this task, e.g. rgb_condition or thermal_fault")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--manifest", type=Path, default=ROOT / "models" / "models.json")
    args = parser.parse_args()
    download(args.manifest, args.models_dir, task=args.task)


if __name__ == "__main__":
    sys.exit(main())
