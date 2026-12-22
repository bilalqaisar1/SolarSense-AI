"""Pack code + prepared splits + images into one zip: train on Colab, or on a local GPU via ml/gpu_kit/."""
import hashlib
import zipfile
from pathlib import Path

from solarsense_ml.data.manifest import IMAGE_EXTS

_CODE = ("pyproject.toml", "src", "configs")


def _files(root: Path):
    for p in sorted(root.rglob("*") if root.is_dir() else [root]):
        if p.is_file() and "__pycache__" not in p.parts and p.name.lower() != "desktop.ini":
            yield p


def make_colab_bundle(repo_root: Path, task: str, data_root: Path, out_zip: Path) -> Path:
    repo_root, data_root, out_zip = Path(repo_root), Path(data_root), Path(out_zip)
    processed = repo_root / "data" / "processed" / task
    if not (processed / "manifest.csv").exists():
        raise FileNotFoundError(f"{processed / 'manifest.csv'} not found: run `solarsense-ml prepare-data` first")

    entries = [(p, Path("solarsense/ml") / p.relative_to(repo_root / "ml"))
               for name in _CODE for p in _files(repo_root / "ml" / name)]
    entries += [(p, Path("solarsense/data/processed") / task / p.relative_to(processed)) for p in _files(processed)]
    entries += [(p, Path("solarsense/dataset") / p.relative_to(data_root))
                for p in _files(data_root) if p.suffix.lower() in IMAGE_EXTS]
    kit = repo_root / "ml" / "gpu_kit"  # Claude Code instructions for a local GPU; they sit at the bundle root
    entries += [(p, Path("solarsense") / p.relative_to(kit)) for p in _files(kit)] if kit.is_dir() else []
    # the training run records these so its results can be tied to the exact splits and gold labels
    sums = "".join(f"{hashlib.sha256(src.read_bytes()).hexdigest()}  {arc.relative_to('solarsense').as_posix()}\n"
                   for src, arc in entries if src.is_relative_to(processed))

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w") as zf:
        for src, arc in entries:
            # images are already compressed; deflating them only costs time
            kind = zipfile.ZIP_STORED if src.suffix.lower() in IMAGE_EXTS else zipfile.ZIP_DEFLATED
            zf.write(src, arc.as_posix(), compress_type=kind)
        zf.writestr("solarsense/SHA256SUMS_data.txt", sums)
    return out_zip
