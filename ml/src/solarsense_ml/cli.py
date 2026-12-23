"""Command-line entry point: `solarsense-ml <command>` or `python -m solarsense_ml <command>`."""
import argparse
from pathlib import Path

import pandas as pd

from solarsense_ml.tasks import TASKS, get_task


def _prepare_data(args: argparse.Namespace) -> None:
    from solarsense_ml.data.gold import write_gold_review
    from solarsense_ml.data.manifest import build_manifest
    from solarsense_ml.data.splits import assign_splits, is_group_disjoint

    task = get_task(args.task)
    manifest = build_manifest(args.data_root, task.CLASS_MAP, args.near_dup_threshold, args.group_threshold)
    manifest = assign_splits(manifest, args.test_fraction, args.folds, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.out / "manifest.csv", index=False)
    csv_path, html_path = write_gold_review(manifest, args.data_root, args.out)

    used = manifest[manifest["split"] != "excluded"]
    largest = int(used.groupby("group_id").size().max())
    print(f"images scanned: {len(manifest)}")
    print("exclusions:", manifest["exclude_reason"].replace("", "kept").value_counts().to_dict())
    print(pd.crosstab(used["label"], used["split"], margins=True).to_string())
    print(f"largest leakage group: {largest} images ({largest / len(used):.1%} of usable)")
    print(f"group-disjoint: {'OK' if is_group_disjoint(manifest) else 'FAILED'}")
    print(f"wrote {args.out / 'manifest.csv'}\nreview the gold set: {html_path}\n  then edit: {csv_path}")


def _prepare_thermal(args: argparse.Namespace) -> None:
    from solarsense_ml.data.thermal import prepare_thermal

    s = prepare_thermal(args.pvf10_root, args.suas_ir_root, args.out, args.segment_gap, args.test_fraction,
                        args.folds, args.seed)
    p, u = s["pvf10"], s["suas_ir"]
    print(f"PVF-10: {p['images']} crops, {p['usable']} usable, exclusions {p['exclusions']}; "
          f"{p['frames']} frames in {p['flight_segments']} flight segments; test share {p['test_share']:.1%}")
    print(pd.DataFrame(p["counts"]).T.to_string())
    print(f"sUAS-IR: {u['images']} crops; external test {u['external_test']}; exclusions {u['exclusions']}")
    print(f"checks passed: group-disjoint, every class in test and every fold, no image in both datasets\n"
          f"wrote {args.out}")


def _train(args: argparse.Namespace) -> None:
    from solarsense_ml.data.manifest import read_manifest
    from solarsense_ml.training.config import load_config
    from solarsense_ml.training.engine import resolve_device
    from solarsense_ml.training.runner import fit_final, run_cv, run_naive_split

    cfg = load_config(args.config)
    if args.epochs:
        cfg.epochs = args.epochs
    manifest, device = read_manifest(args.manifest), resolve_device(args.device)
    print(f"task={cfg.task} backbone={cfg.backbone} device={device} mode={args.mode}")
    if args.mode == "all":
        if not args.gold:
            raise SystemExit("--gold is required for --mode all")
        from solarsense_ml.pipeline import run_all
        run_all(cfg, manifest, args.data_root, args.gold, args.out, args.models_dir, device)
    elif args.mode == "cv":
        print(run_cv(cfg, manifest, args.data_root, args.out, device)["mean"])
    elif args.mode == "naive":
        print({k: v for k, v in run_naive_split(cfg, manifest, args.data_root, args.out, device).items()
               if k in ("accuracy", "macro_f1")})
    else:
        print(f"artifact: {fit_final(cfg, manifest, args.data_root, args.models_dir, device, cfg.epochs)}")


def _evaluate(args: argparse.Namespace) -> None:
    from solarsense_ml.data.gold import load_gold
    from solarsense_ml.evaluation.evaluate import evaluate_artifact
    from solarsense_ml.inference.artifact import read_card
    from solarsense_ml.training.engine import resolve_device

    gold = load_gold(args.gold, read_card(args.artifact).class_names)
    m = evaluate_artifact(args.artifact, gold, args.data_root, args.out, resolve_device(args.device))
    print(f"gold test: accuracy {m['accuracy']:.3f} {m['ci95']['accuracy']}, "
          f"macro-F1 {m['macro_f1']:.3f} {m['ci95']['macro_f1']} (n={m['n']})")


def _baseline_dinov2(args: argparse.Namespace) -> None:
    from solarsense_ml.data.gold import load_gold
    from solarsense_ml.data.manifest import read_manifest
    from solarsense_ml.evaluation.dinov2_probe import run_dinov2_probe
    from solarsense_ml.training.engine import resolve_device

    classes = get_task(args.task).CLASS_NAMES
    r = run_dinov2_probe(read_manifest(args.manifest), load_gold(args.gold, classes), args.data_root, classes,
                         args.out, resolve_device(args.device))
    print(f"DINOv2 probe: group CV macro-F1 {r['group_cv']['mean']['macro_f1']:.3f}, "
          f"gold test macro-F1 {r['gold_test']['macro_f1']:.3f}")


def _train_probe(args: argparse.Namespace) -> None:
    from solarsense_ml.data.manifest import read_manifest
    from solarsense_ml.training import linear_probe
    from solarsense_ml.training.engine import resolve_device

    linear_probe.run_probe_all(read_manifest(args.manifest), args.data_root, args.gold, args.out, args.models_dir,
                               resolve_device(args.device), backbone=args.backbone or linear_probe.DINOV2,
                               img_size=args.img_size)


def _train_thermal(args: argparse.Namespace) -> None:
    import hashlib

    from solarsense_ml.data.manifest import read_manifest
    from solarsense_ml.training.engine import resolve_device
    from solarsense_ml.training.thermal_probe import PREREGISTERED_SHA256, run_thermal_probe

    sha = {name: hashlib.sha256((args.manifests_dir / name).read_bytes()).hexdigest() for name in PREREGISTERED_SHA256}
    if sha != PREREGISTERED_SHA256:
        raise SystemExit(f"manifests differ from the pre-registered ones (docs/model5/decisions.md): {sha}")
    run_thermal_probe(read_manifest(args.manifests_dir / "pvf10_manifest.csv"),
                      read_manifest(args.manifests_dir / "suas_ir_manifest.csv"), args.pvf10_root, args.suas_ir_root,
                      args.out, args.models_dir, resolve_device(args.device), manifest_sha256=sha)


def _bundle(args: argparse.Namespace) -> None:
    from solarsense_ml.bundle import make_colab_bundle

    out = make_colab_bundle(args.repo_root, args.task, args.data_root, args.out)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.0f} MB)\n"
          f"upload it to Google Drive as MyDrive/SolarSense/{out.name}, then run the Colab notebook "
          f"ml/notebooks/train_{args.task}_colab.ipynb")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="solarsense-ml", description="SolarSense AI ML toolkit")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare-data", help="scan a dataset, de-duplicate, split, write gold review files")
    p.add_argument("--task", choices=sorted(TASKS), required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--near-dup-threshold", type=int, default=6)
    p.add_argument("--group-threshold", type=int, default=10)
    p.add_argument("--test-fraction", type=float, default=0.25)  # spec: 150-250 gold images
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=_prepare_data)

    p = sub.add_parser("prepare-thermal", help="Model 5: PVF-10 + sUAS-IR manifests, flight-segment split, CV folds")
    p.add_argument("--pvf10-root", type=Path, required=True, help="the PVF_10_Ori folder")
    p.add_argument("--suas-ir-root", type=Path, required=True, help="the PV_Fault_Classification_Dataset folder")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--segment-gap", type=int, default=120, help="seconds without a frame that start a new segment")
    p.add_argument("--test-fraction", type=float, default=0.2)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=_prepare_thermal)

    p = sub.add_parser("train", help="cross-validate, train and evaluate a model")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="run directory for metrics and plots")
    p.add_argument("--models-dir", type=Path, default=Path("models"))
    p.add_argument("--gold", type=Path, help="gold_review.csv (required for --mode all)")
    p.add_argument("--mode", choices=["all", "cv", "naive", "final"], default="all")
    p.add_argument("--epochs", type=int, help="override the config's epochs")
    p.add_argument("--device", default="auto", help="auto | cpu | cuda")
    p.set_defaults(func=_train)

    p = sub.add_parser("evaluate", help="evaluate a saved artifact on the gold test set")
    p.add_argument("--artifact", type=Path, required=True)
    p.add_argument("--gold", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="auto")
    p.set_defaults(func=_evaluate)

    p = sub.add_parser("baseline-dinov2", help="frozen DINOv2 + logistic regression baseline")
    p.add_argument("--task", choices=sorted(TASKS), default="rgb_condition")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--gold", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="auto")
    p.set_defaults(func=_baseline_dinov2)

    p = sub.add_parser("train-probe", help="Model 1: frozen DINOv2 + linear head; group CV, final fit, gold evaluation")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--gold", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="run directory for metrics and plots")
    p.add_argument("--models-dir", type=Path, default=Path("models"))
    p.add_argument("--backbone", help="timm ViT name (default: DINOv2 ViT-S/14)")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--device", default="auto", help="auto | cpu | cuda")
    p.set_defaults(func=_train_probe)

    p = sub.add_parser("train-thermal", help="Model 5: DINOv2 thermal probe; CV selection, PVF-10 test, sUAS-IR test")
    p.add_argument("--manifests-dir", type=Path, default=Path("data/processed/thermal_fault"))
    p.add_argument("--pvf10-root", type=Path, required=True, help="the PVF_10_Ori folder")
    p.add_argument("--suas-ir-root", type=Path, required=True, help="the PV_Fault_Classification_Dataset folder")
    p.add_argument("--out", type=Path, required=True, help="run directory for metrics, plots and the feature cache")
    p.add_argument("--models-dir", type=Path, default=Path("models"))
    p.add_argument("--device", default="auto", help="auto | cpu | cuda")
    p.set_defaults(func=_train_thermal)

    p = sub.add_parser("bundle", help="zip code + prepared data + images for Colab training")
    p.add_argument("--task", choices=sorted(TASKS), required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repo-root", type=Path, default=Path("."))
    p.set_defaults(func=_bundle)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)
