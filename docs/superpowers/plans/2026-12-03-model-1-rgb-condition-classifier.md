# Model 1 — RGB Condition Classifier Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train, evaluate and serve a 6-class RGB solar-panel condition classifier through a FastAPI backend and a Next.js frontend. The repo layout should be reusable for Models 2–7.

**Architecture:** This is a monorepo with three parts:
- `ml/` is an installable Python package (`solarsense_ml`) that owns data prep, training, evaluation and inference.
- `backend/` is a FastAPI service. It imports `solarsense_ml.inference` and only handles HTTP concerns.
- `frontend/` is a Next.js App Router app that calls the backend.

Each model is a *task* (`solarsense_ml/tasks/<task>.py`) plus a YAML config, and produces a versioned *artifact* folder (`weights.pt` + `model_card.json`) that the backend loads. Training runs on Colab from a single zip bundle uploaded to Google Drive.

**Tech Stack:**
- Python 3.12 via a `uv` workspace: PyTorch, timm, torchvision, scikit-learn, pandas, Pillow, PyYAML, matplotlib.
- Backend: FastAPI, Uvicorn, pydantic-settings, pytest.
- Frontend: Next.js (App Router, TypeScript, Tailwind CSS).

**Spec:** `docs/RESEARCH_REPORT.md` — §4 "Model 1 — RGB condition classifier", §6 "How we keep results honest", §7 "What the finished solution looks like".

## Global Constraints

- **Never modify, move or delete files in `Faulty_solar_panel/`.** It stays at the repo root, is gitignored, and is read only.
- **Classes** (folder → label): Bird-drop → `bird_drop`, Clean → `clean`, Dusty → `dusty`, Electrical-damage → `electrical_damage`, Physical-Damage → `physical_damage`, Snow-Covered → `snow_covered`. `Bird-drop/New/*` inherits `bird_drop`.
- **Display name** for `electrical_damage`: "Visible electrical damage symptoms" (spec §2 / §3).
- **Duplicates:**
  - Exact = same MD5. Near = dHash Hamming distance ≤ 6.
  - One representative per duplicate cluster (largest pixel area).
  - A cluster containing more than one label → all its rows are excluded as `label_conflict`.
- **Splits:**
  - Gold test ≈ 15% and 5 CV folds, both from `StratifiedGroupKFold`, seed 42.
  - No group may appear in two splits.
  - Augmentation is applied only after splitting.
- **Report three numbers:** naive random-split score, group-CV mean ± std, and gold-test score with bootstrap 95% CI (1,000 resamples).
- **Models:**
  - Primary: `efficientnet_b0`.
  - Alternative config: `convnext_tiny`.
  - Baseline: frozen `vit_small_patch14_dinov2.lvd142m` + logistic regression.
- **Paths and models:**
  - Manifests store POSIX paths relative to the dataset root, so they work on Windows and on Colab (Linux).
  - Python `requires-python = ">=3.11"`. The local workspace is pinned to 3.12; locally torch is CPU-only, on Colab it uses Colab's preinstalled CUDA torch.
  - Artifact dir: `models/<task>/<version>/` with `weights.pt` + `model_card.json`. Version = `YYYYMMDD-HHMM-<backbone>`. The backend loads the lexicographically last version unless `SOLARSENSE_RGB_CONDITION_VERSION` pins one.
- **API:** `POST /api/v1/inspections/rgb-condition` (multipart `file`, query `explain: bool = false`), `GET /api/v1/health`, `GET /api/v1/models`.
  - Uploads larger than 10 MB → 413.
  - Non-image → 415.
  - Undecodable image → 422.
  - Model not trained yet → 503.
- **Git:** no commits without the user's go-ahead. Commit steps below are prepared but held.

## Review Focus

1. **Mislabelled image files** (PNG named `.jpg`, RGBA, MPO, grayscale) must be converted to RGB and never crash training or the API. Test in Task 4 (dataset) and Task 9 (API).
2. **Backend started before any model is trained** must still boot. `/health` reports `rgb_condition: unavailable`, and predict returns 503 with a clear message the frontend displays. Tested in Task 9 and verified in Task 10.
3. **Leakage:** a duplicate group split across train and test. The splits test asserts group-disjointness, and the real-data run in Task 3 prints the check.
4. **Windows paths reaching Colab:** the manifest test asserts there are no backslashes in `path` (Task 2).
5. **Grouping threshold that chains too much:** if one group swallows a large share of the data, stratification fails. Task 3 prints the largest group size on real data, which must be ≤ 5% of images, otherwise lower `group_threshold`.

---

## File Structure

```
SolarSense AI/
├── README.md                     # project overview + how to run everything (rewritten, Task 11)
├── pyproject.toml                # uv workspace root (members: ml, backend)
├── .python-version               # 3.12
├── .gitignore
├── docs/RESEARCH_REPORT.md       # moved from repo root
├── docs/superpowers/plans/…      # this plan
├── scripts/audit_dataset.py      # moved from root; imports hashing from solarsense_ml
├── Faulty_solar_panel/           # raw dataset (untouched, gitignored)
├── data/processed/<task>/        # manifest.csv, gold_review.csv/.html (gitignored)
├── runs/<task>/<run>/            # training outputs (gitignored)
├── models/<task>/<version>/      # served artifacts (gitignored, .gitkeep)
├── ml/
│   ├── pyproject.toml            # dist: solarsense-ml, console script solarsense-ml
│   ├── configs/rgb_condition/{efficientnet_b0,convnext_tiny}.yaml
│   ├── notebooks/train_rgb_condition_colab.ipynb
│   ├── src/solarsense_ml/
│   │   ├── __main__.py, cli.py   # argparse subcommands
│   │   ├── bundle.py             # Colab zip bundle
│   │   ├── tasks/rgb_condition.py# CLASS_MAP, DISPLAY_NAMES, NOTES, TASK
│   │   ├── data/{hashing,manifest,splits,gold,dataset,transforms}.py
│   │   ├── models/factory.py
│   │   ├── training/{config,engine,metrics,runner}.py
│   │   ├── evaluation/{gradcam,evaluate,dinov2_probe}.py
│   │   └── inference/{artifact,classifier,heatmap}.py
│   └── tests/                    # pytest; synthetic images in tmp_path
├── backend/
│   ├── pyproject.toml            # dist: solarsense-backend (depends on solarsense-ml)
│   ├── app/main.py               # create_app() + lifespan
│   ├── app/core/config.py        # Settings (env prefix SOLARSENSE_)
│   ├── app/api/deps.py, app/api/v1/router.py
│   ├── app/api/v1/routes/{health,models,inspections}.py
│   ├── app/schemas/inspection.py
│   ├── app/services/{model_registry,image_io}.py
│   └── tests/
└── frontend/                     # create-next-app (src/, App Router, TS, Tailwind)
    └── src/{app/page.tsx, app/inspect/rgb/page.tsx, components/*, lib/api.ts}
```

---

### Task 1: Repo scaffolding and uv workspace

**Files:**
- Create: `pyproject.toml`, `.python-version`, `.gitignore`, `models/.gitkeep`, `ml/pyproject.toml`, `ml/src/solarsense_ml/__init__.py`, `ml/src/solarsense_ml/__main__.py`, `backend/pyproject.toml`, `backend/app/__init__.py`
- Move: `RESEARCH_REPORT.md` → `docs/`; `audit_dataset.py` → `scripts/`. Delete the generated `audit_report.csv` (regenerable).

**Interfaces:** Produces `uv sync` → `.venv` with `solarsense_ml` and `app` importable, and `uv run pytest` runnable from the root.

- [ ] **Step 1:** `git init`. Create `.gitignore` covering:
  - `Faulty_solar_panel/`, `data/`, `runs/`, `models/*` (but keep `!models/.gitkeep`), `reports/`
  - `.venv/`, `__pycache__/`, `*.egg-info`, `.pytest_cache/`
  - `frontend/node_modules/`, `frontend/.next/`, `.env*` (but keep `!.env.example`)
  - `*.zip`
- [ ] **Step 2:** Root `pyproject.toml`:
  - `[tool.uv.workspace] members = ["ml", "backend"]`.
  - Dev group: `pytest>=8`, `httpx>=0.27`.
  - A `pytorch-cpu` index (`https://download.pytorch.org/whl/cpu`, `explicit = true`), with `torch`/`torchvision` sourced from it.
  - `[tool.pytest.ini_options] testpaths = ["ml/tests", "backend/tests"]`.
- [ ] **Step 3:** `ml/pyproject.toml` (hatchling, src layout):
  - deps `torch>=2.4`, `torchvision>=0.19`, `timm>=1.0`, `numpy>=1.26`, `pillow>=10`, `pandas>=2.2`, `scikit-learn>=1.5`, `pyyaml>=6`, `matplotlib>=3.9`.
  - Script `solarsense-ml = "solarsense_ml.cli:main"`.
- [ ] **Step 4:** `backend/pyproject.toml`:
  - deps `solarsense-ml`, `fastapi>=0.115`, `uvicorn[standard]>=0.30`, `python-multipart>=0.0.9`, `pydantic-settings>=2.4`.
  - `[tool.uv.sources] solarsense-ml = { workspace = true }`.
- [ ] **Step 5:** Run `uv sync`. Expected: it resolves and installs, and `uv run python -c "import solarsense_ml, app, torch; print(torch.__version__)"` prints a `+cpu` version.
- [ ] **Step 6:** Move the files. In `scripts/audit_dataset.py`, set the default `ROOT` to `<repo>/Faulty_solar_panel`, write output to `<repo>/reports/dataset_audit/audit_report.csv`, and replace its local `dhash`/`hamming` with imports from `solarsense_ml.data.hashing` (that module is created in Task 2; run the script after Task 2).
- [ ] **Step 7 (held):** Commit `chore: scaffold monorepo`.

### Task 2: Hashing and manifest builder

**Files:**
- Create: `ml/src/solarsense_ml/data/hashing.py`, `data/manifest.py`, `tasks/rgb_condition.py`
- Test: `ml/tests/conftest.py`, `ml/tests/test_manifest.py`

**Interfaces:**
- `hashing.md5_file(path: Path) -> str`
- `hashing.dhash(img: Image.Image, size: int = 8) -> int`
- `hashing.hamming(a: int, b: int) -> int`
- `tasks.rgb_condition`:
  - `TASK = "rgb_condition"`
  - `CLASS_MAP: dict[str, str]` (folder → label)
  - `CLASS_NAMES: list[str]` (sorted labels)
  - `DISPLAY_NAMES: dict[str, str]`
  - `NOTES: list[str]`
- `manifest.build_manifest(data_root: Path, class_map: dict[str, str], near_dup_threshold: int = 6, group_threshold: int = 10) -> pd.DataFrame`
  - Columns: `path, label, md5, dhash, width, height, dup_cluster, group_id, is_representative, exclude_reason`.
  - `exclude_reason` ∈ `{"", "duplicate", "label_conflict", "unreadable"}`.
  - Images in folders not in `class_map` are skipped. Non-image files are ignored.
  - `dup_cluster` = union-find over exact + near (≤ `near_dup_threshold`).
  - `group_id` = union-find at ≤ `group_threshold`, a superset of the clusters.

- [ ] **Step 1:** In `conftest.py`, the fixture `synthetic_dataset(tmp_path) -> Path` builds class folders `Bird-drop`, `Bird-drop/New`, `Clean`, `Dusty`, `Electrical-damage`, `Physical-Damage`, `Snow-Covered`, each with 6 distinct 96×96 random-pattern JPEGs. It also adds:
  - an exact copy inside `Clean`;
  - a resized copy (64×64) inside `Dusty`;
  - one image copied into both `Clean` and `Dusty` (label conflict);
  - an RGBA PNG saved with a `.jpg` name;
  - a corrupt `broken.jpg` (random bytes);
  - a `desktop.ini`.
- [ ] **Step 2:** Write the tests in `test_manifest.py`:
  - `test_paths_are_posix_relative`: no `\\` in `path`, and the root is not included.
  - `test_new_subfolder_maps_to_bird_drop`.
  - `test_exact_and_resized_copies_collapse_to_one_representative`: exactly 1 `is_representative` per `dup_cluster`; the extras are `duplicate`.
  - `test_cross_label_cluster_is_excluded`: both rows are `label_conflict`.
  - `test_corrupt_file_marked_unreadable`.
  - `test_rgba_png_with_jpg_extension_is_readable`.
  - `test_group_id_contains_dup_cluster`: each `dup_cluster` maps to one `group_id`.
  - `test_dhash_survives_resize`: a resized copy is within ≤ 2 bits.
- [ ] **Step 3:** Run `uv run pytest ml/tests/test_manifest.py -v`. Expected: FAIL (module missing).
- [ ] **Step 4:** Implement `hashing.py` (port of the audit script) and `manifest.py`. Union-find is an O(n²) pair loop; that is fine for fewer than 5k images.
- [ ] **Step 5:** Run the tests. Expected: PASS.
- [ ] **Step 6:** Run `uv run python scripts/audit_dataset.py`. Expected: the same counts as the original audit (885 images, 74 exact groups).
- [ ] **Step 7 (held):** Commit `feat(ml): dataset manifest with duplicate clustering`.

### Task 3: Splits, gold-review files, `prepare-data` CLI

**Files:**
- Create: `ml/src/solarsense_ml/data/splits.py`, `data/gold.py`, `cli.py`
- Test: `ml/tests/test_splits.py`, `ml/tests/test_gold.py`

**Interfaces:**
- `splits.assign_splits(manifest: pd.DataFrame, test_fraction: float = 0.15, n_folds: int = 5, seed: int = 42) -> pd.DataFrame`
  - Adds `split ∈ {"trainval","test","excluded"}` and `fold` (0..n_folds-1 for trainval, else -1).
  - Only `exclude_reason == ""` rows take part.
- `gold.write_gold_review(manifest: pd.DataFrame, data_root: Path, out_dir: Path) -> tuple[Path, Path]`
  - Writes `gold_review.csv` (`path,label,verified_label,notes`) and `gold_review.html`.
  - The HTML is a grid of test images showing label + path, with `<img src>` pointing at the absolute file URI.
- `gold.load_gold(csv_path: Path) -> pd.DataFrame`
  - Returns `path,label`. `verified_label` overrides `label` when non-empty; `verified_label == "drop"` removes the row.
  - Raises `ValueError` on an unknown label.
- CLI: `solarsense-ml prepare-data --task rgb_condition --data-root Faulty_solar_panel --out data/processed/rgb_condition`
  - Writes `manifest.csv` + gold files.
  - Prints counts per split/class, the largest group size, and a group-disjointness check.

- [ ] **Step 1:** Tests:
  - `test_groups_never_cross_splits_or_folds` (synthetic manifest of 120 rows with groups of 1–3).
  - `test_excluded_rows_get_split_excluded`.
  - `test_every_class_present_in_test` (synthetic data with 20 per class).
  - `test_split_is_deterministic_for_seed`.
  - `test_load_gold_applies_verified_label_and_drop`.
  - `test_load_gold_rejects_unknown_label`.
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement:
  - Test split: the first fold of `StratifiedGroupKFold(n_splits=round(1/test_fraction), shuffle=True, random_state=seed)`.
  - CV folds: a second `StratifiedGroupKFold(n_folds)` over the trainval rows.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Run `prepare-data` on the real data. Expected:
  - About 700 representatives, about 105 test images, all 6 classes in test.
  - Disjointness check `OK`.
  - Largest group ≤ 5% of images; otherwise rerun with `--group-threshold 8` and note the value used.
- [ ] **Step 6 (held):** Commit `feat(ml): group-aware splits and gold review files`.

### Task 4: Dataset, transforms, model factory, artifact I/O

**Files:**
- Create: `ml/src/solarsense_ml/data/dataset.py`, `data/transforms.py`, `models/factory.py`, `inference/artifact.py`
- Test: `ml/tests/test_dataset_and_artifact.py`

**Interfaces:**
- `dataset.ImageClassificationDataset(records: list[tuple[Path, int]], transform)`: `__getitem__ -> (Tensor[3,H,W], int)`, always using `.convert("RGB")`.
- `transforms`:
  - `build_train_transform(img_size: int, mean, std)`: RandomResizedCrop(scale 0.6–1), HFlip, small rotation ±10°, ColorJitter(0.2, 0.2, 0.1).
  - `build_eval_transform(img_size, mean, std)`: Resize(int(img_size/0.875)) → CenterCrop.
- `factory.create_classifier(backbone: str, num_classes: int, pretrained: bool = True) -> nn.Module` (timm).
- `factory.data_config(model) -> dict` with keys `img_size, mean, std` (from `timm.data.resolve_data_config`).
- `artifact`:
  - `@dataclass ModelCard(task, version, backbone, class_names, display_names, img_size, mean, std, metrics: dict, created_at: str, training: dict, notes: list[str])`
  - `save_artifact(model, card, out_dir: Path) -> Path` (writes `weights.pt` as a state_dict and `model_card.json`)
  - `load_artifact(artifact_dir: Path, device: str = "cpu") -> tuple[nn.Module, ModelCard]`
  - `make_version(backbone: str) -> str`

- [ ] **Step 1:** Tests:
  - `test_dataset_returns_rgb_tensor_for_rgba_and_grayscale` (shape `[3,64,64]`).
  - `test_artifact_roundtrip_same_logits`: `resnet18`, `pretrained=False`, 6 classes, eval mode, `torch.allclose`.
  - `test_model_card_json_has_class_names_in_order`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5 (held):** Commit.

### Task 5: Training engine, metrics, runners, configs, `train` CLI

**Files:**
- Create: `ml/src/solarsense_ml/training/config.py`, `engine.py`, `metrics.py`, `runner.py`, `ml/configs/rgb_condition/efficientnet_b0.yaml`, `convnext_tiny.yaml`
- Test: `ml/tests/test_metrics.py`, `ml/tests/test_training_smoke.py`

**Interfaces:**
- `config.TrainConfig` (dataclass) and `load_config(path) -> TrainConfig`. Fields and values for `efficientnet_b0.yaml`:
  - `task: rgb_condition`, `backbone: efficientnet_b0`, `pretrained: true`, `img_size: 224`
  - `epochs: 30`, `batch_size: 32`, `lr: 3.0e-4`, `weight_decay: 0.05`, `label_smoothing: 0.1`
  - `early_stopping_patience: 7`, `num_workers: 2`, `seed: 42`, `mixed_precision: true`, `class_weighting: true`
  - `convnext_tiny.yaml` differs only in `backbone: convnext_tiny`, `lr: 1.0e-4`.
- `metrics.classification_metrics(y_true: np.ndarray, y_prob: np.ndarray, class_names: list[str]) -> dict`
  - Keys: `accuracy, macro_f1, per_class{name:{precision,recall,f1,support}}, confusion_matrix (list[list[int]])`.
- `metrics.bootstrap_ci(y_true, y_pred, metric: Callable, n: int = 1000, seed: int = 42) -> tuple[float, float]`
- `engine.train_model(cfg, train_records, val_records | None, class_names, device, epochs: int) -> tuple[nn.Module, dict]`
  - History keys: `train_loss[], val_macro_f1[], best_epoch`.
  - AdamW, cosine LR, AMP only when CUDA is available.
  - Class-weighted cross-entropy when `class_weighting` is set.
  - Keeps the best-val-macro-F1 weights; early stopping on patience.
- `engine.predict_probs(model, records, cfg, device) -> tuple[np.ndarray, np.ndarray]`
- `runner`:
  - `run_cv(cfg, manifest, data_root, out_dir, device) -> dict` (`folds[], mean{}, std{}, best_epochs[]`)
  - `run_naive_split(cfg, manifest, data_root, out_dir, device) -> dict`: one random stratified 80/20 split over **all readable rows, including duplicates and conflicts**.
  - `fit_final(cfg, manifest, data_root, models_dir, device, epochs) -> Path`: trains on all trainval and saves the artifact to `models_dir/<task>/<version>/`.
  - `run_all(cfg, manifest, data_root, gold_csv, out_dir, models_dir, device) -> dict`: cv → naive → final (epochs = median of CV best epochs, minimum 3) → `evaluate_artifact` (Task 6) → `summary.json`.
- CLI: `solarsense-ml train --config … --manifest … --data-root … --gold … --out runs/rgb_condition/<run> --models-dir models --mode all|cv|naive|final [--epochs N] [--device auto|cpu|cuda]`.

- [ ] **Step 1:** Tests:
  - `test_metrics_perfect_predictions`: accuracy 1.0, macro_f1 1.0.
  - `test_metrics_confusion_matrix_shape`.
  - `test_bootstrap_ci_brackets_point_estimate`.
  - `test_train_model_one_epoch_on_synthetic`: `resnet18`, `pretrained=False`, `img_size: 64`, `epochs: 1`, cpu; asserts the history has 1 loss.
  - `test_fit_final_writes_artifact` (`weights.pt` and `model_card.json` exist, `class_names == CLASS_NAMES`).
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement. Seed everything from `cfg.seed`. Use `num_workers=0` on Windows/CPU.
- [ ] **Step 4:** Run. Expected: PASS (under 2 minutes on CPU).
- [ ] **Step 5 (held):** Commit.

### Task 6: Evaluation, Grad-CAM, DINOv2 baseline

**Files:**
- Create: `ml/src/solarsense_ml/evaluation/gradcam.py`, `evaluate.py`, `dinov2_probe.py`
- Test: `ml/tests/test_evaluation.py`

**Interfaces:**
- `gradcam.grad_cam(model, x: Tensor[1,3,H,W], class_idx: int) -> np.ndarray[h,w]` in [0,1].
  - Uses `model.forward_features` → `retain_grad` → `model.forward_head`.
  - Needs NCHW features (EfficientNet, ConvNeXt, ResNet).
- `evaluate.evaluate_artifact(artifact_dir: Path, gold: pd.DataFrame, data_root: Path, out_dir: Path, device: str) -> dict`
  - Writes `metrics.json` (metrics + `ci95: {accuracy:[lo,hi], macro_f1:[lo,hi]}`), `confusion_matrix.png`, `gradcam_examples.png` (≤ 4 test images per class).
  - Writes the metrics back into the artifact's `model_card.json`.
- `dinov2_probe.run_dinov2_probe(manifest, gold, data_root, out_dir, device, feature_fn: Callable | None = None) -> dict`
  - Frozen `vit_small_patch14_dinov2.lvd142m` embeddings + `LogisticRegression(max_iter=2000, class_weight="balanced")`.
  - Same CV folds + gold test. `feature_fn` is injectable for tests.
- CLI:
  - `solarsense-ml evaluate --artifact … --gold … --data-root … --out …`
  - `solarsense-ml baseline-dinov2 --manifest … --gold … --data-root … --out …`

- [ ] **Step 1:** Tests:
  - `test_grad_cam_shape_and_range`: `resnet18`; the output is 2-D with values within [0,1].
  - `test_evaluate_artifact_writes_metrics_and_plots` (synthetic data + the Task 5 artifact).
  - `test_dinov2_probe_with_fake_features`: `feature_fn` returns a class one-hot + noise; macro_f1 > 0.9.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5 (held):** Commit.

### Task 7: Inference predictor (shared by backend)

**Files:**
- Create: `ml/src/solarsense_ml/inference/classifier.py`, `inference/heatmap.py`
- Test: `ml/tests/test_inference.py`

**Interfaces:**
- `@dataclass ClassProbability(label: str, display_name: str, probability: float)`
- `@dataclass ClassificationResult(label: str, display_name: str, confidence: float, probabilities: list[ClassProbability], heatmap: np.ndarray | None)`
  - `probabilities` is sorted in descending order.
- `class ImageClassifier`:
  - `from_artifact(artifact_dir: Path, device: str = "cpu") -> ImageClassifier`
  - `.card: ModelCard`
  - `.predict(image: Image.Image, explain: bool = False) -> ClassificationResult`
  - Uses the eval transform from the card.
- `heatmap.heatmap_overlay_png(heatmap: np.ndarray, size: tuple[int, int]) -> bytes`
  - RGBA PNG at `size` (W, H), jet colormap, alpha = 0.55 × heat.

- [ ] **Step 1:** Tests:
  - `test_predict_probabilities_sum_to_one_and_sorted`.
  - `test_predict_label_in_class_names`.
  - `test_explain_returns_heatmap_and_png_has_requested_size`.
  - `test_predict_accepts_rgba_and_grayscale`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5 (held):** Commit.

### Task 8: Colab bundle and notebook

**Files:**
- Create: `ml/src/solarsense_ml/bundle.py`, `ml/notebooks/train_rgb_condition_colab.ipynb`
- Test: `ml/tests/test_bundle.py`

**Interfaces:**
- `bundle.make_colab_bundle(repo_root: Path, task: str, data_root: Path, out_zip: Path) -> Path`
  - Zip layout: `solarsense/ml/{pyproject.toml,src/**,configs/**}`, `solarsense/data/processed/<task>/**`, `solarsense/dataset/**` (images only).
  - Excludes `__pycache__` and `desktop.ini`.
- CLI: `solarsense-ml bundle --task rgb_condition --data-root Faulty_solar_panel --out solarsense_rgb_condition_bundle.zip`
- Notebook cells, in order:
  1. GPU check.
  2. Mount Drive.
  3. `BUNDLE = "/content/drive/MyDrive/SolarSense/solarsense_rgb_condition_bundle.zip"`.
  4. Unzip to `/content`.
  5. `pip install -e /content/solarsense/ml` (keeps Colab's torch).
  6. `python -m solarsense_ml train --mode all --config configs/rgb_condition/efficientnet_b0.yaml --device cuda --out /content/drive/MyDrive/SolarSense/runs/rgb_condition/<run> --models-dir /content/drive/MyDrive/SolarSense/models`.
  7. Optional ConvNeXt run.
  8. DINOv2 baseline.
  9. Print `summary.json`.

- [ ] **Step 1:** Test `test_bundle_contains_code_manifest_and_images_only` (no `desktop.ini`, no `__pycache__`).
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement the bundle and write the notebook JSON.
- [ ] **Step 4:** Run. Expected: PASS. Then `uv run python -c "import json;json.load(open('ml/notebooks/train_rgb_condition_colab.ipynb'))"` must succeed.
- [ ] **Step 5 (held):** Commit.

### Task 9: FastAPI backend

**Files:**
- Create: `backend/app/main.py`, `core/config.py`, `api/deps.py`, `api/v1/router.py`, `api/v1/routes/health.py`, `routes/models.py`, `routes/inspections.py`, `schemas/inspection.py`, `services/model_registry.py`, `services/image_io.py`
- Test: `backend/tests/conftest.py`, `test_health.py`, `test_inspections.py`

**Interfaces:**
- `Settings` (pydantic-settings, `env_prefix="SOLARSENSE_"`, `.env` supported):
  - `models_dir: Path = <repo>/models`
  - `rgb_condition_version: str | None = None`
  - `cors_origins: list[str] = ["http://localhost:3000"]`
  - `max_upload_mb: int = 10`
  - `device: str = "cpu"`
- `ModelRegistry`:
  - `load(settings) -> None`: loads whichever tasks have artifacts. A missing artifact is not an error.
  - `get(task: str) -> ImageClassifier`: raises `ModelUnavailableError`.
  - `status() -> dict[str, dict]`: `{task: {"available": bool, "version": str | None}}`.
- `image_io.read_image(data: bytes, max_bytes: int) -> Image.Image`
  - Raises `ImageTooLargeError` or `UnsupportedImageError` (decoded format not in JPEG/PNG/WEBP/BMP/MPO, or a decompression bomb) or `CorruptImageError`.
- Routes:
  - `GET /api/v1/health` → `{status:"ok", models:{…status}}`
  - `GET /api/v1/models` → list of model cards (without the training dict)
  - `POST /api/v1/inspections/rgb-condition?explain=false` → `RGBConditionResponse{model:{task,version,backbone}, prediction:{label,display_name,confidence}, probabilities:[{label,display_name,probability}], heatmap_png:str|None (data URL), notes:[str], inference_ms:int}`
  - Errors: 413 / 415 / 422 / 503 with body `{detail: str}`.

- [ ] **Step 1:** `conftest.py`:
  - The fixture `artifact_models_dir(tmp_path)` saves a `resnet18` (pretrained=False) 6-class artifact under `tmp/models/rgb_condition/20260101-0000-resnet18/`.
  - `client` builds `create_app(Settings(models_dir=…))`.
  - `client_no_model` uses an empty models dir.
- [ ] **Step 2:** Tests:
  - `test_health_reports_model_available` / `_unavailable`.
  - `test_predict_returns_six_sorted_probabilities`.
  - `test_predict_explain_returns_png_data_url`.
  - `test_rgba_png_upload_ok`.
  - `test_text_file_returns_415`.
  - `test_corrupt_jpeg_returns_422`.
  - `test_oversize_returns_413` (`max_upload_mb=1` + 2 MB payload).
  - `test_no_model_returns_503_with_message`.
  - `test_cors_header_for_frontend_origin`.
- [ ] **Step 3:** Run `uv run pytest backend/tests -v`. Expected: FAIL.
- [ ] **Step 4:** Implement. Make the predict route a sync `def` (it runs in the threadpool). Load the registry in the lifespan and store it on `app.state.registry`.
- [ ] **Step 5:** Run. Expected: PASS. Then run `uv run uvicorn app.main:app --app-dir backend` and check that `/docs` loads.
- [ ] **Step 6 (held):** Commit.

### Task 10: Next.js frontend

**Files:**
- Create via `npx create-next-app@latest frontend` (TypeScript, Tailwind, ESLint, App Router, `src/`, alias `@/*`, npm).
- Create: `frontend/.env.example`, `src/lib/api.ts`, `src/components/{SiteHeader,ImageDropzone,PredictionPanel,ProbabilityBars,HeatmapOverlay,ModelStatusBadge}.tsx`, `src/app/inspect/rgb/page.tsx`.
- Modify: `src/app/layout.tsx`, `src/app/page.tsx`.

**Interfaces:**
- `api.ts`:
  - `API_BASE = process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000"`.
  - Types mirror `RGBConditionResponse` and the health response.
  - `getHealth(): Promise<Health>`.
  - `inspectRgbCondition(file: File, explain: boolean): Promise<RGBConditionResponse>`: throws `ApiError(status, detail)`.
- Home page: feature cards for the 7 models. Only "Inspect Photo (RGB condition)" is active; the others are labelled "Coming soon".
- `/inspect/rgb`:
  - Drag-drop or click upload, with a local preview.
  - An "Explain (heatmap)" toggle and an Analyze button.
  - Result panel: label, confidence, 6 probability bars, heatmap overlay with an opacity slider, model version, notes.
  - Errors from `ApiError.detail` are shown inline (including the 503 "model not trained yet").

- [ ] **Step 1:** Scaffold and add the files.
- [ ] **Step 2:** Run `npm run lint` and `npm run build` in `frontend/`. Expected: both succeed with no type errors.
- [ ] **Step 3:** Manual check with the backend running and no model: the page shows the 503 message.

### Task 11: Real-data smoke run, README

**Files:**
- Create: `backend/.env.example`
- Rewrite: `README.md`

- [ ] **Step 1:** Run `solarsense-ml prepare-data` on the real data (if not already done in Task 3).
- [ ] **Step 2:** Local CPU smoke train:
  - `uv run solarsense-ml train --mode final --epochs 1 --device cpu --config ml/configs/rgb_condition/efficientnet_b0.yaml …`
  - Expected: an artifact in `models/rgb_condition/<version>/`.
  - This proves the pipeline end to end. The weights are throwaway.
- [ ] **Step 3:** Run the backend and frontend, upload a real photo, and check that the label, bars and heatmap render (browser screenshot).
- [ ] **Step 4:** Write the README:
  - Overview and architecture diagram, repo layout, prerequisites, setup (`uv sync`, `npm install`).
  - Data prep, gold review (manual).
  - Colab training (manual): bundle → Drive → notebook → download artifact into `models/`.
  - Running backend and frontend, API reference, tests, roadmap (Models 2–7), limits.
- [ ] **Step 5:** Run the full suite `uv run pytest`. Expected: all pass.
- [ ] **Step 6 (held):** Commit.

---

## Manual steps for the user (not automatable)

1. **Gold review (Task 3, about 30–45 min).**
   - Open `data/processed/rgb_condition/gold_review.html`.
   - For each image, fill `verified_label` in `gold_review.csv` only if the label is wrong. Write `drop` for unusable images.
2. **Colab training (after Task 8).**
   - Upload `solarsense_rgb_condition_bundle.zip` to `MyDrive/SolarSense/`.
   - Open the notebook in Colab with a GPU runtime and run all cells (about 20–40 min).
3. **Install the trained model.** Download `MyDrive/SolarSense/models/rgb_condition/<version>/` into the local `models/rgb_condition/`, then restart the backend.
4. **Commits.** Approve the held commits.
