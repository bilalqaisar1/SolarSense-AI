# SolarSense AI

A multi-modal solar panel fault and thermal inspector. Upload a picture of a solar panel and get its condition, the probability of every class, and a heatmap showing what the model based its answer on.

**Status:** Model 1 (RGB condition classifier) is built, trained, evaluated and served. It covers data preparation, honest evaluation, training, a FastAPI service and a Next.js web app. The served model is a frozen **DINOv2 ViT-S/14 with a linear head**. It was chosen over a fine-tuned EfficientNet-B0 by group cross-validation, and the full experiment history is in [docs/model1/](docs/model1/). See [Model 1 results](#model-1-results). **Model 5 (thermal fault classifier) is built, trained, evaluated and served** too: a frozen DINOv2 probe on thermal module crops, selected by cross-validation on PVF-10 and tested on PVF-10's held-out flights and on an independent dataset, sUAS-IR ([docs/model5/](docs/model5/)). Trained weights for both models are published as a GitHub release; see [Get the trained models](#get-the-trained-models). Models 2–4, 6 and 7 are planned; the full project plan is in [docs/RESEARCH_REPORT.md](docs/RESEARCH_REPORT.md).

## What works today

- Upload an RGB photo of a panel and get one of 6 conditions: bird droppings, clean, dusty, visible electrical damage symptoms, physical damage or snow covered.
- See the probabilities for all 6 classes, plus a Grad-CAM heatmap with an opacity slider. It works for both the ViT (DINOv2) and CNN models.
- Upload a thermal (IR) crop of one module, including 8 or 16-bit TIFF, and get one of 10 thermal patterns (Model 5), with a description of the pattern, all probabilities, a Grad-CAM heatmap and the grayscale image the model saw.
- The app shows whether a trained model is installed. If none is installed, it explains what to do instead of failing.

## Architecture

```mermaid
flowchart LR
    D["Faulty_solar_panel/ (raw images, read-only)"] --> P["solarsense-ml prepare-data<br/>de-duplicate, group, split, gold set"]
    P --> T["solarsense-ml train-probe<br/>frozen DINOv2 + linear head, CPU"]
    T --> A["models/rgb_condition/VERSION<br/>weights.pt + model_card.json"]
    P -.-> C["Colab or local GPU<br/>solarsense-ml train (CNN fallback)"]
    C -.-> A
    A --> B["FastAPI backend<br/>model registry + validation"]
    TD["data/external/thermal/<br/>PVF-10 + sUAS-IR (read-only)"] --> TP["solarsense-ml prepare-thermal<br/>flight-segment split, CV folds"]
    TP --> TT["solarsense-ml train-thermal<br/>pre-registered CV, internal + external test"]
    TT --> A5["models/thermal_fault/VERSION"]
    A5 --> B
    R["GitHub release models-v1"] -. "scripts/download_models.py" .-> A
    R -.-> A5
    F["Next.js frontend"] -- "POST /api/v1/inspections/rgb-condition<br/>POST /api/v1/inspections/thermal-fault" --> B
```

The repo has three parts:

- **`ml/`** is the Python package `solarsense_ml`. It holds everything about data, training, evaluation and inference. Each model is a *task* (a small module plus a YAML config), so later models reuse the same code.
- **`backend/`** is the FastAPI app. It loads the installed models at startup, validates uploads and returns JSON.
- **`frontend/`** is the Next.js (React, TypeScript, Tailwind) web app.

## Repository layout

```
├── ml/
│   ├── src/solarsense_ml/
│   │   ├── tasks/         one module per model: class map, display names, notes
│   │   ├── data/          hashing, de-dup manifest, group splits, gold set, dataset, transforms
│   │   ├── models/        timm backbone factory
│   │   ├── training/      config, training loop, CV / naive / final runs, metrics, linear probes (Model 1, Model 5)
│   │   ├── evaluation/    gold-test evaluation, Grad-CAM (CNN and ViT), DINOv2 baseline
│   │   ├── inference/     model artifact format, single-image predictor, heatmap PNG
│   │   ├── pipeline.py    one-command CNN experiment (train --mode all)
│   │   ├── bundle.py      zip for Colab or a local GPU
│   │   └── cli.py         the solarsense-ml command
│   ├── configs/rgb_condition/        efficientnet_b0.yaml, convnext_tiny.yaml
│   ├── notebooks/train_rgb_condition_colab.ipynb
│   ├── gpu_kit/           Claude Code instructions for training on a local NVIDIA GPU
│   └── tests/
├── backend/
│   ├── app/
│   │   ├── main.py        create_app(); models load at startup
│   │   ├── core/          settings (SOLARSENSE_* environment variables)
│   │   ├── api/v1/routes/ health, models, inspections
│   │   ├── schemas/       response models
│   │   └── services/      model registry, image validation
│   └── tests/
├── frontend/              Next.js app: src/app (pages), src/components, src/lib/api.ts
├── scripts/
│   ├── download_models.py         fetch the trained weights from the GitHub release
│   ├── check_thermal_palette.py   Model 5 preprocessing check (grayscale keeps the palette's order)
│   └── audit_dataset.py           read-only dataset audit
├── docs/                  project plan, implementation plans, Model 1 and Model 5 records, docs/models.md
├── models/                trained models (git-ignored, except models.json, the download list)
├── data/processed/        generated manifests and gold set (git-ignored)
└── Faulty_solar_panel/    raw dataset (git-ignored, never modified)
```

## Prerequisites

- [uv](https://docs.astral.sh/uv/). It installs Python 3.12 for you.
- Node.js 20 or newer (tested with 24) and npm.
- No GPU is needed: Model 1 trains on a laptop CPU. A Google account (Colab) or an NVIDIA GPU is only needed to fine-tune the CNN fallback.
- The dataset folder `Faulty_solar_panel/` at the repo root. It is not in git.

## Setup

```bash
uv sync                                  # Python environment for ml + backend (CPU PyTorch)
cd frontend && npm install && cd ..
```

### Get the trained models

The weights are not in git. They are assets of the GitHub release [`models-v1`](https://github.com/bilalqaisar1/SolarSense-AI/releases/tag/models-v1), listed with their SHA-256 in [models/models.json](models/models.json):

```bash
uv run python scripts/download_models.py           # every model, into models/<task>/<version>/
uv run python scripts/download_models.py --task thermal_fault
```

The script uses only the Python standard library, checks each zip's SHA-256 before unpacking, and skips models already installed. Then go straight to [Run the app](#6-run-the-app). Licences differ per model (Model 5 is non-commercial research only); see [docs/models.md](docs/models.md).

## Model 1, step by step

### 1. Prepare the data

```bash
uv run solarsense-ml prepare-data --task rgb_condition --data-root Faulty_solar_panel --out data/processed/rgb_condition
```

This step only reads the images; it never changes them. It does four things:

- Finds exact and near duplicates (MD5 and a perceptual hash).
- Drops the extra copies and any image that was filed under two classes.
- Groups look-alike photos so a group never ends up on both sides of a split.
- Splits off a gold test set (25%, so the spec's 150–250 hand-checked images) and makes 5 cross-validation folds from the rest.

On the current dataset this gives: 885 images → 705 usable (169 duplicates, 11 label conflicts) → 176 gold test images and 529 for training.

### 2. Review the gold test set (manual, about 45–60 minutes)

The final score is reported on the gold set, so its labels must be right.

1. Open `data/processed/rgb_condition/gold_review.html` in a browser to see every gold image with its current label.
2. Edit `data/processed/rgb_condition/gold_review.csv`:
   - Fill `verified_label` only where the label is wrong. Use one of `bird_drop`, `clean`, `dusty`, `electrical_damage`, `physical_damage`, `snow_covered`.
   - Write `drop` for an image that should not be used at all.
   - Leave correct rows empty. `notes` is free text.
3. Save it as CSV. Re-running `prepare-data` with the same settings keeps your edits. With different settings, the gold set changes, and edits for images that leave it are dropped.

### 3. Train Model 1 (DINOv2 linear probe, on CPU)

```bash
uv run solarsense-ml train-probe --manifest data/processed/rgb_condition/manifest.csv --gold data/processed/rgb_condition/gold_review.csv --data-root Faulty_solar_panel --out runs/rgb_condition/<stamp>-dinov2_probe --models-dir models
```

Model 1 is a frozen, self-supervised DINOv2 ViT-S/14 with a logistic-regression head. The command does five things:

- Downloads the DINOv2 weights once (about 90 MB) and turns each image into a 384-number embedding. The backbone itself is never trained.
- Scores the head with the same group 5-fold CV and naive split as every Model 1 candidate.
- Fits the head on all 529 training images.
- Folds the head exactly into the ViT's own linear layer, so the saved model is an ordinary `weights.pt` + `model_card.json`.
- Evaluates that saved model once on the gold set. Metrics, the confusion matrix and heatmap examples go to `runs/.../gold_test/`.

The model is written straight into `models/rgb_condition/<version>/`. Why this model was chosen over a fine-tuned CNN is explained in [docs/model1/decisions.md](docs/model1/decisions.md).

### 4. Optional: fine-tune a CNN on a GPU (EfficientNet-B0, the fallback)

This is how experiment [E1](docs/model1/experiments/E1-efficientnet-b0-finetune.md) was trained. Fine-tuning needs a GPU: use Google Colab or a local NVIDIA GPU.

1. Build the upload bundle. Do this *after* the gold review, because the bundle includes `gold_review.csv`:
   ```bash
   uv run solarsense-ml bundle --task rgb_condition --data-root Faulty_solar_panel --out solarsense_rgb_condition_bundle.zip
   ```
   The zip is about 320 MB and holds the code, the prepared splits and the images.
2. In Google Drive, create a folder `SolarSense` in My Drive and upload the zip into it: `MyDrive/SolarSense/solarsense_rgb_condition_bundle.zip`.
3. In Colab, open `ml/notebooks/train_rgb_condition_colab.ipynb` (File > Upload notebook). Choose Runtime > Change runtime type > T4 GPU, then Runtime > Run all. Allow Drive access when asked.
4. Wait about 20–35 minutes. The notebook prints the three scores (see [How results are reported](#how-results-are-reported)), the confusion matrix and Grad-CAM examples. Everything is saved to Drive, so a disconnect loses nothing:
   - `MyDrive/SolarSense/runs/rgb_condition/<stamp>-efficientnet_b0/` holds the metrics and plots.
   - `MyDrive/SolarSense/models/rgb_condition/<version>/` holds the trained model (`weights.pt` and `model_card.json`).

   The notebook also runs the DINOv2 baseline. To compare ConvNeXt-Tiny as well, set `RUN_CONVNEXT = True` in its cell.

**Or train on a local NVIDIA GPU with Claude Code.** The same bundle has `TRAINING_PROMPT.md`, `CLAUDE.md` and `START_HERE.md` at its root (from [ml/gpu_kit/](ml/gpu_kit/)), plus `SHA256SUMS_data.txt`. Copy the zip to the GPU machine and follow `START_HERE.md`. Claude Code sets up CUDA PyTorch, runs a smoke test, then runs the same `train --mode all` pipeline and the DINOv2 baseline. It writes `TRAINING_REPORT.md` and packs `solarsense_model1_results_<stamp>.zip`. That zip mirrors this repo's `models/` and `runs/` folders, so it extracts straight into the repo root. On an RTX 3070 laptop the first run took about 2 hours. Loading images, not the GPU, was the bottleneck; see [E1](docs/model1/experiments/E1-efficientnet-b0-finetune.md).

### 5. Install the model

To use the published weights instead of training, see [Get the trained models](#get-the-trained-models). `train-probe` already writes into `models/rgb_condition/`. For a Colab run, download the `<version>` folder from Drive into `models/rgb_condition/`. You should end up with `models/rgb_condition/<version>/weights.pt` and `model_card.json`.

If there are several versions, the API serves the one with the best **group cross-validation** macro-F1 recorded in its `model_card.json`. It never ranks by the gold test score, because that would be model selection on the test set. Versions without scores, such as smoke runs, rank last, and ties go to the newest. A folder missing `weights.pt` (for example a half-finished download) is skipped. To serve a specific version, set `SOLARSENSE_RGB_CONDITION_VERSION` in `backend/.env` (see [backend/.env.example](backend/.env.example)).

### 6. Run the app

Use two terminals:

```bash
uv run uvicorn app.main:app --app-dir backend --reload     # API on http://localhost:8000, docs at /docs
```

```bash
cd frontend && npm run dev                                  # web app on http://localhost:3000
```

Open http://localhost:3000, click **Inspect photo**, drop in a panel photo and press **Analyze**. Keep **Explain (heatmap)** on to see where the model looked. For Model 5, click **Inspect thermal** and drop in a thermal crop of one module; TIFF works too.

To point the frontend at another API address, copy `frontend/.env.example` to `frontend/.env.local` and edit it.

## How results are reported

Every model reports three numbers, so duplicate leakage cannot inflate the result:

- **Naive random split.** An 80/20 split with the duplicates left in. This score looks high but is inflated; it is reported only to show how big the leakage effect is.
- **Group cross-validation.** 5 folds with look-alike photos kept together, reported as mean ± std. This is the development score and the model-selection metric. For fine-tuned CNNs it is somewhat optimistic, because each fold keeps its best epoch as judged on that same fold. The DINOv2 probe has no epochs, so this bias doesn't apply to it.
- **Gold test set.** Reviewed image by image (AI-assisted; 17 uncertain cases still await a manual check), and never used for training or model choice. Reported as macro-F1 and accuracy with a bootstrap 95% confidence interval. This is the headline number.

Every Model 1 candidate is scored on the same folds and the same gold set. Macro-F1 is the main metric because the classes are imbalanced. Physical damage has only 13 gold images, so its per-class score is uncertain.

## Model 1 results

All runs were on 22 Dec 2026, with the same dataset version, folds and gold set. Full records are in [docs/model1/](docs/model1/).

| Macro-F1 | Naive split (leaky) | Group 5-fold CV (selection) | Gold test (n = 176, 95% CI) |
|---|---|---|---|
| **E3: DINOv2 ViT-S/14 probe (served)** | 0.903 | **0.867 ± 0.028** | **0.817 [0.744, 0.875]** |
| E1: EfficientNet-B0 fine-tune (fallback) | 0.831 | 0.679 ± 0.046 | 0.576 [0.499, 0.647] |
| E2: DINOv2 baseline (metrics only) | n/a | 0.867 ± 0.028 | 0.817 [0.744, 0.875] |

Gold-test F1 per class for the served model:

| Class | Bird droppings | Clean | Dusty | Electrical damage | Physical damage | Snow covered |
|---|---|---|---|---|---|---|
| F1 | 0.754 | 0.875 | 0.843 | 0.732 | 0.696 | 1.000 |

**Why DINOv2, not EfficientNet-B0.** EfficientNet-B0 was the planned model, and DINOv2 the planned baseline.
- **E1 under-trained the CNN.** The rule for choosing its epoch count (the median of the folds' best epochs) picked only 3 epochs, because the validation scores were noisy. Its heatmaps often landed on grass, roof tiles or frames.
- **DINOv2 wins on the selection metric.** The frozen DINOv2 probe scores higher on group CV in all five folds, and higher on gold in every class. It also trains in about 2 minutes on a laptop CPU.
- **Gold played no part in the choice.** See [ADR-002](docs/model1/decisions.md#adr-002-serve-a-frozen-dinov2-vit-s14--linear-probe-as-model-1).
- **E3 reproduces E2 exactly** after exporting the probe into a servable model. Because the gold numbers were already known from E2, they are a re-check of the same model, not a fresh test.

## Model 5 results

Model 5 classifies a thermal crop of one module into 10 PVF-10 patterns. It was run once, on 23 Dec 2026, exactly as pre-registered in [ADR-M5-001](docs/model5/decisions.md) before training. The full record is in [docs/model5/](docs/model5/README.md#results).

| Set | What it measures | Result |
|---|---|---|
| PVF-10, 5-fold CV grouped by flight (selection) | macro-F1 | 0.743 ± 0.045 |
| PVF-10 test: 1,138 crops from unseen flights | macro-F1 (95% CI) | **0.738** [0.701, 0.771] |
| | accuracy (95% CI) | 0.794 [0.771, 0.818] |
| sUAS-IR: another site and camera, 4 classes | balanced accuracy (95% CI) | **0.261** [0.208, 0.320] |
| | healthy modules flagged as faulty | 57.6% |

- **Within PVF-10:** substring open circuit (F1 0.97), short-circuited module (0.94) and junction box heat (0.88) are reliable. Dirt and debris are the weakest (0.57, 0.55).
- **On sUAS-IR,** the model over-calls faults, mostly as junction box heat. It is a research prototype for PVF-10-like imagery, not a field-ready detector.
- **The serving choice:** CV picked 224 px input, no augmentation and C = 0.1 out of 8 candidates; see [ADR-M5-002](docs/model5/decisions.md#adr-m5-002-protocol-run-results-and-the-served-model).
- **The weights are for non-commercial research only** (PVF-10 licence).

## API

The base URL is `http://localhost:8000`, with interactive docs at `/docs`.

- `GET /api/v1/health` returns `{"status": "ok", "models": {"rgb_condition": {"available": true, "version": "..."}, "thermal_fault": {...}}}`.
- `GET /api/v1/models` returns the model cards of the loaded models: classes, version and metrics.
- `POST /api/v1/inspections/rgb-condition?explain=true` takes a multipart field `file` and returns:

```json
{
  "model": {"task": "rgb_condition", "version": "20261222-2214-dinov2_probe", "backbone": "vit_small_patch14_dinov2.lvd142m"},
  "prediction": {"label": "dusty", "display_name": "Dusty", "confidence": 0.91},
  "probabilities": [{"label": "dusty", "display_name": "Dusty", "probability": 0.91}, "... 6 entries, most likely first"],
  "heatmap_png": "data:image/png;base64,... (only with explain=true; same aspect ratio as the upload, edges the model did not see are dimmed)",
  "notes": ["RGB photos only show visible symptoms. ..."],
  "inference_ms": 350
}
```

Errors return `{"detail": "..."}`:

- 413: the file is over 10 MB.
- 415: not a JPEG, PNG, WEBP or BMP image (the thermal endpoint also accepts TIFF).
- 422: the image is damaged and can't be decoded.
- 503: no model is installed yet.

`POST /api/v1/inspections/thermal-fault?explain=true` (Model 5) takes the same `file` field and also accepts TIFF, including 16-bit. Its response adds two fields:
- `prediction.description`: what the predicted pattern typically looks like;
- `input_png`: the grayscale crop the model saw, as a PNG data URL.

The heatmap covers the whole crop, because Model 5 letterboxes instead of cropping.

Here is an example with curl:

```bash
curl -F "file=@Faulty_solar_panel/Dusty/Dust (1).jpg" "http://localhost:8000/api/v1/inspections/rgb-condition"
```

## Other commands

Every command accepts `--help`.

- `uv run solarsense-ml train-probe ...` trains Model 1 (see step 3). `--backbone` takes another timm ViT name.
- `uv run solarsense-ml train --mode all|cv|naive|final ...` fine-tunes a CNN (the fallback). It works on CPU but is slow; use a GPU for real runs.
- `uv run solarsense-ml evaluate --artifact models/rgb_condition/<version> --gold data/processed/rgb_condition/gold_review.csv --data-root Faulty_solar_panel --out reports/eval` re-scores a model on the gold set.
- `uv run solarsense-ml baseline-dinov2 --manifest ... --gold ... --data-root Faulty_solar_panel --out reports/dinov2` reproduces the metrics-only DINOv2 baseline (experiment E2).
- `uv run solarsense-ml train-thermal ...` trains and evaluates Model 5 exactly as pre-registered; see [docs/model5/README.md](docs/model5/README.md#reproduce-the-training-run).
- `uv run python scripts/check_thermal_palette.py` re-runs the Model 5 palette check on PVF-10 training crops.
- `uv run solarsense-ml prepare-thermal ...` prepares the Model 5 thermal datasets: PVF-10 (Wang et al. 2024, non-commercial research only) and sUAS-IR (Schaefer 2026, CC BY 4.0). See [docs/model5/dataset_preparation.md](docs/model5/dataset_preparation.md).
- `uv run python scripts/audit_dataset.py` runs the read-only dataset audit and writes `reports/dataset_audit/audit_report.csv`.

## Tests

```bash
uv run pytest                                    # ML + API tests: synthetic data, CPU, about 1 minute
cd frontend && npm run lint && npm run build
```

## Adding the next model

- **Another image classifier** (for example Model 6, EL defects):
  - Add `ml/src/solarsense_ml/tasks/<task>.py` (class map, display names, notes) and register it in `tasks/__init__.py`.
  - If the images need their own input pipeline, add it to `data/transforms.py` and name it in the model card's `preprocessing` field, as Model 5 does (`thermal_gray_letterbox`). Cards without the field use Model 1's.
  - Add `ml/configs/<task>/<backbone>.yaml`.
  - `prepare-data`, `train`, `train-probe`, `evaluate` and `bundle` then work unchanged. Copy the Colab notebook and change the task name.
  - The API's model registry loads `models/<task>/<version>/` automatically.
  - Add a route in `backend/app/api/v1/routes/inspections.py` and a page under `frontend/src/app/inspect/`.
- **Detectors and segmenters** (Models 2, 3, 4 and 7, planned with Ultralytics YOLO11) need their own trainer and predictor. They plug into the same model-folder layout, registry, API and frontend structure.

## Roadmap

- Model 2: RGB defect detector.
- Model 3: panel segmentation and coverage.
- Model 4: thermal panel detector.
- Model 5: thermal fault classifier (done, see [docs/model5/](docs/model5/)). A repairable/non-repairable flag is not served: the grouping could only be found in a secondary source.
- Model 6: EL defect model.
- Model 7: RGB + thermal fusion detector.

Datasets, timeline and evaluation plans for each are in [docs/RESEARCH_REPORT.md](docs/RESEARCH_REPORT.md).

## Limits of Model 5

- It is trained on PVF-10, so it is **non-commercial research only**.
- It reads thermal patterns, not temperatures.
- It expects one module per crop.
- It flags many healthy modules on cameras unlike PVF-10's.
- A repairability flag is not served, because the grouping could not be verified in the paper.

Details: [docs/model5/README.md](docs/model5/README.md#limitations).

## Limits of Model 1

- An RGB photo shows only visible symptoms. "Visible electrical damage symptoms" means burn marks or discolouration you can see. Hidden electrical faults need thermal or EL imaging (Models 4–6).
- It was trained on about 700 unique photos collected from the web. Expect lower accuracy on very different cameras, angles or lighting. Watermarks and other artefacts of web photos may act as shortcuts.
- The gold set's labels were reviewed with AI assistance; 17 uncertain labels still need a manual check ([docs/model1/gold_review.md](docs/model1/gold_review.md)). Physical damage has only 13 gold images.
- The DINOv2 heatmaps sit on a 16 × 16 patch grid, so they are patchy. On snow photos they also respond to snow on the ground. Grad-CAM shows where the model looked, not proof of correct reasoning.
- Predictions support an inspection; they do not replace a certified one.
