# E1: EfficientNet-B0 fine-tune (first Model 1 training run)

| | |
|---|---|
| **ID** | E1 |
| **Date** | 22 Dec 2026 (run stamp `20261222-1912`) |
| **Status** | Completed. Not selected: superseded by E3. The artifact is kept as a fallback. |
| **Artifact** | `models/rgb_condition/20261222-2104-efficientnet_b0/` |
| **Code** | commit `6e6868e`. The 32 code and config files in the training kit are identical to it. |
| **Decision records** | [ADR-001](../decisions.md#adr-001-efficientnet-b0-as-the-initial-model-1), [ADR-002](../decisions.md#adr-002-serve-a-frozen-dinov2-vit-s14--linear-probe-as-model-1) |

## Objective

Train the planned primary Model 1, a 6-class RGB condition classifier. Measure it with the project's three-number protocol (naive split, group CV and gold test), then deploy it behind the FastAPI service and the web app.

## Why EfficientNet-B0 was the initial choice

- **Research report.** [RESEARCH_REPORT.md](../../RESEARCH_REPORT.md) §4 specifies "EfficientNet-B0 or ConvNeXt-Tiny, pretrained on ImageNet and fine-tuned" for Model 1. A frozen DINOv2 feature extractor with a linear classifier is named there as the baseline to compare against.
- **Implementation plan.** The [plan](../../superpowers/plans/2026-12-03-model-1-rgb-condition-classifier.md) fixed `efficientnet_b0` as the primary config, `convnext_tiny` as the alternative and the DINOv2 probe as the baseline.
- **Compute budget.** The report requires every model to fit on a free Colab or Kaggle GPU. A small ImageNet-pretrained CNN is the standard way to fine-tune on about 700 unique images.
- **Explainability.** Grad-CAM was designed around CNN feature maps (NCHW), which EfficientNet provides directly.

## Architecture

- timm `efficientnet_b0`, ImageNet-pretrained, with all layers fine-tuned and a new 6-class linear head. `weights.pt` is 16,349,935 bytes.
- **Input:** 224 × 224 RGB with ImageNet normalisation (mean 0.485/0.456/0.406, std 0.229/0.224/0.225).
- **Training augmentation:** RandomResizedCrop (scale 0.6–1.0), horizontal flip, rotation ±10°, and colour jitter (brightness and contrast 0.2, saturation 0.1).
- **Evaluation and serving:** resize the short side to 256, then centre-crop to 224. EXIF orientation is applied before both.

## Dataset version

| Item | Value |
|---|---|
| `manifest.csv` SHA256 | `d0a907d9fd61256e095614d3b856b761ce13b1f2067e8ea2467543e6dadb364f` |
| `gold_review.csv` SHA256 | `3857b56bfdee6b12847765b7e986c383f4e636eec996b6ed9394a439a7ebcb6c` |
| Manifest rows | 885 photos: 705 unique representatives; 169 excluded as duplicates, 11 as label conflicts |
| Trainval (CV and final fit) | 529 images: clean 135, dusty 133, bird_drop 94, snow_covered 73, electrical_damage 58, physical_damage 36 |
| CV folds | 106 / 106 / 106 / 105 / 106 images, group-disjoint |
| Gold test | 176 images: clean 45, dusty 44, bird_drop 32, snow_covered 24, electrical_damage 18, physical_damage 13 |

The gold labels come from an AI-assisted image-by-image review: 1 relabel, 0 drops, and 17 cases flagged UNCERTAIN that still await a manual check. See [gold_review.md](../gold_review.md).

The checksums above matched the kit's `SHA256SUMS_data.txt` on the training machine.

## Training configuration

`ml/configs/rgb_condition/efficientnet_b0.yaml`, used unchanged:

| Setting | Value | Setting | Value |
|---|---|---|---|
| pretrained | true | img_size | 224 |
| epochs (max) | 30 | batch_size | 32 |
| optimiser | AdamW, lr 3e-4 | weight_decay | 0.05 |
| LR schedule | cosine annealing over all steps of the run | label_smoothing | 0.1 |
| class_weighting | true (inverse frequency) | early_stopping_patience | 7 |
| mixed_precision | true (CUDA AMP) | num_workers | 2 |
| seed | 42 | | |

## Evaluation methodology

1. **Group 5-fold CV** on trainval, the leak-free development score and the model-selection metric. The folds come from `StratifiedGroupKFold` with seed 42, so look-alike photos never cross folds. Each fold trains with early stopping on its own validation fold and reports the metrics of its best epoch.
2. **Naive random split**, for contrast only. An 80/20 stratified split over all 885 readable files, duplicates included, scored on 177 images. It shows how much leakage inflates a score.
3. **Final fit** on all 529 trainval images for `max(3, median of the folds' best epochs)` epochs, without validation.
4. **Gold test**, a single evaluation of the saved artifact on the 176 gold images. It reports macro-F1 (the headline metric, because the classes are imbalanced), accuracy, a 95% percentile bootstrap CI (1,000 resamples, seed 42), per-class precision, recall and F1, the confusion matrix, and Grad-CAM for the first 4 gold images of each class. These are not cherry-picked.

## Execution

The run used the GPU training kit ([ml/gpu_kit/TRAINING_PROMPT.md](../../../ml/gpu_kit/TRAINING_PROMPT.md)) on a second laptop, driven by Claude Code.

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 3070 Laptop GPU, 8 GB; driver 560.76 (CUDA 12.6) |
| CPU / RAM / OS | AMD Ryzen 7 5800H, 19.9 GB, Windows 11 Home |
| Software | Python 3.12.11; torch 2.14.1+cu126; torchvision 0.29.1+cu126; timm 1.0.32 |

| Stage | Wall-clock |
|---|---|
| Setup | 7 min 33 s |
| Smoke test (1-epoch, throwaway) | 15 min 53 s |
| Full run | 1 h 52 min 41 s |
| DINOv2 baseline ([E2](E2-dinov2-probe-baseline.md)) | 1 min 14 s |

The run had no crashes, re-runs, config fallbacks or code changes. The real experiment ran exactly once.

## Results

| | Accuracy | Macro-F1 |
|---|---|---|
| Naive random split (leaky, n = 177) | 0.847 | 0.831 |
| Group 5-fold CV, mean ± std | 0.694 ± 0.049 | **0.679 ± 0.046** |
| Gold test (n = 176, 95% CI) | 0.597 [0.528, 0.670] | **0.576 [0.499, 0.647]** |

Per fold:

| Fold | n | Accuracy | Macro-F1 | Best epoch | Epochs run |
|---|---|---|---|---|---|
| 0 | 106 | 0.651 | 0.645 | 2 | 9 |
| 1 | 106 | 0.717 | 0.689 | 21 | 28 |
| 2 | 106 | 0.774 | 0.764 | 17 | 24 |
| 3 | 105 | 0.638 | 0.633 | 2 | 9 |
| 4 | 106 | 0.689 | 0.666 | 3 | 10 |

Final fit: **3 epochs**, the median of [2, 21, 17, 2, 3].

Gold test per class:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| bird_drop | 0.545 | 0.562 | 0.554 | 32 |
| clean | 0.711 | 0.600 | 0.651 | 45 |
| dusty | 0.786 | 0.500 | 0.611 | 44 |
| electrical_damage | 0.469 | 0.833 | 0.600 | 18 |
| physical_damage | 0.250 | 0.385 | 0.303 | 13 |
| snow_covered | 0.720 | 0.750 | 0.735 | 24 |

Confusion matrix on gold (rows = true, columns = predicted):

| true \ predicted | bird_drop | clean | dusty | electrical | physical | snow |
|---|---|---|---|---|---|---|
| bird_drop | **18** | 2 | 2 | 5 | 3 | 2 |
| clean | 4 | **27** | 1 | 5 | 7 | 1 |
| dusty | 4 | 8 | **22** | 3 | 4 | 3 |
| electrical_damage | 1 | 1 | 0 | **15** | 0 | 1 |
| physical_damage | 4 | 0 | 0 | 4 | **5** | 0 |
| snow_covered | 2 | 0 | 3 | 0 | 1 | **18** |

![EfficientNet-B0 gold-test confusion matrix](../confusion_matrix_efficientnet_b0.png)

The largest confusions (true → predicted) are dusty → clean (8), clean → physical damage (7), clean → electrical damage (5) and bird droppings → electrical damage (5).

## Analysis

1. **Duplicate leakage is real.** The naive split scores 0.152 macro-F1 higher than group CV (0.831 against 0.679). Without the group-aware evaluation, this model would have looked good.

2. **The final model is under-trained, because of the epoch rule.**
   - Validation macro-F1 on a fold of about 106 images jumps by around ±0.05 between epochs.
   - In folds 0, 3 and 4 an early peak at epoch 2–3 set the "best" epoch. Patience 7 then stopped those folds at epochs 9–10, before the slow climb that folds 1 and 2 show; those reached 0.689 and 0.764 at epochs 21 and 17.
   - The median, 3, became the final epoch count. The final model stopped at training loss 1.28, against 0.57–0.65 at the end of the longer runs.
   - The final fit's cosine schedule also decays over 3 epochs, while the CV runs' schedule spans 30. So the deployed model was not trained the way any CV fold was.

3. **The CV score is optimistic.** Each fold reports the epoch chosen on that same validation fold, so the reported fold score is the maximum of a noisy curve. Together with point 2, this explains most of the 0.104 drop from CV (0.679) to gold (0.576).

4. **The heatmaps are inconsistent.** `gold_test/gradcam_examples.png` shows the first 4 gold images per class:
   - **On the evidence:** some maps land on it, such as the droppings in a correct bird_drop example, a localised mark in an electrical_damage example, and the snow in a correct snow_covered example.
   - **Off the evidence:** many fall on borders, frames or the ground. A correct "dusty" map covers the sandy ground and mounting frame under the panel. A correct physical_damage map covers the left edge rather than the shattered area. The misclassified physical_damage → electrical_damage example lights up the right edge, not the impact crack, and a snow_covered → dusty error focuses on the ground and frame.
   - **In the web app:** for `Dust (104).jpg` the map highlighted the roof tiles around the panel rather than the panel itself.
   - The model often relies on context, not the defect.

5. **The GPU was idle most of the time.** About 107 epochs (80 CV, 24 naive, 3 final) took 1 h 53 min, roughly 63 s per epoch, which matches the main laptop's CPU. GPU use read 0–20% in early samples. Two things kept it waiting for images:
   - Windows starts new DataLoader worker processes every epoch.
   - 48 photos are larger than 4 MP, up to 26 MP.

## Deployment record

On the main laptop, CPU only, 22 Dec 2026:

- **Loading:** the API loaded `20261222-2104-efficientnet_b0` automatically. `/api/v1/health` and `/api/v1/models` reported it with its card metrics.
- **Predictions:** one trainval photo per class went through `POST /api/v1/inspections/rgb-condition?explain=true`. All six returned the expected label, a probability ranking and a heatmap PNG. These were training images, so this checks the plumbing only.
- **Web app:** on `/inspect/rgb` (port 3001; port 3000 was taken), `Dust (104).jpg` gave Dusty at 99.0%. The probability bars appeared, and the heatmap was drawn inside the centre-crop box with the unseen margin dimmed. There were no console errors.
- **Upload errors:** 11 MB → 413, a text file or corrupt JPEG → 415, a missing file → 422.

## Reproduce

```bash
# main machine: build the kit (code + splits + images + Claude Code prompt)
uv run solarsense-ml bundle --task rgb_condition --data-root Faulty_solar_panel --out solarsense_model1_gpu_kit.zip
# GPU machine, from the extracted kit root
python -u -m solarsense_ml train --mode all --device cuda \
  --config ml/configs/rgb_condition/efficientnet_b0.yaml \
  --manifest data/processed/rgb_condition/manifest.csv \
  --gold data/processed/rgb_condition/gold_review.csv \
  --data-root dataset --out runs/rgb_condition/<stamp>-efficientnet_b0 --models-dir models
```

## Where the outputs live (git-ignored)

- **Model:** `models/rgb_condition/20261222-2104-efficientnet_b0/`. `weights.pt` has SHA256 `54f275b8462bce6b65e2411b7ae6048c5558e1793739783e7529d39457e13350`.
- **Run:** `runs/rgb_condition/20261222-1912-efficientnet_b0/`, holding:
  - `train.log`, `cv_metrics.json`, `naive_metrics.json`, `summary.json`
  - `gold_test/`, with `metrics.json`, `confusion_matrix.png` and `gradcam_examples.png`
  - `TRAINING_REPORT.md`, `environment.txt`, `SHA256SUMS.txt`

## Caveats

- The gold labels include 17 UNCERTAIN cases still awaiting a manual check. Gold numbers may move slightly afterwards.
- Physical damage has only 13 gold images, so its per-class score is very uncertain.
- Grad-CAM shows where the model looked; it is not proof of correct reasoning.
