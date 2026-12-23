# Model 5: thermal fault classifier

Model 5 names the thermal pattern in a drone thermal (IR) crop of **one** PV module. It predicts one of the 10 PVF-10 classes and returns the probabilities and a Grad-CAM heatmap:

bottom-edge dirt, broken module, debris cover, healthy module, hot cell, junction box heating, shadow, short-circuited module, string short circuit, substring open circuit.

**Served model:** `20261223-1913-dinov2_thermal_probe`, a frozen DINOv2 ViT-S/14 with a logistic-regression head folded into its linear layer. It was chosen by PVF-10 cross-validation, as pre-registered in [ADR-M5-001](decisions.md#adr-m5-001-evaluation-protocol-pre-registered). The outcome is in [ADR-M5-002](decisions.md#adr-m5-002-protocol-run-results-and-the-served-model).

**Licence:** the model is trained on PVF-10, which is free for **non-commercial research only**. The weights inherit that restriction: commercial use, including deploying them in a commercial product or service, needs a written licence from the PVF-10 rights holders. Results that use the model must cite Wang et al. (2024), below.

## Documents

- [dataset_inspection.md](dataset_inspection.md): the PVF-10 and sUAS-IR inspection, and why the sUAS-IR class mapping is what it is.
- [dataset_preparation.md](dataset_preparation.md): Step 1, the manifests, flight-segment split and CV folds.
- [decisions.md](decisions.md): ADR-M5-001 (the protocol, committed before any training) and ADR-M5-002 (the results).
- [confusion_matrix_cv_oof.png](confusion_matrix_cv_oof.png), [confusion_matrix_pvf10_test.png](confusion_matrix_pvf10_test.png), [confusion_matrix_suas_ir_direct.png](confusion_matrix_suas_ir_direct.png): the three confusion matrices. They contain counts only, no images.

## Results

All numbers are copied from the files the protocol run wrote (`runs/thermal_fault/protocol_run/`, git-ignored). The run took 50 minutes (18:36 to 19:26 on 23 December 2026) on a laptop CPU.

### Model selection: 5-fold cross-validation on PVF-10 `trainval`

The 4,434 training crops are in 5 folds grouped by flight segment. The winner is in bold.

| Input | Augmentation | C | CV macro-F1 (mean ± std) | CV accuracy | Train-fold macro-F1 | Gap |
|---|---|---|---|---|---|---|
| 112 | off | 0.1 | 0.703 ± 0.059 | 0.782 | 0.951 | 0.249 |
| 112 | off | 1.0 | 0.693 ± 0.052 | 0.775 | 0.991 | 0.297 |
| 112 | 3 views | 0.1 | 0.694 ± 0.057 | 0.770 | 0.885 | 0.191 |
| 112 | 3 views | 1.0 | 0.677 ± 0.059 | 0.757 | 0.914 | 0.238 |
| **224** | **off** | **0.1** | **0.743 ± 0.045** | **0.817** | **0.961** | **0.218** |
| 224 | off | 1.0 | 0.739 ± 0.051 | 0.816 | 0.994 | 0.256 |
| 224 | 3 views | 0.1 | 0.723 ± 0.039 | 0.805 | 0.912 | 0.189 |
| 224 | 3 views | 1.0 | 0.723 ± 0.043 | 0.803 | 0.944 | 0.221 |

- **The input size mattered most:** 224 px beat 112 px in every pairing.
- **Augmentation narrowed the overfitting gap but lowered CV,** so the pre-registered rule rejected it.
- **The model overfits the training flights.** The winner reaches 0.96 macro-F1 on training folds and 0.74 on held-out flights.
- **Pooled out-of-fold results for the winner:** macro-F1 0.757, accuracy 0.818. String short circuit is the weakest class (F1 0.36, 58 crops); substring open circuit is the strongest (0.94).

The winner was refit on all of `trainval`.
- The folded ViT head reproduces the probe to within 1.3 × 10⁻⁶.
- Training macro-F1 of the final fit: 0.956.

### Internal test: PVF-10 `test`, once

1,138 crops from flight segments never used in training, scored through the saved artifact. The API's own predictor gave identical probabilities on a spot check (maximum difference 0.0).

| Accuracy (95% CI) | Macro-F1 (95% CI) |
|---|---|
| 0.794 [0.771, 0.818] | **0.738 [0.701, 0.771]** |

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| bottom dirt | 0.694 | 0.479 | 0.567 | 71 |
| break | 0.613 | 0.731 | 0.667 | 26 |
| debris cover | 0.511 | 0.585 | 0.545 | 82 |
| healthy panel | 0.799 | 0.838 | 0.818 | 303 |
| hot cell | 0.758 | 0.765 | 0.762 | 213 |
| junction box heat | 0.926 | 0.846 | 0.884 | 162 |
| shadow | 0.755 | 0.656 | 0.702 | 61 |
| short circuit panel | 0.933 | 0.955 | 0.944 | 88 |
| string short circuit | 0.429 | 0.692 | 0.529 | 13 |
| substring open circuit | 0.966 | 0.966 | 0.966 | 119 |

- The test score is close to CV (0.738 against 0.743), so selection did not overfit the folds.
- **Electrical patterns score best:** substring open circuit, short-circuited module and junction box heat.
- **Soiling and occlusion classes score lowest.** Bottom dirt and debris cover are often confused with healthy modules and hot cells.

### External test: sUAS-IR, once, after the internal test

This is a different site, country and camera, scored on the 3,131 `direct` crops. **The model does not transfer well.**

| Metric | Value (95% CI) |
|---|---|
| Balanced accuracy (mean recall of the 4 classes) | **0.261** [0.208, 0.320] |
| Macro-F1 over the 4 labels | 0.350 [0.269, 0.421] |
| Accuracy | 0.410 |
| Fault detection: fault crops flagged as any fault (n = 296) | 0.963 |
| False alarms: Normal crops flagged as a fault (n = 2,835) | **0.576** |

| sUAS-IR class → PVF-10 label | n | Recall (95% CI) |
|---|---|---|
| Normal → healthy panel | 2,835 | 0.424 [0.408, 0.442] |
| Cell → hot cell | 249 | 0.305 [0.245, 0.369] |
| Short Circuit → short-circuited module | 21 | 0.238 [0.048, 0.429] |
| Open-Circuit Substring → substring open circuit | 26 | 0.077 [0.000, 0.192] |

- **Most healthy sUAS-IR modules are called faulty:** 1,087 of 2,835 (38%) as junction box heat, 356 (13%) as bottom dirt and 182 (6%) as hot cells.
- **Hot cells are mostly called junction box heat** (164 of 249).
- **The high fault-detection rate (0.963) is not skill.** It comes from the model calling most crops a fault, as the 58% false-alarm rate shows.
- The confusion matrix is [confusion_matrix_suas_ir_direct.png](confusion_matrix_suas_ir_direct.png).

**Approximate subset, reported separately:**
- Multi-Cell (96 crops, mapped to hot cell): 57.3% predicted as hot cell, 100% as some fault.
- Multi-Substring (2 crops): 0 as substring open circuit, both as some fault.

**Excluded classes, diagnostic only:**
- Open-Circuit module (431 crops): 49.9% predicted as some fault. The most common predictions are healthy (50.1%), junction box heat (34.3%) and bottom dirt (9.5%).
- Short-Circuit Substring (15 crops): all predicted as faults. The most common are junction box heat (7), hot cell (4) and break (3).

**Possible reasons.** These are hypotheses only; none were tested, and the protocol forbids changing the model after seeing these results:
- sUAS-IR crops have a median size of 36 × 60 px against PVF-10's 70 × 79 px, from a different camera and module type.
- The per-crop contrast stretch is a likely culprit. A near-uniform healthy module gets its tiny temperature differences, such as a warm junction box or frame edge, stretched to full contrast. That can make it look like PVF-10's junction-box or dirt patterns.

Any follow-up, such as augmentation chosen for transfer or keeping absolute contrast, would be a new, separately labelled experiment.

**Bottom line.** Within PVF-10's plants and camera, the model separates the 10 patterns reasonably well (macro-F1 0.74 on held-out flights). On another site and camera it over-calls faults. Treat it as a research prototype for PVF-10-like imagery, not a field-ready detector.

## How it works

- **Input:** one thermal crop of one module. JPEG, PNG, WEBP, BMP or TIFF (8 or 16-bit), up to 10 MB. Whole drone frames with many modules are out of scope: finding modules is Model 4.
- **Preprocessing** (`ThermalGray` and `Letterbox` in [transforms.py](../../ml/src/solarsense_ml/data/transforms.py)):
  - Colour-palette images are turned into luminance. 16-bit and float radiometric images are used as they are.
  - Each crop is then stretched to its own 0–255 range and repeated to 3 channels.
  - The crop is letterboxed: resized so its long side fits, and padded with black to a square. Nothing is cropped off.
- **Palette check:** before training, `scripts/check_thermal_palette.py` checked on 500 PVF-10 training crops that brightness maps one-to-one to the palette colour. Grayscale therefore keeps the temperature order. The weighted colour spread per brightness bin was 11.3, below the limit of 15. The palette runs from dark purple to yellow.
- **Model:** DINOv2 ViT-S/14 features (frozen), then `StandardScaler` + `LogisticRegression(class_weight="balanced")`. The scaler and regression are folded exactly into the ViT's linear head, so the saved model is a plain timm model.
- **Augmentation** (a selection candidate):
  - random 90° rotations and flips;
  - small rotations;
  - random low resolution, which mimics sUAS-IR's ~36 × 60 px crops.
- **Heatmap:** Grad-CAM on the patch tokens entering the last ViT block. The map is cut to the letterboxed crop, so it covers the whole upload. It shows where the model looked, not proof of correct reasoning.

## Setup and usage

### Use the trained model

Download the weights (all models, about 176 MB in total) after cloning:

```bash
uv sync
uv run python scripts/download_models.py          # or: --task thermal_fault
```

Details, checksums and licences are in [docs/models.md](../models.md). Then start the API and the web app (see the main [README](../../README.md#6-run-the-app)) and open **Inspect thermal**.

API:

```bash
curl -F "file=@crop.tif" "http://localhost:8000/api/v1/inspections/thermal-fault?explain=true"
```

The response has the same shape as Model 1's, plus:
- `prediction.description`: what the predicted pattern typically looks like;
- `input_png`: the grayscale crop the model saw, because browsers cannot display TIFF or 16-bit images.

### Reproduce the training run

The datasets are not in git. Download and prepare them as described in [dataset_preparation.md](dataset_preparation.md), then:

```bash
uv run python scripts/check_thermal_palette.py
uv run solarsense-ml train-thermal \
  --pvf10-root data/external/thermal/pvf10/PVF-10/PVF_10_Ori \
  --suas-ir-root data/external/thermal/suas_ir/PV_Fault_Classification_Dataset \
  --out runs/thermal_fault/protocol_run --models-dir models --device cpu
```

- The command refuses to run unless both manifests match the SHA-256 values pre-registered in ADR-M5-001.
- DINOv2 features are cached in `<out>/feature_cache/`, so a re-run skips feature extraction.
- The run writes:
  - `cv_candidates.json`: all 8 candidates, with per-fold and train-fold scores;
  - `cv_oof_metrics.json`: pooled out-of-fold results for the winner;
  - `internal_test/` and `external_test/`: metrics and confusion matrices;
  - `summary.json`;
  - the artifact in `models/thermal_fault/<version>/`.

## Limitations

- **Non-commercial research only** (PVF-10 licence, above).
- **Patterns, not temperatures.** Each crop is stretched to its own range, so the model cannot report a temperature difference or severity (IEC TS 62446-3 classes need ΔT). A cool, uniform module and a uniformly hot one can look alike.
- **One module per crop.** It was trained on single-module crops from 2023 drone flights over 8 Chinese power plants (DJI thermal camera, one iron palette, as the paper reports). Other cameras, palettes, altitudes and module types may score lower.
- **It did not transfer to another site and camera.** On sUAS-IR it flagged 58% of healthy modules as faulty (balanced accuracy 0.26). Expect many false alarms on imagery unlike PVF-10.
- **External testing covered 4 of the 10 classes** (healthy, hot cell, substring open circuit, short-circuited module). Bottom dirt, break, debris cover, junction box heat, shadow and string short circuit were tested only on PVF-10's own test split, which comes from the same plants and camera.
- **Small classes have wide uncertainty.** sUAS-IR has only 21 short-circuited and 26 substring-open-circuit crops. PVF-10's test split has 13 string-short-circuit and 26 break crops.
- **Descriptions are general guidance** on what each pattern typically looks like. They are not a diagnosis. Confirm a fault on site before acting on it.
- **Grad-CAM** sits on a coarse patch grid (8 × 8 or 16 × 16), and tiny crops are upscaled to fill it.

## Repairability: not served

The original plan was to flag whether each fault is repairable. That flag is **not** served, because the grouping could not be verified from the primary source.

- **What was found:** a secondary source, a CSDN blog post reproducing Fig. 1 of the PVF-10 paper in Chinese, groups the faults this way:
  - **repairable:** occlusion (debris covering, shadowing, dust band), panel short circuit and panel open circuit;
  - **irreparable:** substring open circuit, substring short circuit, broken panel, overheated cell and junction box overheating.
  - Source: https://blog.csdn.net/qq_42483600/article/details/148111695.
- **Why it is not used:**
  - The paper itself (ScienceDirect) could not be accessed to confirm the figure.
  - "Panel open circuit" is not one of the dataset's classes.
  - Matching the figure's names to the dataset's folder names would be an assumption.
- **Rule:** fault categories are not invented or assumed. If the figure can be checked in the paper, the flag can be added as a separate change that cites it.

## Data and citations

- **PVF-10:** Wang, B., Chen, Q., Wang, M., Chen, Y., Zhang, Z., Liu, X., Gao, W., Zhang, Y., & Zhang, H. (2024). PVF-10: A high-resolution unmanned aerial vehicle thermal infrared image dataset for fine-grained photovoltaic fault classification. *Applied Energy* 376, 124187. https://doi.org/10.1016/j.apenergy.2024.124187. Non-commercial research only.
- **sUAS-IR:** Schaefer, C. (2026). sUAS Infrared Image Dataset for Photovoltaic Module Fault Classification. Zenodo. https://doi.org/10.5281/zenodo.20860870. CC BY 4.0. Used only for the external test.
- **DINOv2:** Oquab, M. et al. (2023). DINOv2: Learning Robust Visual Features without Supervision. The weights are Apache 2.0, loaded through timm (`vit_small_patch14_dinov2.lvd142m`).

No images from either dataset are in this repository.
