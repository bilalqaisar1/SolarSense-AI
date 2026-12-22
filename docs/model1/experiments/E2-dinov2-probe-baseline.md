# E2: Frozen DINOv2 + logistic-regression baseline

| | |
|---|---|
| **ID** | E2 |
| **Date** | 22 Dec 2026 (run stamp `20261222-1912`, same GPU session as [E1](E1-efficientnet-b0-finetune.md)) |
| **Status** | Completed. Baseline only: metrics, no servable artifact. It led to E3. |
| **Code** | commit `6e6868e`, `ml/src/solarsense_ml/evaluation/dinov2_probe.py`, command `baseline-dinov2` |
| **Outputs (git-ignored)** | `runs/rgb_condition/20261222-1912-dinov2/dinov2_probe.json`, `baseline.log` |

## Purpose

This is the comparison planned in [RESEARCH_REPORT.md](../../RESEARCH_REPORT.md) §4 and in the Model 1 implementation plan: does fine-tuning a CNN beat a frozen self-supervised backbone with a linear classifier? It was run as that pre-planned baseline, in the same session and on the same data as E1. It was not added after looking at E1's gold score, and nothing was selected on gold.

## Method

1. **Backbone.** timm `vit_small_patch14_dinov2.lvd142m` (DINOv2 ViT-S/14), pretrained weights from Hugging Face. It is frozen, with no training of any backbone layer, and created at `img_size=224`, which gives a 16 × 16 patch grid. `num_classes=0` makes it output the pooled 384-dimensional embedding.
2. **Pre-processing.** The same evaluation transform as E1: resize the short side to 256, centre-crop to 224, and normalise with the model's data config. EXIF orientation is applied. There is no augmentation.
3. **Classifier.** `StandardScaler` → `LogisticRegression(max_iter=2000, class_weight="balanced")`, otherwise at scikit-learn defaults (L2, C = 1.0, lbfgs). No hyperparameter was tuned.
4. **Group CV.** The same 5 group-disjoint folds of the 529 trainval images as E1. For each fold, the probe is fitted on the other four folds and scored on the held-out one. There are no epochs and no early stopping, so the score carries no best-epoch selection.
5. **Gold test.** The probe is fitted on all 529 trainval embeddings and scored once on the 176 gold images, with the same 1,000-resample bootstrap 95% CI as E1.
6. **No naive split.** This command does not compute one.

**Dataset version:** identical to E1 (manifest SHA256 `d0a907d9…364f`, gold SHA256 `3857b56b…cb6c`).

**Environment:** RTX 3070 Laptop GPU, torch 2.14.1+cu126, timm 1.0.32, scikit-learn 1.10.0, numpy 2.5.5. Wall-clock 1 min 14 s, including feature extraction for 705 images.

## Results

| | Accuracy | Macro-F1 |
|---|---|---|
| Group 5-fold CV, mean ± std | 0.862 ± 0.025 | **0.867 ± 0.028** |
| Gold test (n = 176, 95% CI) | 0.835 [0.784, 0.886] | **0.817 [0.744, 0.875]** |

The JSON stores only the mean and std of the CV folds, not each fold's score.

Gold test per class, with E1 for comparison:

| Class | Precision | Recall | F1 | E1 F1 | Support |
|---|---|---|---|---|---|
| bird_drop | 0.793 | 0.719 | 0.754 | 0.554 | 32 |
| clean | 0.824 | 0.933 | 0.875 | 0.651 | 45 |
| dusty | 0.897 | 0.795 | 0.843 | 0.611 | 44 |
| electrical_damage | 0.652 | 0.833 | 0.732 | 0.600 | 18 |
| physical_damage | 0.800 | 0.615 | 0.696 | 0.303 | 13 |
| snow_covered | 1.000 | 1.000 | 1.000 | 0.735 | 24 |

Confusion matrix on gold (rows = true, columns = predicted):

| true \ predicted | bird_drop | clean | dusty | electrical | physical | snow |
|---|---|---|---|---|---|---|
| bird_drop | **23** | 3 | 3 | 3 | 0 | 0 |
| clean | 0 | **42** | 1 | 2 | 0 | 0 |
| dusty | 3 | 2 | **35** | 2 | 2 | 0 |
| electrical_damage | 0 | 3 | 0 | **15** | 0 | 0 |
| physical_damage | 3 | 1 | 0 | 1 | **8** | 0 |
| snow_covered | 0 | 0 | 0 | 0 | 0 | **24** |

## Findings

- **Better than E1 everywhere.** It beats E1 on the selection metric (group-CV macro-F1 0.867 ± 0.028 against 0.679 ± 0.046) and in every class on gold. The two gold-test CIs do not overlap.
- **The CV-to-gold drop is small:** 0.867 to 0.817, against E1's 0.679 to 0.576.
- **Remaining errors** are mostly bird_drop and dusty confused with neighbouring classes, and physical damage (8 of 13 correct). Physical damage also has the smallest support.
- **Not servable yet.** The run saved only metrics. Serving this model needs a saved artifact that the API can load, and a heatmap method that works on a ViT. Both are delivered in E3.

## Reproduce

```bash
python -u -m solarsense_ml baseline-dinov2 --device cuda \
  --manifest data/processed/rgb_condition/manifest.csv \
  --gold data/processed/rgb_condition/gold_review.csv \
  --data-root dataset --out runs/rgb_condition/<stamp>-dinov2
```

The run above used the kit's paths. On the main machine, use `--data-root Faulty_solar_panel` and `--device cpu`.
