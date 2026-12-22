# E3: DINOv2 ViT-S/14 linear probe, exported and served as Model 1

| | |
|---|---|
| **ID** | E3 |
| **Date** | 22 Dec 2026 (run stamp `20261222-2212`) |
| **Status** | Completed. **Selected and served as Model 1** ([ADR-002](../decisions.md#adr-002-serve-a-frozen-dinov2-vit-s14--linear-probe-as-model-1)). |
| **Code** | `ml/src/solarsense_ml/training/linear_probe.py`, command `train-probe`; ViT Grad-CAM in `evaluation/gradcam.py` |
| **Artifact (git-ignored)** | `models/rgb_condition/20261222-2214-dinov2_probe/`. `weights.pt` is 83 MB, SHA256 `0aac0886…e2a3a8`. |
| **Outputs (git-ignored)** | `runs/rgb_condition/20261222-2212-dinov2_probe/`: `train.log`, `environment.txt`, `cv_metrics.json`, `naive_metrics.json`, `summary.json`, `gold_test/` (`metrics.json`, `confusion_matrix.png`, `gradcam_examples.png`), `heatmap_check_trainval_e1_vs_e3.png` |

## Objective

Turn the [E2](E2-dinov2-probe-baseline.md) baseline into a servable Model 1 without changing the model.

- It keeps the same backbone, the same features and the same probe settings, so ADR-002's decision, made on group CV, applies to exactly this model.
- The headline gold number comes from the **saved artifact**, reloaded and run through the same evaluation and inference code the API uses, not from the scikit-learn object.

## Method

1. **Backbone.** timm `vit_small_patch14_dinov2.lvd142m` (DINOv2 ViT-S/14, self-supervised pretraining), frozen and never trained. It is created with `num_classes=6` and `img_size=224`, which gives a 16 × 16 patch grid. Each image becomes the input of the model's own linear head (`forward_head(…, pre_logits=True)`): the 384-number pooled class-token embedding. This is the same vector E2 used (`num_classes=0`).
2. **Pre-processing.** The same evaluation transform as E1 and E2: EXIF orientation applied, short side resized to 256, centre crop 224, ImageNet normalisation. There is no augmentation.
3. **Probe.** `StandardScaler` → `LogisticRegression(max_iter=2000, class_weight="balanced")`, otherwise at scikit-learn defaults (C = 1.0, L2, lbfgs). It is imported from the E2 module, so the definition is shared. No hyperparameter was tuned.
4. **Group CV.** The same 5 group-disjoint folds of the 529 trainval images as E1 and E2. This is the selection metric.
5. **Naive split.** The same 80/20 random split as E1: all 885 readable files including duplicates, stratified, seed 42. It is reported only as leakage contrast; E2 had none.
6. **Final fit and export.**
   - The probe is fitted on all 529 trainval images and folded exactly into the ViT's linear head: `W = coef / scale` and `b = intercept − W · mean`. A class never seen in training would get bias −10⁴; all 6 were seen.
   - A built-in self-check compares the folded head with the scikit-learn probabilities on the training features and fails above 10⁻⁴. The measured maximum difference was **2.7 × 10⁻⁷**.
   - The result is saved in the standard artifact format (`weights.pt` + `model_card.json`). The card records `model_kwargs = {"img_size": 224}` so the API can rebuild the ViT.
7. **Gold test.** The artifact is reloaded from disk and evaluated **once** on the 176 gold images with `evaluate_artifact`, the same code as E1, including the 1,000-resample bootstrap 95% CI.
8. **Heatmap: Grad-CAM on the patch tokens entering the last transformer block.**
   - At the model's output only the class token feeds the head, so patch tokens there get no gradient. One block earlier, they reach the class token through attention.
   - Token activations × mean gradient, ReLU, reshaped to the 16 × 16 grid, normalised to [0, 1].
   - It works with the existing overlay, the centre-crop box and the frontend.
   - It is thread-safe for concurrent API requests: a per-call hook keeps only its own thread's tensor.

**Dataset version:** identical to E1 and E2.
- Manifest SHA256 `d0a907d9…364f`, gold SHA256 `3857b56b…cb6c`, 885 manifest rows, 529 trainval, 176 gold.
- The trainval fingerprint `train_set_md5 = d1ff75dc705e4bdfe71e7e15423c50fc` equals E1's model card, so both trained on exactly the same images.

**Environment:** the main laptop's CPU (6 threads, no GPU), Windows 11, Python 3.12, torch 2.15.0+cpu, timm 1.0.31, scikit-learn 1.9.1, numpy 2.5.5.
- **Wall clock: 127 s** end to end. That covers features for 885 images, CV, the naive split, the final fit, export, gold evaluation and the Grad-CAM figure.
- The DINOv2 weights (about 90 MB) were already cached from the heatmap-method check; a first run also downloads them.

## Results

| | Accuracy | Macro-F1 |
|---|---|---|
| Naive random split (leaky; contrast only) | 0.898 | 0.903 |
| **Group 5-fold CV, mean ± std (selection metric)** | 0.862 ± 0.025 | **0.867 ± 0.028** |
| **Gold test of the saved artifact (n = 176, 95% CI)** | 0.835 [0.784, 0.886] | **0.817 [0.744, 0.875]** |

Per fold, on the same folds as E1:

| Fold | Images | Accuracy | Macro-F1 | E1 macro-F1 |
|---|---|---|---|---|
| 0 | 106 | 0.830 | 0.840 | 0.645 |
| 1 | 106 | 0.840 | 0.826 | 0.689 |
| 2 | 106 | 0.858 | 0.879 | 0.764 |
| 3 | 105 | 0.895 | 0.896 | 0.633 |
| 4 | 106 | 0.887 | 0.892 | 0.666 |

E3 beats E1 on every one of the five identical folds. Its worst fold (0.826) is above E1's best (0.764).

Gold test per class:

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

![DINOv2 probe gold-test confusion matrix](../confusion_matrix_dinov2_probe.png)

### Reproducibility against E2

E3 reproduces E2 exactly, although E2 ran on an RTX 3070 GPU and E3 on a laptop CPU, with different torch, timm and scikit-learn versions.
- The group-CV mean and std are identical to every stored digit.
- The gold confusion matrix is identical.
- So the export (folding the probe into the ViT head) loses nothing, and the E2 numbers that ADR-002 relied on describe the model that is actually served.

### Comparison with E1

| Macro-F1 | E1 EfficientNet-B0 fine-tune | E3 DINOv2 probe (served) |
|---|---|---|
| Naive split (leaky) | 0.831 | 0.903 |
| Group 5-fold CV | 0.679 ± 0.046 | **0.867 ± 0.028** |
| Gold test (95% CI) | 0.576 [0.499, 0.647] | **0.817 [0.744, 0.875]** |
| Gap naive − CV (leakage effect) | 0.152 | 0.036 |
| Gap CV − gold | 0.104 | 0.050 |
| Training | ~1 h 53 min on an RTX 3070 | 127 s on a laptop CPU |

The two gold CIs do not overlap, and E3 wins in every class. Its smaller CV-to-gold gap fits the method: there is no epoch selection, so the CV score carries no best-epoch optimism.

## Heatmap verification

**Choosing the method, on trainval photos only.** The gold set was not used. On 13 trainval photos (2 per class plus `Dusty/Dust (104).jpg`), I compared:
- (a) Grad-CAM on tokens entering the last block;
- (b) the same, one block earlier;
- (c) the head applied to each patch token.

(b) and (c) were noisier and spread onto sky, grass and road. (a) was chosen.

**E1 against E3 through the production predictor** (`ImageClassifier.predict(explain=True)` plus the API overlay), on the same 13 trainval photos (`heatmap_check_trainval_e1_vs_e3.png`). This is a qualitative visual check, not a metric.
- **E1** put its strongest response off the panel on about 6 of 13 photos: grass (`Clean (106)`), roof tiles (`Clean (100)`, `Dust (104)`), and frame or corner regions (`Bird (10)`, `Physical (23)`, `Dust (108)`).
- **E3** stayed on the panel surface or the defect on most photos. It lit the droppings on `Bird (10)`, the shattered area on `Physical (23)` and the panel cells (not the grass) on `Clean (106)`.

**Limitations seen:**
- E3's maps are patchier: a 16 × 16 token grid against E1's smooth 7 × 7 map.
- They are faint on `Bird (108)` and `Dust (104)`.
- E1 is sharper on the single impact point of `Physical (13)`.
- On snow photos both models also respond to snow lying on the ground.
- On `Clean (106)`, a faint stock-photo watermark runs along the bottom of the panels just below E3's hot region. Watermarks are a possible spurious cue in this web-sourced dataset and are not controlled for (see [gold_review.md](../gold_review.md)).

Gold-set Grad-CAM examples are in `gold_test/gradcam_examples.png`. They were generated by the evaluation step and not used for any decision.

## Deployment verification (main laptop, CPU)

| Check | Result |
|---|---|
| Model selection with both artifacts installed | `/api/v1/health` serves `20261222-2214-dinov2_probe` (group-CV 0.867), not the EfficientNet (0.679) |
| One trainval photo per class, `explain=true` | All 6 predicted correctly. Probabilities sum to 1; heatmap PNG returned; 281–503 ms per request on CPU |
| 6 concurrent `explain=true` requests | All returned the correct class with a heatmap (thread-safe hook) |
| Upload errors | 11 MB → 413, text file → 415, truncated JPEG → 422 ("damaged or incomplete"), missing file field → 422 |
| Fallback | With `SOLARSENSE_RGB_CONDITION_VERSION=20261222-2104-efficientnet_b0`, the API serves E1, with heatmaps |
| Web app (Next.js) | Badge shows `20261222-2214-dinov2_probe`; prediction, probability bars and heatmap overlay rendered; no console errors |
| Automated tests | 80 passed, including probe folding, ViT Grad-CAM, the end-to-end `train-probe` pipeline, and an API test where a ViT probe wins over a CNN on CV and serves heatmaps |

## Reproduce

```bash
uv run solarsense-ml train-probe \
  --manifest data/processed/rgb_condition/manifest.csv \
  --gold data/processed/rgb_condition/gold_review.csv \
  --data-root Faulty_solar_panel \
  --out runs/rgb_condition/<stamp>-dinov2_probe --models-dir models
```

## Caveats

- **These gold numbers are not a fresh test.** They were already known from E2 before E3 ran, because E3 re-implements E2's model as a deployable artifact. The model choice was made on group CV (ADR-002), and nothing in E3 was tuned.
- **17 of the 176 gold labels are flagged UNCERTAIN** in the AI-assisted review and still need a manual check. Physical damage has only 13 gold images, so its per-class score is very uncertain.
- **The training set is small and web-sourced:** about 700 unique photos. Expect lower accuracy on different cameras, angles or lighting. Watermarks and other photo artefacts may act as shortcuts.
- **Grad-CAM shows where the model looked,** not proof of correct reasoning.
- **Cost of the larger backbone:** the artifact is 83 MB (E1: 16 MB), and CPU inference with a heatmap takes about 0.3–0.5 s.
