# Model 1 results: first training run (22 Dec 2026)

## What was run

- **Pipeline:** the full `train --mode all` pipeline for EfficientNet-B0, using the config in `ml/configs/rgb_condition/efficientnet_b0.yaml` without changes. It ran group 5-fold CV, then the naive split, then the final fit, then one evaluation on the gold set.
- **Baseline:** the frozen DINOv2 + logistic-regression probe, scored on the same folds and the same gold set.
- **Hardware:** an RTX 3070 Laptop GPU (CUDA 12.6, torch 2.14.1). It was driven by the [GPU kit](../../ml/gpu_kit/TRAINING_PROMPT.md).
- **Run:** stamp `20261222-1912`, model `20261222-2104-efficientnet_b0`, with no crashes, re-runs or code changes.
- **Integrity:** the checksums of `manifest.csv` and `gold_review.csv` matched the kit, and the gold set was used once per model.

The full machine report, logs and plots are in `runs/rgb_condition/20261222-1912-*` (git-ignored).

## Headline numbers

| | Accuracy | Macro-F1 |
|---|---|---|
| EfficientNet-B0, naive random split (leaky) | 0.847 | 0.831 |
| EfficientNet-B0, group 5-fold CV | 0.694 ± 0.049 | **0.679 ± 0.046** |
| EfficientNet-B0, gold test (n = 176, 95% CI) | 0.597 [0.528, 0.670] | **0.576 [0.499, 0.647]** |
| DINOv2 probe, group 5-fold CV | 0.862 ± 0.025 | **0.867 ± 0.028** |
| DINOv2 probe, gold test (n = 176, 95% CI) | 0.835 [0.784, 0.886] | **0.817 [0.744, 0.875]** |

Gold-test F1 per class:

| Class | EfficientNet-B0 | DINOv2 probe | Gold images |
|---|---|---|---|
| bird_drop | 0.554 | 0.754 | 32 |
| clean | 0.651 | 0.875 | 45 |
| dusty | 0.611 | 0.843 | 44 |
| electrical_damage | 0.600 | 0.732 | 18 |
| physical_damage | 0.303 | 0.696 | 13 |
| snow_covered | 0.735 | 1.000 | 24 |

![EfficientNet-B0 gold-test confusion matrix](confusion_matrix_efficientnet_b0.png)

The largest EfficientNet confusions (true → predicted) are dusty → clean (8), clean → physical damage (7), clean → electrical damage (5) and bird droppings → electrical damage (5).

## What the numbers say

1. **Duplicate leakage is real.** The naive split scores 0.15 macro-F1 higher than group CV (0.831 against 0.679). Without the group-aware evaluation, this model would have looked good.

2. **The served EfficientNet is under-trained, because of the rule that picks its epoch count.**
   - The final model trains for the median of each fold's best epoch: [2, 21, 17, 2, 3], so 3.
   - Validation macro-F1 on a fold of about 106 images jumps by ±0.05 between epochs. In folds 0, 3 and 4 an early lucky peak at epoch 2–3 triggered early stopping (patience 7) before the slow climb that folds 1 and 2 show; those reached 0.69–0.76 at epochs 17–21.
   - The final model therefore stopped at training loss 1.28, while the longer runs reached 0.57–0.65.
   - This, together with the optimism of best-epoch CV scores, explains most of the drop from CV (0.679) to gold (0.576).
   - The heatmaps support this. On some photos the model looks at the roof or background rather than the panel.

3. **The DINOv2 probe is clearly the better Model 1.**
   - It wins on group CV, the selection metric (0.867 against 0.679), by far more than either model's fold-to-fold spread, and in every class.
   - It does not depend on epoch choice; it is a frozen backbone plus a linear classifier.
   - Its gold-test CI does not overlap EfficientNet's.
   - Choosing it on group CV alone gives the same answer, so this choice does not use the gold set.

4. **The GPU barely helped.** The run took 1 h 53 min for about 107 epochs, roughly 63 s per epoch, which is the same speed as this laptop's CPU. GPU use was 0–20%. Two things kept it waiting for images:
   - On Windows, every epoch starts new DataLoader worker processes, and each one re-imports torch.
   - 48 photos are larger than 4 MP, up to 26 MP.

## Deployment check (main laptop, CPU)

- **Loading:** the API picked up `20261222-2104-efficientnet_b0` automatically, and `/api/v1/health` and `/api/v1/models` report it.
- **Predictions:** one photo per class, with heatmaps, returned through the API and through the web app.
- **Heatmap:** it is drawn inside the area the model sees, and the cropped margin is dimmed. The browser console showed no errors.
- **Errors:** an 11 MB upload returns 413, a text file or corrupt JPEG returns 415, and a missing file returns 422.

## Caveats

- 17 of the 176 gold labels are flagged UNCERTAIN in the AI-assisted review ([gold_review.md](gold_review.md)) and still need a manual check. Gold numbers may move slightly afterwards.
- Physical damage has only 13 gold images, so its per-class score is very uncertain.
- Grad-CAM shows where the model looked; it is not proof of correct reasoning.
