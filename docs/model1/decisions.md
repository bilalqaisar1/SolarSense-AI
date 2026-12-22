# Model 1: architecture decision records

Each record states the context, the decision, the evidence and the consequences, so every choice about Model 1 can be traced back to the experiments in [experiments/](experiments/).

| ADR | Date | Decision | Status |
|---|---|---|---|
| [ADR-001](#adr-001-efficientnet-b0-as-the-initial-model-1) | 2026-12-03 | Fine-tuned EfficientNet-B0 as Model 1 | Superseded by ADR-002 |
| [ADR-002](#adr-002-serve-a-frozen-dinov2-vit-s14--linear-probe-as-model-1) | 2026-12-22 | Serve a frozen DINOv2 ViT-S/14 + linear probe as Model 1 | Accepted |

---

## ADR-001: EfficientNet-B0 as the initial Model 1

**Date:** 2026-12-03. **Status:** Superseded by ADR-002 (2026-12-22).

### Context

Model 1 classifies an RGB panel photo into 6 conditions: clean, dusty, bird droppings, snow covered, visible electrical damage symptoms and physical damage. It learns from about 700 unique web photos after de-duplication. [RESEARCH_REPORT.md](../RESEARCH_REPORT.md) §4 calls for "EfficientNet-B0 or ConvNeXt-Tiny, pretrained on ImageNet and fine-tuned", with a frozen DINOv2 feature extractor plus a linear classifier as the baseline. It also requires every model to fit on a free Colab or Kaggle GPU.

### Decision

Use timm `efficientnet_b0`, ImageNet-pretrained and fully fine-tuned, as the primary Model 1 ([plan](../superpowers/plans/2026-12-03-model-1-rgb-condition-classifier.md), config `ml/configs/rgb_condition/efficientnet_b0.yaml`).

### Alternatives considered

- **ConvNeXt-Tiny fine-tune.** It is implemented as an alternative config (`convnext_tiny.yaml`, lr 1e-4) but has not been run.
- **Frozen DINOv2 ViT-S/14 + logistic regression.** Implemented as the baseline (`baseline-dinov2`). It was planned only as a comparison, not as a servable model.

### Consequences

- Training needs a GPU, which led to the Colab notebook and later the local GPU kit.
- Grad-CAM was built for CNN feature maps (NCHW).
- The final fit needs an epoch count chosen from CV: early stopping per fold, then the median best epoch. [E1](experiments/E1-efficientnet-b0-finetune.md) showed this rule is fragile on small, noisy validation folds.

---

## ADR-002: Serve a frozen DINOv2 ViT-S/14 + linear probe as Model 1

**Date:** 2026-12-22. **Status:** Accepted.

### Context

The first full training run compared the planned primary model with the planned baseline, on identical data and folds and on the same 176-image gold set.

| Experiment | Group 5-fold CV macro-F1 | Gold macro-F1 (95% CI) |
|---|---|---|
| [E1](experiments/E1-efficientnet-b0-finetune.md): EfficientNet-B0 fine-tune | 0.679 ± 0.046 | 0.576 [0.499, 0.647] |
| [E2](experiments/E2-dinov2-probe-baseline.md): frozen DINOv2 + logistic regression | 0.867 ± 0.028 | 0.817 [0.744, 0.875] |

E1 also showed:
- an under-trained final model (3 epochs, from noisy early-stopping peaks);
- an optimistic CV score from best-epoch selection;
- Grad-CAM maps that often fall on borders, frames or background rather than the defect.

### Decision

1. Serve the DINOv2 ViT-S/14 linear probe as Model 1.
2. Keep EfficientNet-B0 as a fallback.

### Decision rule and gold-set independence

- **The rule is group-CV macro-F1.** It is the project's development and selection metric, and the model registry uses it to choose which artifact to serve. That selection code (highest group-CV macro-F1, never the gold score) was implemented and tested before E1 and E2 ran.
- **On CV alone, the choice is the same.** DINOv2 scores 0.867 ± 0.028 against E1's 0.679 ± 0.046, a gap far larger than either model's fold-to-fold spread. Even E1's best single fold (0.764) is below DINOv2's CV mean.
- **Both gold numbers had been seen** before this decision, because each experiment's pipeline ends with its single gold evaluation. The gold set played no part in the choice: the CV comparison alone selects DINOv2, and no setting of either model was changed after seeing gold.

### Alternatives considered

- **Fix the epoch rule and retrain EfficientNet-B0.** Possible, but even E1's best folds peaked at 0.689–0.764 group-CV macro-F1, below DINOv2's mean. It would also cost another GPU run. It stays as future work, and the training code and kit are kept for it.
- **Fine-tune DINOv2.** More compute, and a higher risk of overfitting about 530 training images. Not attempted yet.
- **ConvNeXt-Tiny.** Configured but not run.

### Consequences

- **The EfficientNet-B0 artifact stays installed** (`models/rgb_condition/20261222-2104-efficientnet_b0/`), along with its training code, config, Colab notebook and GPU kit. It can be served by pinning `SOLARSENSE_RGB_CONDITION_VERSION=20261222-2104-efficientnet_b0`. Without a pin, the registry serves the highest group-CV score.
- **The probe needs a servable artifact.** It must be saved in the same `weights.pt` + `model_card.json` format and load through the existing registry and API, keeping the six-class interface.
- **Heatmaps need a ViT method.** Grad-CAM on CNN feature maps does not apply to a ViT, so it needs a token-based heatmap that fits the existing overlay.
- **No GPU fine-tuning is needed.** Training is one forward pass per image through the frozen backbone plus a logistic regression, so it can be reproduced without a GPU.

### Verification (E3, 22 Dec 2026)

[E3](experiments/E3-dinov2-probe-model1.md) implemented the decision and checked it:

- **The exported model is the E2 model.** The DINOv2 probe was folded into the ViT's linear head and saved as a standard artifact. It was re-run on the laptop CPU and reproduced E2 exactly: group-CV macro-F1 0.867 ± 0.028, and gold 0.817 [0.744, 0.875] with an identical confusion matrix. The folded head differs from the scikit-learn probe by at most 2.7 × 10⁻⁷.
- **It wins on every fold.** On the five identical folds, E3 beats E1 in each one: 0.826–0.896 against 0.633–0.764.
- **The registry serves it unpinned,** with E1 installed alongside. The fallback serves E1 when pinned.
- **Heatmaps:** Grad-CAM on the patch tokens entering the last block, with the method chosen on trainval photos only. On a 13-photo trainval check, it stayed on the panel or defect more often than E1's maps, which hit grass, roof tiles or frames on about 6 of 13. The limitations are recorded in E3.
- **Training** takes 127 s on a laptop CPU, against about 1 h 53 min on a GPU for E1.
