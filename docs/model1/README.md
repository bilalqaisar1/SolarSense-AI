# Model 1: RGB condition classifier, experiment history

Model 1 classifies an RGB photo of a solar panel into 6 conditions: bird droppings, clean, dusty, visible electrical damage symptoms, physical damage, snow covered.

**Served model:** `20261222-2214-dinov2_probe`, a frozen DINOv2 ViT-S/14 with a logistic-regression head folded into its linear layer ([E3](experiments/E3-dinov2-probe-model1.md)). It was chosen by group cross-validation ([ADR-002](decisions.md#adr-002-serve-a-frozen-dinov2-vit-s14--linear-probe-as-model-1)). The fine-tuned EfficientNet-B0 from E1 stays installed as the fallback.

## Experiments

All three use the same dataset version (manifest SHA256 `d0a907d9…364f`, gold SHA256 `3857b56b…cb6c`), the same 5 group-disjoint folds of 529 training images, and the same 176-image gold set.

| ID | Experiment | Group 5-fold CV macro-F1 | Gold macro-F1 (95% CI) | Status |
|---|---|---|---|---|
| [E1](experiments/E1-efficientnet-b0-finetune.md) | EfficientNet-B0, ImageNet-pretrained, fine-tuned (RTX 3070, ~1 h 53 min) | 0.679 ± 0.046 | 0.576 [0.499, 0.647] | Not selected; fallback |
| [E2](experiments/E2-dinov2-probe-baseline.md) | Frozen DINOv2 + logistic regression, planned baseline (metrics only) | 0.867 ± 0.028 | 0.817 [0.744, 0.875] | Baseline; led to E3 |
| [E3](experiments/E3-dinov2-probe-model1.md) | E2's model exported as a servable artifact (laptop CPU, 127 s) | 0.867 ± 0.028 | 0.817 [0.744, 0.875] | **Served** |

E3 reproduces E2 exactly. Its gold numbers are therefore a re-check of the same model, not a fresh test (see the E3 caveats).

## Documents

- [decisions.md](decisions.md): architecture decision records. ADR-001 covers the initial EfficientNet-B0 choice, and ADR-002 the switch to DINOv2, including the decision rule and how the gold set was kept out of the choice.
- [experiments/](experiments/): one record per experiment, with method, configuration, dataset version, environment, results, analysis and how to reproduce it.
- [gold_review.md](gold_review.md): how the 176 gold labels were reviewed (AI-assisted). 1 label was relabelled and 17 are uncertain, pending a manual check.

## Rules every experiment follows

- **Selection metric:** group 5-fold CV macro-F1. The API's model registry serves the installed version with the highest group-CV score and never ranks by gold.
- **Gold set:** evaluated once per experiment, by the pipeline's final step. It is never used for training, tuning or selection.
- **Three numbers per model:** a naive random split (leakage contrast), group CV, and gold with a bootstrap 95% CI.
- **Outputs:** run outputs (`runs/`) and model artifacts (`models/`) are git-ignored and stay on the machine. The experiment records hold every number needed to review a result.
