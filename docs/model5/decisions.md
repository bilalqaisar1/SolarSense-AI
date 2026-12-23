# Model 5 decisions

## ADR-M5-001: Evaluation protocol (pre-registered)

*Written and committed on 23 December 2026, before any Model 5 training code existed and before any model saw the data. Everything below is fixed. Results are reported against it as they come.*

### Data

These are the frozen manifests from Step 1 ([dataset_preparation.md](dataset_preparation.md)), identified by SHA-256:

| File | SHA-256 |
|---|---|
| `pvf10_manifest.csv` | `b21e683a…3332e` |
| `suas_ir_manifest.csv` | `27f4a8a3…717a9` |

| Set | Size | Use |
|---|---|---|
| PVF-10 `trainval` | 4,434 crops in 5 folds grouped by flight segment | Training and model selection only |
| PVF-10 `test` | 1,138 crops from flight segments never used in training | Internal test, evaluated **once** |
| sUAS-IR `external_test` | Different site, country and camera | External test, evaluated **once**, after the internal test |

### Model family

The model family is fixed before any training. Model 1's method ([model1/decisions.md](../model1/decisions.md), ADR-002) is reused:
- **Features:** frozen DINOv2 ViT-S/14 (`vit_small_patch14_dinov2.lvd142m`), pre-logits class token.
- **Classifier:** `StandardScaler` + multinomial `LogisticRegression(class_weight="balanced", max_iter=2000)`.
- **Export:** the classifier is folded exactly into the ViT's linear head (self-check below 1e-4).

**Class imbalance:** `class_weight="balanced"` handles the 21:1 imbalance, and macro-F1 is the headline metric.

**Why not full fine-tuning:**
- This machine has no GPU, and DINOv2 runs at about 13 crops/s at 224 px. Fine-tuning would take many hours per configuration.
- For Model 1, the frozen probe beat a fine-tuned CNN on a dataset of similar size.

Fine-tuning on a GPU remains a possible later experiment. It would be recorded separately and would not change this protocol.

### Preprocessing

Fixed for domain reasons, before training:

1. **Grayscale intensity**, so the model sees the same kind of input from PVF-10's false-colour palette and from sUAS-IR's grayscale:
   - RGB or palette images: luminance, then a per-crop min-max stretch to 0–255.
   - 16-bit or float (radiometric) images: per-crop min-max to 0–255.
   - The result is repeated to 3 channels.
2. **Letterbox:** resize so the longest side equals the input size, keeping the aspect ratio, then pad with black to a square. Model 1's centre crop would cut off module ends (junction boxes, bottom edges).
3. **Normalisation:** DINOv2's own mean and std.

**Validation before training:** on a sample of PVF-10 crops, check that luminance is a one-to-one function of the palette colour, with no two clearly different palette colours sharing one brightness.

**Training augmentation (one of the candidates below):**
- grayscale;
- a random multiple of 90° rotation;
- horizontal and vertical flips;
- a random rotation of up to ±10° (black fill);
- random low resolution: with probability 0.5, the short side is downsampled to 24–48 px and back up, which mimics sUAS-IR's ~36 × 60 px crops;
- letterbox.

Each training crop gets 3 augmented views. Features are computed once with seed 42, and the classifier trains on the original plus augmented views. Validation and test always use the plain view.

### Model selection: PVF-10 cross-validation only

The candidates are every combination of:
- input size: 112 or 224;
- augmentation: off, or on with 3 views;
- C: 0.1 or 1.0.

That gives 8 candidates.

- **Selection metric:** mean macro-F1 over the 5 validation folds.
- **Winner:** the highest mean. Exact ties go to the smaller input size, then no augmentation, then the smaller C.
- **Overfitting check:** for every candidate, the mean training-fold macro-F1 and its gap to CV are also reported.
- **What selection never uses:** the internal test and sUAS-IR.

The winner is refit on all of `trainval` and saved as the served artifact.

### Internal test: PVF-10 `test`, once

Evaluated through the saved artifact, which is exactly the serving path. Reported:
- accuracy and macro-F1, with 95% bootstrap confidence intervals (1,000 resamples);
- per-class precision, recall, F1 and support;
- the 10 × 10 confusion matrix.

### External test: sUAS-IR, once, after the internal test

Evaluated through the saved artifact. The model predicts one of the 10 PVF-10 classes.

**Headline results, `direct` subset (3,131 crops):**
- recall for `hot_cell`, `substring_open_circuit`, `short_circuit_panel` and `healthy_panel`, each with a 95% bootstrap CI;
- balanced accuracy: the mean of those 4 recalls;
- macro-F1 over those 4 labels, where a prediction into one of the other 6 classes counts as a miss;
- accuracy;
- **fault detection:**
  - the share of the 296 fault crops predicted as any fault (anything but `healthy_panel`);
  - the false-alarm rate: the share of the 2,835 Normal crops predicted as any fault;
- the 4 × 10 confusion matrix.

**Reported separately, `approximate` subset (Multi-Cell 96 → `hot_cell`, Multi-Substring 2 → `substring_open_circuit`):** for each sUAS-IR class, the share predicted as the mapped label and the share predicted as any fault.

**Diagnostic only, not a performance claim:** for the excluded classes (Open-Circuit 431, Short-Circuit Substring 15), the share predicted as any fault and the most frequent predicted classes.

### What will not happen

After seeing internal-test or sUAS-IR results, there will be no:
- retraining;
- threshold, class-weight or class-mapping changes;
- preprocessing changes;
- re-running.

Weak results are reported as they are. Any follow-up is a new, separately labelled experiment. Every reported number is copied from a file the run wrote.

## ADR-M5-002: Protocol run results and the served model

*23 December 2026. Written after the single run of ADR-M5-001. Every number is copied from `runs/thermal_fault/protocol_run/` (git-ignored); the full tables are in [README.md](README.md#results).*

### What was run

- **One run**, 18:36 to 19:26 on a laptop CPU, with `solarsense-ml train-thermal`.
- The command checked both manifest SHA-256 values against the table above before starting.
- The preprocessing check passed first: weighted colour spread per brightness bin 11.3, against a limit of 15 (`scripts/check_thermal_palette.py`, 500 training crops).

### Selection

- **Winner:** 224 px, no augmentation, C = 0.1, by the highest mean CV macro-F1 (0.743 ± 0.045). No tie-break was needed.
- **Runner-up:** 224 px, no augmentation, C = 1.0, at 0.739.
- **Augmentation** cut the train-to-CV gap from 0.218 to 0.189 but lowered CV to 0.723, so it was not chosen.

### Results, each test set evaluated once

| Set | Headline |
|---|---|
| PVF-10 CV (selection) | macro-F1 0.743 ± 0.045 |
| PVF-10 `test` (1,138 crops) | macro-F1 **0.738** [0.701, 0.771], accuracy 0.794 [0.771, 0.818] |
| sUAS-IR `direct` (3,131 crops) | balanced accuracy **0.261** [0.208, 0.320], macro-F1 over 4 labels 0.350 [0.269, 0.421], false-alarm rate 0.576 |

### Decision

**Serve `20261223-1913-dinov2_thermal_probe` as Model 5, with its limits stated wherever it appears.**
- The API notes, the docs and the web page state that it was tested externally on only 4 classes and is for non-commercial research.
- It is the only model the protocol produced, and it works within PVF-10's domain.
- The external result shows that it does not yet generalise to other sites and cameras: it over-calls faults on healthy modules.
- That result is reported, not tuned away. The protocol forbids retraining or changing thresholds, the class mapping or the preprocessing after seeing it.

### Follow-ups

These are possible new experiments, each to be labelled separately and evaluated on fresh terms:
- augmentation or preprocessing aimed at cross-camera transfer, such as frame-level rather than per-crop contrast;
- training on sUAS-IR-like data;
- a GPU fine-tune.

sUAS-IR has now been seen. A model tuned for it would need another external test set.

### Repairability

The planned repairable/irreparable flag is **not** served. The grouping was found only in a secondary source (a blog reproduction of the paper's Fig. 1); the paper itself was not accessible. See [README.md](README.md#repairability-not-served).
