# Model 5 (thermal fault classifier): dataset inspection

*22 December 2026 · inspection only. No model has been trained, and no project code was changed.*

*Step 1 (dataset preparation) is done: see [dataset_preparation.md](dataset_preparation.md).*

## Summary

- **PVF-10 can be used as the training set, but its official train/test split cannot.** 526 of its 554 test crops come from drone frames that also supply training crops. We must build our own group-aware split.
- **sUAS-IR can be used as an external test, but only partly.** It covers 4 of PVF-10's 10 classes, it stores grayscale instead of false colour, and its crops are about half the size.
- **Neither dataset stores temperatures**, so temperature-based severity cannot come from these datasets.
- **PVF-10's licence allows non-commercial research only.** This semester project qualifies, but every model trained on PVF-10 inherits that restriction.

## 1. Availability, versions and licences

| | PVF-10 | sUAS-IR |
|---|---|---|
| Source | [github.com/wangbobby1026/PVF-Dataset](https://github.com/wangbobby1026/PVF-Dataset), Git LFS (a Google Drive mirror is listed in its Readme) | [Zenodo record 20860870](https://zenodo.org/records/20860870), DOI 10.5281/zenodo.20860870 |
| File | `PVF-10.zip`, 165,094,105 bytes | `PV_Fault_Classification_Dataset.zip`, 3,980,731 bytes |
| Integrity | SHA-256 `5bbedd95…19195189`, matches the LFS pointer | MD5 `9f8a4dc8…079286bf`, matches Zenodo |
| Paper / author | Wang et al., *Applied Energy* 376 (2024) 124187 | C. Schaefer, University of Louisiana at Lafayette, published 25 June 2026 |
| Licence | Free for **non-commercial research** only. Commercial use needs a paid written licence, including benchmarking, training or fine-tuning for commercial software, and deploying models trained on PVF-10. The licence covers the dataset only; the repository's code has no licence. | **CC BY 4.0**: any use, with attribution |

Local copies are in `data/external/thermal/`, which git ignores. That folder also holds snapshots of the PVF-10 licence and Readme and of the Zenodo record, as they stood on the download date.

## 2. PVF-10

### Structure

- 5,579 module crops in 10 classes.
- Each crop comes in three versions: `PVF_10_Ori` (original-size `.tif`), `PVF_10_110x60` and `PVF_10_112x112` (`.png` resizes).
- Each version has its own `train/` and `test/` folders.

Three traps in this structure:

1. **The numeric folder prefixes differ between train and test.** For example, `train/01bottom dirt` and `test/01substring open circuit` share the prefix 01. Any loader that sorts folders, such as torchvision's `ImageFolder`, would scramble the test labels. Classes must be matched by name.
2. **The `112x112` version uses a different train/test split.** 994 crops sit on the other side of the split compared with `Ori` and `110x60`, although no class labels differ. Never mix versions.
3. **The official split leaks.** 396 of the 422 test frames also supply training crops, which accounts for 526 of the 554 test crops. Neighbouring modules from the same frame share lighting, palette scaling and flight. The published 93.3% accuracy was measured on this split, so our honest numbers will not be directly comparable.

### Classes (train + test, Ori version)

| Class | Crops | Source frames | Flight segments¹ | Flight dates |
|---|---|---|---|---|
| healthy panel | 1,519 | 893 | 225 | 18 |
| hot cell | 946 | 415 | 106 | 14 |
| junction box heat | 800 | 166 | 41 | 6 |
| substring open circuit | 595 | 436 | 146 | 17 |
| short circuit panel | 427 | 69 | 25 | 8 |
| debris cover | 410 | 227 | 103 | 13 |
| bottom dirt | 377 | 113 | 38 | 9 |
| shadow | 303 | 106 | 48 | 9 |
| break | 131 | 118 | 40 | 9 |
| string short circuit | 71 | 56 | 25 | 7 |

¹ A new segment starts when consecutive frames are more than 120 s apart; this gives 287 segments in total. No class has more than 28% of its crops in a single segment.

- Imbalance: the largest class is 21 times the smallest (1,519 vs 71).
- The paper groups the classes into 5 repairable and 5 irreparable. The repository files don't say which class falls in which group; that comes only from the paper.

### Images

- **Format:** 8-bit RGB in a false-colour "iron" palette. This is not a standard matplotlib colormap. The colours vary mostly along one axis (82% of colour variance), which suggests the palette can be converted to a grayscale intensity. That still has to be checked. **The images are not radiometric: they hold no temperatures.**
- **Size:** median about 69 × 91 px, ranging from 20 × 26 to 170 × 212. 461 crops (8%) have a short side under 32 px.
- **Background:** modules are cropped at an angle, with black corners outside the module.
- **Provenance:** filenames encode the source frame (`DJI_<YYYYMMDDhhmmss>_<seq>_T_<crop>`).
  - 1,236 frames, 18 flight dates between February and November 2023, a median of 3 crops per frame.
  - The paper reports 8 power plants, but plant IDs are not in the data.

### Duplicates and quality

- **Exact duplicates:** 7 pairs (14 files), all crops saved twice within 2 frames (`…0290` and `…0638`). One pair crosses the official split. No pair has conflicting labels.
- **dHash is not usable here.** Thermal crops of modules look alike: the median nearest-neighbour dHash distance is 4, and more than 12,000 different-class pairs fall within distance 4. Model 1's dHash grouping (thresholds 6 and 10) would merge almost everything into one group. **Groups must come from the frame and flight metadata instead.**
- **Class confounded with flight date:**
  - 448 of the 800 junction-box-heat crops are from 27 Feb 2023, and 320 are from 14 Nov 2023.
  - 262 of the 427 short-circuit-panel crops are from 14 Nov 2023.

  A model could learn flight-day appearance as a shortcut, so flight-disjoint evaluation matters.

## 3. sUAS-IR

- **Content:** 3,675 module crops as 8-bit grayscale `.jpg`, about 36 × 60 px (portrait).
- **Source:** cut from one orthomosaic of one PV array at 3.13 cm/pixel, so all crops come from one site.
- **Folders:** named `1`–`8`. Class names come only from the Zenodo description.
- **Normalisation:** each crop is min-max normalised; 2,736 of 3,675 span the full 0–255. This keeps the pattern within a module but **removes how hot the whole module is compared with its neighbours.**
- **Duplicates:** none, exact or pixel-identical. dHash is again not discriminative.
- **No position or frame metadata.** That's acceptable, because sUAS-IR is used only as a test set.

## 4. Class mapping: sUAS-IR to PVF-10

I built this mapping from the class names plus a visual check of 8 labelled crops per class. No model has seen sUAS-IR.

| sUAS-IR class | Crops | PVF-10 class | Match |
|---|---|---|---|
| 1 Cell | 249 | hot cell | Direct |
| 2 Multi-Cell | 96 | hot cell | Approximate: larger or double hot spots. Report separately. |
| 3 Open-Circuit Substring | 26 | substring open circuit | Direct: one bright substring band |
| 4 Open-Circuit (whole module) | 431 | — | **Excluded.** PVF-10 has no "uniformly hot module" class, and per-crop normalisation makes these look like Normal. Diagnostic only. |
| 5 Open-Circuit Multi-Substring | 2 | substring open circuit | Approximate. Too few to report. |
| 6 Short-Circuit Substring | 15 | — | **Excluded as ambiguous.** The name says substring, but the crops look like hot spots. |
| 7 Short Circuit (whole module) | 21 | short circuit panel | Direct: scattered hot cells across the module |
| 8 Normal | 2,835 | healthy panel | Direct |

- **Usable external test set:** 3,229 crops in 4 PVF-10 classes (direct matches 3,131, approximate 98).
- **Never testable on sUAS-IR:** bottom dirt, break, debris cover, junction box heat, shadow, string short circuit.
- **Small classes:** with only 21 and 26 crops, short circuit and substring open circuit will have wide confidence intervals.

## 5. Gap between the two datasets

| | PVF-10 | sUAS-IR |
|---|---|---|
| Colour | False-colour RGB | Grayscale |
| Scaling | Camera range for the whole frame | Min-max per crop |
| Size | ~69 × 91 px | ~36 × 60 px |
| Site and camera | 8 Chinese plants, DJI | 1 US array, camera unspecified |

Planned mitigations, decided now from the dataset descriptions and not from any sUAS-IR result:
- Convert the palette to grayscale intensity, then normalise each crop.
- Pad (letterbox) instead of centre-cropping.
- Add 90° rotations and flips.
- Add random down-sampling to about 36 × 60 px.

## 6. What Model 1 code can be reused

| Component | Reuse | Change needed |
|---|---|---|
| `tasks/` registry | Yes | Add `tasks/thermal_fault.py` (classes, display names, repairable flag, notes) |
| `data/hashing.md5_file` | Yes | Exact-duplicate removal |
| `data/manifest.build_manifest` | No | It expects `<class>/<file>` and dHash groups. PVF-10 needs an adapter that writes the same manifest columns, with classes matched by name and `group_id` = flight segment. |
| `data/splits.assign_splits` | Yes, unchanged | StratifiedGroupKFold on `group_id` |
| `data/dataset` | Yes | Add the grayscale + per-crop normalisation step |
| `data/transforms` | Partly | The eval centre crop keeps only 52% of a 36 × 60 module's length (66% for a median PVF crop), cutting off junction boxes and bottom edges. Thermal crops need letterbox padding, rotations and flips, low-resolution augmentation, and no colour jitter. |
| `training/linear_probe.run_probe_all` | Yes | Its `gold_csv` becomes our group-held-out internal test |
| `evaluation/evaluate_artifact` | Yes, for the internal test | New: a sUAS-IR evaluation with the mapping above, per-class recall and fault-vs-healthy metrics |
| `inference/` artifact, `ModelCard`, ViT Grad-CAM | Yes | The card must record the preprocessing so the backend applies it too |
| Backend registry | Yes, unchanged | Add `POST /api/v1/inspections/thermal-fault` |
| Frontend components | Yes | New page `/inspect/thermal` and one function in `lib/api.ts` |
| CNN trainer and GPU kit | Optional | For an EfficientNet comparison |

## 7. Limitations and licence concerns

- **Licence:**
  - Models trained on PVF-10 are for non-commercial research only. Their model cards must say so and cite the paper.
  - Do not copy code from the PVF-10 repository; it has no licence.
  - sUAS-IR requires attribution to Schaefer (2026).
  - Neither dataset, nor any image from them, may be pushed to GitHub.
- **No temperatures:** IEC-style ΔT severity needs radiometric data, such as the Catanzaro sample.
- **No plant IDs:** flight segments are the strictest groups we can build. A plant flown on several dates could still span groups.
- **Tiny crops:** 8% of PVF-10 crops have a short side under 32 px, so heatmaps will be coarse.
- **Unproven palette conversion:** converting the palette to intensity is plausible but unverified. It must be checked before it is relied on.

## 8. Recommended next steps

1. **Data preparation (no training):**
   - Build the PVF-10 manifest: classes matched by name, MD5 duplicates removed, `group_id` = flight segment.
   - Hold out 20% as an internal test set, split by group, and make 5 group-CV folds from the rest.
   - Build the sUAS-IR manifest with the mapping above.
   - Add tests for the folder-prefix trap and for group disjointness, then freeze both manifests with checksums.
2. **Pre-register the evaluation** in `docs/model5/decisions.md`:
   - Choose preprocessing and models by group CV on PVF-10 only.
   - Evaluate on the internal test set once, then on sUAS-IR once.
   - Fix the metrics in advance: macro-F1 with bootstrap confidence intervals; for sUAS-IR, per-class recall plus fault-vs-healthy recall and false-alarm rate.
3. **Preprocessing and transforms:**
   - Verify that the palette-to-intensity conversion is monotonic.
   - Add the letterbox, rotation and down-sampling augmentations.
   - Compare RGB vs grayscale input using CV only.
4. **Train the DINOv2 probe on CPU, as for Model 1.** Optionally train EfficientNet on the GPU, and run a check that trains on the Feb–May 2023 flights and tests on the Nov 2023 flights.
5. **Serve it:** task module, API route, thermal page. The repairable flag needs the paper's class grouping.
