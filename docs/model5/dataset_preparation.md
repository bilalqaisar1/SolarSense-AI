# Model 5 (thermal fault classifier): dataset preparation

*Step 1, completed 23 December 2026. No model has been trained. The dataset choice and its problems are in [dataset_inspection.md](dataset_inspection.md).*

This step turns the two downloaded thermal datasets into two manifests: one CSV row per image. Together they fix, before any training:
- which crops train the model;
- which crops form the internal test set;
- which crops form the external test set.

| Dataset | Role |
|---|---|
| **PVF-10** | Training, 5-fold cross-validation and a 20% internal test set |
| **sUAS-IR** | External test only. It never enters training. |

## 1. Sources and licences

| | PVF-10 | sUAS-IR |
|---|---|---|
| Citation | Wang, B. et al. (2024). PVF-10: A high-resolution unmanned aerial vehicle thermal infrared image dataset for fine-grained photovoltaic fault classification. *Applied Energy* 376, 124187. https://doi.org/10.1016/j.apenergy.2024.124187 | Schaefer, C. (2026). sUAS Infrared Image Dataset for Photovoltaic Module Fault Classification. Zenodo. https://doi.org/10.5281/zenodo.20860870 |
| Licence | Free for **non-commercial research only**. Commercial use, including training or deploying models for commercial software, needs a paid written licence. | **CC BY 4.0**: attribution required |
| What it means for us | This project may use it. Every model trained on it carries the same restriction. The images and data derived from them (crops, manifests, cached features) are never pushed to GitHub. The trained Model 5 weights are published as a release asset for non-commercial research, with the restriction and citation attached ([docs/models.md](../models.md)); the licence covers the dataset and does not forbid that. The repository's code has no licence, so none of it is copied. | Cite it wherever its results are reported |

- The datasets, the prepared manifests, future runs and future models all sit in git-ignored folders (`/data/`, `/runs/`, `models/*`). A test checks this.
- Snapshots of the licence texts, as they stood on the download date, are kept next to the data in `data/external/thermal/`.

## 2. How to reproduce

```bash
# 1. Download (PVF-10 is stored with Git LFS; the Google Drive mirror in its Readme is an alternative)
mkdir -p data/external/thermal/pvf10 data/external/thermal/suas_ir
curl -L -o data/external/thermal/pvf10/PVF-10.zip \
  https://media.githubusercontent.com/media/wangbobby1026/PVF-Dataset/master/PVF-10.zip
curl -L -o data/external/thermal/suas_ir/PV_Fault_Classification_Dataset.zip \
  "https://zenodo.org/records/20860870/files/PV_Fault_Classification_Dataset.zip?download=1"

# 2. Verify. Expected values:
#    PVF-10  sha256 5bbedd95fd99b98198fcea84017c9243af8d4e8aeef307a3bd77200919195189
#    sUAS-IR md5    9f8a4dc88a5e1474cdd30697079286bf
sha256sum data/external/thermal/pvf10/PVF-10.zip
md5sum data/external/thermal/suas_ir/PV_Fault_Classification_Dataset.zip

# 3. Extract
python -m zipfile -e data/external/thermal/pvf10/PVF-10.zip data/external/thermal/pvf10/
python -m zipfile -e data/external/thermal/suas_ir/PV_Fault_Classification_Dataset.zip data/external/thermal/suas_ir/

# 4. Prepare (about 1 minute on CPU)
uv run solarsense-ml prepare-thermal \
  --pvf10-root data/external/thermal/pvf10/PVF-10/PVF_10_Ori \
  --suas-ir-root data/external/thermal/suas_ir/PV_Fault_Classification_Dataset \
  --out data/processed/thermal_fault

# 5. Check
uv run pytest ml/tests/test_thermal_data.py ml/tests/test_thermal_real_data.py
```

The run is deterministic. Running it twice gave byte-identical manifests, with these checksums (also written to `SHA256SUMS.txt`):

```
b21e683a002ba54522c45e5cfa7c066a14a765bcab1da1622ae690b61f93332e  pvf10_manifest.csv
27f4a8a32e1ab15390235ae15643fefd3795398d951ec205fa2164f9427717a9  suas_ir_manifest.csv
```

## 3. Method

### PVF-10

1. **Which version.** Only `PVF_10_Ori` is used: the original-size crops. The two resized versions are ignored, because one of them (`112x112`) uses a different train/test split.
2. **Labels come from folder names, not numeric prefixes.** The prefix is removed and the rest matched against the 10 names in `tasks/thermal_fault.py`, so `05hot cell` and `09hot cell` both become `hot_cell`. PVF-10 numbers its train and test folders differently, which is why the prefix can't be trusted.
   - An unknown folder name stops the run with an error.
   - So does a file that doesn't follow the `DJI_<time>_<frame>_T_<n>` naming.
3. **Groups are flight segments.** The capture time comes from the file name. Frames are sorted by time, and a new segment starts when more than 120 s pass without a frame. All crops of a frame, and any overlapping frames taken seconds apart, share one group.
   - The result is 1,236 frames in 287 segments.
   - Every class spans at least 25 segments.
4. **Duplicates.** Only byte-identical files count as duplicates. dHash, which Model 1 uses for near-duplicates, cannot tell thermal module crops apart (see the inspection report).
   - Model 1's duplicate rule is reused unchanged (`resolve_duplicates`): keep one copy; exclude every copy if the copies disagree on the class.
   - The real data has 7 duplicate pairs and no conflicts.
5. **Split.** Model 1's `assign_splits` is reused unchanged: StratifiedGroupKFold with seed 42, grouped by flight segment.
   - First, about 20% of the segments become the internal test set.
   - The rest are divided into 5 cross-validation folds.
   - PVF-10's own train/test assignment is kept only as a record (`source_split`), because 526 of its 554 test crops share a frame with its training crops.
6. **Checks** (`check_pvf10_split`). The run stops if any of these fail:
   - no flight segment, frame or image appears on both sides of a split;
   - every class is present in the test set and in every fold.

### sUAS-IR

- **Class mapping.** Each crop gets a PVF-10 label from the approved mapping, by folder name. The folder names `1`–`8` are defined in the Zenodo record.

| Folder | sUAS-IR class | PVF-10 label | Subset | Crops |
|---|---|---|---|---|
| 1 | Cell | hot_cell | direct | 249 |
| 2 | Multi-Cell | hot_cell | approximate | 96 |
| 3 | Open-Circuit Substring | substring_open_circuit | direct | 26 |
| 4 | Open-Circuit (module) | — | excluded: `no_pvf10_class` | 431 |
| 5 | Open-Circuit Multi-Substring | substring_open_circuit | approximate | 2 |
| 6 | Short-Circuit Substring | — | excluded: `ambiguous_label` | 15 |
| 7 | Short Circuit (module) | short_circuit_panel | direct | 21 |
| 8 | Normal | healthy_panel | direct | 2,835 |

- **Subsets.** Results will be reported for the `direct` subset (3,131 crops). The `approximate` subset (98 crops) is reported separately.
- **Split value.** Usable rows get the split value `external_test`. No sUAS-IR row can ever be `trainval` or `test`.
- **Duplicates.** These are compared on the sUAS-IR class, not on the mapped label. A crop filed under both Cell and Multi-Cell is therefore a labelling conflict, even though both map to `hot_cell`. The real data has none.

### Isolation

- **Between the datasets.** The run stops before writing anything if any image appears in both datasets.
- **The data is only read.** A test checks that the dataset folders are byte-for-byte unchanged after a run, and that the command writes nothing outside `--out`.
- **Model 1 is unaffected.** Model 5 writes to `data/processed/thermal_fault/`. The Model 5 task is not yet registered in `tasks/__init__.py`, so the API's `/health` and `/models` responses do not change. It will be registered when Model 5 is served.

## 4. Results

### PVF-10

- 5,579 crops, of which 5,572 are usable (7 duplicates excluded).
- The internal test set has 1,138 crops (20.4%).

| Class | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Test | Total |
|---|---|---|---|---|---|---|---|
| bottom_dirt | 55 | 47 | 49 | 63 | 92 | 71 | 377 |
| break | 21 | 21 | 20 | 20 | 23 | 26 | 131 |
| debris_cover | 66 | 65 | 66 | 66 | 65 | 82 | 410 |
| healthy_panel | 234 | 255 | 241 | 247 | 235 | 303 | 1,515 |
| hot_cell | 145 | 155 | 143 | 144 | 144 | 213 | 944 |
| junction_box_heat | 144 | 123 | 123 | 123 | 125 | 162 | 800 |
| shadow | 48 | 48 | 48 | 48 | 50 | 61 | 303 |
| short_circuit_panel | 25 | 135 | 58 | 23 | 98 | 88 | 427 |
| string_short_circuit | 12 | 10 | 12 | 12 | 12 | 13 | 71 |
| substring_open_circuit | 95 | 95 | 95 | 95 | 95 | 119 | 594 |
| **Total** | 845 | 954 | 855 | 841 | 939 | 1,138 | 5,572 |

`short_circuit_panel` is uneven across folds (23 to 135 crops). The class sits in only 25 segments, and one segment holds 28% of it. This is the price of keeping segments whole. Per-fold scores for this class will vary.

### sUAS-IR

3,675 crops:

| Group | Crops | Breakdown |
|---|---|---|
| External test, direct | 3,131 | Normal 2,835 · Cell 249 · Open-Circuit Substring 26 · Short Circuit 21 |
| External test, approximate | 98 | Multi-Cell 96 · Multi-Substring 2 |
| Excluded | 446 | Open-Circuit 431 · Short-Circuit Substring 15 |

## 5. Files

All files are in `data/processed/thermal_fault/`, which git ignores.

| File | Contents |
|---|---|
| `pvf10_manifest.csv` | One row per PVF-10 crop. Columns: `path` (relative to `PVF_10_Ori`), `label`, `source_split`, `frame`, `md5`, `width`, `height`, `dup_cluster`, `group_id` (flight segment), `is_representative`, `exclude_reason`, `split` (`trainval` / `test` / `excluded`), `fold` (0–4, or −1) |
| `suas_ir_manifest.csv` | One row per sUAS-IR crop. Columns: `path`, `source_class`, `source_name`, `label`, `subset` (`direct` / `approximate` / `excluded`), `md5`, `width`, `height`, `dup_cluster`, `is_representative`, `exclude_reason`, `split` (`external_test` / `excluded`) |
| `summary.json` | The counts above, the parameters (`segment_gap_s` 120, `test_fraction` 0.2, `folds` 5, `seed` 42), and each source's licence, citation and archive checksum |
| `SHA256SUMS.txt` | Checksums of both manifests. A test fails if either manifest is edited by hand. |

## 6. Code and tests

| File | What it does |
|---|---|
| `ml/src/solarsense_ml/tasks/thermal_fault.py` | The 10 classes |
| `ml/src/solarsense_ml/data/thermal.py` | Both manifest builders, flight segments, split checks, `prepare_thermal` |
| `ml/src/solarsense_ml/cli.py` | New `prepare-thermal` command |
| `ml/src/solarsense_ml/data/manifest.py` | Model 1's duplicate rule moved into `resolve_duplicates()`, with no change in behaviour |

**`ml/tests/test_thermal_data.py`: 21 tests on synthetic data.** The synthetic data copies the real traps:
- folder prefixes that differ between train and test;
- PVF-10 test crops sharing frames with train;
- a crop saved twice;
- the same crop on both sides of the official split;
- a crop filed under two classes;
- an unreadable file and a junk file;
- for sUAS-IR, a duplicate and a Cell / Multi-Cell copy.

The tests cover label mapping, duplicate handling, flight segments, split integrity, the checker catching a leak and a missing class, the approved sUAS-IR mapping, isolation of the dataset folders and Git, and the summary.

**`ml/tests/test_thermal_real_data.py`: 5 tests on the real manifests.** They skip on a fresh clone. They pin the counts above and check that:
- the split passes every check;
- no image is in both datasets;
- the manifests still match their checksums.

**`ml/tests/test_repo_hygiene.py`:** one new test that the thermal data, manifests, runs and models are all git-ignored.

**Full suite:** 107 tests pass (80 existing + 27 new).

## 7. Limitations

- **The internal test labels are PVF-10's own.** They were not hand-checked the way Model 1's gold set was.
- **No plant IDs.** PVF-10 has 8 plants but no plant IDs. Flight segments are the strictest groups we can build, but one plant flown on several dates can appear in several segments, so the internal test is not a test on unseen plants. sUAS-IR (a different site and country) provides that.
- **The 120 s gap is a judgement call.** It is longer than the few seconds between overlapping frames, and short enough to leave 287 groups.
- **Small classes.** `string_short_circuit` has 13 test crops. In sUAS-IR, Short Circuit has 21 and Open-Circuit Substring 26. Their confidence intervals will be wide.

## 8. Next step

Step 2:
1. Pre-register the evaluation protocol in `docs/model5/decisions.md`, before any training.
2. Add the thermal preprocessing: palette-to-intensity conversion (checked to be monotonic), per-crop normalisation, letterbox padding instead of a centre crop, rotations and flips, and low-resolution augmentation.
