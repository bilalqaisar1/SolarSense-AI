# Trained models: where they are and how to get them

Model weights are not in git: at 15–90 MB each they would bloat the history of every clone (GitHub warns above 50 MB per file). Each trained model is a zip attached to the GitHub release **[`models-v1`](https://github.com/bilalqaisar1/SolarSense-AI/releases/tag/models-v1)**. [models/models.json](../models/models.json) lists them with their size and SHA-256.

## Install after cloning

```bash
uv sync
uv run python scripts/download_models.py                 # all models
uv run python scripts/download_models.py --task thermal_fault
```

- The script uses only the Python standard library.
- It downloads each zip, checks its SHA-256 against `models/models.json`, and refuses entries outside `<task>/<version>/`.
- It then unpacks to `models/<task>/<version>/{weights.pt, model_card.json}` and skips models that are already installed.

The API loads whatever is in `models/` at startup; see the [README](../README.md#6-run-the-app).

**Manual install:** download a zip from the release page and unzip it into `models/`. Each zip already contains the `<task>/<version>/` folders.

## Published models

| Model | Version (folder) | Role | Backbone | Zip size | SHA-256 of the zip |
|---|---|---|---|---|---|
| 1: RGB condition | `20261222-2214-dinov2_probe` | Served | DINOv2 ViT-S/14 + linear head | 80.4 MB | `ca7d36b2c40ef80cdbd3d1c6f645104d23d102a210b5954d90a15bf1d93f32a3` |
| 1: RGB condition | `20261222-2104-efficientnet_b0` | Fallback | EfficientNet-B0, fine-tuned | 15.1 MB | `2ea3dd698adf64928f8792a37c146e6d324f604fb15a166c60800820766dc14e` |
| 5: Thermal fault | `20261223-1913-dinov2_thermal_probe` | Served | DINOv2 ViT-S/14 + linear head | 80.4 MB | `c1814e926148d883bb4c51b731eb4970ef6f4a8d1d580b064641b7a3041818cd` |

When a task has several versions, the API serves the one with the best group cross-validation score in its `model_card.json`. That is why the EfficientNet fallback is installed but not served. To pin a version, set `SOLARSENSE_<TASK>_VERSION`, for example `SOLARSENSE_THERMAL_FAULT_VERSION`, in `backend/.env`.

Each `model_card.json` records the classes, preprocessing, training settings, the manifest checksums of the training data and every reported metric. Results: [Model 1](model1/README.md), [Model 5](model5/README.md#results).

## Licences and terms of use

The weights contain no images, but they inherit the terms of the data they were trained on.

- **Model 5 (`thermal_fault`):**
  - Trained on **PVF-10**, which is free for **non-commercial research only**.
  - Commercial use needs a prior written licence from the PVF-10 rights holders. That includes deploying these weights in a commercial product or service, and benchmarking or fine-tuning them for commercial software.
  - Work that uses the model must cite: Wang, B. et al. (2024). PVF-10: A high-resolution unmanned aerial vehicle thermal infrared image dataset for fine-grained photovoltaic fault classification. *Applied Energy* 376, 124187. https://doi.org/10.1016/j.apenergy.2024.124187.
  - sUAS-IR (Schaefer 2026, CC BY 4.0, https://doi.org/10.5281/zenodo.20860870) was used only as an external test set.
- **Model 1 (`rgb_condition`):**
  - Trained on the Kaggle dataset `pythonafroz/solar-panel-images`, whose licence is listed as *Unknown*.
  - The weights are shared for coursework and research only, and the images are never redistributed.
- **Backbones:** DINOv2 (Meta) weights are Apache 2.0 and are loaded through timm. The EfficientNet-B0 starting weights come from timm's ImageNet checkpoint.

## Publishing a new model

1. Train it into `models/<task>/<version>/`.
2. Zip the folder so that the archive contains `<task>/<version>/weights.pt` and `<task>/<version>/model_card.json`.
3. Attach the zip to a release: `gh release upload <tag> <zip>`, or create a new tag.
4. Add an entry to `models/models.json` with the task, version, file name, size and SHA-256 (`sha256sum <zip>`), and the licence note.
5. Commit `models/models.json`. Never commit weights or dataset files.
