# Task: train SolarSense AI Model 1 on this machine's NVIDIA GPU and package the results

You are Claude Code, working in this folder (the "kit root": the folder that contains this file). Work through every step below in order, without waiting for the user between steps. Ask the user only when the instructions tell you to, or when you are blocked. When you finish, the user should have **one results zip** to carry back to their main laptop.

## What this is

SolarSense AI classifies RGB photos of solar panels into 6 conditions: `clean, dusty, bird_drop, snow_covered, electrical_damage, physical_damage`. This kit fine-tunes the Model 1 CNN candidate, an ImageNet-pretrained **EfficientNet-B0** (timm). It is experiment E1 in `docs/model1/`; since ADR-002 the served Model 1 is a frozen DINOv2 probe that trains on CPU, and this CNN is kept as the fallback. The code, the prepared splits and the images are all in this folder. The main laptop has no CUDA GPU (a CPU run takes over 2 hours), so the training runs here. The trained model is then deployed back on the main laptop, on CPU.

```
kit root/
  TRAINING_PROMPT.md        this file
  CLAUDE.md, START_HERE.md
  SHA256SUMS_data.txt       checksums of the prepared split files
  ml/                       Python package `solarsense_ml` (pyproject.toml, src/, configs/)
  data/processed/rgb_condition/
    manifest.csv            every image: label, duplicate group, split (trainval / test), CV fold
    gold_review.csv         the hand-reviewed GOLD TEST SET (176 images)
  dataset/                  the images (paths in manifest.csv are relative to this folder)
```

One command, `train --mode all`, runs the whole pipeline. It does a leak-free group 5-fold CV on trainval, then a naive random split (a deliberately leaky number, kept for contrast), then a final fit on all of trainval. Its last step is a single evaluation on the gold test set, with 95% bootstrap CIs, a confusion matrix and Grad-CAM. Separately, a frozen **DINOv2 + logistic regression** probe gives a no-fine-tuning baseline.

## Hard rules (these override everything else)

1. **Gold test set integrity.** `gold_review.csv` may only be used by the pipeline's own final evaluation step (and by the DINOv2 baseline's gold evaluation). Never train on it or tune with it. Never pick a model, epoch count or setting by looking at gold numbers. Never re-run training because a gold number looks bad.
2. **Run the real experiment exactly once.** If a run crashes partway, fix only the cause of the crash (see rule 4) and run the whole pipeline again from the start. Report every crash and re-run in the report.
3. **Change nothing about the method.** Do not edit anything in `data/` or `dataset/`, the config `ml/configs/rgb_condition/efficientnet_b0.yaml`, or the source in `ml/src/`. That covers the architecture, hyperparameters, seed, epochs, splits, labels, metrics and evaluation. Do not pass `--epochs` to the real run.
4. **The only allowed fixes** are for environment problems on this machine:
   - **DataLoader worker crash on Windows** (errors mentioning workers, pickling, `spawn`, or `BrokenPipe`): copy the config to `ml/configs/rgb_condition/efficientnet_b0_workers0.yaml` and change *only* `num_workers: 2` to `num_workers: 0`. Use that copy for the run.
   - **Package or version problems:** install a different package version. Do not edit the code.
   - **Anything else** that would require editing `ml/src/`: stop and do the "If you are blocked" section instead. Record any fix you make in `code_changes.md`: what failed, the exact error line, and what you changed.
5. **No fabrication.** Every number in the report must be copied from a file the run wrote (JSON, log). Never estimate, round-trip or "fill in" a number. If a number does not exist, write "not produced" and explain why.
6. **Never train on CPU.** If CUDA does not work, stop and report. Avoiding a CPU run is the whole point of this machine.
7. **Nothing leaves this machine.** Do not upload, push, e-mail or share anything. You may download only Python packages (PyPI and download.pytorch.org) and the pretrained weights that timm fetches from Hugging Face.
8. **Never delete or modify** `dataset/` or `data/`.

## Shell notes

The commands below are written for **Bash** (Git Bash on Windows) and run from the kit root. Use forward slashes. On Windows the venv's Python is `.venv/Scripts/python`; on Linux it is `.venv/bin/python`. Below, `PY` stands for whichever applies. Use `python -u` (unbuffered) for long runs so the log fills live.

## Step 1: Record the environment

Create `environment.txt` in the kit root containing:
- the full output of `nvidia-smi`
- the OS name and version, CPU model, total RAM and free disk space on this drive
- the outputs of `python --version` and `uv --version`, if present

Read the **driver version** and the **"CUDA Version"** from the `nvidia-smi` header; you need the CUDA version in Step 3. If `nvidia-smi` fails, stop: the NVIDIA driver is missing. Tell the user to install the latest NVIDIA driver for the RTX 3070, then restart.

Note the start time; the report needs wall-clock timings for each stage.

## Step 2: Check the kit is complete

Run this from the kit root with any Python 3:

```python
import csv, hashlib, pathlib
for line in pathlib.Path("SHA256SUMS_data.txt").read_text().splitlines():
    digest, rel = line.split("  ", 1)
    ok = hashlib.sha256(pathlib.Path(rel).read_bytes()).hexdigest() == digest
    print("OK  " if ok else "BAD ", rel)
rows = list(csv.DictReader(open("data/processed/rgb_condition/manifest.csv", encoding="utf-8")))
missing = [r["path"] for r in rows if not (pathlib.Path("dataset") / r["path"]).is_file()]
print(len(rows), "manifest rows;", len(missing), "missing images", missing[:5])
gold = list(csv.DictReader(open("data/processed/rgb_condition/gold_review.csv", encoding="utf-8")))
print(len(gold), "gold rows")
```

Expected: every line `OK`, `885 manifest rows; 0 missing images`, and `176 gold rows`. If anything differs, stop. The zip was damaged or extracted incompletely, so ask the user to extract it again. Copy this output into the report.

## Step 3: Set up Python with CUDA PyTorch

1. **Create a virtual environment** in `.venv` with Python 3.12 (3.11 is also fine):
   - If `uv` is available: `uv venv --python 3.12 .venv`.
   - Otherwise: `py -3.12 -m venv .venv` (Windows) or `python3.12 -m venv .venv`.
   - If no suitable Python exists, ask the user to install Python 3.12 from python.org. Do not download installers yourself.
2. **Install PyTorch with CUDA first.** The plain PyPI torch for Windows is CPU-only, so install `torch` and `torchvision` together from the PyTorch index:

   ```bash
   uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cuXYZ
   ```

   (uv installs into `./.venv` automatically.) Without uv, run `PY -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cuXYZ`.
   - For `cuXYZ`, use the newest CUDA build that PyTorch publishes and that is **not higher** than the driver's "CUDA Version" from Step 1. Check https://pytorch.org/get-started/locally/ for the current list (for example cu128, cu126 or cu118).
   - The RTX 3070 works with any of them.
3. **Install the project:** `uv pip install -e ./ml` (or `PY -m pip install -e ./ml`). This must not replace torch. Afterwards torch must still report a `+cuXYZ` version.
4. **Verify CUDA:**

   ```bash
   PY -c "import torch, torchvision, timm; print(torch.__version__, torchvision.__version__, timm.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```

   This must print `True` and the RTX 3070's name. If it prints `False`, fix the install. A common cause is a CPU wheel that got installed; uninstall it and reinstall from the CUDA index. Do not continue on CPU.
5. **Append to `environment.txt`:** the line printed above and `PY -m pip freeze`.

## Step 4: Smoke test (throwaway, about 15 minutes)

This proves the CUDA, mixed-precision, DataLoader-worker and evaluation code paths work end to end before the real run. It writes only to `_smoke/`.

```bash
PY -u -m solarsense_ml train --mode all --epochs 1 --device cuda \
  --config ml/configs/rgb_condition/efficientnet_b0.yaml \
  --manifest data/processed/rgb_condition/manifest.csv \
  --gold data/processed/rgb_condition/gold_review.csv \
  --data-root dataset --out _smoke/run --models-dir _smoke/models 2>&1 | tee _smoke.log
```

- It must finish without a traceback and print `device=cuda`. If it crashes, apply rule 4 and repeat the smoke test.
- **Its numbers are meaningless** (1 epoch). Do not read them, report them or act on them. Once it succeeds, delete `_smoke/` and `_smoke.log`.
- Note in the report that the smoke test passed and how long it took.

## Step 5: The real training run (one time only)

Set `STAMP=$(date +%Y%m%d-%H%M)` once and reuse that value in Steps 5–8.

```bash
mkdir -p runs/rgb_condition/$STAMP-efficientnet_b0
PY -u -m solarsense_ml train --mode all --device cuda \
  --config ml/configs/rgb_condition/efficientnet_b0.yaml \
  --manifest data/processed/rgb_condition/manifest.csv \
  --gold data/processed/rgb_condition/gold_review.csv \
  --data-root dataset \
  --out runs/rgb_condition/$STAMP-efficientnet_b0 \
  --models-dir models 2>&1 | tee runs/rgb_condition/$STAMP-efficientnet_b0/train.log
```

(If you used the `num_workers: 0` fallback, pass `--config ml/configs/rgb_condition/efficientnet_b0_workers0.yaml` instead.)

- Expect roughly **2 hours** on an RTX 3070 laptop (image loading is the bottleneck). That is longer than one tool call may run, so **start it in the background** and check the tail of `train.log` every few minutes until the process exits. Never start a second copy while it runs.
- It ends by printing a `=== Results (macro-F1) ===` block and an `artifact:` path. It writes:
  - `runs/rgb_condition/$STAMP-efficientnet_b0/`, containing `train.log`, `cv_metrics.json`, `naive_metrics.json`, `summary.json`, and `gold_test/` with `metrics.json`, `confusion_matrix.png` and `gradcam_examples.png`
  - `models/rgb_condition/<VERSION>/`, containing `weights.pt` and `model_card.json`

## Step 6: DINOv2 baseline (about 2–5 minutes, downloads ~90 MB of weights)

```bash
mkdir -p runs/rgb_condition/$STAMP-dinov2
PY -u -m solarsense_ml baseline-dinov2 --device cuda \
  --manifest data/processed/rgb_condition/manifest.csv \
  --gold data/processed/rgb_condition/gold_review.csv \
  --data-root dataset --out runs/rgb_condition/$STAMP-dinov2 2>&1 | tee runs/rgb_condition/$STAMP-dinov2/baseline.log
```

It writes `dinov2_probe.json`. This baseline is only for comparison; nothing is selected with it. If it fails for a reason that is not covered by rule 4 (for example, the weights cannot be downloaded), record that in the report and continue. Do not let it block the deliverable.

## Step 7: Sanity checks

1. Every file listed in Step 5 exists.
2. `model_card.json` contains `metrics.group_cv.mean.macro_f1`, `metrics.naive_random_split` and `metrics.test`. The main laptop picks which model to serve using the group-CV score.
3. **The model loads and predicts on CPU**, which is how the main laptop will serve it:

   ```bash
   PY -c "
   import csv, pathlib, sys
   from PIL import Image
   from solarsense_ml.inference.classifier import ImageClassifier
   art = sorted(pathlib.Path('models/rgb_condition').glob('*/weights.pt'))[-1].parent
   row = next(r for r in csv.DictReader(open('data/processed/rgb_condition/manifest.csv', encoding='utf-8')) if r['split'] == 'trainval')
   res = ImageClassifier.from_artifact(art, device='cpu').predict(Image.open(pathlib.Path('dataset') / row['path']))
   print(art.name, row['path'], row['label'], '->', res)
   "
   ```

   It must print a prediction without an error. Correctness does not matter here: this is a load check on a trainval image, not an evaluation.
4. Look at `confusion_matrix.png` and `gradcam_examples.png` and confirm they render. Mention anything clearly broken, such as blank images.

## Step 8: Write `TRAINING_REPORT.md` (kit root)

Copy every number from the JSON files and give metrics to 3 decimals. Use these sections:

1. **Summary.** 3–5 sentences: what was trained, on what hardware, how long it took, and the headline gold-test macro-F1 with its 95% CI.
2. **Headline results** (a table with accuracy and macro-F1 columns):
   - naive random split (leaky, contrast only), from `summary.json` → `naive_random_split`
   - group 5-fold CV mean ± std (leak-free, the selection metric), from `summary.json` → `group_cv`
   - gold test (n, value and 95% CI), from `summary.json` → `gold_test`
   - the DINOv2 probe's group CV and gold test, from `dinov2_probe.json`
3. **Gold test per class.** Precision, recall, F1 and support for each class, from `gold_test/metrics.json` → `per_class`. Add the confusion matrix as a table (rows = true, columns = predicted, in the class order from `model_card.json` → `class_names`) and link `confusion_matrix.png` and `gradcam_examples.png` by relative path.
4. **Cross-validation detail.** Per fold: accuracy, macro-F1 and `best_epoch` (from `cv_metrics.json`). Also give `final_epochs` from `summary.json`.
5. **Model artifact.** The version folder name, the size and SHA256 of `weights.pt`, and the backbone and image size from `model_card.json`.
6. **Data provenance.** The output of Step 2: SHA256 of `manifest.csv` and `gold_review.csv` and whether they match `SHA256SUMS_data.txt`, plus the row counts.
7. **Environment and timings.** GPU, driver, CUDA build of torch, and versions of torch, torchvision and timm. Wall-clock time for setup, the smoke test, the real run and the baseline.
8. **Deviations and incidents.** Every crash, retry, fallback and package workaround. Write "None" if there were none.
9. **Caveats.** Include these exactly:
   - "The gold set was used once, after training, by the pipeline's evaluation step; no setting was chosen using it."
   - "17 of the 176 gold labels are flagged UNCERTAIN in gold_review.csv pending a manual check, so gold-test numbers may shift slightly after that review."
   - "Grad-CAM shows where the model looked, not proof of correct reasoning."
10. **Observations.** Facts only, read from the numbers: the gap between the naive and group-CV scores, the weakest and strongest classes, the largest confusions, and EfficientNet against DINOv2. No speculation beyond the data.

## Step 9: Package the deliverable

Create `solarsense_model1_results_$STAMP.zip` in the kit root with Python's `zipfile` (deflate). It mirrors the main repo's layout so it can be extracted straight into the repo:

```
models/rgb_condition/<VERSION>/weights.pt
models/rgb_condition/<VERSION>/model_card.json
runs/rgb_condition/<STAMP>-efficientnet_b0/...   (everything in it)
runs/rgb_condition/<STAMP>-dinov2/...            (everything in it, if produced)
TRAINING_REPORT.md
environment.txt
code_changes.md                                  (only if rule 4 was used)
ml/configs/rgb_condition/efficientnet_b0_workers0.yaml   (only if that fallback was used)
SHA256SUMS.txt                                   (SHA256 of every other file in the zip, relative paths)
```

- **Never include** `dataset/`, `data/`, `.venv/`, `_smoke/`, any other zip, or caches.
- Afterwards, reopen the zip, run `testzip()` (it must return `None`), list its contents and print its size. It should be roughly 15–40 MB.

## Step 10: Final message to the user

Keep it short:
- the full path of the results zip and its size
- the headline numbers (group-CV macro-F1 mean ± std, and gold-test macro-F1 with its 95% CI), plus the DINOv2 baseline
- any deviations or incidents
- next step: "Copy this zip to your main laptop, put it in the SolarSense AI repo root, and ask Claude there to install the Model 1 results zip and finish deployment."

## If you are blocked

Do not improvise around the hard rules. Write `TRAINING_REPORT.md` with the status **BLOCKED**, the exact step, the full error text and what you tried. Still package whatever exists: logs, `environment.txt`, `code_changes.md` and any partial `runs/`. Put it in `solarsense_model1_results_$STAMP_BLOCKED.zip` and tell the user what they need to do.
