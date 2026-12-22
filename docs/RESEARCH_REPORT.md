# SolarSense AI — Project Plan

*Multi-modal PV fault and thermal inspector · Research summary, 3 December 2026*

---

## 1. What we are building

SolarSense AI looks at images of solar panels, finds what is wrong with them, shows where the problem is, decides how serious it is, and tells the operator what to do next.

It works with three kinds of images, because each one sees different faults:

- **RGB photos** (normal camera or drone) see surface problems: dust, snow, bird droppings, broken glass, burn marks.
- **Thermal images** (infrared drone camera) see hidden electrical problems as heat: faulty bypass diodes, disconnected modules or strings, overheating cells.
- **EL images** (electroluminescence, taken in a lab or at night) see problems inside the cell: micro-cracks, dead cell areas, broken contacts.

Each image type has its own models, trained on real data of that type. Their results are combined into one **maintenance triage report** that follows the industry standard for PV thermal inspection, IEC TS 62446-3.

---

## 2. Why our current dataset is not enough on its own

The audit of `Faulty_solar_panel/` found:

- 885 RGB photos scraped from the web, in 6 folders (Bird-drop, Clean, Dusty, Electrical-damage, Physical-Damage, Snow-Covered).
- No thermal images and no box or mask annotations.
- About 20% duplicates, watermarks, and a few images that appear in two classes at once.

RGB photos can never show electrical faults that produce no visible mark. The IEA PVPS failure review states that "many changes in performance are invisible" in normal photos. So we bring in public thermal, EL and drone datasets. We keep our own dataset for the RGB part, cleaned and evaluated properly.

---

## 3. Features

These are all the features the finished system will have.

1. **Image intake and routing.** The user uploads an RGB photo, a thermal image, an EL image, or an RGB + thermal pair. The app sends each to the right branch.

2. **RGB condition classification.** Says whether the panel is Clean, Dusty, Bird-drop, Snow-Covered, Physical-Damage or "visible electrical damage symptoms", with a confidence score.

3. **RGB defect localization.** Draws boxes around bird droppings, cracks, broken glass and burn marks.

4. **Panel segmentation and coverage measurement.** Outlines each panel and measures what percentage of it is covered by snow, dust or droppings.

5. **Thermal panel detection.** Finds every individual module in a drone thermal image.

6. **Thermal fault classification.** Labels each detected module with its fault (hot cell, bypass diode fault, open circuit, short-circuited string, junction-box heating, shadow, debris, broken panel, or healthy). Also says whether the fault is repairable.

7. **Thermal severity grading.** Converts the temperature difference between a hot spot and its surroundings into the standard's three classes:
   - **CoA 1:** no action.
   - **CoA 2:** investigate and repair.
   - **CoA 3:** safety issue, act now.

8. **EL crack and defect analysis.** Scores each solar cell for defects, and optionally outlines cracks pixel by pixel.

9. **RGB + thermal fusion.** For paired images of the same panel, combines both views into one detector. This shows that fusion finds more faults than either view alone.

10. **Explainability heatmaps.** Grad-CAM heatmaps show which part of the image each model's decision was based on. This helps the user trust the result and helps us catch models cheating on watermarks.

11. **Triage engine.** Merges all findings into one list of faults, each with a location, severity, priority and recommended action.

12. **Evidence-by-modality panel.** Shows, for every fault type, which image types were checked. Faults that the provided images cannot reveal are marked "not assessable" instead of being silently marked "OK".

13. **Maintenance report.** An on-screen report card plus a downloadable JSON / Markdown report. An optional LLM can rewrite the structured result into plain English, but it never makes the decision itself.

14. **Batch mode.** Runs on a whole folder and produces a CSV ranking every panel by priority.

15. **Leak-free evaluation toolkit.** Removes duplicates across all datasets, makes group-aware splits, and runs tests on external datasets. This keeps reported accuracy honest.

16. **Drone-scale support.** Tiles large drone images into smaller pieces so small modules are not missed, and tests the models on solar farms they were not trained on.

---

## 4. Models we will train

Seven models, each with one clear job. All of them fit on a free Colab or Kaggle GPU.

### Model 1 — RGB condition classifier

- **Purpose:** Feature 2, deciding the panel's overall condition.
- **Architecture:** EfficientNet-B0 or ConvNeXt-Tiny, pretrained on ImageNet and fine-tuned. Baseline to compare against: a frozen DINOv2 feature extractor with a linear classifier.
- **Data:** our 885 photos after removing duplicates (about 700 unique images).
- **Output:** probabilities for the 6 classes.
- **How it's tested:** group-aware cross-validation, plus our hand-checked gold test set.
- **Update (22 Dec 2026):** the experiments reversed this plan. The frozen DINOv2 + linear classifier beat the fine-tuned EfficientNet-B0 on group cross-validation, so DINOv2 is now the served Model 1 and EfficientNet-B0 is kept as a fallback. See [model1/decisions.md](model1/decisions.md) and the experiment records in [model1/experiments/](model1/experiments/).

### Model 2 — RGB defect detector

- **Purpose:** Feature 3, putting boxes around visible defects.
- **Architecture:** YOLO11 (nano or small), starting from the public MIT-licensed `4keles/solar-panel-od` weights.
- **Data:** our photos with boxes. First they are auto-labelled by Grounded-SAM / SAM 3 using text prompts like "bird droppings" or "shattered glass", then quickly reviewed by us. A small model trained on the reviewed set labels the rest.
- **Output:** boxes for bird droppings, cracks / broken glass and burn marks.
- **How it's tested:** mAP on the gold test set, which is labelled by hand. Auto-labels are never used for testing.

### Model 3 — Panel segmentation model

- **Purpose:** Feature 4, outlining panels so coverage can be measured.
- **Architecture:** YOLO11n-seg.
- **Data:** the PVIS-10K drone dataset (63,632 labelled modules), the CVUT close-up panel masks, and SAM 2 masks on our own photos that we correct by hand.
- **Output:** a mask for each panel.
- **How it's tested:** IoU on our gold set. Testing a drone-trained model on close-up photos also tells us how well it generalizes.
- **No training needed for coverage itself:** inside each panel mask, snow, dust and droppings are separated by simple thresholding (Otsu's method). A published pipeline measured snow coverage this way with about 1% error.

### Model 4 — Thermal panel detector

- **Purpose:** Feature 5, finding each module in a thermal drone image.
- **Architecture:** YOLO11n.
- **Data:** the CERTH thermal dataset (26,678 panel boxes, DJI Mavic 3T, CC BY 4.0).
- **Output:** a box for each module, which is then cropped and passed to Model 5.

### Model 5 — Thermal fault classifier

- **Purpose:** Feature 6, naming the fault in each module crop.
- **Architecture:** EfficientNet-B0 or ResNet-50, with a small ViT as a comparison.
- **Data:** PVF-10 for training (5,579 drone crops from 8 solar plants, 10 classes). InfraredSolarModules (20,000 crops, 12 classes) as a second benchmark.
- **Output:** fault class, confidence, and a repairable / not-repairable flag.
- **How it's tested:** on the sUAS-IR dataset from the USA. It is a different site and camera, so it measures real generalization.
- **Reference results:** published papers reach about 93–94% on PVF-10 and about 73–84% on the 12-class InfraredSolarModules task.

### Model 6 — EL defect model

- **Purpose:** Feature 8, finding faults that neither RGB nor thermal can see.
- **Architecture:** ResNet-18 or EfficientNet-B0 classifier. Optional DeepLabv3+ for crack masks.
- **Data:** ELPV (2,624 cell images; installs with `pip install elpv-dataset`). Optionally the Pratt / SCDD pixel masks for segmentation.
- **Output:** a defect probability per cell, plus an optional crack mask.
- **Reference result:** about 88% accuracy in the original ELPV paper.

### Model 7 — RGB + thermal fusion detector

- **Purpose:** Feature 9, proving that combining both views beats either one alone.
- **Architecture:** YOLO11n with a 4-channel input (R, G, B + thermal) for early fusion. Compared against two separate detectors whose outputs are merged (late fusion). Optional: the dual-stream DEYOLO model.
- **Data:** DD-LIVM (MobiCom 2025), the only public paired RGB + thermal solar dataset with defect labels. Its downloadable sample covers 2 sites; the full 7,078 pairs are available on request. Optionally, a few pairs we capture ourselves with a phone thermal camera.
- **Output:** defect boxes on the paired image.
- **How it's tested:** a comparison of RGB-only vs thermal-only vs early fusion vs late fusion. Published work shows fusion adds about +1 to +3 mAP over thermal alone, so we expect a modest, honest gain.

### Parts that are rules, not trained models

- **Coverage measurement:** Otsu threshold inside the panel mask.
- **Severity grading:**
  - Coverage bands for soiling and snow.
  - IEC CoA classes for thermal faults. The temperature thresholds (under 10 °C, 10–20 °C, over 20 °C) follow common industry practice and can be changed, because the standard itself gives none.
- **Triage rules:**
  - Fault type + severity → priority and action.
  - Physical damage and burn marks are always high priority, for safety.
- **Grad-CAM heatmaps and the duplicate-removal tool.**

---

## 5. Datasets we will use

**Our own data**

- **Faulty_solar_panel** (885 RGB photos). Main data for the RGB branch after cleaning. Its Kaggle licence is "Unknown", so we use it for coursework only and do not redistribute it.

**Thermal**

- **PVF-10.** Main thermal training set. Free for non-commercial research.
- **InfraredSolarModules** (Raptor Maps). Thermal benchmark. MIT licence.
- **sUAS-IR** (Zenodo). External thermal test set. CC BY 4.0.
- **CERTH** (Zenodo). Thermal panel boxes. CC BY 4.0.
- **Catanzaro sample** (Mendeley). A few radiometric thermal images (they store real temperatures). Used to demonstrate true temperature-based severity. CC BY 4.0.

**Paired and EL**

- **DD-LIVM.** Paired RGB + thermal, used for fusion. Sample is public (MIT per its README); full set on request.
- **ELPV.** EL cell images. Non-commercial (CC BY-NC-SA).
- **PVEL-AD.** Optional EL boxes. Needs a signed request form from a university email.

**Panel masks**

- **PVIS-10K** and **CVUT PVsegmentation.** Panel masks. CC BY 4.0.

**Datasets we will avoid as test data:**

- Roboflow's `solarpanel-ggmtm` and a 14,999-image Hugging Face copy. They very likely contain our own images, which would leak test data into training.
- PVMD. Its 350 hotspot images turned out to be near-duplicates of each other.

---

## 6. How we keep results honest

Many published results on our exact dataset are inflated because duplicate images end up in both training and test sets. We will avoid that:

1. **Remove duplicates first,** across all datasets together:
   - Exact copies by file hash.
   - Near-copies by perceptual hash and image embeddings.
2. **Split by group, not by image,** so copies and resized versions of the same photo never cross between training and testing. For drone data, split by solar plant.
3. **Augment only after splitting.**
4. **Report three numbers** and explain the gap between them:
   - a naive random-split score;
   - a proper group-split score with confidence intervals;
   - the score on an external dataset.
5. **Check for cheating.** Use heatmaps to see if the model looks at watermarks, and retrain with watermarks masked. Also test whether a model can guess which dataset an image came from; if it can, sources and labels are tangled.
6. **Hand-check a gold test set** of 150–250 of our photos. All localization scores come from this set only.

---

## 7. What the finished solution looks like

### Starting it

The system is a web app: a **FastAPI** backend serves the models and a **Next.js (React)** frontend runs in the browser. On a laptop:

```
uv run uvicorn app.main:app --app-dir backend     # API on http://localhost:8000
cd frontend && npm run dev                         # app on http://localhost:3000
```

Inference runs on a normal laptop CPU; a GPU is only needed for training, which we do on Google Colab. Setup details are in the README.

### The screens

The app has five tabs:

- **Inspect Photo**: upload an RGB photo of a panel.
- **Inspect Thermal**: upload a drone thermal image.
- **Inspect EL**: upload an electroluminescence image of a cell or module.
- **Paired RGB + Thermal**: upload both views of the same scene.
- **Batch**: point to a folder and get a ranked CSV of all panels.

*The numbers in these examples are illustrative, not measured results.*

### Example 1 — a rooftop photo

You upload a phone photo of a dirty rooftop panel. Within a few seconds you see:

- **Condition:** Bird-drop, 91% confidence.
- **Boxes** drawn around each dropping, and a **heatmap** showing the model looked at the droppings, not the background.
- **Panel outline** and coverage: *14% of panel area covered.*
- **Severity:** Medium. **Action:** "Schedule cleaning within 2 weeks."
- **Evidence panel:**
  - Surface condition: checked (RGB).
  - Hot spots under droppings: *not assessable, no thermal image provided.*
  - Suggestion: "Run a thermal scan to rule out hot spots."

### Example 2 — a drone thermal image of a solar farm

You upload a thermal frame showing 40 modules.

- Every module gets a box. 38 are green (healthy).
- **Module 12:** *Bypass diode fault, one third of the module warm.* Temperature rise about 14 °C → **CoA 2**, priority Medium, repairable. Action: "Inspect junction box and replace bypass diode."
- **Module 27:** *Hot cell, temperature rise about 23 °C* → **CoA 3**, priority High. Action: "Prompt inspection; possible fire risk."
- A note reminds you that the inspection standard expects sunlight above 600 W/m² for reliable thermal readings.

### Example 3 — a paired RGB + thermal image

The app shows both images side by side with fused detections. It explains which defects were found only by thermal (hidden hot spots), only by RGB (surface soiling), or by both.

### What you get out

- An **on-screen report card** for each image.
- A downloadable **JSON / Markdown report** listing every fault with location, severity, priority and action.
- In batch mode, a **CSV** of all panels sorted from most to least urgent, ready to hand to a maintenance team.

There is also a command-line version for scripting:

```
python inspect.py --rgb roof.jpg --thermal roof_ir.jpg --out report.json
```

---

## 8. Timeline (12 weeks)

- **Week 1:**
  - Send data requests (PVEL-AD form, full DD-LIVM set).
  - Download the main datasets and check their licences.
  - Optionally order a phone thermal camera (InfiRay P2 Pro, about $250–300).
- **Weeks 1–2:** Remove duplicates across all data, build group splits, and freeze the external test sets.
- **Weeks 2–3:** Model 1 (RGB classifier) with the honest-evaluation protocol and heatmap checks.
- **Weeks 2–4:** Hand-label the gold test set.
- **Weeks 3–5:** Models 4 and 5 (thermal panel detector and fault classifier), with external testing.
- **Weeks 5–6:** Model 6 (EL).
- **Weeks 5–7:** Models 2 and 3 (RGB defect detector, panel segmentation) and coverage-based severity.
- **Weeks 7–8:** Model 7 (fusion) on DD-LIVM.
- **Weeks 8–9:** Drone generalization tests (cross-site, close-up to aerial, tiling).
- **Weeks 9–10:** Triage engine, report generation, and the web app screens.
- **Weeks 11–12:** Error analysis, write-up, presentation, buffer.

**If time runs short, drop features in this order:** fusion → EL crack masks → RGB drone testing.

---

## 9. Honest limits

- **Fusion is shown on a small sample.** It uses the DD-LIVM sample with the dataset authors' approximate alignment, unless the full set arrives.
- **Temperature severity is mostly estimated.** Most public thermal images store colours, not temperatures, so severity is estimated from relative brightness. True temperature readings are shown only on the radiometric sample.
- **No public drone RGB dataset has fault labels,** so RGB results on solar farms cannot be fully measured.
- **EL data comes from labs and factories.** It shows what EL can detect, not a drone capability.
- **Licences:**
  - Several datasets are for non-commercial research only. That is fine for this project, but the system cannot be sold as-is.
  - Our own Kaggle data has an unknown licence.

---

## 10. Key sources

- IEA-PVPS T13-01:2014, *Review of Failures of PV Modules*, and T13-10:2018, *Review on IR and EL Imaging for PV Field Applications*. These are the basis for which modality sees which fault.
- IEC TS 62446-3:2017, *Outdoor infrared thermography of PV modules and plants*. Source of the CoA 1/2/3 severity classes.
- PVF-10: https://github.com/wangbobby1026/PVF-Dataset
- InfraredSolarModules: https://github.com/RaptorMaps/InfraredSolarModules
- sUAS-IR fault dataset: https://zenodo.org/records/20860870
- CERTH thermal panels: https://zenodo.org/records/16420123
- Catanzaro radiometric sample: https://data.mendeley.com/datasets/5jkd8b3zh5/1
- DD-LIVM paper: https://hyanhu.github.io/files/DD-LIVM.pdf
- DD-LIVM sample data: https://drive.google.com/drive/folders/1-EMVcw5exQqCqP5eeL8RqvrUreGYwHWE
- ELPV: https://github.com/zae-bayern/elpv-dataset
- PVEL-AD: https://github.com/binyisu/PVEL-AD
- Pratt EL masks: https://github.com/TheMakiran/BenchmarkELimages
- PVIS-10K: https://arxiv.org/abs/2611.13892
- CVUT PV segmentation: https://imr.ciirc.cvut.cz/Datasets/PVsegmentation
- RFE-YOLO (fusion gains on paired data): https://pmc.ncbi.nlm.nih.gov/articles/PMC12609231/
- Cross-plant domain shift (Bommes et al.): https://arxiv.org/abs/2112.02922
- SolarFCD (duplicates in public PV data): https://arxiv.org/abs/2604.23662
- HybridSolarNet (results on our dataset without deduplication): https://arxiv.org/html/2601.02928v1
- Starter YOLO weights: https://huggingface.co/4keles/solar-panel-od
- SAHI tiling: https://github.com/obss/sahi
- Our dataset's Kaggle page: https://www.kaggle.com/datasets/pythonafroz/solar-panel-images
