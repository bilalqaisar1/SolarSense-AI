# SolarSense AI: GPU training kit

This folder is a self-contained kit for training SolarSense AI Model 1 (EfficientNet-B0 RGB condition classifier) on this machine's NVIDIA GPU. The complete task is in **TRAINING_PROMPT.md**.

When the user asks you to start, train, run the kit, or similar, read TRAINING_PROMPT.md in full and carry it out from Step 1 to Step 10 without pausing between steps. The deliverable is `solarsense_model1_results_<stamp>.zip` in this folder.

Non-negotiable (full wording in TRAINING_PROMPT.md, "Hard rules"):
- Never edit `data/`, `dataset/`, the training config or `ml/src/`, except for the environment fallbacks that the prompt allows.
- The gold test set is used only by the pipeline's single final evaluation. Never tune, select or re-run because of gold numbers.
- Every number you report is copied from a file the run wrote. Never estimate or invent one.
- Never train on CPU. Never upload or share anything from this machine.
