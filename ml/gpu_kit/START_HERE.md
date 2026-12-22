# Train SolarSense Model 1 on the RTX laptop

Claude Code does the work; you start it and approve its commands. It takes about 2.5 hours in total, including downloads; the first run on an RTX 3070 laptop took that long.

## Before you start (on the RTX 3070 laptop)

- **NVIDIA driver:** run `nvidia-smi` in a terminal. It should list the RTX 3070. If it doesn't, install the latest driver from nvidia.com and restart.
- **Claude Code** must be installed and logged in, plus **Git for Windows**, which Claude Code uses for its shell.
- **Internet:** CUDA PyTorch is about a 3 GB download.
- **About 10 GB free disk.**
- **Power:** plug in the charger and stop the laptop from sleeping during the run (Settings → System → Power → Screen and sleep → Never while plugged in). Sleep kills the training.

## Run it

1. Extract the zip to a short path outside OneDrive, for example `C:\solarsense_kit\`. You get `C:\solarsense_kit\solarsense\`.
2. Open a terminal in that `solarsense` folder and start Claude:
   ```
   cd C:\solarsense_kit\solarsense
   claude
   ```
3. Type:
   > Read TRAINING_PROMPT.md and carry out every step in it.
4. Approve the commands it asks to run. Choosing "don't ask again" for `python`, `uv` and `pip` lets it work unattended.

## What you get

`solarsense_model1_results_<date-time>.zip` (about 15–40 MB) in the same `solarsense` folder. It contains:
- the trained model
- all metrics, plots and logs
- `TRAINING_REPORT.md`, with the real results

## Bring it back

1. Copy that zip to your main laptop (USB or Google Drive).
2. Put it in the `SolarSense AI` repo folder.
3. Ask Claude there: "Install the Model 1 results zip and finish deployment."

Claude on the main laptop then installs the model and tests the website with it.
