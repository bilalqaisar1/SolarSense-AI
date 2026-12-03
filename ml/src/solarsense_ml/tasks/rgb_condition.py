"""Model 1 — RGB condition classifier: label set and user-facing text.

Each model in SolarSense AI is a *task* module like this one; the shared data, training,
evaluation and inference code takes these constants as inputs.
"""

TASK = "rgb_condition"

# dataset folder name -> canonical label (subfolders such as Bird-drop/New inherit the top folder)
CLASS_MAP: dict[str, str] = {
    "Bird-drop": "bird_drop",
    "Clean": "clean",
    "Dusty": "dusty",
    "Electrical-damage": "electrical_damage",
    "Physical-Damage": "physical_damage",
    "Snow-Covered": "snow_covered",
}

CLASS_NAMES: list[str] = sorted(CLASS_MAP.values())

DISPLAY_NAMES: dict[str, str] = {
    "bird_drop": "Bird droppings",
    "clean": "Clean",
    "dusty": "Dusty",
    "electrical_damage": "Visible electrical damage symptoms",
    "physical_damage": "Physical damage",
    "snow_covered": "Snow covered",
}

NOTES: list[str] = [
    "RGB photos only show visible symptoms. Electrical faults without visible marks "
    "(bypass diodes, hot cells, PID, micro-cracks) need thermal or EL imaging.",
]
