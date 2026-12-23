"""Model 5 — thermal fault classifier: the 10 PVF-10 classes and user-facing text."""

TASK = "thermal_fault"

# PVF-10 class folder name, numeric prefix removed and lower-cased -> canonical label.
# The prefixes differ between PVF-10's train/ and test/ folders, so only the name identifies the class.
CLASS_MAP: dict[str, str] = {
    "bottom dirt": "bottom_dirt",
    "break": "break",
    "debris cover": "debris_cover",
    "healthy panel": "healthy_panel",
    "hot cell": "hot_cell",
    "junction box heat": "junction_box_heat",
    "shadow": "shadow",
    "short circuit panel": "short_circuit_panel",
    "string short circuit": "string_short_circuit",
    "substring open circuit": "substring_open_circuit",
}

CLASS_NAMES: list[str] = sorted(CLASS_MAP.values())

DISPLAY_NAMES: dict[str, str] = {
    "bottom_dirt": "Bottom-edge dirt",
    "break": "Broken module",
    "debris_cover": "Debris cover",
    "healthy_panel": "Healthy module",
    "hot_cell": "Hot cell",
    "junction_box_heat": "Junction box heating",
    "shadow": "Shadow",
    "short_circuit_panel": "Short-circuited module",
    "string_short_circuit": "String short circuit",
    "substring_open_circuit": "Substring open circuit",
}

# What each PVF-10 label typically looks like in a thermal image: general guidance, not a diagnosis.
DESCRIPTIONS: dict[str, str] = {
    "bottom_dirt": "A warm band along the lower edge of the module, typical of dirt or dust collecting at the frame.",
    "break": "Irregular warm areas consistent with cracked glass or broken cells.",
    "debris_cover": "A local hot spot under something lying on the module, such as leaves or bird droppings.",
    "healthy_panel": "An even temperature across the module with no isolated warm areas.",
    "hot_cell": "A single cell noticeably warmer than the cells around it.",
    "junction_box_heat": "Heat concentrated at the junction box, where the cables and bypass diodes sit.",
    "shadow": "A temperature pattern following the shape of a shadow cast on the module.",
    "short_circuit_panel": "Much of the module, or many cells across it, warmer than in a healthy module.",
    "string_short_circuit": "A pattern PVF-10 labels as a short circuit in the string the module belongs to.",
    "substring_open_circuit": "One substring, about a third of the module, evenly warmer than the rest; typical of an "
                              "open circuit or an active bypass diode.",
}

NOTES: list[str] = [
    "Trained on PVF-10, which is licensed for non-commercial research only: for research and coursework, "
    "not commercial inspection.",
    "Reads thermal patterns, not temperatures: each image is stretched to its own range, so the model cannot report "
    "temperature differences or severity.",
    "On an independent dataset from another site and camera (sUAS-IR), it flagged 58% of healthy modules as faulty: "
    "expect false alarms on imagery unlike PVF-10.",
    "External testing (sUAS-IR) covered 4 of the 10 classes; the other 6 were tested only on PVF-10's own test set.",
    "Descriptions are general guidance on typical patterns. Confirm a fault on site before acting on it.",
]
