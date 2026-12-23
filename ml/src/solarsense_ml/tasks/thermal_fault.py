"""Model 5 — thermal fault classifier: the 10 PVF-10 classes.

Not registered in tasks/__init__.py yet: the API lists every registered task, and Model 5 is not served yet.
"""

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
