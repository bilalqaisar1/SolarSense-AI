"""Registry of model tasks. Add a module per new model and register it here."""
from types import ModuleType

from solarsense_ml.tasks import rgb_condition, thermal_fault

TASKS: dict[str, ModuleType] = {rgb_condition.TASK: rgb_condition, thermal_fault.TASK: thermal_fault}


def get_task(name: str) -> ModuleType:
    if name not in TASKS:
        raise KeyError(f"unknown task {name!r}; available: {sorted(TASKS)}")
    return TASKS[name]
