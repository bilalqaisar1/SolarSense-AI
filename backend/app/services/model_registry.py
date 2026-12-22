"""Loads the best (or pinned) artifact for each task at startup. A task with no artifact is simply unavailable."""
import json
import logging
from dataclasses import asdict
from pathlib import Path

from app.core.config import Settings
from solarsense_ml.inference.artifact import CARD, WEIGHTS
from solarsense_ml.inference.classifier import ImageClassifier
from solarsense_ml.tasks import TASKS

log = logging.getLogger(__name__)


class ModelUnavailableError(LookupError):
    def __init__(self, task: str):
        super().__init__(f"The {task} model has not been trained yet. Train it (see README) and copy the "
                         f"model folder to models/{task}/<version>/, then restart the API.")


def _cv_score(version_dir: Path) -> float:
    """Group-CV mean macro-F1 from the card; never the gold-test score (that would select on the test set)."""
    try:
        return float(json.loads((version_dir / CARD).read_text(encoding="utf-8"))
                     ["metrics"]["group_cv"]["mean"]["macro_f1"])
    except (KeyError, TypeError, ValueError):
        return float("-inf")  # smoke runs / hand-made folders rank last


def _pick_version(task_dir: Path, pinned: str | None) -> str | None:
    # a folder only counts when both files arrived (a half-copied Drive download is skipped, not a crash)
    dirs = [card.parent for card in task_dir.glob(f"*/{CARD}") if (card.parent / WEIGHTS).exists()]
    if pinned:
        return pinned if pinned in {d.name for d in dirs} else None
    # best group-CV score wins; ties (e.g. no scores at all) go to the newest YYYYMMDD-HHMM name
    return max(dirs, key=lambda d: (_cv_score(d), d.name)).name if dirs else None


class ModelRegistry:
    def __init__(self) -> None:
        self._models: dict[str, ImageClassifier] = {}

    def load(self, settings: Settings) -> None:
        for task in TASKS:
            pinned = getattr(settings, f"{task}_version", None)
            version = _pick_version(Path(settings.models_dir) / task, pinned)
            if version is None:
                log.warning("no model for %s in %s%s", task, settings.models_dir,
                            f" (pinned version {pinned} not found)" if pinned else "")
                continue
            self._models[task] = ImageClassifier.from_artifact(Path(settings.models_dir) / task / version,
                                                               settings.device)
            log.info("loaded %s model %s", task, version)

    def get(self, task: str) -> ImageClassifier:
        if task not in self._models:
            raise ModelUnavailableError(task)
        return self._models[task]

    def status(self) -> dict[str, dict]:
        return {task: {"available": task in self._models,
                       "version": self._models[task].card.version if task in self._models else None}
                for task in TASKS}

    def cards(self) -> list[dict]:
        return [{k: v for k, v in asdict(m.card).items() if k != "training"} for m in self._models.values()]
