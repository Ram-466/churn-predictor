"""Saving and loading the trained pipeline bundle."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import joblib
from sklearn.pipeline import Pipeline

from . import config


@dataclass
class ModelBundle:
    """A fitted pipeline plus everything needed to interpret it later."""

    pipeline: Pipeline
    model_name: str
    features: list[str]
    trained_at: str
    metrics: dict[str, Any] = field(default_factory=dict)

    def as_metadata(self) -> dict[str, Any]:
        meta = asdict(self)
        meta.pop("pipeline")
        return meta


def save_model(bundle: ModelBundle, path: Path = config.MODEL_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return path


def load_model(path: Path = config.MODEL_PATH) -> ModelBundle:
    if not Path(path).exists():
        raise FileNotFoundError(
            f"No trained model at {path}. Run `make train` (or `python -m churn.train`) first."
        )
    return joblib.load(path)
