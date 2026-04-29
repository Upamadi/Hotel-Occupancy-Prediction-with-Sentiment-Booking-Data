"""
Shared prediction code used by both the Streamlit app and the FastAPI
service. Putting it here means both sides give the exact same answer
for the same input — no chance of them drifting apart.

What this module does:
- loads the latest model files (LR, RF, GB, XGB) plus the metadata on startup
- double-checks the feature order in the loaded models matches the metadata,
  so we don't silently use a stale model
- builds the input row by looking up features by name (not position!) — this
  way if I ever reorder things in config.py, columns can't end up shuffled.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd

from config import (
    BEST_MODEL_PATH,
    FEATURES,
    GB_MODEL_PATH,
    LR_MODEL_PATH,
    METADATA_PATH,
    MODELS_DIR,
    RF_MODEL_PATH,
    XGB_MODEL_PATH,
)

log = logging.getLogger("predict")


MODEL_KEYS = ("random_forest", "linear_regression", "gradient_boosting", "xgboost")
MODEL_PATHS = {
    "random_forest": RF_MODEL_PATH,
    "linear_regression": LR_MODEL_PATH,
    "gradient_boosting": GB_MODEL_PATH,
    "xgboost": XGB_MODEL_PATH,
}


@dataclass(frozen=True)
class ModelBundle:
    estimators: dict[str, Any]
    meta: dict
    feature_order: list[str]
    best_model_name: str | None = None
    best_estimator: Any = None

    @property
    def trained_at(self) -> str | None:
        return self.meta.get("trained_at") or self.meta.get("timestamp")

    @property
    def model_version(self) -> str | None:
        return self.meta.get("model_version")

    # Shortcut properties — old code uses these, easier to leave them in.
    @property
    def rf(self):
        return self.estimators["random_forest"]

    @property
    def lr(self):
        return self.estimators["linear_regression"]

    @property
    def gb(self):
        return self.estimators["gradient_boosting"]

    @property
    def xgb(self):
        return self.estimators.get("xgboost")


@dataclass(frozen=True)
class Prediction:
    raw: float
    clipped: float


@dataclass(frozen=True)
class PredictionResult:
    predictions: dict[str, Prediction]
    feature_order: list[str]
    model_version: str | None
    trained_at: str | None

    # Old attribute names, kept around so I don't break older callers.
    @property
    def random_forest(self) -> Prediction:
        return self.predictions["random_forest"]

    @property
    def linear_regression(self) -> Prediction:
        return self.predictions["linear_regression"]

    @property
    def gradient_boosting(self) -> Prediction:
        return self.predictions["gradient_boosting"]

    @property
    def xgboost(self) -> Prediction | None:
        return self.predictions.get("xgboost")


class ModelArtifactError(RuntimeError):
    """Thrown when model files or metadata are missing or don't line up."""


def load_bundle() -> ModelBundle:
    """Load whatever models we have plus the metadata. Errors out if the core ones are missing."""
    core_missing = [
        name for name in ("random_forest", "linear_regression", "gradient_boosting")
        if not MODEL_PATHS[name].exists()
    ]
    if core_missing:
        raise ModelArtifactError(
            f"Model artifacts missing in {MODELS_DIR}: {core_missing}. "
            "Run `python train.py` first."
        )

    estimators: dict[str, Any] = {}
    for name in MODEL_KEYS:
        path = MODEL_PATHS[name]
        if path.exists():
            estimators[name] = joblib.load(path)
        else:
            log.warning("Optional model artifact missing: %s", path.name)

    meta = json.loads(METADATA_PATH.read_text()) if METADATA_PATH.exists() else {}
    feature_order = meta.get("features") or FEATURES

    best_model_name = meta.get("best_model")
    best_estimator = None
    if BEST_MODEL_PATH.exists():
        best_estimator = joblib.load(BEST_MODEL_PATH)
    elif best_model_name and best_model_name in estimators:
        best_estimator = estimators[best_model_name]

    _verify_consistency(estimators, feature_order, meta)
    return ModelBundle(
        estimators=estimators,
        meta=meta,
        feature_order=feature_order,
        best_model_name=best_model_name,
        best_estimator=best_estimator,
    )


def _verify_consistency(estimators: dict, feature_order: list[str], meta: dict) -> None:
    for name, estimator in estimators.items():
        names_in = getattr(estimator, "feature_names_in_", None)
        if names_in is None:
            continue
        loaded = list(names_in)
        if loaded != feature_order:
            raise ModelArtifactError(
                f"Feature mismatch: metadata says {feature_order} but the loaded "
                f"{name} model was trained on {loaded}. Re-run `python train.py`."
            )

    for name, spec in meta.get("models", {}).items():
        versioned = spec.get("versioned_file")
        if versioned and not (MODELS_DIR / versioned).exists():
            log.warning(
                "metadata references versioned file %s (%s) which is not on disk.",
                versioned, name,
            )


def build_input_row(payload: dict, feature_order: list[str]) -> pd.DataFrame:
    missing = [f for f in feature_order if f not in payload]
    if missing:
        raise KeyError(f"Payload missing required features: {missing}")
    return pd.DataFrame([[payload[f] for f in feature_order]], columns=feature_order)


def predict_one(bundle: ModelBundle, payload: dict) -> PredictionResult:
    """Run all loaded models on the payload, return both the raw and the clipped output."""
    row = build_input_row(payload, bundle.feature_order)
    predictions: dict[str, Prediction] = {}
    for name, estimator in bundle.estimators.items():
        raw = float(estimator.predict(row)[0])
        predictions[name] = Prediction(raw=raw, clipped=float(np.clip(raw, 0.0, 1.0)))
    return PredictionResult(
        predictions=predictions,
        feature_order=bundle.feature_order,
        model_version=bundle.model_version,
        trained_at=bundle.trained_at,
    )


def predict_best(bundle: ModelBundle, payload: dict) -> Prediction:
    """Predict using only the best_model.joblib file (whichever one won during training)."""
    if bundle.best_estimator is None:
        raise ModelArtifactError(
            "best_model.joblib not loaded. Run `python train.py` first."
        )
    row = build_input_row(payload, bundle.feature_order)
    raw = float(bundle.best_estimator.predict(row)[0])
    return Prediction(raw=raw, clipped=float(np.clip(raw, 0.0, 1.0)))
