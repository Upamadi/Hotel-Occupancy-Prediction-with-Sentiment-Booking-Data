"""
FastAPI service that serves predictions from the trained hotel occupancy models.

Loads all four saved models (LR, RF, GB, XGB) when it starts up, and exposes:

    GET  /health       — is the service alive?
    GET  /info         — dataset details, per-model metrics, feature importance.
                         The dashboard pulls everything from here.
    GET  /predictions  — the test-set predictions train.py wrote out.
    POST /predict      — score a single input row.

To run, from the project root:

    uvicorn api:app --reload --port 8000
"""

from __future__ import annotations

import csv
import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

from config import DATASETS_DIR, FEATURES, PROJECT_ROOT
from predict import ModelArtifactError, load_bundle, predict_best, predict_one

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger("api")

PREDICTIONS_CSV = PROJECT_ROOT / "model_predictions.csv"
FALLBACK_PREDICTIONS_CSV = DATASETS_DIR / "model_predictions.csv"


class PredictionInput(BaseModel):
    ADR: float = Field(..., gt=0, description="Average Daily Rate in GBP. Has to be positive.")
    CancellationRate: float = Field(..., ge=0.0, le=1.0)
    MeanSentiment: float = Field(..., ge=-1.0, le=1.0)
    ReviewCount: int = Field(..., ge=0)
    Sentiment_Lag1: float = Field(..., ge=-1.0, le=1.0)
    HotelID: int = Field(..., ge=1)
    Month_of_year: int = Field(..., ge=1, le=12)
    OccupancyRate_Lag1: float = Field(..., ge=0.0, le=1.0)
    OccupancyRate_Lag2: float = Field(..., ge=0.0, le=1.0)
    OccupancyRate_Roll3: float = Field(..., ge=0.0, le=1.0)
    ReviewCount_Lag1: int = Field(..., ge=0)

    model_config = {
        "json_schema_extra": {
            "example": {
                "ADR": 200.0,
                "CancellationRate": 0.3,
                "MeanSentiment": 0.4,
                "ReviewCount": 5,
                "Sentiment_Lag1": 0.35,
                "HotelID": 1,
                "Month_of_year": 9,
                "OccupancyRate_Lag1": 0.55,
                "OccupancyRate_Lag2": 0.50,
                "OccupancyRate_Roll3": 0.52,
                "ReviewCount_Lag1": 4,
            }
        }
    }


class ModelPrediction(BaseModel):
    occupancy_rate: float = Field(..., description="Predicted occupancy rate, clamped between 0 and 1.")
    raw: float = Field(..., description="The model's raw output before clamping.")


class PredictionResponse(BaseModel):
    predictions: dict[str, ModelPrediction]
    best_model: str | None = None
    best_prediction: ModelPrediction | None = None
    features_used: list[str]
    model_trained_at: str | None = None
    model_version: str | None = None


class BestPredictionResponse(BaseModel):
    best_model: str
    prediction: ModelPrediction
    features_used: list[str]
    model_trained_at: str | None = None
    model_version: str | None = None


_state: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        bundle = load_bundle()
    except ModelArtifactError as exc:
        raise RuntimeError(str(exc)) from exc
    _state["bundle"] = bundle
    log.info(
        "Loaded model_version=%s models=%s best=%s",
        bundle.model_version, list(bundle.estimators.keys()), bundle.best_model_name,
    )
    yield
    _state.clear()


app = FastAPI(
    title="Hotel Occupancy Prediction API",
    description="Just serves predictions. All the metrics and metadata come straight from model_metadata.json.",
    version="2.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, Any]:
    bundle = _state.get("bundle")
    return {
        "status": "ok",
        "models_loaded": list(bundle.estimators.keys()) if bundle else [],
    }


@app.get("/info")
def info() -> dict[str, Any]:
    """Everything the dashboard needs — all of it pulled from the metadata file."""
    bundle = _state.get("bundle")
    if bundle is None:
        return {"features": FEATURES, "models_loaded": False}

    meta = bundle.meta
    models_block = meta.get("models", {}) or {}

    return {
        "features": bundle.feature_order,
        "model_version": bundle.model_version,
        "trained_at": bundle.trained_at,
        "timestamp": meta.get("timestamp"),
        "split_strategy": meta.get("split_strategy"),
        "best_model": meta.get("best_model"),
        "models": models_block,
        "dataset": meta.get("dataset", {}),
        "feature_importance": meta.get("feature_importance", {}),
        "sarima_series": meta.get("sarima_series"),
        "target": meta.get("target"),
        "test_size": meta.get("test_size"),
    }


@app.get("/predictions")
def predictions_csv() -> dict[str, Any]:
    """Hands back the test-set predictions that train.py saved to disk."""
    path = PREDICTIONS_CSV if PREDICTIONS_CSV.exists() else FALLBACK_PREDICTIONS_CSV
    if not path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="model_predictions.csv not found. Run `python train.py` first.",
        )
    rows: list[dict[str, Any]] = []
    with path.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            parsed: dict[str, Any] = {}
            for k, v in row.items():
                try:
                    parsed[k] = float(v)
                except ValueError:
                    parsed[k] = v
            rows.append(parsed)
    return {"source": str(path.relative_to(PROJECT_ROOT)), "rows": rows}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionInput) -> PredictionResponse:
    bundle = _state.get("bundle")
    if bundle is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Models are not loaded.",
        )

    try:
        result = predict_one(bundle, payload.model_dump())
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Schema/model feature mismatch: {exc}",
        )
    except Exception as exc:
        log.exception("Inference failed for payload %s", payload.model_dump())
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference failed: {exc}",
        )

    log.info(
        "Predicted %s version=%s",
        {k: round(v.clipped, 4) for k, v in result.predictions.items()},
        result.model_version,
    )
    predictions_by_name = {
        name: ModelPrediction(occupancy_rate=p.clipped, raw=p.raw)
        for name, p in result.predictions.items()
    }
    best_name = bundle.best_model_name
    best_pred = predictions_by_name.get(best_name) if best_name else None
    return PredictionResponse(
        predictions=predictions_by_name,
        best_model=best_name,
        best_prediction=best_pred,
        features_used=result.feature_order,
        model_trained_at=result.trained_at,
        model_version=result.model_version,
    )


@app.post("/predict/best", response_model=BestPredictionResponse)
def predict_best_endpoint(payload: PredictionInput) -> BestPredictionResponse:
    """Predict using only the best_model.joblib file."""
    bundle = _state.get("bundle")
    if bundle is None or bundle.best_estimator is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="best_model.joblib is not loaded.",
        )
    try:
        p = predict_best(bundle, payload.model_dump())
    except Exception as exc:
        log.exception("Best-model inference failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference failed: {exc}",
        )
    return BestPredictionResponse(
        best_model=bundle.best_model_name or "unknown",
        prediction=ModelPrediction(occupancy_rate=p.clipped, raw=p.raw),
        features_used=bundle.feature_order,
        model_trained_at=bundle.trained_at,
        model_version=bundle.model_version,
    )
