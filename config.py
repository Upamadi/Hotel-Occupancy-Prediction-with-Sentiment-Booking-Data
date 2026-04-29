"""
Project config — paths, features, target, split settings, model params.

Kept in one place so train.py and the notebook stay in sync. If you want
to tweak hyperparameters or change the feature list, do it here.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

DATASETS_DIR = PROJECT_ROOT / "Model_data" / "Datasets"
DATA_PATH = DATASETS_DIR / "final_model_dataset_enriched.csv"
MODELS_DIR = PROJECT_ROOT / "models"

RF_MODEL_PATH = MODELS_DIR / "rf_model.joblib"
LR_MODEL_PATH = MODELS_DIR / "lr_model.joblib"
GB_MODEL_PATH = MODELS_DIR / "gb_model.joblib"
XGB_MODEL_PATH = MODELS_DIR / "xgb_model.joblib"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

FEATURES: list[str] = [
    "ADR",
    "CancellationRate",
    "MeanSentiment",
    "ReviewCount",
    "Sentiment_Lag1",
    "HotelID",
    "Month_of_year",
    "OccupancyRate_Lag1",
    "OccupancyRate_Lag2",
    "OccupancyRate_Roll3",
    "ReviewCount_Lag1",
]
TARGET = "OccupancyRate"
TIME_COL = "Month"

TEST_SIZE = 0.2
RANDOM_STATE = 42

# Old scalar names — keeping these around so the older notebook code still runs.
RF_N_ESTIMATORS = 400
GB_N_ESTIMATORS = 300

RF_PARAMS: dict = {
    "n_estimators": RF_N_ESTIMATORS,
    "max_features": "sqrt",
    "min_samples_leaf": 2,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

GB_PARAMS: dict = {
    "n_estimators": GB_N_ESTIMATORS,
    "learning_rate": 0.05,
    "max_depth": 3,
    "subsample": 0.8,
    "random_state": RANDOM_STATE,
}

XGB_PARAMS: dict = {
    "n_estimators": 400,
    "learning_rate": 0.05,
    "max_depth": 4,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
    "tree_method": "hist",
}

SARIMA_ORDER = (1, 1, 1)
SARIMA_SEASONAL_ORDER = (1, 1, 1, 12)
