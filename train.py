"""
Training script for the hotel occupancy project.

Trains all the models on the enriched dataset. I'm using a strict
chronological 80/20 split (first 80% of months for training, last 20%
for testing) because shuffling would let the model peek at the future,
which defeats the point of forecasting.

Models trained here:
    - SARIMA              (classic time-series baseline)
    - Linear Regression   (simple reference point)
    - Random Forest       (handles non-linear stuff)
    - Gradient Boosting   (params live in config.py)
    - XGBoost             (params live in config.py)

Every model goes through the same evaluate() function so the numbers
are comparable. Metrics get rounded to 4 d.p. and saved to
model_metadata.json, which is what the API and dashboard read from.

Run it from the project root:

    python train.py
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

try:
    from sklearn.metrics import root_mean_squared_error  # sklearn >= 1.4
except ImportError:  # pragma: no cover
    from sklearn.metrics import mean_squared_error

    def root_mean_squared_error(y_true, y_pred):
        return float(np.sqrt(mean_squared_error(y_true, y_pred)))

from config import (
    BEST_MODEL_PATH,
    DATA_PATH,
    DATASETS_DIR,
    FEATURES,
    GB_MODEL_PATH,
    GB_PARAMS,
    LR_MODEL_PATH,
    METADATA_PATH,
    MODELS_DIR,
    PROJECT_ROOT,
    RANDOM_STATE,
    RF_MODEL_PATH,
    RF_PARAMS,
    SARIMA_ORDER,
    SARIMA_SEASONAL_ORDER,
    TARGET,
    TEST_SIZE,
    TIME_COL,
    XGB_MODEL_PATH,
    XGB_PARAMS,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger("train")

METRIC_DP = 4  # round every metric to this many d.p. before saving


def evaluate(y_true, y_pred) -> dict[str, float]:
    """The metrics I care about for every model. Rounded to 4 d.p."""
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), METRIC_DP),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), METRIC_DP),
        "r2": round(float(r2_score(y_true, y_pred)), METRIC_DP),
    }


def validate_dataset(df: pd.DataFrame) -> None:
    missing = [c for c in FEATURES + [TARGET, TIME_COL] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if df[FEATURES + [TARGET]].isna().any().any():
        na_cols = df[FEATURES + [TARGET]].isna().sum()
        log.warning("NaNs present in training columns:\n%s", na_cols[na_cols > 0])


def chronological_split(
    df: pd.DataFrame, test_size: float = TEST_SIZE
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sort by Month, then chop off the last `test_size` chunk as the test set. No shuffling."""
    df_sorted = df.sort_values(TIME_COL, kind="stable").reset_index(drop=True)
    cutoff = int(len(df_sorted) * (1 - test_size))
    return df_sorted.iloc[:cutoff], df_sorted.iloc[cutoff:]


def build_xgb_regressor():
    try:
        from xgboost import XGBRegressor
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "xgboost is required. Install with `pip install xgboost`."
        ) from exc
    return XGBRegressor(**XGB_PARAMS)


def train_feature_models(X_train, y_train) -> dict:
    return {
        "linear_regression": LinearRegression().fit(X_train, y_train),
        "random_forest": RandomForestRegressor(**RF_PARAMS).fit(X_train, y_train),
        "gradient_boosting": GradientBoostingRegressor(**GB_PARAMS).fit(X_train, y_train),
        "xgboost": build_xgb_regressor().fit(X_train, y_train),
    }


def score_models(models: dict, X_test, y_test) -> tuple[dict, dict]:
    metrics, predictions = {}, {}
    for name, model in models.items():
        pred = np.asarray(model.predict(X_test))
        predictions[name] = pred
        metrics[name] = evaluate(y_test, pred)
    return metrics, predictions


def fit_sarima_baseline(
    df: pd.DataFrame, test_size: float = TEST_SIZE
) -> dict | None:
    """Fit SARIMA on the monthly average occupancy across hotels. Returns metrics or None if it can't run."""
    try:
        from statsmodels.tsa.statespace.sarimax import SARIMAX
    except ImportError:
        log.warning("statsmodels not installed; skipping SARIMA baseline.")
        return None

    series = (
        df.assign(_m=pd.to_datetime(df[TIME_COL]))
        .groupby("_m")[TARGET]
        .mean()
        .sort_index()
        .asfreq("MS")
    )
    if series.isna().any():
        series = series.interpolate(limit_direction="both")

    cutoff = int(len(series) * (1 - test_size))
    s_train, s_test = series.iloc[:cutoff], series.iloc[cutoff:]
    if len(s_test) < 2 or len(s_train) < 13:
        log.warning(
            "SARIMA baseline skipped: insufficient history (train=%d, test=%d).",
            len(s_train), len(s_test),
        )
        return None

    seasonal_period = SARIMA_SEASONAL_ORDER[-1]
    seasonal_order = SARIMA_SEASONAL_ORDER
    if len(s_train) < 2 * seasonal_period:
        log.warning(
            "Train history (%d) < 2x seasonal period (%d); "
            "falling back to non-seasonal ARIMA%s.",
            len(s_train), seasonal_period, SARIMA_ORDER,
        )
        seasonal_order = (0, 0, 0, 0)

    model = SARIMAX(
        s_train,
        order=SARIMA_ORDER,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False)
    forecast = model.forecast(steps=len(s_test))
    metrics = evaluate(s_test.values, forecast.values)
    log.info("SARIMA baseline (monthly mean occupancy): %s", metrics)
    return {
        "metrics": metrics,
        "order": list(SARIMA_ORDER),
        "seasonal_order": list(seasonal_order),
        "series": "monthly mean OccupancyRate across hotels",
        "train_points": int(len(s_train)),
        "test_points": int(len(s_test)),
        "train_range": [str(s_train.index.min().date()), str(s_train.index.max().date())],
        "test_range": [str(s_test.index.min().date()), str(s_test.index.max().date())],
        "forecast": [round(float(v), METRIC_DP) for v in forecast.values],
        "actual": [round(float(v), METRIC_DP) for v in s_test.values],
        "forecast_index": [str(i.date()) for i in s_test.index],
    }


def print_comparison(metrics: dict[str, dict[str, float]]) -> None:
    print()
    print("=" * 72)
    print("CHRONOLOGICAL 80/20 SPLIT — MODEL COMPARISON")
    print("=" * 72)
    print(f"{'Model':<22}{'MAE':>14}{'RMSE':>14}{'R2':>14}")
    print("-" * 72)
    for name, m in metrics.items():
        label = name.replace("_", " ").title()
        print(f"{label:<22}{m['mae']:>14.4f}{m['rmse']:>14.4f}{m['r2']:>14.4f}")
    print("=" * 72)
    print()


ESTIMATOR_NAMES = {
    "linear_regression": "LinearRegression",
    "random_forest": "RandomForestRegressor",
    "gradient_boosting": "GradientBoostingRegressor",
    "xgboost": "XGBRegressor",
    "sarima": "SARIMAX",
}

TREE_IMPORTANCE_MODELS = ("random_forest", "gradient_boosting", "xgboost")


def collect_feature_importance(models: dict) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for name in TREE_IMPORTANCE_MODELS:
        model = models.get(name)
        importances = getattr(model, "feature_importances_", None)
        if importances is None:
            continue
        out[name] = {
            feat: round(float(v), METRIC_DP)
            for feat, v in zip(FEATURES, importances)
        }
    return out


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    trained_at = datetime.now(timezone.utc)
    trained_at_iso = trained_at.isoformat()
    model_version = trained_at.strftime("%Y%m%d_%H%M")

    log.info("Loading dataset from %s", DATA_PATH)
    df = pd.read_csv(DATA_PATH)
    validate_dataset(df)

    train_df, test_df = chronological_split(df, TEST_SIZE)
    X_train, y_train = train_df[FEATURES], train_df[TARGET]
    X_test, y_test = test_df[FEATURES], test_df[TARGET]

    train_months = pd.to_datetime(train_df[TIME_COL])
    test_months = pd.to_datetime(test_df[TIME_COL])
    train_range = [str(train_months.min().date()), str(train_months.max().date())]
    test_range = [str(test_months.min().date()), str(test_months.max().date())]
    log.info(
        "Chronological split | train=%d (%s → %s) | test=%d (%s → %s)",
        len(train_df), train_range[0], train_range[1],
        len(test_df), test_range[0], test_range[1],
    )

    models = train_feature_models(X_train, y_train)
    metrics, predictions = score_models(models, X_test, y_test)
    for name, m in metrics.items():
        log.info("%s (time split): %s", name, m)

    sarima_result = fit_sarima_baseline(df, TEST_SIZE)

    # ---- Save models: one timestamped copy + a "latest" file ----
    model_paths = {
        "linear_regression": LR_MODEL_PATH,
        "random_forest": RF_MODEL_PATH,
        "gradient_boosting": GB_MODEL_PATH,
        "xgboost": XGB_MODEL_PATH,
    }
    versioned_names: dict[str, str] = {}
    for name, path in model_paths.items():
        versioned = MODELS_DIR / f"{path.stem}_{model_version}.joblib"
        joblib.dump(models[name], versioned)
        joblib.dump(models[name], path)
        versioned_names[name] = versioned.name
    log.info("Saved models: %s", list(versioned_names.values()))

    predictions_df = pd.DataFrame({
        "Month": test_df[TIME_COL].astype(str).values,
        "HotelID": test_df["HotelID"].values,
        "Actual": y_test.values,
        "Predicted_LR": predictions["linear_regression"],
        "Predicted_RF": predictions["random_forest"],
        "Predicted_GB": predictions["gradient_boosting"],
        "Predicted_XGB": predictions["xgboost"],
    })
    importance = pd.Series(
        models["gradient_boosting"].feature_importances_, index=FEATURES
    ).sort_values(ascending=False)
    for out_dir in (PROJECT_ROOT, DATASETS_DIR):
        predictions_df.to_csv(out_dir / "model_predictions.csv", index=False)
        importance.to_csv(out_dir / "feature_importance.csv", header=["Importance"])

    # ---- Metadata file — this is what the API and dashboard actually read ----
    model_params = {
        "linear_regression": {},
        "random_forest": RF_PARAMS,
        "gradient_boosting": GB_PARAMS,
        "xgboost": XGB_PARAMS,
    }

    models_block: dict[str, dict[str, Any]] = {}
    for name in models:
        models_block[name] = {
            "mae": metrics[name]["mae"],
            "rmse": metrics[name]["rmse"],
            "r2": metrics[name]["r2"],
            "trained_at": trained_at_iso,
            "estimator": ESTIMATOR_NAMES[name],
            "file": model_paths[name].name,
            "versioned_file": versioned_names[name],
            "params": model_params[name],
        }

    if sarima_result is not None:
        models_block["sarima"] = {
            "mae": sarima_result["metrics"]["mae"],
            "rmse": sarima_result["metrics"]["rmse"],
            "r2": sarima_result["metrics"]["r2"],
            "trained_at": trained_at_iso,
            "estimator": ESTIMATOR_NAMES["sarima"],
            "order": sarima_result["order"],
            "seasonal_order": sarima_result["seasonal_order"],
            "series": sarima_result["series"],
        }

    # Skipping SARIMA here — it's scored on the monthly average across hotels,
    # not on individual rows, so comparing it against the others isn't fair.
    # Picking the winner by lowest RMSE; if tied, lowest MAE, then highest R².
    comparable = {k: v for k, v in models_block.items() if k != "sarima"}
    best_model = min(
        comparable.items(),
        key=lambda kv: (kv[1]["rmse"], kv[1]["mae"], -kv[1]["r2"]),
    )[0]

    # Save whichever model won as best_model.joblib so the API can just load
    # one file without caring which type of model it actually is.
    joblib.dump(models[best_model], BEST_MODEL_PATH)
    log.info("Saved best model '%s' to %s", best_model, BEST_MODEL_PATH)

    metadata = {
        "model_version": model_version,
        "trained_at": trained_at_iso,
        "timestamp": trained_at_iso,
        "split_strategy": "chronological_80_20_no_shuffle",
        "best_model": best_model,
        "models": models_block,
        "dataset": {
            "name": DATA_PATH.name,
            "path": str(DATA_PATH.relative_to(PROJECT_ROOT)),
            "train_range": f"{train_range[0]} to {train_range[1]}",
            "test_range": f"{test_range[0]} to {test_range[1]}",
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "total_rows": int(len(df)),
            "n_features": len(FEATURES),
            "n_hotels": int(df["HotelID"].nunique()) if "HotelID" in df.columns else None,
            "target": TARGET,
        },
        "features": FEATURES,
        "target": TARGET,
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "feature_importance": collect_feature_importance(models),
        "sarima_series": (
            {
                "index": sarima_result["forecast_index"],
                "actual": sarima_result["actual"],
                "forecast": sarima_result["forecast"],
            }
            if sarima_result is not None else None
        ),
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2, default=str))
    log.info("Wrote metadata to %s (best_model=%s)", METADATA_PATH, best_model)

    print_comparison(metrics)
    if sarima_result is not None:
        sm = sarima_result["metrics"]
        print(
            f"SARIMA baseline (monthly mean): "
            f"MAE={sm['mae']:.4f}  RMSE={sm['rmse']:.4f}  R2={sm['r2']:.4f}"
        )
    print(f"Best model (lowest RMSE): {best_model}")


if __name__ == "__main__":
    main()
