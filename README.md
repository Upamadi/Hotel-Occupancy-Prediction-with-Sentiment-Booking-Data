# Hotel Occupancy Prediction with Sentiment & Booking Data

This project tries to forecast monthly hotel occupancy by mixing booking
data (ADR, cancellations, lagged occupancy) with the sentiment of guest
reviews. I trained five different models on a chronological train/test
split, wrapped the best ones in a FastAPI service, and built a
Streamlit dashboard to view everything in one place.

## What's in here

- **`build_enriched_dataset.py`** — adds the calendar / lag / rolling features (HotelID, month-of-year, occupancy lags 1 and 2, rolling 3-month occupancy, review-count lag 1) on top of the lagged dataset, and saves `final_model_dataset_enriched.csv`.
- **`train.py`** — trains Linear Regression, Random Forest, Gradient Boosting, XGBoost, and a SARIMA baseline on a chronological 80/20 split. Picks whichever model has the lowest RMSE as the "best" one and writes out `model_metadata.json`, the per-model `.joblib` files, `best_model.joblib`, `model_predictions.csv` and `feature_importance.csv`.
- **`predict.py`** — the shared prediction layer that both the API and the dashboard use. Loads the model files, double-checks the feature order matches the metadata, and runs predictions by feature name (not position).
- **`api.py`** — FastAPI service. Endpoints: `/health`, `/info`, `/predictions`, `/predict`, `/predict/best`. All numbers come from `model_metadata.json`.
- **`app.py`** — Streamlit dashboard. Pulls everything live from the API, and will auto-start `uvicorn` once if the API isn't already up.
- **`config.py`** — paths, the feature list, target column (`OccupancyRate`), time column (`Month`), the train/test split, and all the model hyperparameters in one place.
- **`tests/test_pipeline.py`** — a few smoke tests for the pipeline.

## Features used by the models

`ADR`, `CancellationRate`, `MeanSentiment`, `ReviewCount`, `Sentiment_Lag1`, `HotelID`, `Month_of_year`, `OccupancyRate_Lag1`, `OccupancyRate_Lag2`, `OccupancyRate_Roll3`, `ReviewCount_Lag1`. Target: `OccupancyRate`.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate    # macOS / Linux
pip install -r requirements.txt
```

## How to run it

### 1. Build the enriched dataset (only needed if you don't already have it)

You'll need `Model_data/Datasets/final_model_dataset_lagged.csv` for this step.

```bash
python build_enriched_dataset.py
```

### 2. Train the models

```bash
python train.py
```

This dumps the trained models and `model_metadata.json` into `models/`, and refreshes `model_predictions.csv` / `feature_importance.csv`. The script logs MAE, RMSE and R² for every model along the way, plus the SARIMA baseline (which is scored on the monthly mean across hotels).

### 3. Start the API

```bash
uvicorn api:app --reload --port 8000
```

The Swagger UI is at `http://127.0.0.1:8000/docs` if you want to poke at it.

### 4. Launch the dashboard

```bash
streamlit run app.py
```

By default the dashboard looks for the API at `http://127.0.0.1:8000`. You can override that with the `API_HOST` / `API_PORT` env vars. If it can't find one, it'll try once to start uvicorn for you.

## API at a glance

| Method | Path            | What it does                                                     |
| ------ | --------------- | ---------------------------------------------------------------- |
| GET    | `/health`       | Is the service alive, and which models loaded?                   |
| GET    | `/info`         | Dataset summary, per-model metrics, feature importance           |
| GET    | `/predictions`  | The test-set predictions saved by `train.py`                     |
| POST   | `/predict`      | Score one input row against every loaded model                   |
| POST   | `/predict/best` | Score using only `best_model.joblib`                             |

Example body for `/predict`:

```json
{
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
  "ReviewCount_Lag1": 4
}
```

## Tests

```bash
pytest
```

## A few things worth knowing

- The split is strictly chronological — first 80% of the months go into training, last 20% into testing. No shuffling, because shuffling lets the model see the future and the whole point here is forecasting.
- "Best model" is whichever one has the lowest RMSE on the held-out months. Ties are broken by MAE first, then by R². SARIMA isn't part of that comparison since it's scored on a different series (the monthly mean across hotels).
- Every metric in `model_metadata.json` is rounded to 4 d.p. Both the API and the dashboard read straight from that file, so it's the single source of truth.
