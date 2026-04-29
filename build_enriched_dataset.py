"""
Builds the enriched dataset I use for training.

Takes final_model_dataset_lagged.csv and adds a few features that turned
out to actually help the models:

- HotelID — each hotel behaves a bit differently
- Month_of_year — 1..12, picks up seasonality
- OccupancyRate_Lag1 — last month's occupancy (this one matters a lot)
- OccupancyRate_Lag2 — two months back
- OccupancyRate_Roll3 — rolling 3-month mean, not including the current month
- ReviewCount_Lag1 — last month's review count

The first 2 rows per hotel get dropped because the lags are NaN there.
Saves to final_model_dataset_enriched.csv in the same folder.
"""

from __future__ import annotations

import pandas as pd

from config import DATASETS_DIR

SRC = DATASETS_DIR / "final_model_dataset_lagged.csv"
DST = DATASETS_DIR / "final_model_dataset_enriched.csv"


def main() -> None:
    df = pd.read_csv(SRC)
    df["Month"] = pd.to_datetime(df["Month"])
    df = df.sort_values(["HotelID", "Month"]).reset_index(drop=True)

    df["Month_of_year"] = df["Month"].dt.month

    g = df.groupby("HotelID", sort=False)
    df["OccupancyRate_Lag1"] = g["OccupancyRate"].shift(1)
    df["OccupancyRate_Lag2"] = g["OccupancyRate"].shift(2)
    # Roll within each hotel so one hotel's data never leaks into another's window.
    df["OccupancyRate_Roll3"] = (
        df.groupby("HotelID", sort=False)["OccupancyRate"]
          .shift(1)
          .groupby(df["HotelID"])
          .rolling(window=3, min_periods=1)
          .mean()
          .reset_index(level=0, drop=True)
    )
    df["ReviewCount_Lag1"] = g["ReviewCount"].shift(1)

    before = len(df)
    df = df.dropna(subset=[
        "OccupancyRate_Lag1",
        "OccupancyRate_Lag2",
        "OccupancyRate_Roll3",
        "ReviewCount_Lag1",
    ]).reset_index(drop=True)
    dropped = before - len(df)

    df["Month"] = df["Month"].dt.strftime("%Y-%m-%d")
    df.to_csv(DST, index=False)
    print(f"Wrote {DST} — rows={len(df)} (dropped {dropped} warm-up rows)")
    print("Columns:", list(df.columns))


if __name__ == "__main__":
    main()
