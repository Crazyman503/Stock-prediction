import pandas as pd
import numpy as np
from prophet import Prophet
from datetime import timedelta
import warnings
import sys
import os
import logging

warnings.filterwarnings("ignore")
logging.getLogger("prophet").setLevel(logging.WARNING)
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from utils import (
    get_stock_data,
    calculate_metrics,
    store_predictions,
    store_metrics,
    get_db
)

MODEL_NAME = "Prophet"
FORECAST_DAYS = 30

def make_prophet_frame(df, transform):
    prophet_df = df.reset_index()
    prophet_df = prophet_df.rename(columns={"date": "ds"})
    prophet_df["ds"] = pd.to_datetime(prophet_df["ds"])
    prophet_df["close"] = prophet_df["close"].astype(float)
    prophet_df["y"] = np.log(prophet_df["close"]) if transform == "log" else prophet_df["close"]
    return prophet_df

def make_model(transform):
    if transform == "log":
        return Prophet(
            weekly_seasonality=True,
            yearly_seasonality=True,
            daily_seasonality=False,
            seasonality_mode="multiplicative",
            changepoint_prior_scale=0.03,
            seasonality_prior_scale=5.0
        )
    return Prophet(
        weekly_seasonality=True,
        yearly_seasonality=True,
        daily_seasonality=False,
        changepoint_prior_scale=0.05,
        seasonality_prior_scale=10.0
    )

def inverse_forecast(values, transform):
    return np.exp(values) if transform == "log" else values

def fit_and_backtest(prophet_df, transform):
    train = prophet_df.iloc[:-FORECAST_DAYS]
    test = prophet_df.iloc[-FORECAST_DAYS:]
    model = make_model(transform)
    model.fit(train)
    future = model.make_future_dataframe(
        periods=FORECAST_DAYS,
        freq="B",
        include_history=True
    )
    forecast = model.predict(future)
    predicted = inverse_forecast(forecast.tail(FORECAST_DAYS)["yhat"].values.astype(float), transform)
    actual = test["close"].values.astype(float)
    return predicted, calculate_metrics(actual, predicted)

def run_prophet(symbol: str):
    print(f"\n[{MODEL_NAME}] Starting for {symbol}...")

    df = get_stock_data(symbol)
    if df is None or len(df) == 0:
        print(f"[{MODEL_NAME}] No data found for {symbol}")
        return

    df["close"] = df["close"].astype(float)
    print(f"[{MODEL_NAME}] Loaded {len(df)} rows for {symbol}")

    prophet_df = make_prophet_frame(df, "price")

    train = prophet_df.iloc[:-FORECAST_DAYS]
    test = prophet_df.iloc[-FORECAST_DAYS:]
    print(f"[{MODEL_NAME}] Train: {len(train)} Test: {len(test)}")

    candidates = []
    for transform in ["price", "log"]:
        try:
            candidate_frame = make_prophet_frame(df, transform)
            predicted, candidate_metrics = fit_and_backtest(candidate_frame, transform)
            candidates.append((transform, candidate_metrics))
        except Exception as e:
            print(f"[{MODEL_NAME}] {transform} candidate failed: {e}")

    if not candidates:
        print(f"[{MODEL_NAME}] All candidates failed")
        return

    selected_transform, metrics = min(candidates, key=lambda item: item[1]["MAPE"])
    print(f"[{MODEL_NAME}] Selected {selected_transform} candidate")
    print(f"[{MODEL_NAME}] RMSE: {metrics['RMSE']} MAPE: {metrics['MAPE']}%")

    store_metrics(symbol, MODEL_NAME, metrics["RMSE"], metrics["MAPE"])
    print(f"[{MODEL_NAME}] Metrics stored")

    try:
        final_frame = make_prophet_frame(df, selected_transform)
        final_model = make_model(selected_transform)
        final_model.fit(final_frame)
    except Exception as e:
        print(f"[{MODEL_NAME}] Final fitting failed: {e}")
        return

    future_final = final_model.make_future_dataframe(
        periods=FORECAST_DAYS,
        freq="B",
        include_history=False
    )
    future_forecast = final_model.predict(future_final)

    print(f"[{MODEL_NAME}] Forecasting {future_forecast['ds'].iloc[0].date()} to {future_forecast['ds'].iloc[-1].date()}")

    predictions = [
        (
            future_forecast["ds"].iloc[i].date(),
            round(float(inverse_forecast(np.array([future_forecast["yhat"].iloc[i]]), selected_transform)[0]), 4)
        )
        for i in range(len(future_forecast))
    ]

    store_predictions(symbol, predictions, MODEL_NAME)
    print(f"[{MODEL_NAME}] Stored {len(predictions)} predictions for {symbol}")
    print(f"[{MODEL_NAME}] Complete for {symbol} ✓")


if __name__ == "__main__":
    import sys as _sys

    if len(_sys.argv) > 1:
        tickers = [s.upper() for s in _sys.argv[1:]]
        print(f"Running Prophet for: {tickers}")
    else:
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute("SELECT symbol FROM tickers ORDER BY symbol ASC")
        tickers = [row[0] for row in cursor.fetchall()]
        cursor.close()
        conn.close()
        print(f"Running Prophet for all {len(tickers)} tickers")

    print("=" * 50)

    success = 0
    failed = 0

    for symbol in tickers:
        try:
            run_prophet(symbol)
            success += 1
        except Exception as e:
            print(f"[{MODEL_NAME}] Failed for {symbol}: {e}")
            failed += 1

    print(f"\n{'=' * 50}")
    print(f"Prophet complete — Success: {success} Failed: {failed}")
