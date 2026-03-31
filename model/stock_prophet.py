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

def run_prophet(symbol: str):
    print(f"\n[{MODEL_NAME}] Starting for {symbol}...")

    df = get_stock_data(symbol)
    if df is None or len(df) == 0:
        print(f"[{MODEL_NAME}] No data found for {symbol}")
        return

    df["close"] = df["close"].astype(float)
    print(f"[{MODEL_NAME}] Loaded {len(df)} rows for {symbol}")

    prophet_df = df.reset_index()
    prophet_df = prophet_df.rename(columns={"date": "ds", "close": "y"})
    prophet_df["ds"] = pd.to_datetime(prophet_df["ds"])

    train = prophet_df.iloc[:-FORECAST_DAYS]
    test = prophet_df.iloc[-FORECAST_DAYS:]
    print(f"[{MODEL_NAME}] Train: {len(train)} Test: {len(test)}")

    try:
        model = Prophet(
            weekly_seasonality=True,
            yearly_seasonality=True,
            daily_seasonality=False
        )
        model.fit(train)
    except Exception as e:
        print(f"[{MODEL_NAME}] Fitting failed: {e}")
        return

    future = model.make_future_dataframe(
        periods=FORECAST_DAYS,
        freq="B",
        include_history=True
    )
    forecast = model.predict(future)

    backtest_forecast = forecast.iloc[len(train) - FORECAST_DAYS:len(train)]
    actual = test["y"].values.astype(float)
    predicted = backtest_forecast["yhat"].values.astype(float)

    metrics = calculate_metrics(actual, predicted)
    print(f"[{MODEL_NAME}] RMSE: {metrics['RMSE']} MAPE: {metrics['MAPE']}%")

    store_metrics(symbol, MODEL_NAME, metrics["RMSE"], metrics["MAPE"])
    print(f"[{MODEL_NAME}] Metrics stored")

    try:
        final_model = Prophet(
            weekly_seasonality=True,
            yearly_seasonality=True,
            daily_seasonality=False
        )
        final_model.fit(prophet_df)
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
        (future_forecast["ds"].iloc[i].date(), round(float(future_forecast["yhat"].iloc[i]), 4))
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