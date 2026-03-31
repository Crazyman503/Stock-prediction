import pandas as pd
import numpy as np
from prophet import Prophet
from datetime import date, timedelta
import warnings
import sys
import os

# Suppress Prophet and Stan output
# Prophet prints a lot of fitting progress messages
# that aren't useful for production
warnings.filterwarnings("ignore")
import logging
logging.getLogger("prophet").setLevel(logging.WARNING)
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from utils import (
    get_stock_data,
    calculate_metrics,
    store_predictions,
    store_metrics
)

MODEL_NAME = "Prophet"
FORECAST_DAYS = 30

def run_prophet(symbol: str):
    print(f"\n[{MODEL_NAME}] Starting for {symbol}...")

    # ── Step 1 — Pull Data ────────────────────────
    # get_stock_data returns DataFrame with date index
    # and close column already converted to float
    df = get_stock_data(symbol)

    if df is None or len(df) == 0:
        print(f"[{MODEL_NAME}] No data found for {symbol}")
        return

    df["close"] = df["close"].astype(float)
    print(f"[{MODEL_NAME}] Loaded {len(df)} rows for {symbol}")

    # ── Step 2 — Format for Prophet ───────────────
    # Prophet requires exactly two columns named ds and y
    # ds = datestamp (datetime)
    # y  = value to predict (close price)
    # reset_index() moves the date index back to a column
    # so we can rename it to ds
    prophet_df = df.reset_index()
    prophet_df = prophet_df.rename(columns={
        "date": "ds",
        "close": "y"
    })

    # Ensure ds is datetime — Prophet is strict about this
    prophet_df["ds"] = pd.to_datetime(prophet_df["ds"])

    # ── Step 3 — Split Train and Test ─────────────
    # Hold out last 30 rows for backtesting
    # Same strategy as ARIMA for fair comparison
    train = prophet_df.iloc[:-FORECAST_DAYS]
    test = prophet_df.iloc[-FORECAST_DAYS:]

    print(f"[{MODEL_NAME}] Train size: {len(train)} rows")
    print(f"[{MODEL_NAME}] Test size:  {len(test)} rows")

    # ── Step 4 — Create and Fit Prophet Model ─────
    # weekly_seasonality=True — captures Mon-Fri patterns
    # yearly_seasonality=True — captures Jan-Dec patterns
    # daily_seasonality=False — we have daily data so
    #                           this would overfit
    print(f"[{MODEL_NAME}] Fitting model on training data...")

    try:
        model = Prophet(
            weekly_seasonality=True,
            yearly_seasonality=True,
            daily_seasonality=False
        )
        model.fit(train)
    except Exception as e:
        print(f"[{MODEL_NAME}] Model fitting failed: {e}")
        return

    # ── Step 5 — Create Future DataFrame ──────────
    # make_future_dataframe creates a DataFrame of dates
    # extending beyond the training data
    # periods=30 means 30 additional days
    # freq="B" means business days only — skips weekends
    # include_history=True means it includes training dates too
    # so the forecast covers both past and future
    future = model.make_future_dataframe(
        periods=FORECAST_DAYS,
        freq="B",
        include_history=True
    )

    # ── Step 6 — Generate Forecast ────────────────
    # predict() returns a DataFrame with many columns
    # The important ones are:
    # yhat       → predicted value (our prediction)
    # yhat_lower → lower confidence interval
    # yhat_upper → upper confidence interval
    # ds         → the date
    forecast = model.predict(future)

    # ── Step 7 — Extract Backtest Predictions ─────
    # The forecast covers training period + 30 future days
    # We want the last 30 rows of the training period
    # to compare against our actual test values
    # The forecast has len(train) + 30 rows total
    # So rows from len(train)-30 to len(train) are our backtest
    backtest_forecast = forecast.iloc[
        len(train) - FORECAST_DAYS:len(train)
    ]

    actual = test["y"].values.astype(float)
    predicted = backtest_forecast["yhat"].values.astype(float)

    # ── Step 8 — Calculate Metrics ────────────────
    metrics = calculate_metrics(actual, predicted)
    print(f"[{MODEL_NAME}] RMSE: {metrics['RMSE']}")
    print(f"[{MODEL_NAME}] MAPE: {metrics['MAPE']}%")

    # ── Step 9 — Store Metrics ────────────────────
    store_metrics(symbol, MODEL_NAME, metrics["RMSE"], metrics["MAPE"])
    print(f"[{MODEL_NAME}] Metrics stored")

    # ── Step 10 — Refit on ALL Data ───────────────
    # Refit on complete dataset for best future predictions
    # Same pattern as ARIMA — metrics first, then refit
    print(f"[{MODEL_NAME}] Refitting on full dataset...")

    try:
        final_model = Prophet(
            weekly_seasonality=True,
            yearly_seasonality=True,
            daily_seasonality=False
        )
        final_model.fit(prophet_df)
    except Exception as e:
        print(f"[{MODEL_NAME}] Final model fitting failed: {e}")
        return

    # ── Step 11 — Create Future DataFrame ─────────
    # Now create 30 business days BEYOND the last known date
    # make_future_dataframe automatically starts from
    # the last date in the training data
    future_final = final_model.make_future_dataframe(
        periods=FORECAST_DAYS,
        freq="B",
        include_history=False
    )

    # ── Step 12 — Generate Future Predictions ─────
    future_forecast = final_model.predict(future_final)

    last_date = prophet_df["ds"].max()
    print(f"[{MODEL_NAME}] Forecasting from {future_forecast['ds'].iloc[0].date()} to {future_forecast['ds'].iloc[-1].date()}")

    # ── Step 13 — Store Predictions ───────────────
    # Build list of (date, price) tuples
    # store_predictions expects exactly this format
    predictions = [
        (
            future_forecast["ds"].iloc[i].date(),
            round(float(future_forecast["yhat"].iloc[i]), 4)
        )
        for i in range(len(future_forecast))
    ]

    store_predictions(symbol, predictions, MODEL_NAME)
    print(f"[{MODEL_NAME}] Stored {len(predictions)} predictions for {symbol}")
    print(f"[{MODEL_NAME}] Complete for {symbol}")


if __name__ == "__main__":
    import sys as _sys

    conn = get_stock_data.__globals__.get("get_db", None)

    # Check if specific symbols passed as arguments
    if len(_sys.argv) > 1:
        tickers = [s.upper() for s in _sys.argv[1:]]
        print(f"Running Prophet for specified tickers: {tickers}")
    else:
        # Pull all tickers from database dynamically
        from utils import get_db
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute("SELECT symbol FROM tickers ORDER BY symbol ASC")
        tickers = [row[0] for row in cursor.fetchall()]
        cursor.close()
        conn.close()
        print(f"Running Prophet for all {len(tickers)} tickers in database")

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
            continue

    print(f"\n{'=' * 50}")
    print(f"Prophet complete — Success: {success} Failed: {failed}")