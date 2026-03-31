import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from datetime import date, timedelta
import warnings
import sys
import os
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env.local'))
# Suppress statsmodels convergence warnings
# These are normal and don't affect results
warnings.filterwarnings("ignore")

# Add model directory to path so we can import utils
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from utils import (
    get_stock_data,
    calculate_metrics,
    store_predictions,
    store_metrics, get_db
)

MODEL_NAME = "ARIMA"
FORECAST_DAYS = 30
ORDER = (5, 1, 0)  # p=5, d=1, q=0

def run_arima(symbol: str):
    print(f"\n[{MODEL_NAME}] Starting for {symbol}...")

    # ── Step 1 — Pull Data ────────────────────────
    # get_stock_data returns a DataFrame with date as index
    # and close as a column — convert to float to avoid
    # PostgreSQL Decimal type issues later
    df = get_stock_data(symbol)

    if df is None or len(df) == 0:
        print(f"[{MODEL_NAME}] No data found for {symbol}")
        return

    # Convert close to float — PostgreSQL returns Decimal type
    # which causes issues with ARIMA and numpy operations
    df["close"] = df["close"].astype(float)

    print(f"[{MODEL_NAME}] Loaded {len(df)} rows for {symbol}")

    # ── Step 2 — Split Train and Test ─────────────
    # Hold out last 30 days for backtesting
    # Train on everything before that
    # This simulates real world performance —
    # how well would the model have predicted the last 30 days
    train = df.iloc[:-FORECAST_DAYS]
    test = df.iloc[-FORECAST_DAYS:]

    print(f"[{MODEL_NAME}] Train size: {len(train)} rows")
    print(f"[{MODEL_NAME}] Test size:  {len(test)} rows")

    # ── Step 3 — Fit ARIMA on Training Data ───────
    # ORDER = (p, d, q)
    # p=5 → use last 5 days as predictors
    # d=1 → difference once to remove trend
    # q=0 → no moving average component
    # We fit on train["close"] — just the price series
    print(f"[{MODEL_NAME}] Fitting ARIMA{ORDER} on training data...")

    try:
        model = ARIMA(train["close"], order=ORDER)
        fitted_model = model.fit()
    except Exception as e:
        print(f"[{MODEL_NAME}] Model fitting failed: {e}")
        return

    # ── Step 4 — Backtest on Test Period ──────────
    # forecast(steps=30) generates 30 predictions
    # starting from where training data ended
    # These predictions cover the same period as our test set
    backtest_predictions = fitted_model.forecast(steps=FORECAST_DAYS)

    # Convert to numpy array for metric calculation
    actual = test["close"].values.astype(float)
    predicted = np.array(backtest_predictions)

    # ── Step 5 — Calculate Metrics ────────────────
    # RMSE — average error in dollars
    # MAPE — average error as percentage
    # Lower is better for both
    metrics = calculate_metrics(actual, predicted)
    print(f"[{MODEL_NAME}] RMSE: {metrics['RMSE']}")
    print(f"[{MODEL_NAME}] MAPE: {metrics['MAPE']}%")

    # ── Step 6 — Store Metrics ────────────────────
    # Save to model_metrics table so frontend can
    # display and compare accuracy across models
    store_metrics(symbol, MODEL_NAME, metrics["RMSE"], metrics["MAPE"])
    print(f"[{MODEL_NAME}] Metrics stored")

    # ── Step 7 — Refit on ALL Data ────────────────
    # Now that we have metrics we refit on the full dataset
    # This gives the best possible forecast since it uses
    # all available data including the test period
    print(f"[{MODEL_NAME}] Refitting on full dataset...")

    try:
        final_model = ARIMA(df["close"], order=ORDER)
        final_fitted = final_model.fit()
    except Exception as e:
        print(f"[{MODEL_NAME}] Final model fitting failed: {e}")
        return

    # ── Step 8 — Generate Future Business Dates ───
    # pd.bdate_range generates business days only
    # This skips weekends since markets are closed
    # start = day after the last date in our dataset
    last_date = df.index[-1]
    future_dates = pd.bdate_range(
        start=last_date + timedelta(days=1),
        periods=FORECAST_DAYS
    )

    print(f"[{MODEL_NAME}] Forecasting from {future_dates[0].date()} to {future_dates[-1].date()}")

    # ── Step 9 — Forecast Next 30 Business Days ───
    # forecast() generates predictions for the next N steps
    # Each step is one trading day
    future_forecast = final_fitted.forecast(steps=FORECAST_DAYS)

    # ── Step 10 — Store Predictions ───────────────
    # Build list of (date, price) tuples
    # store_predictions expects exactly this format
    predictions = [
        (future_dates[i].date(), round(float(future_forecast.iloc[i]), 4))
        for i in range(FORECAST_DAYS)
    ]

    store_predictions(symbol, predictions, MODEL_NAME)
    print(f"[{MODEL_NAME}] Stored {len(predictions)} predictions for {symbol}")
    print(f"[{MODEL_NAME}] Complete for {symbol}")

if __name__ == "__main__":
    import sys

    conn = get_db()
    cursor = conn.cursor()

    if len(sys.argv) > 1:
        tickers = [s.upper() for s in sys.argv[1:]]
        print(f"Running ARIMA for specified tickers: {tickers}")
    else:
        # Pull all tickers from database dynamically
        cursor.execute("SELECT symbol FROM tickers ORDER BY symbol ASC")
        tickers = [row[0] for row in cursor.fetchall()]
        print(f"Running ARIMA for all {len(tickers)} tickers in database")

    cursor.close()
    conn.close()

    print("=" * 50)

    success = 0
    failed = 0

    for symbol in tickers:
        try:
            run_arima(symbol)
            success += 1
        except Exception as e:
            print(f"[ARIMA] Failed for {symbol}: {e}")
            failed += 1
            continue

    print(f"\n{'=' * 50}")
    print(f"ARIMA complete — Success: {success} Failed: {failed}")