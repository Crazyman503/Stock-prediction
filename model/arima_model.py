import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from datetime import timedelta
import warnings
import sys
import os
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env.local'))
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from utils import (
    get_stock_data,
    calculate_metrics,
    store_predictions,
    store_metrics,
    get_db
)

MODEL_NAME = "ARIMA"
FORECAST_DAYS = 30
ORDER = (5, 1, 0)

def run_arima(symbol: str):
    print(f"\n[{MODEL_NAME}] Starting for {symbol}...")

    df = get_stock_data(symbol)
    if df is None or len(df) == 0:
        print(f"[{MODEL_NAME}] No data found for {symbol}")
        return

    df["close"] = df["close"].astype(float)
    print(f"[{MODEL_NAME}] Loaded {len(df)} rows for {symbol}")

    train = df.iloc[:-FORECAST_DAYS]
    test = df.iloc[-FORECAST_DAYS:]
    print(f"[{MODEL_NAME}] Train: {len(train)} Test: {len(test)}")

    try:
        model = ARIMA(train["close"], order=ORDER)
        fitted_model = model.fit()
    except Exception as e:
        print(f"[{MODEL_NAME}] Fitting failed: {e}")
        return

    backtest_predictions = fitted_model.forecast(steps=FORECAST_DAYS)
    actual = test["close"].values.astype(float)
    predicted = np.array(backtest_predictions)

    metrics = calculate_metrics(actual, predicted)
    print(f"[{MODEL_NAME}] RMSE: {metrics['RMSE']} MAPE: {metrics['MAPE']}%")

    store_metrics(symbol, MODEL_NAME, metrics["RMSE"], metrics["MAPE"])
    print(f"[{MODEL_NAME}] Metrics stored")

    try:
        final_model = ARIMA(df["close"], order=ORDER)
        final_fitted = final_model.fit()
    except Exception as e:
        print(f"[{MODEL_NAME}] Final fitting failed: {e}")
        return

    last_date = df.index[-1]
    future_dates = pd.bdate_range(
        start=last_date + timedelta(days=1),
        periods=FORECAST_DAYS
    )

    print(f"[{MODEL_NAME}] Forecasting {future_dates[0].date()} to {future_dates[-1].date()}")

    future_forecast = final_fitted.forecast(steps=FORECAST_DAYS)
    predictions = [
        (future_dates[i].date(), round(float(future_forecast.iloc[i]), 4))
        for i in range(FORECAST_DAYS)
    ]

    store_predictions(symbol, predictions, MODEL_NAME)
    print(f"[{MODEL_NAME}] Stored {len(predictions)} predictions for {symbol}")
    print(f"[{MODEL_NAME}] Complete for {symbol} ✓")


if __name__ == "__main__":
    import sys

    conn = get_db()
    cursor = conn.cursor()

    if len(sys.argv) > 1:
        tickers = [s.upper() for s in sys.argv[1:]]
        print(f"Running ARIMA for: {tickers}")
    else:
        cursor.execute("SELECT symbol FROM tickers ORDER BY symbol ASC")
        tickers = [row[0] for row in cursor.fetchall()]
        print(f"Running ARIMA for all {len(tickers)} tickers")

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

    print(f"\n{'=' * 50}")
    print(f"ARIMA complete — Success: {success} Failed: {failed}")