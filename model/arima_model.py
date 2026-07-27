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
PRICE_ORDER = (5, 1, 0)
RETURN_ORDER = (2, 0, 2)
MAX_DAILY_RETURN = 0.08

def clean_returns(close_series):
    returns = np.log(close_series / close_series.shift(1))
    return returns.replace([np.inf, -np.inf], np.nan).dropna().clip(
        -MAX_DAILY_RETURN,
        MAX_DAILY_RETURN
    )

def prices_from_returns(start_price, returns):
    prices = []
    current_price = float(start_price)
    for next_return in returns:
        current_price = max(0.01, current_price * float(np.exp(next_return)))
        prices.append(current_price)
    return np.array(prices)

def forecast_price_model(train_close, steps):
    model = ARIMA(train_close, order=PRICE_ORDER)
    fitted = model.fit()
    return np.array(fitted.forecast(steps=steps)), fitted

def forecast_return_model(train_close, steps):
    returns = clean_returns(train_close)
    model = ARIMA(returns, order=RETURN_ORDER)
    fitted = model.fit()
    forecast_returns = np.array(fitted.forecast(steps=steps))
    return prices_from_returns(train_close.iloc[-1], forecast_returns), fitted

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

    actual = test["close"].values.astype(float)
    candidates = []
    try:
        predicted, _ = forecast_price_model(train["close"], FORECAST_DAYS)
        candidates.append(("price", predicted, calculate_metrics(actual, predicted)))
    except Exception as e:
        print(f"[{MODEL_NAME}] Price-level candidate failed: {e}")

    try:
        predicted, _ = forecast_return_model(train["close"], FORECAST_DAYS)
        candidates.append(("returns", predicted, calculate_metrics(actual, predicted)))
    except Exception as e:
        print(f"[{MODEL_NAME}] Return candidate failed: {e}")

    if not candidates:
        print(f"[{MODEL_NAME}] All candidates failed")
        return

    selected_name, _, metrics = min(candidates, key=lambda item: item[2]["MAPE"])
    print(f"[{MODEL_NAME}] Selected {selected_name} candidate")
    print(f"[{MODEL_NAME}] RMSE: {metrics['RMSE']} MAPE: {metrics['MAPE']}%")

    store_metrics(symbol, MODEL_NAME, metrics["RMSE"], metrics["MAPE"])
    print(f"[{MODEL_NAME}] Metrics stored")

    try:
        if selected_name == "returns":
            final_forecast, _ = forecast_return_model(df["close"], FORECAST_DAYS)
        else:
            final_forecast, _ = forecast_price_model(df["close"], FORECAST_DAYS)
    except Exception as e:
        print(f"[{MODEL_NAME}] Final fitting failed: {e}")
        return

    last_date = df.index[-1]
    future_dates = pd.bdate_range(
        start=last_date + timedelta(days=1),
        periods=FORECAST_DAYS
    )

    print(f"[{MODEL_NAME}] Forecasting {future_dates[0].date()} to {future_dates[-1].date()}")

    predictions = [
        (future_dates[i].date(), round(float(final_forecast[i]), 4))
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
