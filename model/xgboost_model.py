import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from datetime import timedelta
import warnings
import sys
import os

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from utils import (
    get_stock_data,
    calculate_metrics,
    store_predictions,
    store_metrics
)

MODEL_NAME = "XGBoost"
FORECAST_DAYS = 30
LAG_DAYS = [1, 2, 3, 5, 10, 20]
MA_WINDOWS = [7, 14, 21, 30]
EMA_WINDOWS = [7, 14, 21]

def engineer_features(df):
    feature_df = df.copy()

    for lag in LAG_DAYS:
        feature_df[f"lag_{lag}"] = feature_df["close"].shift(lag)

    for window in MA_WINDOWS:
        feature_df[f"ma_{window}"] = feature_df["close"].rolling(window).mean()

    for window in EMA_WINDOWS:
        feature_df[f"ema_{window}"] = feature_df["close"].ewm(span=window).mean()

    feature_df["price_change"] = feature_df["close"].diff(1)
    feature_df["price_change_pct"] = feature_df["close"].pct_change(1) * 100
    feature_df["momentum_5"] = feature_df["close"] - feature_df["close"].shift(5)
    feature_df["volatility_10"] = feature_df["close"].rolling(10).std()
    feature_df["volatility_20"] = feature_df["close"].rolling(20).std()
    feature_df["dist_ma_7"] = feature_df["close"] - feature_df["ma_7"]
    feature_df["dist_ma_21"] = feature_df["close"] - feature_df["ma_21"]
    feature_df["day_of_week"] = feature_df.index.dayofweek
    feature_df["month"] = feature_df.index.month
    feature_df["quarter"] = feature_df.index.quarter

    feature_df.dropna(inplace=True)
    return feature_df

def run_xgboost(symbol: str):
    print(f"\n[{MODEL_NAME}] Starting for {symbol}...")

    df = get_stock_data(symbol)
    if df is None or len(df) == 0:
        print(f"[{MODEL_NAME}] No data found for {symbol}")
        return

    df["close"] = df["close"].astype(float)
    print(f"[{MODEL_NAME}] Loaded {len(df)} rows for {symbol}")

    feature_df = engineer_features(df)
    print(f"[{MODEL_NAME}] Features engineered — {len(feature_df)} rows")

    feature_columns = [col for col in feature_df.columns if col != "close"]
    X = feature_df[feature_columns].values
    y = feature_df["close"].values

    split = len(X) - FORECAST_DAYS
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    print(f"[{MODEL_NAME}] Train: {len(X_train)} Test: {len(X_test)} Features: {len(feature_columns)}")

    model = XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
        early_stopping_rounds=50,
        eval_metric="rmse",
        verbosity=0
    )

    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    print(f"[{MODEL_NAME}] Training complete — best iteration: {model.best_iteration}")

    backtest_predictions = model.predict(X_test)
    metrics = calculate_metrics(y_test, backtest_predictions)
    print(f"[{MODEL_NAME}] RMSE: {metrics['RMSE']} MAPE: {metrics['MAPE']}%")

    store_metrics(symbol, MODEL_NAME, metrics["RMSE"], metrics["MAPE"])
    print(f"[{MODEL_NAME}] Metrics stored")

    final_model = XGBRegressor(
        n_estimators=model.best_iteration + 1,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
        verbosity=0
    )
    final_model.fit(X, y, verbose=False)

    forecast_df = feature_df.copy()
    future_dates = pd.bdate_range(
        start=df.index[-1] + timedelta(days=1),
        periods=FORECAST_DAYS
    )
    future_predictions = []

    for future_date in future_dates:
        last_close = forecast_df["close"].iloc[-1]
        new_row = {}

        for lag in LAG_DAYS:
            new_row[f"lag_{lag}"] = forecast_df["close"].iloc[-lag] if len(forecast_df) >= lag else last_close

        for window in MA_WINDOWS:
            new_row[f"ma_{window}"] = forecast_df["close"].tail(window).mean()

        for window in EMA_WINDOWS:
            new_row[f"ema_{window}"] = forecast_df["close"].ewm(span=window).mean().iloc[-1]

        new_row["price_change"] = last_close - forecast_df["close"].iloc[-2]
        new_row["price_change_pct"] = (last_close / forecast_df["close"].iloc[-2] - 1) * 100
        new_row["momentum_5"] = last_close - forecast_df["close"].iloc[-5] if len(forecast_df) >= 5 else 0
        new_row["volatility_10"] = forecast_df["close"].tail(10).std()
        new_row["volatility_20"] = forecast_df["close"].tail(20).std()
        new_row["dist_ma_7"] = last_close - new_row["ma_7"]
        new_row["dist_ma_21"] = last_close - new_row["ma_21"]
        new_row["day_of_week"] = future_date.dayofweek
        new_row["month"] = future_date.month
        new_row["quarter"] = future_date.quarter

        feature_values = np.array([new_row[col] for col in feature_columns]).reshape(1, -1)
        next_price = float(final_model.predict(feature_values)[0])
        future_predictions.append((future_date.date(), round(next_price, 4)))

        new_close_row = pd.DataFrame({"close": [next_price]}, index=[future_date])
        forecast_df = pd.concat([forecast_df, new_close_row])

    print(f"[{MODEL_NAME}] Forecasting {future_dates[0].date()} to {future_dates[-1].date()}")

    store_predictions(symbol, future_predictions, MODEL_NAME)
    print(f"[{MODEL_NAME}] Stored {len(future_predictions)} predictions")
    print(f"[{MODEL_NAME}] Complete for {symbol}")


if __name__ == "__main__":
    import sys as _sys

    if len(_sys.argv) > 1:
        tickers = [s.upper() for s in _sys.argv[1:]]
        print(f"Running XGBoost for: {tickers}")
        for symbol in tickers:
            try:
                run_xgboost(symbol)
            except Exception as e:
                print(f"[{MODEL_NAME}] Failed for {symbol}: {e}")
    else:
        from utils import get_db
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute("SELECT symbol FROM tickers ORDER BY symbol ASC")
        tickers = [row[0] for row in cursor.fetchall()]
        cursor.close()
        conn.close()

        print(f"Running XGBoost for all {len(tickers)} tickers")
        print("=" * 50)

        success = 0
        failed = 0

        for symbol in tickers:
            try:
                run_xgboost(symbol)
                success += 1
            except Exception as e:
                print(f"[{MODEL_NAME}] Failed for {symbol}: {e}")
                failed += 1

        print(f"\n{'=' * 50}")
        print(f"XGBoost complete — Success: {success} Failed: {failed}")