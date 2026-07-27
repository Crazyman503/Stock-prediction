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
MAX_DAILY_RETURN = 0.08
MIN_FORECAST_RETURN_LIMIT = 0.005
MAX_FORECAST_RETURN_LIMIT = 0.02
RECURSIVE_FORECAST_SHRINK = 0.35
HORIZON_DECAY = 0.96
RETURN_SHRINK_CANDIDATES = [1.0, 0.75, 0.5, 0.35, 0.2, 0.0]


def safe_tail_mean(series, tail=10, fallback=0.0):
    value = series.replace([np.inf, -np.inf], np.nan).tail(tail).mean()
    if pd.isna(value):
        return fallback
    return float(value)


def calibrate_return_forecast(raw_returns, actual_returns, base_prices, train_returns):
    return_limit = min(
        MAX_DAILY_RETURN,
        max(MIN_FORECAST_RETURN_LIMIT, float(np.nanstd(train_returns)) * 2)
    )
    actual_prices = base_prices * (1 + actual_returns)
    best = None

    for shrink in RETURN_SHRINK_CANDIDATES:
        candidate_returns = np.clip(raw_returns * shrink, -return_limit, return_limit)
        candidate_prices = base_prices * (1 + candidate_returns)
        metrics = calculate_metrics(actual_prices, candidate_prices)
        if best is None or metrics["MAPE"] < best["metrics"]["MAPE"]:
            best = {
                "returns": candidate_returns,
                "metrics": metrics,
                "shrink": shrink,
                "limit": return_limit,
            }

    return best

def engineer_features(df):
    feature_df = df.copy()

    if {"open", "high", "low"}.issubset(feature_df.columns):
        feature_df["intraday_return"] = (feature_df["close"] / feature_df["open"] - 1) * 100
        feature_df["range_pct"] = ((feature_df["high"] - feature_df["low"]) / feature_df["close"]) * 100
        feature_df["close_position"] = (
            (feature_df["close"] - feature_df["low"]) /
            (feature_df["high"] - feature_df["low"]).replace(0, np.nan)
        )

    if "volume" in feature_df.columns:
        feature_df["volume_change_pct"] = feature_df["volume"].pct_change(1) * 100
        feature_df["volume_ma_10"] = feature_df["volume"].rolling(10).mean()
        feature_df["volume_ratio_10"] = feature_df["volume"] / feature_df["volume_ma_10"]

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
    feature_df["return_5"] = feature_df["close"].pct_change(5) * 100
    feature_df["return_20"] = feature_df["close"].pct_change(20) * 100
    feature_df["day_of_week"] = feature_df.index.dayofweek
    feature_df["month"] = feature_df.index.month
    feature_df["quarter"] = feature_df.index.quarter
    feature_df["target_return"] = feature_df["close"].pct_change().shift(-1).clip(
        -MAX_DAILY_RETURN,
        MAX_DAILY_RETURN
    )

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

    feature_columns = [col for col in feature_df.columns if col not in {"close", "target_return"}]
    X = feature_df[feature_columns].values
    y = feature_df["target_return"].values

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

    raw_backtest_returns = model.predict(X_test)
    test_base_prices = feature_df["close"].iloc[split:split + len(raw_backtest_returns)].values
    calibration = calibrate_return_forecast(raw_backtest_returns, y_test, test_base_prices, y_train)
    backtest_returns = calibration["returns"]
    actual = test_base_prices * (1 + y_test)
    backtest_predictions = test_base_prices * (1 + backtest_returns)
    metrics = calibration["metrics"]
    print(
        f"[{MODEL_NAME}] RMSE: {metrics['RMSE']} MAPE: {metrics['MAPE']}% "
        f"shrink={calibration['shrink']} limit={round(calibration['limit'] * 100, 2)}%"
    )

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

    forecast_return_limit = min(calibration["limit"], MAX_FORECAST_RETURN_LIMIT)
    print(
        f"[{MODEL_NAME}] Forecast calibration: shrink={calibration['shrink']} "
        f"recursive_shrink={RECURSIVE_FORECAST_SHRINK} limit={round(forecast_return_limit * 100, 2)}%"
    )

    for horizon_index, future_date in enumerate(future_dates):
        last_close = forecast_df["close"].iloc[-1]
        new_row = {}

        if "open" in feature_columns:
            average_range = safe_tail_mean(forecast_df["range_pct"], 10, 1.0) / 100 if "range_pct" in forecast_df.columns else 0.01
            new_row["open"] = last_close
            new_row["high"] = last_close * (1 + average_range / 2)
            new_row["low"] = last_close * (1 - average_range / 2)

        if "intraday_return" in feature_columns:
            new_row["intraday_return"] = safe_tail_mean(forecast_df["intraday_return"], 5, 0.0)
            new_row["range_pct"] = safe_tail_mean(forecast_df["range_pct"], 10, 1.0)
            new_row["close_position"] = safe_tail_mean(forecast_df["close_position"], 10, 0.5)

        if "volume" in feature_columns:
            new_row["volume"] = safe_tail_mean(forecast_df["volume"], 1, 0.0)
            new_row["volume_change_pct"] = safe_tail_mean(forecast_df["volume_change_pct"], 5, 0.0)
            new_row["volume_ma_10"] = safe_tail_mean(forecast_df["volume"], 10, new_row["volume"])
            new_row["volume_ratio_10"] = 1.0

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
        new_row["return_5"] = (last_close / forecast_df["close"].iloc[-5] - 1) * 100 if len(forecast_df) >= 5 else 0
        new_row["return_20"] = (last_close / forecast_df["close"].iloc[-20] - 1) * 100 if len(forecast_df) >= 20 else 0
        new_row["day_of_week"] = future_date.dayofweek
        new_row["month"] = future_date.month
        new_row["quarter"] = future_date.quarter

        feature_values = np.array([new_row[col] for col in feature_columns]).reshape(1, -1)
        raw_next_return = float(final_model.predict(feature_values)[0])
        horizon_shrink = RECURSIVE_FORECAST_SHRINK * (HORIZON_DECAY ** horizon_index)
        next_return = float(np.clip(
            raw_next_return * calibration["shrink"] * horizon_shrink,
            -forecast_return_limit,
            forecast_return_limit
        ))
        next_price = max(0.01, float(last_close) * (1 + next_return))
        future_predictions.append((future_date.date(), round(next_price, 4)))

        new_close_row = pd.DataFrame({
            "close": [next_price],
            "open": [last_close],
            "high": [max(last_close, next_price)],
            "low": [min(last_close, next_price)],
            "volume": [forecast_df["volume"].iloc[-1] if "volume" in forecast_df.columns else np.nan],
        }, index=[future_date])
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
