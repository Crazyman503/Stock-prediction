import os
import sys
import warnings
from datetime import timedelta

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from utils import calculate_metrics, get_stock_data, store_metrics, store_predictions

MODEL_NAME = "LSTM"
WINDOW = 60
FORECAST_DAYS = 30
EPOCHS = 80
BATCH_SIZE = 256
LEARNING_RATE = 0.001
PATIENCE = 10
MAX_DAILY_RETURN = 0.08

FEATURE_COLUMNS = [
    "return_1",
    "return_5",
    "return_20",
    "range_pct",
    "intraday_return",
    "volume_change",
    "volume_ratio_20",
    "dist_ma_10",
    "dist_ma_30",
    "volatility_10",
    "volatility_20",
    "rsi_14",
    "macd",
    "day_sin",
    "day_cos",
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[LSTM] Using device: {DEVICE}")
if torch.cuda.is_available():
    print(f"[LSTM] GPU: {torch.cuda.get_device_name(0)}")
    torch.cuda.empty_cache()


class StockLSTM(nn.Module):
    def __init__(self, input_size=len(FEATURE_COLUMNS), hidden_size=64, num_layers=2, dropout=0.25):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_size, 32)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(32, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.dropout(out[:, -1, :])
        out = self.fc1(out)
        out = self.relu(out)
        return self.fc2(out)


def rsi(series, window=14):
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = -delta.clip(upper=0).rolling(window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def feature_frame(df):
    frame = df.copy().sort_index()
    for column in ["open", "high", "low", "close", "volume"]:
        if column not in frame.columns:
            frame[column] = frame["close"] if column != "volume" else 0
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=["close"])
    frame["return_1"] = frame["close"].pct_change().clip(-0.2, 0.2)
    frame["return_5"] = frame["close"].pct_change(5).clip(-0.35, 0.35)
    frame["return_20"] = frame["close"].pct_change(20).clip(-0.6, 0.6)
    frame["range_pct"] = ((frame["high"] - frame["low"]) / frame["close"]).clip(0, 0.2)
    frame["intraday_return"] = (frame["close"] / frame["open"].replace(0, np.nan) - 1).clip(-0.2, 0.2)
    frame["volume_change"] = frame["volume"].pct_change().clip(-2, 2)
    frame["volume_ma_20"] = frame["volume"].rolling(20).mean()
    frame["volume_ratio_20"] = (frame["volume"] / frame["volume_ma_20"].replace(0, np.nan)).clip(0, 5)
    frame["ma_10"] = frame["close"].rolling(10).mean()
    frame["ma_30"] = frame["close"].rolling(30).mean()
    frame["dist_ma_10"] = (frame["close"] / frame["ma_10"] - 1).clip(-0.5, 0.5)
    frame["dist_ma_30"] = (frame["close"] / frame["ma_30"] - 1).clip(-0.7, 0.7)
    frame["volatility_10"] = frame["return_1"].rolling(10).std()
    frame["volatility_20"] = frame["return_1"].rolling(20).std()
    frame["rsi_14"] = (rsi(frame["close"], 14) / 100).clip(0, 1)
    ema_12 = frame["close"].ewm(span=12, adjust=False).mean()
    ema_26 = frame["close"].ewm(span=26, adjust=False).mean()
    frame["macd"] = ((ema_12 - ema_26) / frame["close"]).clip(-0.2, 0.2)
    frame["day_sin"] = np.sin(2 * np.pi * frame.index.dayofweek / 5)
    frame["day_cos"] = np.cos(2 * np.pi * frame.index.dayofweek / 5)
    frame["target_return"] = frame["close"].pct_change().shift(-1).clip(-MAX_DAILY_RETURN, MAX_DAILY_RETURN)
    return frame.dropna(subset=FEATURE_COLUMNS + ["target_return"])


def make_sequences(frame, scaled_features):
    x, y, base_prices = [], [], []
    for i in range(WINDOW, len(frame)):
        x.append(scaled_features[i - WINDOW:i])
        y.append(frame["target_return"].iloc[i])
        base_prices.append(frame["close"].iloc[i])
    return np.array(x), np.array(y), np.array(base_prices)


def train_model(model, x_train, y_train):
    x_tensor = torch.FloatTensor(x_train).to(DEVICE)
    y_tensor = torch.FloatTensor(y_train).unsqueeze(1).to(DEVICE)
    loader = DataLoader(TensorDataset(x_tensor, y_tensor), batch_size=BATCH_SIZE, shuffle=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    criterion = nn.SmoothL1Loss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    best_loss = float("inf")
    best_weights = None
    patience_counter = 0

    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0
        for x_batch, y_batch in loader:
            optimizer.zero_grad()
            loss = criterion(model(x_batch), y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(loader)
        scheduler.step(avg_loss)
        if avg_loss < best_loss:
            best_loss = avg_loss
            best_weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"[LSTM] Early stopping at epoch {epoch + 1}")
                break

    if best_weights:
        model.load_state_dict(best_weights)
    return model


def predict_returns(model, x):
    model.eval()
    with torch.no_grad():
        values = model(torch.FloatTensor(x).to(DEVICE)).cpu().numpy().flatten()
    return np.clip(values, -MAX_DAILY_RETURN, MAX_DAILY_RETURN)


def append_forecast_row(df, next_date, next_price):
    last_close = float(df["close"].iloc[-1])
    average_range = float(((df["high"] - df["low"]) / df["close"]).tail(20).mean())
    average_volume = float(df["volume"].tail(20).mean())
    high = max(last_close, next_price) * (1 + average_range / 4)
    low = min(last_close, next_price) * (1 - average_range / 4)
    next_row = pd.DataFrame(
        {
            "open": [last_close],
            "high": [high],
            "low": [low],
            "close": [next_price],
            "volume": [average_volume],
        },
        index=[next_date],
    )
    return pd.concat([df, next_row])


def run_lstm(symbol: str):
    print(f"\n[{MODEL_NAME}] Starting for {symbol}...")
    df = get_stock_data(symbol)
    if df is None or len(df) < WINDOW + FORECAST_DAYS + 40:
        print(f"[{MODEL_NAME}] Not enough data for {symbol}")
        return

    frame = feature_frame(df)
    if len(frame) < WINDOW + FORECAST_DAYS:
        print(f"[{MODEL_NAME}] Not enough engineered data for {symbol}")
        return

    split = len(frame) - FORECAST_DAYS
    scaler = StandardScaler()
    scaler.fit(frame[FEATURE_COLUMNS].iloc[:split])
    scaled_features = scaler.transform(frame[FEATURE_COLUMNS])
    x, y, base_prices = make_sequences(frame, scaled_features)

    train_end = len(x) - FORECAST_DAYS
    x_train, x_test = x[:train_end], x[train_end:]
    y_train, y_test = y[:train_end], y[train_end:]
    test_base_prices = base_prices[train_end:]
    print(f"[{MODEL_NAME}] Loaded {len(df)} rows, engineered {len(frame)} rows")
    print(f"[{MODEL_NAME}] Train: {len(x_train)} Test: {len(x_test)} Features: {len(FEATURE_COLUMNS)}")

    model = StockLSTM().to(DEVICE)
    print(f"[{MODEL_NAME}] Training on {DEVICE}...")
    model = train_model(model, x_train, y_train)
    print(f"[{MODEL_NAME}] Training complete")

    predicted_returns = predict_returns(model, x_test)
    backtest_predictions = test_base_prices * (1 + predicted_returns)
    actual_prices = test_base_prices * (1 + y_test)
    metrics = calculate_metrics(actual_prices, backtest_predictions)
    print(f"[{MODEL_NAME}] RMSE: {metrics['RMSE']} MAPE: {metrics['MAPE']}%")
    store_metrics(symbol, MODEL_NAME, metrics["RMSE"], metrics["MAPE"])

    forecast_df = df.copy()
    future_dates = pd.bdate_range(start=forecast_df.index[-1] + timedelta(days=1), periods=FORECAST_DAYS)
    predictions = []
    for future_date in future_dates:
        current_frame = feature_frame(forecast_df)
        if len(current_frame) < WINDOW:
            break
        current_features = scaler.transform(current_frame[FEATURE_COLUMNS])
        sequence = current_features[-WINDOW:].reshape(1, WINDOW, len(FEATURE_COLUMNS))
        next_return = float(predict_returns(model, sequence)[0])
        last_close = float(forecast_df["close"].iloc[-1])
        next_price = max(0.01, last_close * (1 + next_return))
        predictions.append((future_date.date(), round(next_price, 4)))
        forecast_df = append_forecast_row(forecast_df, future_date, next_price)

    print(f"[{MODEL_NAME}] Forecasting {future_dates[0].date()} to {future_dates[-1].date()}")
    store_predictions(symbol, predictions, MODEL_NAME)
    print(f"[{MODEL_NAME}] Stored {len(predictions)} predictions")
    print(f"[{MODEL_NAME}] Complete for {symbol}")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    import sys as _sys

    args = [arg for arg in _sys.argv[1:] if not arg.startswith("--")]
    if args:
        tickers = [s.upper() for s in args]
    else:
        from utils import get_db

        conn = get_db()
        cursor = conn.cursor()
        cursor.execute("SELECT symbol FROM tickers ORDER BY symbol ASC")
        tickers = [row[0] for row in cursor.fetchall()]
        cursor.close()
        conn.close()

    print(f"Running LSTM for {len(tickers)} tickers")
    success = 0
    failed = 0
    for symbol in tickers:
        try:
            run_lstm(symbol)
            success += 1
        except Exception as e:
            print(f"[{MODEL_NAME}] Failed for {symbol}: {e}")
            failed += 1

    print(f"\nLSTM complete - Success: {success} Failed: {failed}")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
