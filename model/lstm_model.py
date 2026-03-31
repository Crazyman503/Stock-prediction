import numpy as np
import pandas as pd
from datetime import timedelta
import warnings
import sys
import os

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from utils import (
    get_stock_data,
    scale_data,
    create_sequences,
    calculate_metrics,
    store_predictions,
    store_metrics
)

MODEL_NAME = "LSTM"
WINDOW = 60
FORECAST_DAYS = 30
EPOCHS = 100
BATCH_SIZE = 256
LEARNING_RATE = 0.001
PATIENCE = 10

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[LSTM] Using device: {DEVICE}")
if torch.cuda.is_available():
    print(f"[LSTM] GPU: {torch.cuda.get_device_name(0)}")
    torch.cuda.empty_cache()

class StockLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=128, num_layers=3, dropout=0.2):
        super(StockLSTM, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout
        )
        self.batch_norm = nn.BatchNorm1d(hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_size, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.batch_norm(out)
        out = self.dropout(out)
        out = self.fc1(out)
        out = self.relu(out)
        out = self.fc2(out)
        return out

def train_model(model, X_train, y_train):
    X_tensor = torch.FloatTensor(X_train).to(DEVICE)
    y_tensor = torch.FloatTensor(y_train).unsqueeze(1).to(DEVICE)

    dataset = TensorDataset(X_tensor, y_tensor)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5, factor=0.5
    )

    best_loss = float("inf")
    patience_counter = 0
    best_weights = None

    model.train()

    for epoch in range(EPOCHS):
        epoch_loss = 0
        for X_batch, y_batch in loader:
            optimizer.zero_grad()
            predictions = model(X_batch)
            loss = criterion(predictions, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(loader)
        scheduler.step(avg_loss)

        if avg_loss < best_loss:
            best_loss = avg_loss
            patience_counter = 0
            best_weights = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"[LSTM] Early stopping at epoch {epoch + 1}")
                break

    if best_weights:
        model.load_state_dict(best_weights)

    return model

def run_lstm(symbol: str):
    print(f"\n[{MODEL_NAME}] Starting for {symbol}...")

    df = get_stock_data(symbol)
    if df is None or len(df) == 0:
        print(f"[{MODEL_NAME}] No data found for {symbol}")
        return

    df["close"] = df["close"].astype(float)
    print(f"[{MODEL_NAME}] Loaded {len(df)} rows for {symbol}")

    scaled, scaler = scale_data(df)
    X, y = create_sequences(scaled, WINDOW)
    X = X.reshape((X.shape[0], X.shape[1], 1))

    split = len(X) - FORECAST_DAYS
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    print(f"[{MODEL_NAME}] Train: {len(X_train)} Test: {len(X_test)}")

    model = StockLSTM().to(DEVICE)
    print(f"[{MODEL_NAME}] Training on {DEVICE}...")
    model = train_model(model, X_train, y_train)
    print(f"[{MODEL_NAME}] Training complete")

    model.eval()
    with torch.no_grad():
        X_test_tensor = torch.FloatTensor(X_test).to(DEVICE)
        backtest_scaled = model(X_test_tensor).cpu().numpy().flatten()

    backtest_predictions = scaler.inverse_transform(
        backtest_scaled.reshape(-1, 1)
    ).flatten()
    actual = scaler.inverse_transform(
        y_test.reshape(-1, 1)
    ).flatten()

    metrics = calculate_metrics(actual, backtest_predictions)
    print(f"[{MODEL_NAME}] RMSE: {metrics['RMSE']} MAPE: {metrics['MAPE']}%")

    store_metrics(symbol, MODEL_NAME, metrics["RMSE"], metrics["MAPE"])
    print(f"[{MODEL_NAME}] Metrics stored")

    print(f"[{MODEL_NAME}] Generating forecast...")
    model.eval()

    last_sequence = scaled[-WINDOW:].flatten()
    future_scaled = []

    with torch.no_grad():
        for _ in range(FORECAST_DAYS):
            input_seq = torch.FloatTensor(
                last_sequence[-WINDOW:].reshape(1, WINDOW, 1)
            ).to(DEVICE)
            next_pred = model(input_seq).cpu().item()
            future_scaled.append(next_pred)
            last_sequence = np.append(last_sequence, next_pred)

    future_prices = scaler.inverse_transform(
        np.array(future_scaled).reshape(-1, 1)
    ).flatten()

    last_date = df.index[-1]
    future_dates = pd.bdate_range(
        start=last_date + timedelta(days=1),
        periods=FORECAST_DAYS
    )

    print(f"[{MODEL_NAME}] Forecasting {future_dates[0].date()} to {future_dates[-1].date()}")

    predictions = [
        (future_dates[i].date(), round(float(future_prices[i]), 4))
        for i in range(FORECAST_DAYS)
    ]

    store_predictions(symbol, predictions, MODEL_NAME)
    print(f"[{MODEL_NAME}] Stored {len(predictions)} predictions")
    print(f"[{MODEL_NAME}] Complete for {symbol} ✓")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    import sys as _sys

    if len(_sys.argv) > 1:
        tickers = [s.upper() for s in _sys.argv[1:]]
        print(f"Running LSTM for: {tickers}")
        for symbol in tickers:
            try:
                run_lstm(symbol)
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

        print(f"Running LSTM for all {len(tickers)} tickers")
        print("=" * 50)

        success = 0
        failed = 0

        for symbol in tickers:
            try:
                run_lstm(symbol)
                success += 1
            except Exception as e:
                print(f"[{MODEL_NAME}] Failed for {symbol}: {e}")
                failed += 1

        print(f"\n{'=' * 50}")
        print(f"LSTM complete — Success: {success} Failed: {failed}")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    import sys
    sys.exit(0)