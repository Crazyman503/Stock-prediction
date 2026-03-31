import numpy as np
import pandas as pd
from datetime import timedelta
import warnings
import sys
import os

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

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

# ── Detect Device ─────────────────────────────────
# Use RTX 5080 if available otherwise fall back to CPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[LSTM] Using device: {DEVICE}")
if torch.cuda.is_available():
    print(f"[LSTM] GPU: {torch.cuda.get_device_name(0)}")

# ── Model Architecture ────────────────────────────
class StockLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=128, num_layers=3, dropout=0.2):
        super(StockLSTM, self).__init__()

        # LSTM layers
        # input_size=1  → one feature (close price)
        # hidden_size=128 → 128 memory units per layer
        # num_layers=3  → three stacked LSTM layers
        # batch_first=True → input shape (batch, seq, features)
        # dropout → randomly zeros connections between layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout
        )

        # Batch normalization — stabilizes training
        # helps the network learn faster and more reliably
        self.batch_norm = nn.BatchNorm1d(hidden_size)

        # Dropout after LSTM
        self.dropout = nn.Dropout(dropout)

        # Fully connected layers
        # hidden_size → 64 → 1
        # progressively narrows down to single price prediction
        self.fc1 = nn.Linear(hidden_size, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        # x shape: (batch, sequence_length, input_size)
        # e.g. (256, 60, 1)

        # Pass through LSTM layers
        # out shape: (batch, sequence_length, hidden_size)
        # we only need the last timestep output
        out, _ = self.lstm(x)

        # Take only last timestep
        # out[:, -1, :] shape: (batch, hidden_size)
        out = out[:, -1, :]

        # Batch normalization
        out = self.batch_norm(out)

        # Dropout
        out = self.dropout(out)

        # Fully connected layers
        out = self.fc1(out)
        out = self.relu(out)
        out = self.fc2(out)

        return out

def train_model(model, X_train, y_train):
    """
    Train the LSTM model using PyTorch training loop
    Returns trained model
    """
    # Convert numpy arrays to PyTorch tensors
    # tensors are PyTorch's version of numpy arrays
    # they can be moved to GPU for acceleration
    X_tensor = torch.FloatTensor(X_train).to(DEVICE)
    y_tensor = torch.FloatTensor(y_train).unsqueeze(1).to(DEVICE)

    # DataLoader batches data automatically
    # shuffle=True randomizes order each epoch
    # helps prevent overfitting
    dataset = TensorDataset(X_tensor, y_tensor)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # Adam optimizer — adapts learning rate per parameter
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # MSE loss — mean squared error standard for regression
    criterion = nn.MSELoss()

    # Learning rate scheduler
    # reduces LR by 50% when loss plateaus for 5 epochs
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5, factor=0.5
    )

    # Early stopping variables
    best_loss = float("inf")
    patience_counter = 0
    best_weights = None

    model.train()

    for epoch in range(EPOCHS):
        epoch_loss = 0

        for X_batch, y_batch in loader:
            # Zero gradients — must do this each batch
            # otherwise gradients accumulate
            optimizer.zero_grad()

            # Forward pass — get predictions
            predictions = model(X_batch)

            # Calculate loss
            loss = criterion(predictions, y_batch)

            # Backward pass — calculate gradients
            loss.backward()

            # Gradient clipping — prevents exploding gradients
            # common issue with LSTMs
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            # Update weights
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(loader)
        scheduler.step(avg_loss)

        # Early stopping check
        if avg_loss < best_loss:
            best_loss = avg_loss
            patience_counter = 0
            # Save best weights
            best_weights = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"[LSTM] Early stopping at epoch {epoch + 1}")
                break

    # Restore best weights
    if best_weights:
        model.load_state_dict(best_weights)

    return model

def run_lstm(symbol: str):
    print(f"\n[{MODEL_NAME}] Starting for {symbol}...")

    # ── Step 1 — Pull Data ────────────────────────
    df = get_stock_data(symbol)

    if df is None or len(df) == 0:
        print(f"[{MODEL_NAME}] No data found for {symbol}")
        return

    df["close"] = df["close"].astype(float)
    print(f"[{MODEL_NAME}] Loaded {len(df)} rows for {symbol}")

    # ── Step 2 — Scale Data ───────────────────────
    scaled, scaler = scale_data(df)

    # ── Step 3 — Create Sequences ─────────────────
    X, y = create_sequences(scaled, WINDOW)

    # ── Step 4 — Reshape for PyTorch ──────────────
    # PyTorch LSTM expects (batch, sequence, features)
    # X is currently (samples, 60)
    # reshape to (samples, 60, 1)
    X = X.reshape((X.shape[0], X.shape[1], 1))

    # ── Step 5 — Split Train and Test ─────────────
    split = len(X) - FORECAST_DAYS
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    print(f"[{MODEL_NAME}] Train: {len(X_train)} Test: {len(X_test)}")

    # ── Step 6 — Build and Train Model ───────────
    model = StockLSTM().to(DEVICE)
    print(f"[{MODEL_NAME}] Training on {DEVICE}...")

    model = train_model(model, X_train, y_train)
    print(f"[{MODEL_NAME}] Training complete")

    # ── Step 7 — Backtest ─────────────────────────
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

    # ── Step 8 — Calculate Metrics ────────────────
    metrics = calculate_metrics(actual, backtest_predictions)
    print(f"[{MODEL_NAME}] RMSE: {metrics['RMSE']}")
    print(f"[{MODEL_NAME}] MAPE: {metrics['MAPE']}%")

    # ── Step 9 — Store Metrics ────────────────────
    store_metrics(symbol, MODEL_NAME, metrics["RMSE"], metrics["MAPE"])
    print(f"[{MODEL_NAME}] Metrics stored")

    # ── Step 10 — Autoregressive Forecast ─────────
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

    # ── Step 11 — Inverse Transform ───────────────
    future_prices = scaler.inverse_transform(
        np.array(future_scaled).reshape(-1, 1)
    ).flatten()

    # ── Step 12 — Generate Future Dates ───────────
    last_date = df.index[-1]
    future_dates = pd.bdate_range(
        start=last_date + timedelta(days=1),
        periods=FORECAST_DAYS
    )

    print(f"[{MODEL_NAME}] Forecasting {future_dates[0].date()} to {future_dates[-1].date()}")

    # ── Step 13 — Store Predictions ───────────────
    predictions = [
        (future_dates[i].date(), round(float(future_prices[i]), 4))
        for i in range(FORECAST_DAYS)
    ]

    store_predictions(symbol, predictions, MODEL_NAME)
    print(f"[{MODEL_NAME}] Stored {len(predictions)} predictions")
    print(f"[{MODEL_NAME}] Complete for {symbol}")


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
