import os
import sys
import psycopg2
import pandas as pd
import numpy as np
from dotenv import load_dotenv
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error

load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env.local'))

def get_db():
    return psycopg2.connect(
        host=os.environ.get("DB_HOST", "db"),
        port=int(os.environ.get("DB_PORT", 5432)),
        dbname=os.environ.get("DB_NAME"),
        user=os.environ.get("DB_USER"),
        password=os.environ.get("DB_PASS")
    )

def get_stock_data(symbol):
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT date, open, high, low, close, volume
        FROM stock_prices
        WHERE symbol = %s
        ORDER BY date ASC
    """, (symbol.upper(),))
    rows = cursor.fetchall()
    cursor.close()
    conn.close()

    if not rows:
        print(f"No data found for {symbol}")
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"])
    df["date"] = pd.to_datetime(df["date"])
    df.set_index("date", inplace=True)
    for column in ["open", "high", "low", "close", "volume"]:
        df[column] = df[column].astype(float)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["close"])
    return df

def scale_data(df):
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(df[["close"]])
    return scaled, scaler

def create_sequences(data, window=60):
    x = []
    y = []
    for i in range(window, len(data)):
        x.append(data[i - window:i, 0])
        y.append(data[i, 0])
    return np.array(x), np.array(y)

def calculate_metrics(actual, predicted):
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mape = np.mean(np.abs((actual - predicted) / actual) * 100)
    return {
        "RMSE": round(float(rmse), 4),
        "MAPE": round(float(mape), 4)
    }

def store_predictions(symbol, predictions, model_name):
    conn = get_db()
    cursor = conn.cursor()
    rows = [
        (symbol.upper(), date, float(price), model_name)
        for date, price in predictions
    ]
    cursor.executemany("""
        INSERT INTO predictions (symbol, predicted_date, predicted_close, model_used)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (symbol, predicted_date, model_used)
        DO UPDATE SET predicted_close = EXCLUDED.predicted_close
    """, rows)
    conn.commit()
    cursor.close()
    conn.close()
    print(f"[{model_name}] Stored {len(rows)} predictions for {symbol}")

def store_metrics(symbol, model_name, rmse, mape):
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO model_metrics (symbol, model_used, rmse, mape)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (symbol, model_used)
        DO UPDATE SET
            rmse = EXCLUDED.rmse,
            mape = EXCLUDED.mape,
            evaluated_at = CURRENT_TIMESTAMP
    """, (symbol.upper(), model_name, float(rmse), float(mape)))
    conn.commit()
    cursor.close()
    conn.close()
    print(f"[{model_name}] Stored metrics for {symbol} RMSE={rmse} MAPE={mape}")

def evaluate_predictions(symbol):
    conn = get_db()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT p.id, p.predicted_date, p.predicted_close, p.model_used
        FROM predictions p
        WHERE p.symbol = %s
        AND p.actual_close IS NULL
        AND p.predicted_date <= CURRENT_DATE
    """, (symbol.upper(),))
    pending = cursor.fetchall()

    if not pending:
        cursor.close()
        conn.close()
        return 0

    updated = 0
    for row in pending:
        pred_id, pred_date, pred_close, model_used = row

        cursor.execute("""
            SELECT close FROM stock_prices
            WHERE symbol = %s AND date = %s
        """, (symbol.upper(), pred_date))
        actual_row = cursor.fetchone()

        if actual_row:
            actual_close = float(actual_row[0])
            predicted_close = float(pred_close)
            error_pct = round(
                abs((actual_close - predicted_close) / actual_close * 100), 4
            )
            cursor.execute("""
                UPDATE predictions
                SET actual_close = %s, error_pct = %s
                WHERE id = %s
            """, (actual_close, error_pct, pred_id))
            updated += 1

    conn.commit()
    cursor.close()
    conn.close()

    if updated > 0:
        print(f"[{symbol}] Evaluated {updated} predictions")

    return updated

def should_retrain(symbol, model_name, threshold=5.0, lookback_days=7):
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT AVG(error_pct) as avg_error, COUNT(*) as count
        FROM predictions
        WHERE symbol = %s
        AND model_used = %s
        AND actual_close IS NOT NULL
        AND predicted_date >= CURRENT_DATE - INTERVAL '7 days'
    """, (symbol, model_name))
    result = cursor.fetchone()
    cursor.close()
    conn.close()

    if result and result[0] and result[1] >= 3:
        avg_error = float(result[0])
        if avg_error > threshold:
            print(f"[{model_name}] {symbol} avg error {avg_error:.2f}% exceeds {threshold}% — needs retrain")
            return True
        print(f"[{model_name}] {symbol} avg error {avg_error:.2f}% — within threshold")
        return False

    return True

def get_model_accuracy_trend(symbol, model_name):
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT
            predicted_date,
            predicted_close,
            actual_close,
            error_pct
        FROM predictions
        WHERE symbol = %s
        AND model_used = %s
        AND actual_close IS NOT NULL
        ORDER BY predicted_date ASC
    """, (symbol.upper(), model_name))
    rows = cursor.fetchall()
    cursor.close()
    conn.close()
    return rows
