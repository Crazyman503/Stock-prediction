import os
import sys
import time
import subprocess
import yfinance as yf
import psycopg2
import schedule
import pandas as pd
from datetime import datetime, timedelta
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env.local'))

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', 'model'
)
sys.path.insert(0, MODEL_PATH)

DEV_MODE = False
DEV_TICKERS = ["TSLA", "AMZN", "NVDA", "AMD"]

def get_db():
    return psycopg2.connect(
        host=os.environ.get("DB_HOST", "db"),
        port=int(os.environ.get("DB_PORT", 5432)),
        dbname=os.environ.get("DB_NAME"),
        user=os.environ.get("DB_USER"),
        password=os.environ.get("DB_PASS")
    )

def get_tracked_tickers(cursor):
    cursor.execute("SELECT symbol FROM tickers")
    return [row[0] for row in cursor.fetchall()]

def fetch_daily_data(symbol, retries=3):
    print(f"[{symbol}] Fetching from yfinance...")
    for attempt in range(retries):
        try:
            ticker = yf.Ticker(symbol)
            df = ticker.history(period="7d", auto_adjust=True)

            if df.empty:
                print(f"[{symbol}] No data returned")
                return []

            df.columns = [col.lower() for col in df.columns]
            df = df.sort_index(ascending=True)

            rows = []
            for date_idx, row in df.iterrows():
                if pd.isna(row["open"]) or pd.isna(row["high"]) or pd.isna(row["low"]) or pd.isna(row["close"]):
                    continue
                rows.append((
                    symbol,
                    date_idx.date(),
                    round(float(row["open"]), 4),
                    round(float(row["high"]), 4),
                    round(float(row["low"]), 4),
                    round(float(row["close"]), 4),
                    int(row["volume"])
                ))
            return rows

        except Exception as e:
            if "Too Many Requests" in str(e) or "rate limit" in str(e).lower():
                if attempt < retries - 1:
                    wait = 30 * (attempt + 1)
                    print(f"[{symbol}] Rate limited — waiting {wait}s")
                    time.sleep(wait)
                else:
                    print(f"[{symbol}] Rate limited — all retries exhausted")
                    return []
            else:
                print(f"[{symbol}] Fetch error: {type(e).__name__}: {e}")
                return []
    return []

def store_prices(cursor, rows):
    cursor.executemany("""
        INSERT INTO stock_prices (symbol, date, open, high, low, close, volume)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (symbol, date) DO NOTHING
    """, rows)

def evaluate_and_retrain(symbol):
    try:
        from utils import evaluate_predictions, should_retrain
    except ImportError as e:
        print(f"[{symbol}] Could not import utils: {e}")
        return

    updated = evaluate_predictions(symbol)
    if updated == 0:
        return

    print(f"[{symbol}] Evaluated {updated} predictions")

    models = ["ARIMA", "Prophet", "XGBoost"]
    models_to_retrain = []

    for model_name in models:
        if should_retrain(symbol, model_name):
            models_to_retrain.append(model_name)

    if not models_to_retrain:
        print(f"[{symbol}] All models within error threshold — no retrain needed")
        return

    print(f"[{symbol}] Models exceeding error threshold: {models_to_retrain}")

    # Step 3 — retrain each model via subprocess
    train_script = os.path.join(MODEL_PATH, 'train.py')

    for model_name in models_to_retrain:
        try:
            print(f"[{symbol}] Retraining {model_name}...")
            result = subprocess.run([
                sys.executable,
                train_script,
                symbol,
                "--model", model_name,
                "--force"
            ], check=True, capture_output=True, text=True)
            print(f"[{symbol}] {model_name} retrain complete")
            if result.stdout:
                print(result.stdout)
        except subprocess.CalledProcessError as e:
            print(f"[{symbol}] {model_name} retrain failed: {e}")
            if e.stderr:
                print(e.stderr)
        except FileNotFoundError:
            print(f"[{symbol}] train.py not found at {train_script}")

    # LSTM excluded — requires PyTorch nightly not installed in pipeline
    # Run manually: python train.py --model LSTM --force
    if should_retrain(symbol, "LSTM"):
        print(f"[{symbol}] LSTM exceeds threshold — run manually: python train.py {symbol} --model LSTM --force")

def run_pipeline():
    print(f"[{datetime.now()}] Running pipeline...")
    try:
        conn = get_db()
        cursor = conn.cursor()

        tickers = get_tracked_tickers(cursor)
        if DEV_MODE:
            tickers = DEV_TICKERS
            print(f"DEV MODE: {tickers}")

        if not tickers:
            print("No tickers to fetch")
            cursor.close()
            conn.close()
            return

        print(f"Fetching {len(tickers)} tickers...")

        for symbol in tickers:
            try:
                rows = fetch_daily_data(symbol)

                if rows:
                    store_prices(cursor, rows)
                    conn.commit()
                    print(f"[{symbol}] ✓ Stored {len(rows)} rows")
                    evaluate_and_retrain(symbol)
                else:
                    print(f"[{symbol}] ✗ No data")

            except Exception as e:
                print(f"[{symbol}] Error: {type(e).__name__}: {e}")
                continue

            time.sleep(3)

        cursor.close()
        conn.close()
        print(f"[{datetime.now()}] Pipeline complete!")

    except Exception as e:
        print(f"[{datetime.now()}] Pipeline error: {type(e).__name__}: {e}")

run_pipeline()

schedule.every().day.at("18:00").do(run_pipeline)

while True:
    schedule.run_pending()
    time.sleep(60)
