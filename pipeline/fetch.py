import os
import time
import yfinance as yf
import psycopg2
import schedule
from datetime import datetime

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

def fetch_daily_data(symbol):
    print(f"[{symbol}] Fetching from Yahoo Finance...")
    try:
        ticker = yf.Ticker(symbol)
        df = ticker.history(period="3mo", timeout=10)

        if df.empty:
            print(f"[{symbol}] No data returned")
            return []

        rows = []
        for date, row in df.iterrows():
            rows.append((
                symbol,
                date.date(),
                round(float(row["Open"]), 4),
                round(float(row["High"]), 4),
                round(float(row["Low"]), 4),
                round(float(row["Close"]), 4),
                int(row["Volume"])
            ))
        return rows

    except Exception as e:
        print(f"[{symbol}] Fetch error: {type(e).__name__}: {e}")
        return []

def store_prices(cursor, rows):
    sql = """
        INSERT INTO stock_prices (symbol, date, open, high, low, close, volume)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (symbol, date) DO NOTHING
    """
    cursor.executemany(sql, rows)

def run_pipeline():
    print(f"[{datetime.now()}] Running pipeline...")
    try:
        conn = get_db()
        cursor = conn.cursor()

        tickers = get_tracked_tickers(cursor)

        if DEV_MODE:
            tickers = DEV_TICKERS
            print(f"DEV MODE - only fetching: {tickers}")

        if not tickers:
            print(f"[{datetime.now()}] No tickers to fetch")
            cursor.close()
            conn.close()
            return

        print(f"Tickers to fetch: {tickers}")

        for symbol in tickers:
            try:
                rows = fetch_daily_data(symbol)

                if rows:
                    store_prices(cursor, rows)
                    conn.commit()
                    print(f"[{symbol}] Stored {len(rows)} rows")
                else:
                    print(f"[{symbol}] No rows to store, skipping")

            except Exception as e:
                error = str(e)
                if "Too Many Requests" in error or "rate limit" in error.lower():
                    print(f"[{symbol}] Rate limited! Stopping for today")
                    cursor.close()
                    conn.close()
                    return
                else:
                    print(f"[{symbol}] Error: {type(e).__name__}: {e}")
                    continue

            print(f"Waiting 30 seconds before next ticker...")
            time.sleep(30)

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