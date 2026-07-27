import os
import time
import psycopg2
import yfinance as yf
import pandas as pd
from datetime import datetime, date
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env.local'))

TICKERS = [
    # Tech
    ("AAPL", "Apple Inc."),
    ("MSFT", "Microsoft Corp."),
    ("GOOGL", "Alphabet Inc."),
    ("AMZN", "Amazon.com Inc."),
    ("NVDA", "NVIDIA Corp."),
    ("META", "Meta Platforms Inc."),
    ("TSLA", "Tesla Inc."),
    ("AMD", "Advanced Micro Devices"),
    ("NFLX", "Netflix Inc."),
    ("ORCL", "Oracle Corp."),
    ("CRM", "Salesforce Inc."),
    ("ADBE", "Adobe Inc."),
    ("INTC", "Intel Corp."),
    ("QCOM", "Qualcomm Inc."),
    ("IBM", "IBM Corp."),
    # Finance
    ("JPM", "JPMorgan Chase & Co."),
    ("BAC", "Bank of America"),
    ("GS", "Goldman Sachs"),
    ("MS", "Morgan Stanley"),
    ("V", "Visa Inc."),
    ("MA", "Mastercard Inc."),
    ("PYPL", "PayPal Holdings"),
    ("AXP", "American Express"),
    # Healthcare
    ("JNJ", "Johnson & Johnson"),
    ("PFE", "Pfizer Inc."),
    ("UNH", "UnitedHealth Group"),
    ("MRNA", "Moderna Inc."),
    ("ABBV", "AbbVie Inc."),
    # Energy
    ("XOM", "Exxon Mobil"),
    ("CVX", "Chevron Corp."),
    ("COP", "ConocoPhillips"),
    # Consumer
    ("WMT", "Walmart Inc."),
    ("TGT", "Target Corp."),
    ("COST", "Costco Wholesale"),
    ("MCD", "McDonalds Corp."),
    ("SBUX", "Starbucks Corp."),
    ("NKE", "Nike Inc."),
    # ETFs
    ("SPY", "S&P 500 ETF"),
    ("QQQ", "Nasdaq 100 ETF"),
    ("DIA", "Dow Jones ETF"),
    ("IWM", "Russell 2000 ETF"),
]

START_DATE = "2023-01-01"
END_DATE = datetime.today().strftime("%Y-%m-%d")

def get_db():
    return psycopg2.connect(
        host=os.environ.get("DB_HOST", "db"),
        port=int(os.environ.get("DB_PORT", 5432)),
        dbname=os.environ.get("DB_NAME"),
        user=os.environ.get("DB_USER"),
        password=os.environ.get("DB_PASS")
    )

def ensure_tickers_exist(cursor, conn):
    cursor.executemany("""
        INSERT INTO tickers (symbol, company_name)
        VALUES (%s, %s)
        ON CONFLICT DO NOTHING
    """, TICKERS)
    conn.commit()
    print(f"Ensured {len(TICKERS)} tickers exist in DB")

def fetch_yfinance(symbol, retries=3):
    for attempt in range(retries):
        try:
            df = yf.download(
                symbol,
                start=START_DATE,
                end=END_DATE,
                progress=False,
                auto_adjust=True
            )

            if df.empty:
                print(f"[{symbol}] No data returned")
                return []

            # Flatten multi level columns
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = [col[0].lower() for col in df.columns]
            else:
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
                    print(f"[{symbol}] Rate limited — waiting {wait}s before retry {attempt + 2}/{retries}")
                    time.sleep(wait)
                else:
                    print(f"[{symbol}] Rate limited — all retries exhausted")
                    return []
            else:
                print(f"[{symbol}] Error: {type(e).__name__}: {e}")
                return []

    return []

def store_prices(cursor, conn, rows):
    cursor.executemany("""
        INSERT INTO stock_prices (symbol, date, open, high, low, close, volume)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (symbol, date) DO NOTHING
    """, rows)
    conn.commit()

def run_bulk_load():
    print(f"[{datetime.now()}] Starting bulk load...")
    print(f"Date range: {START_DATE} to {END_DATE}")
    print(f"Tickers: {len(TICKERS)}")
    print("=" * 50)

    conn = get_db()
    cursor = conn.cursor()

    ensure_tickers_exist(cursor, conn)

    success = 0
    failed = 0
    total_rows = 0

    for symbol, company_name in TICKERS:
        try:
            rows = fetch_yfinance(symbol)

            if rows:
                store_prices(cursor, conn, rows)
                total_rows += len(rows)
                success += 1
                print(f"[{symbol}] Stored {len(rows)} rows")
            else:
                failed += 1
                print(f"[{symbol}] No data")

            time.sleep(3)

        except Exception as e:
            failed += 1
            print(f"[{symbol}] ✗ Error: {type(e).__name__}: {e}")
            continue

    cursor.close()
    conn.close()

    print("=" * 50)
    print(f"[{datetime.now()}] Bulk load complete!")
    print(f"Success: {success} tickers")
    print(f"Failed:  {failed} tickers")
    print(f"Total rows stored: {total_rows}")

run_bulk_load()
