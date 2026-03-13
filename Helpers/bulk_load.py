import os
import time
import psycopg2
import pandas as pd
import pandas_datareader as pdr
from datetime import datetime, date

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

def ensure_ticker_exists(cursor, conn, symbol, company_name):
    cursor.execute("""
        INSERT INTO tickers (symbol, company_name)
        VALUES (%s, %s)
        ON CONFLICT DO NOTHING
    """, (symbol, company_name))
    conn.commit()

def fetch_stooq(symbol):
    """
    Stooq uses a dot suffix for US stocks
    e.g. AAPL.US, MSFT.US
    """
    try:
        df = pdr.get_data_stooq(
            f"{symbol}.US",
            start=START_DATE,
            end=END_DATE
        )

        if df.empty:
            print(f"[{symbol}] No data returned from Stooq")
            return []

        # Stooq returns newest first so sort ascending
        df = df.sort_index(ascending=True)

        rows = []
        for date_idx, row in df.iterrows():
            rows.append((
                symbol,
                date_idx.date(),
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

def store_prices(cursor, conn, rows):
    cursor.executemany("""
        INSERT INTO stock_prices (symbol, date, open, high, low, close, volume)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (symbol, date) DO NOTHING
    """, rows)
    conn.commit()

def run_bulk_load():
    print(f"[{datetime.now()}] Starting bulk load...")
    print(f"Loading {len(TICKERS)} tickers from {START_DATE} to {END_DATE}")
    print("="*50)

    conn = get_db()
    cursor = conn.cursor()

    success = 0
    failed = 0
    total_rows = 0

    for symbol, company_name in TICKERS:
        try:
            # Make sure ticker is in tickers table
            ensure_ticker_exists(cursor, conn, symbol, company_name)

            # Fetch from Stooq
            rows = fetch_stooq(symbol)

            if rows:
                store_prices(cursor, conn, rows)
                total_rows += len(rows)
                success += 1
                print(f"[{symbol}] ✓ Stored {len(rows)} rows")
            else:
                failed += 1
                print(f"[{symbol}] ✗ No data")

            # Small sleep to be polite to Stooq
            time.sleep(2)

        except Exception as e:
            failed += 1
            print(f"[{symbol}] ✗ Error: {type(e).__name__}: {e}")
            continue

    cursor.close()
    conn.close()

    print("="*50)
    print(f"[{datetime.now()}] Bulk load complete!")
    print(f"Success: {success} tickers")
    print(f"Failed:  {failed} tickers")
    print(f"Total rows stored: {total_rows}")

run_bulk_load()
