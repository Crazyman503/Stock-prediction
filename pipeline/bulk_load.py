import os
import time
import psycopg2
import pandas as pd
import yfinance as yf
from datetime import datetime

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
    """Insert all tickers at once"""
    cursor.executemany("""
                       INSERT INTO tickers (symbol, company_name)
                       VALUES (%s, %s) ON CONFLICT DO NOTHING
                       """, TICKERS)
    conn.commit()
    print(f"✓ Ensured {len(TICKERS)} tickers exist in DB")


def fetch_all_batch():
    """
    Download all 41 tickers in one single request
    Much faster and avoids rate limiting
    """
    symbols = [symbol for symbol, _ in TICKERS]

    print(f"Downloading {len(symbols)} tickers in one batch request...")
    print("This may take 30-60 seconds...")

    try:
        df = yf.download(
            symbols,
            start=START_DATE,
            end=END_DATE,
            progress=True,
            auto_adjust=True,
            group_by="ticker"
        )
        return df
    except Exception as e:
        print(f"Batch download failed: {type(e).__name__}: {e}")
        return None


def extract_ticker_rows(df, symbol):
    """
    Extract rows for a single ticker from the batch DataFrame
    yfinance returns a multi-level column structure when downloading multiple tickers
    """
    try:
        # Get data for this specific ticker
        ticker_df = df[symbol].copy()

        # Drop rows where all values are NaN
        ticker_df = ticker_df.dropna(how="all")

        if ticker_df.empty:
            return []

        # Lowercase column names
        ticker_df.columns = [col.lower() for col in ticker_df.columns]

        # Sort oldest to newest
        ticker_df = ticker_df.sort_index(ascending=True)

        rows = []
        for date_idx, row in ticker_df.iterrows():
            try:
                rows.append((
                    symbol,
                    date_idx.date(),
                    round(float(row["open"]), 4),
                    round(float(row["high"]), 4),
                    round(float(row["low"]), 4),
                    round(float(row["close"]), 4),
                    int(row["volume"])
                ))
            except Exception:
                continue

        return rows

    except Exception as e:
        print(f"[{symbol}] Extract error: {type(e).__name__}: {e}")
        return []


def store_prices(cursor, conn, rows):
    """Insert all rows for a ticker into the database"""
    cursor.executemany("""
                       INSERT INTO stock_prices (symbol, date, open, high, low, close, volume)
                       VALUES (%s, %s, %s, %s, %s, %s, %s) ON CONFLICT (symbol, date) DO NOTHING
                       """, rows)
    conn.commit()


def run_bulk_load():
    print(f"[{datetime.now()}] Starting bulk load...")
    print(f"Date range: {START_DATE} to {END_DATE}")
    print(f"Tickers: {len(TICKERS)}")
    print("=" * 50)

    # Step 1 — Connect to database
    conn = get_db()
    cursor = conn.cursor()

    # Step 2 — Insert all tickers into tickers table
    ensure_tickers_exist(cursor, conn)

    # Step 3 — Download all tickers in one batch
    df = fetch_all_batch()

    if df is None or df.empty:
        print("Batch download failed — no data returned")
        cursor.close()
        conn.close()
        return

    print(f"\nBatch download complete")
    print("=" * 50)
    print("Storing data in database...")
    print("=" * 50)

    # Step 4 — Extract and store each ticker
    success = 0
    failed = 0
    total_rows = 0

    for symbol, company_name in TICKERS:
        try:
            rows = extract_ticker_rows(df, symbol)

            if rows:
                store_prices(cursor, conn, rows)
                total_rows += len(rows)
                success += 1
                print(f"[{symbol}] ✓ Stored {len(rows)} rows")
            else:
                failed += 1
                print(f"[{symbol}] ✗ No data extracted")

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