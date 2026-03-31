import sys
import os
import logging
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from arima_model import run_arima
from stock_prophet import run_prophet
from lstm_model import run_lstm
from xgboost_model import run_xgboost
from utils import get_db

# ── Logging Setup ─────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("train.log")
    ]
)
log = logging.getLogger(__name__)

MODELS = [
    ("ARIMA",   run_arima),
    ("Prophet", run_prophet),
    ("LSTM",    run_lstm),
    ("XGBoost", run_xgboost),
]

def get_tickers():
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT symbol FROM tickers ORDER BY symbol ASC")
    tickers = [row[0] for row in cursor.fetchall()]
    cursor.close()
    conn.close()
    return tickers

def train_symbol(symbol: str, models=None):
    """
    Run all models for a single ticker
    If models list provided only run those models
    """
    if models is None:
        models = MODELS

    results = {}

    for model_name, model_fn in models:
        try:
            log.info(f"Running {model_name} for {symbol}")
            model_fn(symbol)
            results[model_name] = "success"
            log.info(f"{model_name} complete for {symbol}")
        except Exception as e:
            results[model_name] = f"failed: {e}"
            log.error(f"{model_name} failed for {symbol}: {e}")

    return results

def train_all(tickers=None, models=None):
    """
    Run all models for all tickers
    Tracks success and failure per model per ticker
    """
    if tickers is None:
        tickers = get_tickers()

    log.info(f"Starting training run — {len(tickers)} tickers")
    log.info(f"Models: {[m[0] for m in (models or MODELS)]}")
    log.info("=" * 50)

    start_time = datetime.now()

    overall_success = 0
    overall_failed = 0

    for symbol in tickers:
        log.info(f"\nProcessing {symbol}...")
        results = train_symbol(symbol, models)

        for model_name, status in results.items():
            if status == "success":
                overall_success += 1
            else:
                overall_failed += 1
                log.warning(f"{symbol} {model_name}: {status}")

    elapsed = datetime.now() - start_time

    log.info("\n" + "=" * 50)
    log.info(f"Training complete!")
    log.info(f"Total success: {overall_success}")
    log.info(f"Total failed:  {overall_failed}")
    log.info(f"Time elapsed:  {elapsed}")
    log.info("=" * 50)

if __name__ == "__main__":
    # Usage examples:
    # python train.py                    → run all models all tickers
    # python train.py AAPL               → run all models for AAPL
    # python train.py AAPL MSFT TSLA     → run all models for specific tickers
    # python train.py --model ARIMA      → run only ARIMA for all tickers
    # python train.py AAPL --model LSTM  → run only LSTM for AAPL

    args = sys.argv[1:]

    # Parse --model flag
    selected_models = None
    if "--model" in args:
        model_idx = args.index("--model")
        model_name = args[model_idx + 1].upper()
        args = [a for a in args if a != "--model" and a != args[model_idx + 1]]

        model_map = {m[0].upper(): m for m in MODELS}
        if model_name in model_map:
            selected_models = [model_map[model_name]]
            log.info(f"Running only {model_name} model")
        else:
            log.error(f"Unknown model: {model_name}")
            log.error(f"Available: {list(model_map.keys())}")
            sys.exit(1)

    # Parse ticker symbols
    if args:
        tickers = [s.upper() for s in args]
        log.info(f"Running for specific tickers: {tickers}")
    else:
        tickers = get_tickers()
        log.info(f"Running for all {len(tickers)} tickers from database")

    train_all(tickers=tickers, models=selected_models)