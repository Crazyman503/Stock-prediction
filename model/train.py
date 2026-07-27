import sys
import os
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from utils import get_db, should_retrain

MODELS = [
    ("ARIMA", "arima_model", "run_arima"),
    ("Prophet", "stock_prophet", "run_prophet"),
    ("LSTM", "lstm_model", "run_lstm"),
    ("XGBoost", "xgboost_model", "run_xgboost"),
]

def load_model_fn(module_name, function_name):
    module = __import__(module_name, fromlist=[function_name])
    return getattr(module, function_name)

def get_tickers():
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT symbol FROM tickers ORDER BY symbol ASC")
    tickers = [row[0] for row in cursor.fetchall()]
    cursor.close()
    conn.close()
    return tickers

def train_symbol(symbol: str, models=None, force=False):
    if models is None:
        models = MODELS

    results = {}

    for model_name, module_name, function_name in models:
        try:
            if force or should_retrain(symbol, model_name):
                print(f"Training {model_name} for {symbol}...")
                model_fn = load_model_fn(module_name, function_name)
                model_fn(symbol)
                results[model_name] = "success"
                print(f"{model_name} complete for {symbol}")
            else:
                results[model_name] = "skipped"
                print(f"{model_name} for {symbol} within threshold — skipped")
        except Exception as e:
            results[model_name] = f"failed: {e}"
            print(f"{model_name} failed for {symbol}: {e}")

    return results

def train_all(tickers=None, models=None, force=False):
    if tickers is None:
        tickers = get_tickers()

    print(f"Starting training — {len(tickers)} tickers")
    print(f"Models: {[m[0] for m in (models or MODELS)]}")
    print(f"Force: {force}")
    print("=" * 50)

    start_time = datetime.now()
    success = 0
    failed = 0
    skipped = 0

    for symbol in tickers:
        print(f"\nProcessing {symbol}...")
        results = train_symbol(symbol, models, force)

        for model_name, status in results.items():
            if status == "success":
                success += 1
            elif status == "skipped":
                skipped += 1
            else:
                failed += 1
                print(f"{symbol} {model_name}: {status}")

    elapsed = datetime.now() - start_time

    print(f"\n{'=' * 50}")
    print(f"Training complete!")
    print(f"Success:  {success}")
    print(f"Skipped:  {skipped}")
    print(f"Failed:   {failed}")
    print(f"Elapsed:  {elapsed}")
    print("=" * 50)


if __name__ == "__main__":
    import sys as _sys

    args = _sys.argv[1:]

    force = False
    if "--force" in args:
        force = True
        args = [a for a in args if a != "--force"]
        print("Force retrain enabled")

    selected_models = None
    if "--model" in args:
        model_idx = args.index("--model")
        model_name = args[model_idx + 1].upper()
        args = [a for a in args if a != "--model" and a != args[model_idx + 1]]

        model_map = {m[0].upper(): m for m in MODELS}
        if model_name in model_map:
            selected_models = [model_map[model_name]]
            print(f"Running only {model_name}")
        else:
            print(f"Unknown model: {model_name}")
            print(f"Available: {list(model_map.keys())}")
            _sys.exit(1)

    if args:
        tickers = [s.upper() for s in args]
        print(f"Running for: {tickers}")
    else:
        tickers = get_tickers()
        print(f"Running for all {len(tickers)} tickers")

    train_all(tickers=tickers, models=selected_models, force=force)
