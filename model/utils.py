import os
import psycopg2
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error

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

    sql = """
        SELECT date, close 
        FROM stock_prices
        WHERE symbol = %s
        ORDER BY date ASC
    """

    cursor.execute(sql, (symbol.upper(),))
    rows = cursor.fetchall()

    cursor.close()
    conn.close()

    df = pd.DataFrame(rows, columns=["date", "close"])
    df["date"] = pd.to_datetime(df["date"])
    df.set_index("date", inplace=True)

    return df

def scale_data(df):
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(df[["close"]])
    return scaled, scaler

def create_sequences(data, window=60):
    x=[]
    y=[]
    for i in range (window, len(data)):
        x.append(data[i-window:i,0])
        y.append(data[i,0])
    return np.array(x), np.array(y)

def calculate_metrics(actual, predicted):
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mape = np.mean(np.abs((actual - predicted) / actual)*100)
    return {"RMSE": round(rmse,4), "MAPE": round(mape,4)}

def store_predictions(symbol, predictions, model_name):
    conn = get_db()
    cursor = conn.cursor()
    sql = """
    INSERT INTO predictions (symbol, predicted_date, predicted_close, model_used)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (symbol, predicted_date, model_used)
        DO UPDATE SET predicted_close = EXCLUDED.predicted_close
    """
    rows = [
        (symbol.upper(), date, float(price), model_name)
        for date, price in predictions
    ]
    cursor.executemany(sql, rows)
    conn.commit()
    cursor.close()
    conn.close()
    print(f"[{model_name}] Stored {len(rows)} predictions for {symbol}")

def store_metrics(symbol, model_name, rmse, mape):
    conn = get_db()
    cursor = conn.cursor()
    sql = """
    INSERT into model_metrics (symbol, model_used, rmse, mape)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (symbol, model_used)
        DO UPDATE SET rmse = EXCLUDED.rmse, mape = EXCLUDED.mape
    """
    cursor.execute(sql, (symbol.upper(), model_name, rmse, mape))
    conn.commit()
    cursor.close()
    conn.close()
    print(f"[{model_name}] Stored metrics for {symbol} RMSE={rmse} MAPE={mape}")

if __name__ == "__main__":
    from datetime import date, timedelta

    # Test store_predictions
    # Create 5 fake predictions starting tomorrow
    fake_predictions = [
        (date.today() + timedelta(days=i), 150.00 + i)
        for i in range(0, 60)
    ]
    store_predictions("AAPL", fake_predictions, "TEST_MODEL")

    # Test store_metrics
    store_metrics("AAPL", "TEST_MODEL", 2.5432, 1.2341)