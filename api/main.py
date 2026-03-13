import os
import psycopg2
from psycopg2.extras import RealDictCursor
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.middleware import SlowAPIMiddleware
from datetime import date


limiter = Limiter(key_func=get_remote_address)

app = FastAPI(title="Stock Prediction API")
app.state.limiter = limiter
app.add_middleware(SlowAPIMiddleware)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def get_db():
    return psycopg2.connect(
        host=os.environ.get("DB_HOST", "db"),
        port=int(os.environ.get("DB_PORT", 5432)),
        dbname=os.environ.get("DB_NAME"),
        user=os.environ.get("DB_USER"),
        password=os.environ.get("DB_PASS"),
        cursor_factory=RealDictCursor
    )

@app.get("/")
def root():
    return {"message": "Stock Prediction API is running"}

@app.get("/health")
def health_check():
    try:
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute("SELECT 1")
        cursor.close()
        conn.close()
        return {"status": "healthy", "database": "connected"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/stocks")
@limiter.limit("30/minute")
def get_stocks(request: Request):
    try:
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT symbol, company_name 
            FROM tickers 
            ORDER BY symbol ASC
        """)
        data = cursor.fetchall()
        cursor.close()
        conn.close()
        return data
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/stocks/{symbol}")
@limiter.limit("10/minute")
def add_stock(request: Request, symbol: str, company_name: str = ""):
    try:
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO tickers (symbol, company_name) 
            VALUES (%s, %s) 
            ON CONFLICT DO NOTHING
        """, (symbol.upper(), company_name))
        conn.commit()
        cursor.close()
        conn.close()
        return {"message": f"{symbol.upper()} added successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stocks/{symbol}/history")
@limiter.limit("30/minute")
def get_history(request: Request, symbol: str, limit: int = 180):
    try:
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT date, open, high, low, close, volume
            FROM stock_prices
            WHERE symbol = %s
            ORDER BY date DESC
            LIMIT %s
        """, (symbol.upper(), limit))
        data = cursor.fetchall()
        cursor.close()
        conn.close()
        if not data:
            raise HTTPException(
                status_code=404,
                detail=f"No data found for {symbol.upper()}"
            )
        return data
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stocks/{symbol}/predictions")
@limiter.limit("30/minute")
def get_predictions(request: Request, symbol: str):
    try:
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT predicted_date, predicted_close, model_used
            FROM predictions
            WHERE symbol = %s
            ORDER BY predicted_date ASC
        """, (symbol.upper(),))
        data = cursor.fetchall()
        cursor.close()
        conn.close()
        if not data:
            raise HTTPException(
                status_code=404,
                detail=f"No predictions found for {symbol.upper()}"
            )
        return data
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stocks/{symbol}/metrics")
@limiter.limit("30/minute")
def get_metrics(request: Request, symbol: str):
    try:
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT model_used, rmse, mape, evaluated_at
            FROM model_metrics
            WHERE symbol = %s
            ORDER BY mape ASC
        """, (symbol.upper(),))
        data = cursor.fetchall()
        cursor.close()
        conn.close()
        if not data:
            raise HTTPException(
                status_code=404,
                detail=f"No metrics found for {symbol.upper()}"
            )
        return data
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/stocks/{symbol}/run-model")
@limiter.limit("5/minute")
def run_model(request: Request, symbol: str):
    try:
        conn = get_db()
        cursor = conn.cursor()


        cursor.execute("""
            INSERT INTO tickers (symbol) 
            VALUES (%s) 
            ON CONFLICT DO NOTHING
        """, (symbol.upper(),))
        conn.commit()


        cursor.execute("""
            SELECT MAX(date) as last_date 
            FROM stock_prices 
            WHERE symbol = %s
        """, (symbol.upper(),))
        result = cursor.fetchone()
        last_date = result["last_date"] if result else None

        cursor.close()
        conn.close()

        if last_date and str(last_date) == str(date.today()):
            return {
                "message": f"Data already fresh for {symbol.upper()}",
                "fetched": False
            }

        return {
            "message": f"Model queued for {symbol.upper()}",
            "fetched": True
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
