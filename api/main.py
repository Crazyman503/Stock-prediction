import os
import psycopg2
import asyncio
import json
from psycopg2.extras import RealDictCursor
from fastapi import FastAPI, HTTPException, Request, Depends, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.middleware import SlowAPIMiddleware
from pydantic import BaseModel
from datetime import date

# ── Rate Limiter ──────────────────────────────────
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

security = HTTPBearer()

# ── Request Models ────────────────────────────────
class RegisterRequest(BaseModel):
    email: str
    password: str

class LoginRequest(BaseModel):
    email: str
    password: str

class PortfolioRequest(BaseModel):
    symbol: str
    shares: float
    purchase_price: float
    purchase_date: str

class AlertRequest(BaseModel):
    symbol: str
    alert_type: str
    price_threshold: float

# ── Database ──────────────────────────────────────
def get_db():
    return psycopg2.connect(
        host=os.environ.get("DB_HOST", "db"),
        port=int(os.environ.get("DB_PORT", 5432)),
        dbname=os.environ.get("DB_NAME"),
        user=os.environ.get("DB_USER"),
        password=os.environ.get("DB_PASS"),
        cursor_factory=RealDictCursor
    )

# ── WebSocket Manager ─────────────────────────────
class ConnectionManager:
    def __init__(self):
        self.active_connections: dict[str, list[WebSocket]] = {}

    async def connect(self, websocket: WebSocket, symbol: str):
        await websocket.accept()
        if symbol not in self.active_connections:
            self.active_connections[symbol] = []
        self.active_connections[symbol].append(websocket)

    def disconnect(self, websocket: WebSocket, symbol: str):
        if symbol in self.active_connections:
            self.active_connections[symbol].remove(websocket)

    async def broadcast(self, symbol: str, data: dict):
        if symbol in self.active_connections:
            for connection in self.active_connections[symbol]:
                await connection.send_json(data)

manager = ConnectionManager()

# ── Root ──────────────────────────────────────────
@app.get("/")
def root():
    return {"message": "Stock Prediction API is running"}

# ── Health Check ──────────────────────────────────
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

# ── Auth ──────────────────────────────────────────
@app.post("/auth/register")
@limiter.limit("5/minute")
def register(request: Request, body: RegisterRequest):
    try:
        from auth import hash_password, create_token
        conn = get_db()
        cursor = conn.cursor()

        cursor.execute(
            "SELECT id FROM users WHERE email = %s",
            (body.email,)
        )
        if cursor.fetchone():
            raise HTTPException(status_code=400, detail="Email already registered")

        hashed = hash_password(body.password)
        cursor.execute(
            """
            INSERT INTO users (email, password_hash)
            VALUES (%s, %s)
            RETURNING id, email
            """,
            (body.email, hashed)
        )
        user = cursor.fetchone()
        conn.commit()
        cursor.close()
        conn.close()

        token = create_token({"user_id": user["id"], "email": user["email"]})
        return {"token": token, "email": user["email"]}

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/auth/login")
@limiter.limit("10/minute")
def login(request: Request, body: LoginRequest):
    try:
        from auth import verify_password, create_token
        conn = get_db()
        cursor = conn.cursor()

        cursor.execute(
            "SELECT id, email, password_hash FROM users WHERE email = %s",
            (body.email,)
        )
        user = cursor.fetchone()
        cursor.close()
        conn.close()

        if not user or not verify_password(body.password, user["password_hash"]):
            raise HTTPException(status_code=401, detail="Invalid email or password")

        token = create_token({"user_id": user["id"], "email": user["email"]})
        return {"token": token, "email": user["email"]}

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ── Stocks ────────────────────────────────────────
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

# ── Stock Data ────────────────────────────────────
@app.get("/stocks/{symbol}/history")
@limiter.limit("30/minute")
def get_history(request: Request, symbol: str, limit: int = 180):
    try:
        from cache import get_cached, set_cached
        cache_key = f"history:{symbol}:{limit}"
        cached = get_cached(cache_key)
        if cached:
            return cached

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

        result = [dict(row) for row in data]
        set_cached(cache_key, result, expire_seconds=3600)
        return result

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/stocks/{symbol}/predictions")
@limiter.limit("30/minute")
def get_predictions(request: Request, symbol: str, model: str = None):
    try:
        from cache import get_cached, set_cached
        cache_key = f"predictions:{symbol}:{model or 'all'}"
        cached = get_cached(cache_key)
        if cached:
            return cached

        conn = get_db()
        cursor = conn.cursor()

        if model:
            cursor.execute("""
                SELECT predicted_date, predicted_close, model_used
                FROM predictions
                WHERE symbol = %s AND model_used = %s
                ORDER BY predicted_date ASC
            """, (symbol.upper(), model))
        else:
            cursor.execute("""
                SELECT predicted_date, predicted_close, model_used
                FROM predictions
                WHERE symbol = %s
                ORDER BY model_used, predicted_date ASC
            """, (symbol.upper(),))

        data = cursor.fetchall()
        cursor.close()
        conn.close()

        if not data:
            raise HTTPException(
                status_code=404,
                detail=f"No predictions found for {symbol.upper()}"
            )

        result = [dict(row) for row in data]
        set_cached(cache_key, result, expire_seconds=86400)
        return result

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/stocks/{symbol}/metrics")
@limiter.limit("30/minute")
def get_metrics(request: Request, symbol: str):
    try:
        from cache import get_cached, set_cached
        cache_key = f"metrics:{symbol}"
        cached = get_cached(cache_key)
        if cached:
            return cached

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

        result = [dict(row) for row in data]
        set_cached(cache_key, result, expire_seconds=86400)
        return result

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/stocks/{symbol}/sentiment")
@limiter.limit("30/minute")
def get_sentiment(request: Request, symbol: str):
    try:
        from cache import get_cached, set_cached
        cache_key = f"sentiment:{symbol}"
        cached = get_cached(cache_key)
        if cached:
            return cached

        conn = get_db()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT score, label, headline_count, analyzed_at
            FROM sentiment
            WHERE symbol = %s
            ORDER BY analyzed_at DESC
            LIMIT 1
        """, (symbol.upper(),))
        data = cursor.fetchone()
        cursor.close()
        conn.close()

        if not data:
            raise HTTPException(
                status_code=404,
                detail=f"No sentiment data found for {symbol.upper()}"
            )

        result = dict(data)
        set_cached(cache_key, result, expire_seconds=21600)
        return result

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/stocks/{symbol}/best-model")
@limiter.limit("30/minute")
def get_best_model(request: Request, symbol: str):
    try:
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT model_used, rmse, mape
            FROM model_metrics
            WHERE symbol = %s
            ORDER BY mape ASC
            LIMIT 1
        """, (symbol.upper(),))
        data = cursor.fetchone()
        cursor.close()
        conn.close()

        if not data:
            raise HTTPException(
                status_code=404,
                detail=f"No metrics found for {symbol.upper()}"
            )

        return dict(data)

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

# ── Watchlist ─────────────────────────────────────
@app.get("/users/watchlist")
@limiter.limit("30/minute")
def get_watchlist(
    request: Request,
    credentials: HTTPAuthorizationCredentials = Depends(security)
):
    try:
        from auth import decode_token
        user = decode_token(credentials.credentials)
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT w.symbol, t.company_name, w.added_at
            FROM watchlists w
            JOIN tickers t ON w.symbol = t.symbol
            WHERE w.user_id = %s
            ORDER BY w.added_at DESC
        """, (user["user_id"],))
        data = cursor.fetchall()
        cursor.close()
        conn.close()
        return [dict(row) for row in data]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/users/watchlist/{symbol}")
@limiter.limit("20/minute")
def add_to_watchlist(
    request: Request,
    symbol: str,
    credentials: HTTPAuthorizationCredentials = Depends(security)
):
    try:
        from auth import decode_token
        user = decode_token(credentials.credentials)
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO watchlists (user_id, symbol)
            VALUES (%s, %s)
            ON CONFLICT DO NOTHING
        """, (user["user_id"], symbol.upper()))
        conn.commit()
        cursor.close()
        conn.close()
        return {"message": f"{symbol.upper()} added to watchlist"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/users/watchlist/{symbol}")
@limiter.limit("20/minute")
def remove_from_watchlist(
    request: Request,
    symbol: str,
    credentials: HTTPAuthorizationCredentials = Depends(security)
):
    try:
        from auth import decode_token
        user = decode_token(credentials.credentials)
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute("""
            DELETE FROM watchlists
            WHERE user_id = %s AND symbol = %s
        """, (user["user_id"], symbol.upper()))
        conn.commit()
        cursor.close()
        conn.close()
        return {"message": f"{symbol.upper()} removed from watchlist"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ── Portfolio ─────────────────────────────────────
@app.get("/users/portfolio")
@limiter.limit("30/minute")
def get_portfolio(
    request: Request,
    credentials: HTTPAuthorizationCredentials = Depends(security)
):
    try:
        from auth import decode_token
        user = decode_token(credentials.credentials)
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT
                p.symbol,
                t.company_name,
                p.shares,
                p.purchase_price,
                p.purchase_date,
                sp.close as current_price,
                ROUND(((sp.close - p.purchase_price) * p.shares)::numeric, 2) as gain_loss
            FROM portfolio p
            JOIN tickers t ON p.symbol = t.symbol
            JOIN stock_prices sp ON p.symbol = sp.symbol
            WHERE p.user_id = %s
            AND sp.date = (
                SELECT MAX(date) FROM stock_prices
                WHERE symbol = p.symbol
            )
            ORDER BY p.symbol ASC
        """, (user["user_id"],))
        data = cursor.fetchall()
        cursor.close()
        conn.close()
        return [dict(row) for row in data]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/users/portfolio")
@limiter.limit("20/minute")
def add_to_portfolio(
    request: Request,
    body: PortfolioRequest,
    credentials: HTTPAuthorizationCredentials = Depends(security)
):
    try:
        from auth import decode_token
        user = decode_token(credentials.credentials)
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO portfolio
                (user_id, symbol, shares, purchase_price, purchase_date)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (user_id, symbol)
            DO UPDATE SET
                shares = EXCLUDED.shares,
                purchase_price = EXCLUDED.purchase_price,
                purchase_date = EXCLUDED.purchase_date
        """, (
            user["user_id"],
            body.symbol.upper(),
            body.shares,
            body.purchase_price,
            body.purchase_date
        ))
        conn.commit()
        cursor.close()
        conn.close()
        return {"message": f"Portfolio updated for {body.symbol.upper()}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ── Alerts ────────────────────────────────────────
@app.get("/users/alerts")
@limiter.limit("30/minute")
def get_alerts(
    request: Request,
    credentials: HTTPAuthorizationCredentials = Depends(security)
):
    try:
        from auth import decode_token
        user = decode_token(credentials.credentials)
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT id, symbol, alert_type, price_threshold, triggered, created_at
            FROM alerts
            WHERE user_id = %s
            ORDER BY created_at DESC
        """, (user["user_id"],))
        data = cursor.fetchall()
        cursor.close()
        conn.close()
        return [dict(row) for row in data]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/users/alerts")
@limiter.limit("10/minute")
def create_alert(
    request: Request,
    body: AlertRequest,
    credentials: HTTPAuthorizationCredentials = Depends(security)
):
    try:
        from auth import decode_token
        user = decode_token(credentials.credentials)
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO alerts
                (user_id, symbol, alert_type, price_threshold)
            VALUES (%s, %s, %s, %s)
            RETURNING id
        """, (
            user["user_id"],
            body.symbol.upper(),
            body.alert_type,
            body.price_threshold
        ))
        alert = cursor.fetchone()
        conn.commit()
        cursor.close()
        conn.close()
        return {"message": "Alert created", "id": alert["id"]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/users/alerts/{alert_id}")
@limiter.limit("20/minute")
def delete_alert(
    request: Request,
    alert_id: int,
    credentials: HTTPAuthorizationCredentials = Depends(security)
):
    try:
        from auth import decode_token
        user = decode_token(credentials.credentials)
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute("""
            DELETE FROM alerts
            WHERE id = %s AND user_id = %s
        """, (alert_id, user["user_id"]))
        conn.commit()
        cursor.close()
        conn.close()
        return {"message": "Alert deleted"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ── System Status ─────────────────────────────────
@app.get("/system/status")
def system_status():
    try:
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) as count FROM stock_prices")
        price_count = cursor.fetchone()["count"]
        cursor.execute("SELECT COUNT(*) as count FROM predictions")
        prediction_count = cursor.fetchone()["count"]
        cursor.execute("SELECT COUNT(*) as count FROM tickers")
        ticker_count = cursor.fetchone()["count"]
        cursor.close()
        conn.close()
        return {
            "status": "healthy",
            "tickers": ticker_count,
            "price_rows": price_count,
            "predictions": prediction_count
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
@app.get("/stocks/{symbol}/accuracy")
@limiter.limit("30/minute")
def get_accuracy(request: Request, symbol: str):
    try:
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT
                model_used,
                predicted_date,
                predicted_close,
                actual_close,
                error_pct
            FROM predictions
            WHERE symbol = %s
            AND actual_close IS NOT NULL
            ORDER BY model_used, predicted_date ASC
        """, (symbol.upper(),))
        data = cursor.fetchall()
        cursor.close()
        conn.close()

        if not data:
            raise HTTPException(
                status_code=404,
                detail=f"No accuracy data yet for {symbol.upper()}"
            )

        return [dict(row) for row in data]

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stocks/{symbol}/backtest")
@limiter.limit("30/minute")
def get_backtest(request: Request, symbol: str):
    try:
        conn = get_db()
        cursor = conn.cursor()

        cursor.execute("""
            SELECT date, close as actual_price
            FROM stock_prices
            WHERE symbol = %s
            ORDER BY date DESC
            LIMIT 30
        """, (symbol.upper(),))
        actual = cursor.fetchall()

        cursor.execute("""
            SELECT
                model_used,
                predicted_date,
                predicted_close,
                actual_close,
                error_pct
            FROM predictions
            WHERE symbol = %s
            AND actual_close IS NOT NULL
            ORDER BY model_used, predicted_date ASC
        """, (symbol.upper(),))
        predictions = cursor.fetchall()

        cursor.execute("""
            SELECT model_used, rmse, mape
            FROM model_metrics
            WHERE symbol = %s
            ORDER BY mape ASC
        """, (symbol.upper(),))
        metrics = cursor.fetchall()

        cursor.close()
        conn.close()

        return {
            "actual": [dict(row) for row in actual],
            "predictions": [dict(row) for row in predictions],
            "metrics": [dict(row) for row in metrics]
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
# ── WebSocket ─────────────────────────────────────
@app.websocket("/ws/{symbol}")
async def websocket_endpoint(websocket: WebSocket, symbol: str):
    await manager.connect(websocket, symbol.upper())
    try:
        while True:
            conn = get_db()
            cursor = conn.cursor()
            cursor.execute("""
                SELECT date, close, volume
                FROM stock_prices
                WHERE symbol = %s
                ORDER BY date DESC
                LIMIT 1
            """, (symbol.upper(),))
            price = cursor.fetchone()
            cursor.close()
            conn.close()

            if price:
                await manager.broadcast(symbol.upper(), {
                    "symbol": symbol.upper(),
                    "date": str(price["date"]),
                    "close": float(price["close"]),
                    "volume": price["volume"]
                })

            await asyncio.sleep(60)

    except WebSocketDisconnect:
        manager.disconnect(websocket, symbol.upper())
