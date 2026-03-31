import os
import sys
import pytest
from dotenv import load_dotenv
from fastapi.testclient import TestClient

load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env.local'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'api'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'model'))

from main import app

client = TestClient(app)

# ── Session Fixtures ──────────────────────────────
@pytest.fixture(scope="session")
def token():
    """Create test user once for entire test session"""
    response = client.post("/auth/register", json={
        "email": "pytest@test.com",
        "password": "testpassword123"
    })
    if response.status_code == 400:
        response = client.post("/auth/login", json={
            "email": "pytest@test.com",
            "password": "testpassword123"
        })
    return response.json()["token"]

@pytest.fixture(scope="session")
def headers(token):
    return {"Authorization": f"Bearer {token}"}

@pytest.fixture(scope="session", autouse=True)
def cleanup():
    """Clean up test data after entire session"""
    yield
    try:
        from utils import get_db
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute("""
            DELETE FROM watchlists
            WHERE user_id = (SELECT id FROM users WHERE email = 'pytest@test.com')
        """)
        cursor.execute("""
            DELETE FROM portfolio
            WHERE user_id = (SELECT id FROM users WHERE email = 'pytest@test.com')
        """)
        cursor.execute("""
            DELETE FROM alerts
            WHERE user_id = (SELECT id FROM users WHERE email = 'pytest@test.com')
        """)
        cursor.execute("DELETE FROM users WHERE email = 'pytest@test.com'")
        conn.commit()
        cursor.close()
        conn.close()
    except Exception as e:
        print(f"Cleanup error: {e}")

# ── Root ──────────────────────────────────────────
class TestRoot:
    def test_root_returns_200(self):
        response = client.get("/")
        assert response.status_code == 200

    def test_root_returns_message(self):
        response = client.get("/")
        assert "message" in response.json()

# ── Health ────────────────────────────────────────
class TestHealth:
    def test_health_returns_200(self):
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_returns_healthy(self):
        response = client.get("/health")
        assert response.json()["status"] == "healthy"

    def test_health_database_connected(self):
        response = client.get("/health")
        assert response.json()["database"] == "connected"

# ── System Status ─────────────────────────────────
class TestSystemStatus:
    def test_status_returns_200(self):
        response = client.get("/system/status")
        assert response.status_code == 200

    def test_status_has_tickers(self):
        response = client.get("/system/status")
        assert response.json()["tickers"] > 0

    def test_status_has_price_rows(self):
        response = client.get("/system/status")
        assert response.json()["price_rows"] > 0

    def test_status_has_predictions(self):
        response = client.get("/system/status")
        assert response.json()["predictions"] > 0

# ── Auth ──────────────────────────────────────────
class TestAuth:
    def test_register_returns_token(self):
        response = client.post("/auth/register", json={
            "email": "pytest@test.com",
            "password": "testpassword123"
        })
        if response.status_code == 400:
            response = client.post("/auth/login", json={
                "email": "pytest@test.com",
                "password": "testpassword123"
            })
        assert response.status_code == 200
        assert "token" in response.json()

    def test_register_duplicate_email(self):
        client.post("/auth/register", json={
            "email": "pytest@test.com",
            "password": "testpassword123"
        })
        response = client.post("/auth/register", json={
            "email": "pytest@test.com",
            "password": "testpassword123"
        })
        assert response.status_code == 400

    def test_login_returns_token(self):
        response = client.post("/auth/login", json={
            "email": "pytest@test.com",
            "password": "testpassword123"
        })
        assert response.status_code == 200
        assert "token" in response.json()

    def test_login_wrong_password(self):
        response = client.post("/auth/login", json={
            "email": "pytest@test.com",
            "password": "wrongpassword"
        })
        assert response.status_code == 401

    def test_login_unknown_email(self):
        response = client.post("/auth/login", json={
            "email": "nobody@nowhere.com",
            "password": "testpassword123"
        })
        assert response.status_code == 401

# ── Stocks ────────────────────────────────────────
class TestStocks:
    def test_get_stocks_returns_200(self):
        response = client.get("/stocks")
        assert response.status_code == 200

    def test_get_stocks_returns_list(self):
        response = client.get("/stocks")
        assert isinstance(response.json(), list)

    def test_get_stocks_has_tickers(self):
        response = client.get("/stocks")
        assert len(response.json()) > 0

    def test_get_stocks_has_correct_fields(self):
        response = client.get("/stocks")
        first = response.json()[0]
        assert "symbol" in first
        assert "company_name" in first

# ── Stock History ─────────────────────────────────
class TestStockHistory:
    @pytest.fixture(autouse=True)
    def fetch_history(self):
        self.response = client.get("/stocks/AAPL/history")

    def test_history_returns_200(self):
        assert self.response.status_code == 200

    def test_history_returns_list(self):
        assert isinstance(self.response.json(), list)

    def test_history_has_correct_fields(self):
        first = self.response.json()[0]
        assert "date" in first
        assert "open" in first
        assert "high" in first
        assert "low" in first
        assert "close" in first
        assert "volume" in first

    def test_history_invalid_symbol_returns_404(self):
        response = client.get("/stocks/INVALIDXYZ/history")
        assert response.status_code == 404

    def test_history_limit_param(self):
        response = client.get("/stocks/AAPL/history?limit=30")
        assert len(response.json()) <= 30

# ── Predictions ───────────────────────────────────
class TestPredictions:
    @pytest.fixture(autouse=True)
    def fetch_predictions(self):
        self.response = client.get("/stocks/AAPL/predictions")

    def test_predictions_returns_200(self):
        assert self.response.status_code == 200

    def test_predictions_returns_list(self):
        assert isinstance(self.response.json(), list)

    def test_predictions_has_correct_fields(self):
        first = self.response.json()[0]
        assert "predicted_date" in first
        assert "predicted_close" in first
        assert "model_used" in first

    def test_predictions_invalid_symbol_returns_404(self):
        response = client.get("/stocks/INVALIDXYZ/predictions")
        assert response.status_code == 404

    def test_predictions_filter_by_model(self):
        response = client.get("/stocks/AAPL/predictions?model=ARIMA")
        assert response.status_code == 200
        data = response.json()
        assert all(p["model_used"] == "ARIMA" for p in data)

# ── Metrics ───────────────────────────────────────
class TestMetrics:
    @pytest.fixture(autouse=True)
    def fetch_metrics(self):
        self.response = client.get("/stocks/AAPL/metrics")

    def test_metrics_returns_200(self):
        assert self.response.status_code == 200

    def test_metrics_returns_list(self):
        assert isinstance(self.response.json(), list)

    def test_metrics_has_correct_fields(self):
        first = self.response.json()[0]
        assert "model_used" in first
        assert "rmse" in first
        assert "mape" in first

    def test_metrics_invalid_symbol_returns_404(self):
        response = client.get("/stocks/INVALIDXYZ/metrics")
        assert response.status_code == 404

    def test_metrics_ordered_by_mape(self):
        mapes = [m["mape"] for m in self.response.json()]
        assert mapes == sorted(mapes)

# ── Best Model ────────────────────────────────────
class TestBestModel:
    def test_best_model_returns_200(self):
        response = client.get("/stocks/AAPL/best-model")
        assert response.status_code == 200

    def test_best_model_has_correct_fields(self):
        response = client.get("/stocks/AAPL/best-model")
        data = response.json()
        assert "model_used" in data
        assert "rmse" in data
        assert "mape" in data

    def test_best_model_invalid_symbol_returns_404(self):
        response = client.get("/stocks/INVALIDXYZ/best-model")
        assert response.status_code == 404

# ── Watchlist ─────────────────────────────────────
class TestWatchlist:
    def test_get_watchlist_requires_auth(self):
        response = client.get("/users/watchlist")
        assert response.status_code == 401

    def test_get_watchlist_returns_200(self, headers):
        response = client.get("/users/watchlist", headers=headers)
        assert response.status_code == 200

    def test_add_to_watchlist(self, headers):
        response = client.post("/users/watchlist/AAPL", headers=headers)
        assert response.status_code == 200

    def test_watchlist_shows_added_stock(self, headers):
        client.post("/users/watchlist/AAPL", headers=headers)
        response = client.get("/users/watchlist", headers=headers)
        symbols = [w["symbol"] for w in response.json()]
        assert "AAPL" in symbols

    def test_remove_from_watchlist(self, headers):
        client.post("/users/watchlist/AAPL", headers=headers)
        response = client.delete("/users/watchlist/AAPL", headers=headers)
        assert response.status_code == 200

# ── Portfolio ─────────────────────────────────────
class TestPortfolio:
    def test_get_portfolio_requires_auth(self):
        response = client.get("/users/portfolio")
        assert response.status_code == 401

    def test_get_portfolio_returns_200(self, headers):
        response = client.get("/users/portfolio", headers=headers)
        assert response.status_code == 200

    def test_add_to_portfolio(self, headers):
        response = client.post("/users/portfolio",
            headers=headers,
            json={
                "symbol": "AAPL",
                "shares": 10,
                "purchase_price": 150.00,
                "purchase_date": "2024-01-15"
            }
        )
        assert response.status_code == 200

    def test_portfolio_shows_added_holding(self, headers):
        client.post("/users/portfolio",
            headers=headers,
            json={
                "symbol": "AAPL",
                "shares": 10,
                "purchase_price": 150.00,
                "purchase_date": "2024-01-15"
            }
        )
        response = client.get("/users/portfolio", headers=headers)
        assert response.status_code == 200
        symbols = [p["symbol"] for p in response.json()]
        assert "AAPL" in symbols

    def test_portfolio_has_gain_loss(self, headers):
        client.post("/users/portfolio",
            headers=headers,
            json={
                "symbol": "AAPL",
                "shares": 10,
                "purchase_price": 150.00,
                "purchase_date": "2024-01-15"
            }
        )
        response = client.get("/users/portfolio", headers=headers)
        first = response.json()[0]
        assert "gain_loss" in first
        assert "current_price" in first

# ── Alerts ────────────────────────────────────────
class TestAlerts:
    def test_get_alerts_requires_auth(self):
        response = client.get("/users/alerts")
        assert response.status_code == 401

    def test_get_alerts_returns_200(self, headers):
        response = client.get("/users/alerts", headers=headers)
        assert response.status_code == 200

    def test_create_alert(self, headers):
        response = client.post("/users/alerts",
            headers=headers,
            json={
                "symbol": "AAPL",
                "alert_type": "above",
                "price_threshold": 300.00
            }
        )
        assert response.status_code == 200
        assert "id" in response.json()

    def test_delete_alert(self, headers):
        create_response = client.post("/users/alerts",
            headers=headers,
            json={
                "symbol": "AAPL",
                "alert_type": "above",
                "price_threshold": 300.00
            }
        )
        alert_id = create_response.json()["id"]
        delete_response = client.delete(
            f"/users/alerts/{alert_id}",
            headers=headers
        )
        assert delete_response.status_code == 200