import numpy as np
import pandas as pd
from datetime import date, timedelta
import sys
import os

from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env.local'))
# Add model directory to path so we can import utils
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'model'))
from utils import (
    get_db,
    get_stock_data,
    scale_data,
    create_sequences,
    calculate_metrics,
    store_predictions,
    store_metrics
)

# ── Database Connection ───────────────────────────
class TestGetDb:
    def test_connection_succeeds(self):
        """Test that database connection can be established"""
        conn = get_db()
        assert conn is not None
        conn.close()

    def test_connection_is_open(self):
        """Test that connection is open and not closed"""
        conn = get_db()
        assert conn.closed == 0  # 0 means open in psycopg2
        conn.close()

# ── Get Stock Data ────────────────────────────────
class TestGetStockData:
    def test_returns_dataframe(self):
        """Test that function returns a pandas DataFrame"""
        df = get_stock_data("AAPL")
        assert isinstance(df, pd.DataFrame)

    def test_correct_columns(self):
        """Test that DataFrame has correct columns"""
        df = get_stock_data("AAPL")
        assert "close" in df.columns

    def test_date_is_index(self):
        """Test that date is set as the index"""
        df = get_stock_data("AAPL")
        assert df.index.name == "date"

    def test_sorted_ascending(self):
        """Test that data is sorted oldest to newest"""
        df = get_stock_data("AAPL")
        assert df.index[0] < df.index[-1]

    def test_has_data(self):
        """Test that data is not empty"""
        df = get_stock_data("AAPL")
        assert len(df) > 0

    def test_close_prices_positive(self):
        """Test that all close prices are positive"""
        df = get_stock_data("AAPL")
        assert (df["close"] > 0).all()

    def test_invalid_symbol_returns_empty(self):
        """Test that invalid symbol returns empty DataFrame"""
        df = get_stock_data("INVALIDXYZ")
        assert len(df) == 0

# ── Scale Data ────────────────────────────────────
class TestScaleData:
    def setup_method(self):
        """Set up test data before each test"""
        self.df = get_stock_data("AAPL")

    def test_returns_two_values(self):
        """Test that function returns scaled data and scaler"""
        result = scale_data(self.df)
        assert len(result) == 2

    def test_min_is_zero(self):
        """Test that minimum scaled value is 0"""
        scaled, scaler = scale_data(self.df)
        assert round(float(scaled.min()), 5) == 0.0

    def test_max_is_one(self):
        """Test that maximum scaled value is 1"""
        scaled, scaler = scale_data(self.df)
        assert round(float(scaled.max()), 5) == 1.0

    def test_all_values_between_zero_and_one(self):
        """Test that all values are between 0 and 1"""
        scaled, scaler = scale_data(self.df)
        assert (scaled >= 0).all()
        assert (scaled <= 1).all()

    def test_shape_is_2d(self):
        """Test that output is 2D array"""
        scaled, scaler = scale_data(self.df)
        assert len(scaled.shape) == 2

    def test_inverse_transform_restores_original(self):
        """Test that unscaling returns original prices"""
        scaled, scaler = scale_data(self.df)
        unscaled = scaler.inverse_transform(scaled)
        original = self.df["close"].values.astype(float)
        np.testing.assert_array_almost_equal(
            unscaled.flatten(),
            original,
            decimal=4
        )

# ── Create Sequences ──────────────────────────────
class TestCreateSequences:
    def setup_method(self):
        """Set up test data before each test"""
        df = get_stock_data("AAPL")
        self.scaled, self.scaler = scale_data(df)
        self.window = 60

    def test_returns_two_arrays(self):
        """Test that function returns X and y arrays"""
        X, y = create_sequences(self.scaled, self.window)
        assert X is not None
        assert y is not None

    def test_x_shape_correct(self):
        """Test that X has correct shape (samples, window)"""
        X, y = create_sequences(self.scaled, self.window)
        assert X.shape[1] == self.window

    def test_y_is_1d(self):
        """Test that y is a 1D array"""
        X, y = create_sequences(self.scaled, self.window)
        assert len(y.shape) == 1

    def test_sample_count_correct(self):
        """Test that number of samples is correct"""
        X, y = create_sequences(self.scaled, self.window)
        expected = len(self.scaled) - self.window
        assert len(X) == expected
        assert len(y) == expected

    def test_x_and_y_same_length(self):
        """Test that X and y have same number of samples"""
        X, y = create_sequences(self.scaled, self.window)
        assert len(X) == len(y)

    def test_values_between_zero_and_one(self):
        """Test that all sequence values are between 0 and 1"""
        X, y = create_sequences(self.scaled, self.window)
        assert (X >= 0).all()
        assert (X <= 1).all()

    def test_custom_window_size(self):
        """Test that custom window size works correctly"""
        X, y = create_sequences(self.scaled, window=30)
        assert X.shape[1] == 30

# ── Calculate Metrics ─────────────────────────────
class TestCalculateMetrics:
    def test_returns_dict(self):
        """Test that function returns a dictionary"""
        actual    = np.array([100, 102, 104, 103, 105])
        predicted = np.array([101, 103, 103, 104, 106])
        result = calculate_metrics(actual, predicted)
        assert isinstance(result, dict)

    def test_has_rmse_key(self):
        """Test that result contains RMSE key"""
        actual    = np.array([100, 102, 104, 103, 105])
        predicted = np.array([101, 103, 103, 104, 106])
        result = calculate_metrics(actual, predicted)
        assert "RMSE" in result

    def test_has_mape_key(self):
        """Test that result contains MAPE key"""
        actual    = np.array([100, 102, 104, 103, 105])
        predicted = np.array([101, 103, 103, 104, 106])
        result = calculate_metrics(actual, predicted)
        assert "MAPE" in result

    def test_rmse_is_positive(self):
        """Test that RMSE is always positive"""
        actual    = np.array([100, 102, 104, 103, 105])
        predicted = np.array([101, 103, 103, 104, 106])
        result = calculate_metrics(actual, predicted)
        assert result["RMSE"] > 0

    def test_mape_is_positive(self):
        """Test that MAPE is always positive"""
        actual    = np.array([100, 102, 104, 103, 105])
        predicted = np.array([101, 103, 103, 104, 106])
        result = calculate_metrics(actual, predicted)
        assert result["MAPE"] > 0

    def test_perfect_predictions_zero_error(self):
        """Test that identical arrays give zero error"""
        actual    = np.array([100.0, 102.0, 104.0])
        predicted = np.array([100.0, 102.0, 104.0])
        result = calculate_metrics(actual, predicted)
        assert result["RMSE"] == 0.0
        assert result["MAPE"] == 0.0

    def test_rmse_value_correct(self):
        """Test that RMSE calculates correctly"""
        actual    = np.array([100.0, 100.0, 100.0])
        predicted = np.array([101.0, 101.0, 101.0])
        result = calculate_metrics(actual, predicted)
        assert result["RMSE"] == 1.0

# ── Store Predictions ─────────────────────────────
class TestStorePredictions:
    def setup_method(self):
        """Create fake predictions before each test"""
        self.symbol = "AAPL"
        self.model_name = "PYTEST_MODEL"
        self.predictions = [
            (date.today() + timedelta(days=i), 150.00 + i)
            for i in range(1, 6)
        ]

    def teardown_method(self):
        """Clean up test data after each test"""
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute("""
            DELETE FROM predictions 
            WHERE model_used = 'PYTEST_MODEL'
        """)
        conn.commit()
        cursor.close()
        conn.close()

    def test_stores_without_error(self):
        """Test that function runs without throwing an error"""
        store_predictions(self.symbol, self.predictions, self.model_name)

    def test_correct_row_count(self):
        """Test that correct number of rows are stored"""
        store_predictions(self.symbol, self.predictions, self.model_name)
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT COUNT(*) FROM predictions 
            WHERE model_used = 'PYTEST_MODEL'
        """)
        count = cursor.fetchone()[0]
        cursor.close()
        conn.close()
        assert count == len(self.predictions)

    def test_idempotent(self):
        """Test that running twice doesnt create duplicates"""
        store_predictions(self.symbol, self.predictions, self.model_name)
        store_predictions(self.symbol, self.predictions, self.model_name)
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT COUNT(*) FROM predictions 
            WHERE model_used = 'PYTEST_MODEL'
        """)
        count = cursor.fetchone()[0]
        cursor.close()
        conn.close()
        assert count == len(self.predictions)

# ── Store Metrics ─────────────────────────────────
class TestStoreMetrics:
    def setup_method(self):
        """Set up test data before each test"""
        self.symbol = "AAPL"
        self.model_name = "PYTEST_MODEL"
        self.rmse = 2.5432
        self.mape = 1.2341

    def teardown_method(self):
        """Clean up test data after each test"""
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute("""
            DELETE FROM model_metrics 
            WHERE model_used = 'PYTEST_MODEL'
        """)
        conn.commit()
        cursor.close()
        conn.close()

    def test_stores_without_error(self):
        """Test that function runs without throwing an error"""
        store_metrics(self.symbol, self.model_name, self.rmse, self.mape)

    def test_values_stored_correctly(self):
        """Test that RMSE and MAPE are stored correctly"""
        store_metrics(self.symbol, self.model_name, self.rmse, self.mape)
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT rmse, mape FROM model_metrics 
            WHERE model_used = 'PYTEST_MODEL'
            AND symbol = 'AAPL'
        """)
        row = cursor.fetchone()
        cursor.close()
        conn.close()
        assert float(row[0]) == self.rmse
        assert float(row[1]) == self.mape

    def test_updates_on_conflict(self):
        """Test that running twice updates rather than duplicates"""
        store_metrics(self.symbol, self.model_name, self.rmse, self.mape)
        store_metrics(self.symbol, self.model_name, 9.9999, 8.8888)
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT COUNT(*), rmse FROM model_metrics 
            WHERE model_used = 'PYTEST_MODEL'
            AND symbol = 'AAPL'
            GROUP BY rmse
        """)
        row = cursor.fetchone()
        cursor.close()
        conn.close()
        assert row[0] == 1
        assert float(row[1]) == 9.9999