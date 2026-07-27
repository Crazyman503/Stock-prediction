CREATE TABLE IF NOT EXISTS tickers (
    id SERIAL PRIMARY KEY,
    symbol VARCHAR(10) NOT NULL UNIQUE,
    company_name VARCHAR(100),
    added_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS stock_prices (
    id SERIAL PRIMARY KEY,
    symbol VARCHAR(10) NOT NULL REFERENCES tickers(symbol),
    date DATE NOT NULL,
    open NUMERIC(10,4),
    high NUMERIC(10,4),
    low NUMERIC(10,4),
    close NUMERIC(10,4),
    volume BIGINT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (symbol, date)
);

CREATE TABLE IF NOT EXISTS predictions (
    id SERIAL PRIMARY KEY,
    symbol VARCHAR(10) NOT NULL REFERENCES tickers(symbol),
    predicted_date DATE NOT NULL,
    predicted_close NUMERIC(10,4),
    model_used VARCHAR(50),
    actual_close NUMERIC(10,4),
    error_pct NUMERIC(10,4),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (symbol, predicted_date, model_used)
);

CREATE TABLE IF NOT EXISTS model_metrics (
    id SERIAL PRIMARY KEY,
    symbol VARCHAR(10) NOT NULL,
    model_used VARCHAR(50) NOT NULL,
    rmse NUMERIC(10,4),
    mape NUMERIC(10,4),
    evaluated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (symbol, model_used)
);
CREATE TABLE IF NOT EXISTS users (
    id SERIAL PRIMARY KEY,
    email VARCHAR(255) UNIQUE NOT NULL,
    password_hash VARCHAR(255) NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS watchlists (
    id SERIAL PRIMARY KEY,
    user_id INTEGER REFERENCES users(id),
    symbol VARCHAR(10) REFERENCES tickers(symbol),
    added_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (user_id, symbol)
);

CREATE TABLE IF NOT EXISTS alerts (
    id SERIAL PRIMARY KEY,
    user_id INTEGER REFERENCES users(id),
    symbol VARCHAR(10) REFERENCES tickers(symbol),
    alert_type VARCHAR(10) NOT NULL,
    price_threshold NUMERIC(10,4) NOT NULL,
    triggered BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS portfolio (
    id SERIAL PRIMARY KEY,
    user_id INTEGER REFERENCES users(id),
    symbol VARCHAR(10) REFERENCES tickers(symbol),
    shares NUMERIC(10,4) NOT NULL,
    purchase_price NUMERIC(10,4) NOT NULL,
    purchase_date DATE NOT NULL,
    UNIQUE (user_id, symbol)
);

CREATE TABLE IF NOT EXISTS sentiment (
    id SERIAL PRIMARY KEY,
    symbol VARCHAR(10) REFERENCES tickers(symbol),
    score NUMERIC(5,4),
    label VARCHAR(10),
    headline_count INTEGER,
    analyzed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);


INSERT INTO tickers (symbol, company_name) VALUES
   ('AAPL', 'Apple Inc.'),
    ('MSFT', 'Microsoft Corp.'),
    ('GOOGL', 'Alphabet Inc.'),
    ('AMZN', 'Amazon.com Inc.'),
    ('NVDA', 'NVIDIA Corp.'),
    ('META', 'Meta Platforms Inc.'),
    ('TSLA', 'Tesla Inc.'),
    ('AMD', 'Advanced Micro Devices'),
    ('NFLX', 'Netflix Inc.'),
    ('ORCL', 'Oracle Corp.'),
    ('CRM', 'Salesforce Inc.'),
    ('ADBE', 'Adobe Inc.'),
    ('INTC', 'Intel Corp.'),
    ('QCOM', 'Qualcomm Inc.'),
    ('IBM', 'IBM Corp.'),
    
    ('JPM', 'JPMorgan Chase & Co.'),
    ('BAC', 'Bank of America'),
    ('GS', 'Goldman Sachs'),
    ('MS', 'Morgan Stanley'),
    ('V', 'Visa Inc.'),
    ('MA', 'Mastercard Inc.'),
    ('PYPL', 'PayPal Holdings'),
    ('AXP', 'American Express'),
    
    ('JNJ', 'Johnson & Johnson'),
    ('PFE', 'Pfizer Inc.'),
    ('UNH', 'UnitedHealth Group'),
    ('MRNA', 'Moderna Inc.'),
    ('ABBV', 'AbbVie Inc.'),
    
    ('XOM', 'Exxon Mobil'),
    ('CVX', 'Chevron Corp.'),
    ('COP', 'ConocoPhillips'),
    
    ('WMT', 'Walmart Inc.'),
    ('TGT', 'Target Corp.'),
    ('COST', 'Costco Wholesale'),
    ('MCD', 'McDonalds Corp.'),
    ('SBUX', 'Starbucks Corp.'),
    ('NKE', 'Nike Inc.'),

    ('SPY', 'S&P 500 ETF'),
    ('QQQ', 'Nasdaq 100 ETF'),
    ('DIA', 'Dow Jones ETF'),
    ('IWM', 'Russell 2000 ETF')
ON CONFLICT DO NOTHING;
