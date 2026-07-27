export interface Ticker {
  symbol: string
  company_name: string
}

export interface StockPrice {
  date: string
  open: number
  high: number
  low: number
  close: number
  volume: number
}

export interface Prediction {
  predicted_date: string
  predicted_close: number
  model_used: string
}

export interface ModelMetrics {
  model_used: string
  rmse: number
  mape: number
  evaluated_at: string
}

export interface Sentiment {
  score: number
  label: string
  headline_count: number
  analyzed_at: string
}

export interface BestModel {
  model_used: string
  rmse: number
  mape: number
}

export interface Accuracy {
  model_used: string
  predicted_date: string
  predicted_close: number
  actual_close: number
  error_pct: number
}

export interface BacktestData {
  actual: { date: string; actual_price: number }[]
  predictions: Accuracy[]
  metrics: ModelMetrics[]
}

export interface PortfolioHolding {
  symbol: string
  company_name: string
  shares: number
  purchase_price: number
  purchase_date: string
  current_price: number
  gain_loss: number
}

export interface Alert {
  id: number
  symbol: string
  alert_type: string
  price_threshold: number
  triggered: boolean
  created_at: string
}

export interface AuthResponse {
  token: string
  email: string
}

export interface WatchlistItem {
  symbol: string
  company_name: string
  added_at: string
}

export interface PortfolioInput {
  symbol: string
  shares: number
  purchase_price: number
  purchase_date: string
}

export interface AlertInput {
  symbol: string
  alert_type: string
  price_threshold: number
}
