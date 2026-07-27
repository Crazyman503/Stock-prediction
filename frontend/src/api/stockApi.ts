import axios from 'axios'
import type {
  Alert,
  AlertInput,
  AuthResponse,
  BacktestData,
  BestModel,
  ModelMetrics,
  PortfolioHolding,
  PortfolioInput,
  Prediction,
  Sentiment,
  StockPrice,
  Ticker,
  WatchlistItem,
  Accuracy,
} from '../types'

export const apiBaseUrl = import.meta.env.VITE_API_URL || 'http://localhost:8000'
export const wsBaseUrl = import.meta.env.VITE_WS_URL || 'ws://localhost:8000'

const api = axios.create({ baseURL: apiBaseUrl })

api.interceptors.request.use((config) => {
  const token = localStorage.getItem('token')
  if (token) config.headers.Authorization = `Bearer ${token}`
  return config
})

export const stockApi = {
  register: (email: string, password: string) =>
    api.post<AuthResponse>('/auth/register', { email, password }).then((r) => r.data),
  login: (email: string, password: string) =>
    api.post<AuthResponse>('/auth/login', { email, password }).then((r) => r.data),
  getTickers: () => api.get<Ticker[]>('/stocks').then((r) => r.data),
  addStock: (symbol: string, companyName = '') =>
    api.post(`/stocks/${symbol}`, null, { params: { company_name: companyName } }).then((r) => r.data),
  getHistory: (symbol: string, limit = 180) =>
    api.get<StockPrice[]>(`/stocks/${symbol}/history`, { params: { limit } }).then((r) => r.data),
  getPredictions: (symbol: string, model?: string) =>
    api.get<Prediction[]>(`/stocks/${symbol}/predictions`, { params: { model } }).then((r) => r.data),
  getMetrics: (symbol: string) => api.get<ModelMetrics[]>(`/stocks/${symbol}/metrics`).then((r) => r.data),
  getSentiment: (symbol: string) => api.get<Sentiment>(`/stocks/${symbol}/sentiment`).then((r) => r.data),
  getBestModel: (symbol: string) => api.get<BestModel>(`/stocks/${symbol}/best-model`).then((r) => r.data),
  getAccuracy: (symbol: string) => api.get<Accuracy[]>(`/stocks/${symbol}/accuracy`).then((r) => r.data),
  getBacktest: (symbol: string) => api.get<BacktestData>(`/stocks/${symbol}/backtest`).then((r) => r.data),
  runModel: (symbol: string) => api.post(`/stocks/${symbol}/run-model`).then((r) => r.data),
  getWatchlist: () => api.get<WatchlistItem[]>('/users/watchlist').then((r) => r.data),
  addToWatchlist: (symbol: string) => api.post(`/users/watchlist/${symbol}`).then((r) => r.data),
  removeFromWatchlist: (symbol: string) => api.delete(`/users/watchlist/${symbol}`).then((r) => r.data),
  getPortfolio: () => api.get<PortfolioHolding[]>('/users/portfolio').then((r) => r.data),
  addToPortfolio: (payload: PortfolioInput) => api.post('/users/portfolio', payload).then((r) => r.data),
  getAlerts: () => api.get<Alert[]>('/users/alerts').then((r) => r.data),
  createAlert: (payload: AlertInput) => api.post('/users/alerts', payload).then((r) => r.data),
  deleteAlert: (id: number) => api.delete(`/users/alerts/${id}`).then((r) => r.data),
  getSystemStatus: () => api.get('/system/status').then((r) => r.data),
}

export default api
