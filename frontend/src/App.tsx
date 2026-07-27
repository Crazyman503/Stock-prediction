import { Navigate, Route, Routes } from 'react-router-dom'
import { useState, type ReactNode } from 'react'
import { AuthProvider } from './context/AuthContext'
import { useAuth } from './hooks/useAuth'
import { useTickers } from './hooks/useStock'
import { Topbar } from './components/layout/Topbar'
import { Dashboard } from './pages/Dashboard'
import { Login } from './pages/Login'
import { Register } from './pages/Register'
import { StockDetail } from './pages/StockDetail'
import { Portfolio } from './pages/Portfolio'
import { Watchlist } from './pages/Watchlist'
import { Alerts } from './pages/Alerts'
import { ErrorBoundary } from './components/shared/ErrorBoundary'
import './App.css'

function ProtectedRoute({ children }: { children: ReactNode }) {
  const { isAuthenticated } = useAuth()
  return isAuthenticated ? children : <Navigate to="/login" replace />
}

function AppRoutes() {
  const { isAuthenticated } = useAuth()
  const { tickers, loading } = useTickers()
  const [selectedSymbol, setSelectedSymbol] = useState('AAPL')

  const effectiveSymbol =
    tickers.length && !tickers.some((ticker) => ticker.symbol === selectedSymbol)
      ? tickers[0].symbol
      : selectedSymbol

  return (
    <ErrorBoundary>
      {isAuthenticated ? (
        <Topbar tickers={tickers} selectedSymbol={effectiveSymbol} onSelect={setSelectedSymbol} />
      ) : null}
      <Routes>
        <Route path="/login" element={<Login />} />
        <Route path="/register" element={<Register />} />
        <Route
          path="/"
          element={
            <ProtectedRoute>
              <Dashboard
                tickers={tickers}
                tickersLoading={loading}
                selectedSymbol={effectiveSymbol}
                onSelectSymbol={setSelectedSymbol}
              />
            </ProtectedRoute>
          }
        />
        <Route
          path="/stock/:symbol"
          element={
            <ProtectedRoute>
              <StockDetail />
            </ProtectedRoute>
          }
        />
        <Route
          path="/portfolio"
          element={
            <ProtectedRoute>
              <Portfolio />
            </ProtectedRoute>
          }
        />
        <Route
          path="/watchlist"
          element={
            <ProtectedRoute>
              <Watchlist />
            </ProtectedRoute>
          }
        />
        <Route
          path="/alerts"
          element={
            <ProtectedRoute>
              <Alerts />
            </ProtectedRoute>
          }
        />
      </Routes>
    </ErrorBoundary>
  )
}

function App() {
  return (
    <AuthProvider>
      <AppRoutes />
    </AuthProvider>
  )
}

export default App
