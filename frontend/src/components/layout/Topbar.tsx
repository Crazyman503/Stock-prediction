import { Link, NavLink, useNavigate } from 'react-router-dom'
import { useMemo, useState } from 'react'
import { useAuth } from '../../hooks/useAuth'
import type { Ticker } from '../../types'

export function Topbar({
  tickers,
  selectedSymbol,
  onSelect,
}: {
  tickers: Ticker[]
  selectedSymbol: string
  onSelect: (symbol: string) => void
}) {
  const { email, logout } = useAuth()
  const navigate = useNavigate()
  const [query, setQuery] = useState('')

  const matches = useMemo(() => {
    const normalized = query.trim().toLowerCase()
    if (!normalized) return []
    return tickers
      .filter((ticker) => `${ticker.symbol} ${ticker.company_name}`.toLowerCase().includes(normalized))
      .slice(0, 6)
  }, [query, tickers])

  return (
    <header className="topbar">
      <Link className="brand" to="/">
        <span className="brand-mark">S</span>
        <span>StockAI</span>
      </Link>
      <div className="search-box">
        <input
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          placeholder="Search stocks..."
          aria-label="Search stocks"
        />
        {matches.length ? (
          <div className="search-results">
            {matches.map((ticker) => (
              <button
                type="button"
                key={ticker.symbol}
                onClick={() => {
                  onSelect(ticker.symbol)
                  setQuery('')
                  navigate('/')
                }}
              >
                <strong>{ticker.symbol}</strong>
                <span>{ticker.company_name}</span>
              </button>
            ))}
          </div>
        ) : null}
      </div>
      <nav>
        <NavLink to="/">Dashboard</NavLink>
        <NavLink to={`/stock/${selectedSymbol}`}>Stock</NavLink>
        <NavLink to="/portfolio">Portfolio</NavLink>
        <NavLink to="/watchlist">Watchlist</NavLink>
        <NavLink to="/alerts">Alerts</NavLink>
      </nav>
      <div className="account">
        <span>{email}</span>
        <button type="button" onClick={logout}>
          Logout
        </button>
      </div>
    </header>
  )
}
