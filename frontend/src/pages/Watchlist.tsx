import { useEffect, useState } from 'react'
import { stockApi } from '../api/stockApi'
import { Panel } from '../components/layout/Panel'
import type { WatchlistItem } from '../types'

export function Watchlist() {
  const [items, setItems] = useState<WatchlistItem[]>([])
  const [symbol, setSymbol] = useState('AAPL')
  const load = () => stockApi.getWatchlist().then(setItems).catch(() => setItems([]))

  useEffect(() => {
    load()
  }, [])

  return (
    <main className="detail-page">
      <Panel title="Watchlist" eyebrow={`${items.length} saved symbols`}>
        <form
          className="inline-form"
          onSubmit={(event) => {
            event.preventDefault()
            stockApi.addToWatchlist(symbol).then(load)
          }}
        >
          <input value={symbol} onChange={(event) => setSymbol(event.target.value.toUpperCase())} />
          <button type="submit">Add Symbol</button>
        </form>
        <div className="watchlist-grid">
          {items.map((item) => (
            <div className="watchlist-item" key={item.symbol}>
              <strong>{item.symbol}</strong>
              <span>{item.company_name}</span>
              <button type="button" onClick={() => stockApi.removeFromWatchlist(item.symbol).then(load)}>
                Remove
              </button>
            </div>
          ))}
          {!items.length ? <div className="empty-state">No saved stocks yet.</div> : null}
        </div>
      </Panel>
    </main>
  )
}
