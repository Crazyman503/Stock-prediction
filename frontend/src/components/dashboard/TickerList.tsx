import { Panel } from '../layout/Panel'
import { LoadingSpinner } from '../shared/LoadingSpinner'
import { currency } from '../../utils/format'
import type { StockPrice, Ticker } from '../../types'

export function TickerList({
  tickers,
  selectedSymbol,
  onSelect,
  latestPrice,
  loading,
}: {
  tickers: Ticker[]
  selectedSymbol: string
  onSelect: (symbol: string) => void
  latestPrice?: StockPrice
  loading: boolean
}) {
  return (
    <Panel title="Ticker List" eyebrow={`${tickers.length} tracked symbols`} className="ticker-panel">
      {loading ? (
        <LoadingSpinner label="Loading tickers" />
      ) : (
        <div className="ticker-list">
          {tickers.map((ticker) => {
            const selected = ticker.symbol === selectedSymbol
            const displayPrice = selected && latestPrice ? currency(latestPrice.close) : 'Open'
            return (
              <button
                type="button"
                key={ticker.symbol}
                className={selected ? 'selected' : ''}
                onClick={() => onSelect(ticker.symbol)}
              >
                <strong>{ticker.symbol}</strong>
                <span>{ticker.company_name || 'Tracked equity'}</span>
                <small>{displayPrice}</small>
              </button>
            )
          })}
        </div>
      )}
    </Panel>
  )
}
