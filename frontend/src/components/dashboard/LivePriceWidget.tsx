import { useWebSocket } from '../../hooks/useWebSocket'
import { compactNumber, currency } from '../../utils/format'
import type { StockPrice } from '../../types'

export function LivePriceWidget({ symbol, fallback }: { symbol: string; fallback?: StockPrice }) {
  const { price, connected } = useWebSocket(symbol)
  const close = price?.close ?? fallback?.close
  const volume = price?.volume ?? fallback?.volume

  return (
    <div className="live-widget">
      <span className={connected ? 'live-dot connected' : 'live-dot'} />
      <strong>{connected ? 'LIVE' : 'LAST'}</strong>
      <span>{currency(close)}</span>
      <small>{volume ? `${compactNumber(volume)} vol` : 'Waiting for price'}</small>
    </div>
  )
}
