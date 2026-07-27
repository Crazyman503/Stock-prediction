import { AlertsPanel } from '../components/dashboard/AlertsPanel'
import { LivePriceWidget } from '../components/dashboard/LivePriceWidget'
import { MetricsTable } from '../components/dashboard/MetricsTable'
import { PortfolioSummary } from '../components/dashboard/PortfolioSummary'
import { SentimentCard } from '../components/dashboard/SentimentCard'
import { TickerList } from '../components/dashboard/TickerList'
import { MainChart } from '../components/charts/MainChart'
import { useStockBundle } from '../hooks/useStock'
import type { Ticker } from '../types'

export function Dashboard({
  tickers,
  tickersLoading,
  selectedSymbol,
  onSelectSymbol,
}: {
  tickers: Ticker[]
  tickersLoading: boolean
  selectedSymbol: string
  onSelectSymbol: (symbol: string) => void
}) {
  const { history, predictions, accuracy, metrics, sentiment, loading } = useStockBundle(selectedSymbol)
  const latestPrice = history.at(-1)

  return (
    <main className="dashboard-grid">
      <div className="chart-area">
        <LivePriceWidget symbol={selectedSymbol} fallback={latestPrice} />
        <MainChart
          symbol={selectedSymbol}
          history={history}
          predictions={predictions}
          accuracy={accuracy}
          loading={loading}
        />
      </div>
      <TickerList
        tickers={tickers}
        selectedSymbol={selectedSymbol}
        onSelect={onSelectSymbol}
        latestPrice={latestPrice}
        loading={tickersLoading}
      />
      <SentimentCard symbol={selectedSymbol} sentiment={sentiment} />
      <div className="metrics-area">
        <MetricsTable metrics={metrics} />
      </div>
      <PortfolioSummary />
      <AlertsPanel selectedSymbol={selectedSymbol} />
    </main>
  )
}
