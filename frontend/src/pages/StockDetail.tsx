import { useParams } from 'react-router-dom'
import { MainChart } from '../components/charts/MainChart'
import { MetricsTable } from '../components/dashboard/MetricsTable'
import { SentimentCard } from '../components/dashboard/SentimentCard'
import { LivePriceWidget } from '../components/dashboard/LivePriceWidget'
import { useStockBundle } from '../hooks/useStock'

export function StockDetail() {
  const { symbol = 'AAPL' } = useParams()
  const normalized = symbol.toUpperCase()
  const { history, predictions, accuracy, metrics, sentiment, loading } = useStockBundle(normalized)

  return (
    <main className="detail-page">
      <LivePriceWidget symbol={normalized} fallback={history.at(-1)} />
      <MainChart symbol={normalized} history={history} predictions={predictions} accuracy={accuracy} loading={loading} />
      <div className="detail-grid">
        <SentimentCard symbol={normalized} sentiment={sentiment} />
        <MetricsTable metrics={metrics} />
      </div>
    </main>
  )
}
