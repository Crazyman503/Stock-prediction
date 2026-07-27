import { useEffect, useState } from 'react'
import { stockApi } from '../api/stockApi'
import type { ModelMetrics, Prediction, Sentiment, StockPrice, Ticker, Accuracy } from '../types'

function validHistoryRows(rows: StockPrice[]) {
  return rows.filter((row) => Number.isFinite(Number(row.close)))
}

function validPredictions(rows: Prediction[]) {
  return rows.filter((row) => Number.isFinite(Number(row.predicted_close)))
}

export function useTickers() {
  const [tickers, setTickers] = useState<Ticker[]>([])
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    stockApi
      .getTickers()
      .then(setTickers)
      .catch(() => setTickers([]))
      .finally(() => setLoading(false))
  }, [])

  return { tickers, loading }
}

export function useStockBundle(symbol: string) {
  const [bundle, setBundle] = useState<{
    symbol: string
    history: StockPrice[]
    predictions: Prediction[]
    accuracy: Accuracy[]
    metrics: ModelMetrics[]
    sentiment: Sentiment | null
    loading: boolean
  }>({
    symbol: '',
    history: [],
    predictions: [],
    accuracy: [],
    metrics: [],
    sentiment: null,
    loading: true,
  })

  useEffect(() => {
    let active = true
    Promise.allSettled([
      stockApi.getHistory(symbol, 180),
      stockApi.getPredictions(symbol),
      stockApi.getAccuracy(symbol),
      stockApi.getMetrics(symbol),
      stockApi.getSentiment(symbol),
    ]).then(([historyResult, predictionResult, accuracyResult, metricResult, sentimentResult]) => {
      if (!active) return
      setBundle({
        symbol,
        history: historyResult.status === 'fulfilled' ? validHistoryRows(historyResult.value).reverse() : [],
        predictions: predictionResult.status === 'fulfilled' ? validPredictions(predictionResult.value) : [],
        accuracy: accuracyResult.status === 'fulfilled' ? accuracyResult.value : [],
        metrics: metricResult.status === 'fulfilled' ? metricResult.value : [],
        sentiment: sentimentResult.status === 'fulfilled' ? sentimentResult.value : null,
        loading: false,
      })
    })
    return () => {
      active = false
    }
  }, [symbol])

  const isStale = bundle.symbol !== symbol

  return {
    history: isStale ? [] : bundle.history,
    predictions: isStale ? [] : bundle.predictions,
    accuracy: isStale ? [] : bundle.accuracy,
    metrics: isStale ? [] : bundle.metrics,
    sentiment: isStale ? null : bundle.sentiment,
    loading: isStale || bundle.loading,
  }
}
