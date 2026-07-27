import { useMemo, useState } from 'react'
import {
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { Panel } from '../layout/Panel'
import { LoadingSpinner } from '../shared/LoadingSpinner'
import { MODEL_COLORS, currency, modelKey } from '../../utils/format'
import { ModelToggle } from '../dashboard/ModelToggle'
import type { Accuracy, Prediction, StockPrice } from '../../types'

interface ChartDataPoint {
  date: string
  actual?: number
  arima?: number
  prophet?: number
  lstm?: number
  xgboost?: number
}

function buildChartData(history: StockPrice[], predictions: Prediction[], accuracy: Accuracy[]): ChartDataPoint[] {
  const actualMap = new Map(history.map((item) => [String(item.date), Number(item.close)]))
  const predMap = new Map<string, Record<string, number>>()

  predictions.forEach((prediction) => {
    const key = modelKey(prediction.model_used)
    predMap.set(String(prediction.predicted_date), {
      ...predMap.get(String(prediction.predicted_date)),
      [key]: Number(prediction.predicted_close),
    })
  })

  accuracy.forEach((prediction) => {
    const key = modelKey(prediction.model_used)
    predMap.set(String(prediction.predicted_date), {
      ...predMap.get(String(prediction.predicted_date)),
      [key]: Number(prediction.predicted_close),
    })
    actualMap.set(String(prediction.predicted_date), Number(prediction.actual_close))
  })

  const allDates = [...new Set([...actualMap.keys(), ...predMap.keys()])].sort()
  return allDates.map((date) => ({
    date,
    actual: actualMap.get(date),
    ...predMap.get(date),
  }))
}

export function MainChart({
  symbol,
  history,
  predictions,
  accuracy,
  loading,
}: {
  symbol: string
  history: StockPrice[]
  predictions: Prediction[]
  accuracy: Accuracy[]
  loading: boolean
}) {
  const models = useMemo(
    () => [...new Set(predictions.map((item) => item.model_used))].sort(),
    [predictions],
  )
  const [enabled, setEnabled] = useState<Record<string, boolean>>({
    arima: true,
    prophet: true,
    lstm: true,
    xgboost: true,
  })
  const data = useMemo(() => buildChartData(history, predictions, accuracy), [history, predictions, accuracy])
  const today = new Date().toISOString().slice(0, 10)

  return (
    <Panel
      title={`${symbol} Actual vs Predicted`}
      eyebrow="180 day history and model forecast"
      action={
        <ModelToggle
          models={models.length ? models : ['ARIMA', 'Prophet', 'LSTM', 'XGBoost']}
          enabled={enabled}
          onToggle={(model) => setEnabled((state) => ({ ...state, [model]: !state[model] }))}
        />
      }
      className="main-chart-panel"
    >
      {loading ? (
        <LoadingSpinner label="Loading chart data" />
      ) : data.length ? (
        <ResponsiveContainer width="100%" height={430}>
          <ComposedChart data={data} margin={{ top: 16, right: 24, left: 4, bottom: 8 }}>
            <CartesianGrid stroke="#1E293B" vertical={false} />
            <XAxis dataKey="date" minTickGap={36} stroke="#94A3B8" tick={{ fontSize: 12 }} />
            <YAxis
              stroke="#94A3B8"
              tick={{ fontSize: 12 }}
              domain={['auto', 'auto']}
              tickFormatter={(value) => `$${Number(value).toFixed(0)}`}
            />
            <Tooltip
              contentStyle={{ background: '#0F172A', border: '1px solid #334155', borderRadius: 8 }}
              formatter={(value, name) => [currency(Number(value)), String(name).toUpperCase()]}
              labelStyle={{ color: '#F1F5F9' }}
            />
            <Legend />
            <ReferenceLine x={today} stroke="#64748B" strokeDasharray="3 3" label="Today" />
            <Line type="monotone" dataKey="actual" stroke={MODEL_COLORS.actual} strokeWidth={2.4} dot={false} />
            {Object.entries(MODEL_COLORS)
              .filter(([key]) => key !== 'actual' && enabled[key])
              .map(([key, color]) => (
                <Line
                  key={key}
                  type="monotone"
                  dataKey={key}
                  stroke={color}
                  strokeWidth={1.8}
                  strokeDasharray="5 5"
                  dot={false}
                  connectNulls
                />
              ))}
          </ComposedChart>
        </ResponsiveContainer>
      ) : (
        <div className="empty-state">No history or predictions available for {symbol} yet.</div>
      )}
    </Panel>
  )
}
