import { Panel } from '../layout/Panel'
import { Badge } from '../shared/Badge'
import { ratingForMape, percent, currency, modelKey, MODEL_COLORS } from '../../utils/format'
import type { ModelMetrics } from '../../types'

export function MetricsTable({ metrics }: { metrics: ModelMetrics[] }) {
  const ordered = [...metrics].sort((a, b) => Number(a.mape) - Number(b.mape))

  return (
    <Panel title="Model Metrics" eyebrow="Ordered by MAPE">
      {ordered.length ? (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th>MAPE</th>
                <th>RMSE</th>
                <th>Rating</th>
                <th>Best</th>
              </tr>
            </thead>
            <tbody>
              {ordered.map((metric, index) => {
                const rating = ratingForMape(Number(metric.mape))
                const key = modelKey(metric.model_used)
                return (
                  <tr key={metric.model_used} className={index === 0 ? 'best-row' : ''}>
                    <td>
                      <span className="model-dot" style={{ background: MODEL_COLORS[key] }} />
                      {metric.model_used}
                    </td>
                    <td>{percent(metric.mape)}</td>
                    <td>{currency(metric.rmse)}</td>
                    <td>
                      <Badge tone={rating.tone}>{rating.label}</Badge>
                    </td>
                    <td>{index === 0 ? '*' : ''}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      ) : (
        <div className="empty-state">Model metrics will appear after training completes.</div>
      )}
    </Panel>
  )
}
