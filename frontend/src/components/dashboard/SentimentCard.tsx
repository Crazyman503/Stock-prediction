import { Panel } from '../layout/Panel'
import { Badge } from '../shared/Badge'
import type { Sentiment } from '../../types'

export function SentimentCard({ symbol, sentiment }: { symbol: string; sentiment: Sentiment | null }) {
  const score = Number(sentiment?.score ?? 0)
  const positive = score > 0.2
  const negative = score < -0.2
  const tone = positive ? 'green' : negative ? 'red' : 'gray'
  const label = positive ? 'Positive' : negative ? 'Negative' : 'Neutral'
  const meter = Math.max(0, Math.min(100, ((score + 1) / 2) * 100))

  return (
    <Panel title="Sentiment" eyebrow={symbol}>
      {sentiment ? (
        <div className="sentiment-card">
          <div className="sentiment-score">{score.toFixed(2)}</div>
          <div className="meter">
            <span style={{ width: `${meter}%` }} className={`meter-${tone}`} />
          </div>
          <Badge tone={tone}>{sentiment.label || label}</Badge>
          <p>{sentiment.headline_count} headlines analyzed</p>
          <small>Updated {new Date(sentiment.analyzed_at).toLocaleString()}</small>
        </div>
      ) : (
        <div className="empty-state">No sentiment has been analyzed for {symbol}.</div>
      )}
    </Panel>
  )
}
