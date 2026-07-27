import { useEffect, useState } from 'react'
import type { FormEvent } from 'react'
import { stockApi } from '../../api/stockApi'
import { currency } from '../../utils/format'
import { Badge } from '../shared/Badge'
import { Panel } from '../layout/Panel'
import type { Alert } from '../../types'

export function AlertsPanel({ selectedSymbol }: { selectedSymbol: string }) {
  const [alerts, setAlerts] = useState<Alert[]>([])
  const [price, setPrice] = useState('')
  const [alertType, setAlertType] = useState('above')

  const load = () => stockApi.getAlerts().then(setAlerts).catch(() => setAlerts([]))

  useEffect(() => {
    load()
  }, [])

  const submit = async (event: FormEvent) => {
    event.preventDefault()
    if (!price) return
    await stockApi.createAlert({
      symbol: selectedSymbol,
      alert_type: alertType,
      price_threshold: Number(price),
    })
    setPrice('')
    load()
  }

  return (
    <Panel title="Price Alerts" eyebrow="Threshold monitors">
      <div className="alert-list">
        {alerts.slice(0, 5).map((alert) => (
          <div key={alert.id} className="alert-item">
            <strong>{alert.symbol}</strong>
            <span>
              {alert.alert_type} {currency(alert.price_threshold)}
            </span>
            <Badge tone={alert.triggered ? 'red' : 'green'}>{alert.triggered ? 'Triggered' : 'Active'}</Badge>
            <button type="button" onClick={() => stockApi.deleteAlert(alert.id).then(load)}>
              x
            </button>
          </div>
        ))}
        {!alerts.length ? <div className="empty-state">No alerts yet.</div> : null}
      </div>
      <form className="inline-form" onSubmit={submit}>
        <select value={alertType} onChange={(event) => setAlertType(event.target.value)}>
          <option value="above">Above</option>
          <option value="below">Below</option>
        </select>
        <input value={price} onChange={(event) => setPrice(event.target.value)} placeholder="$ threshold" />
        <button type="submit">Add Alert</button>
      </form>
    </Panel>
  )
}
