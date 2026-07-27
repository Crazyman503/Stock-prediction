import { AlertsPanel } from '../components/dashboard/AlertsPanel'

export function Alerts() {
  return (
    <main className="detail-page">
      <AlertsPanel selectedSymbol="AAPL" />
    </main>
  )
}
