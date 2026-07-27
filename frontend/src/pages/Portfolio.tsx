import { useState } from 'react'
import type { FormEvent } from 'react'
import { stockApi } from '../api/stockApi'
import { PortfolioSummary } from '../components/dashboard/PortfolioSummary'
import { Panel } from '../components/layout/Panel'

export function Portfolio() {
  const [form, setForm] = useState({
    symbol: 'AAPL',
    shares: '',
    purchase_price: '',
    purchase_date: new Date().toISOString().slice(0, 10),
  })

  const submit = async (event: FormEvent) => {
    event.preventDefault()
    await stockApi.addToPortfolio({
      symbol: form.symbol,
      shares: Number(form.shares),
      purchase_price: Number(form.purchase_price),
      purchase_date: form.purchase_date,
    })
    window.location.reload()
  }

  return (
    <main className="detail-page">
      <PortfolioSummary />
      <Panel title="Add Holding" eyebrow="Portfolio input">
        <form className="form-grid" onSubmit={submit}>
          <input value={form.symbol} onChange={(event) => setForm({ ...form, symbol: event.target.value.toUpperCase() })} />
          <input placeholder="Shares" value={form.shares} onChange={(event) => setForm({ ...form, shares: event.target.value })} />
          <input
            placeholder="Purchase price"
            value={form.purchase_price}
            onChange={(event) => setForm({ ...form, purchase_price: event.target.value })}
          />
          <input
            type="date"
            value={form.purchase_date}
            onChange={(event) => setForm({ ...form, purchase_date: event.target.value })}
          />
          <button type="submit">Save Holding</button>
        </form>
      </Panel>
    </main>
  )
}
