import { useEffect, useMemo, useState } from 'react'
import { stockApi } from '../../api/stockApi'
import { currency } from '../../utils/format'
import { Panel } from '../layout/Panel'
import type { PortfolioHolding } from '../../types'

export function PortfolioSummary() {
  const [holdings, setHoldings] = useState<PortfolioHolding[]>([])

  useEffect(() => {
    stockApi.getPortfolio().then(setHoldings).catch(() => setHoldings([]))
  }, [])

  const totals = useMemo(
    () =>
      holdings.reduce(
        (sum, holding) => ({
          value: sum.value + Number(holding.current_price) * Number(holding.shares),
          gain: sum.gain + Number(holding.gain_loss),
        }),
        { value: 0, gain: 0 },
      ),
    [holdings],
  )

  return (
    <Panel title="Portfolio Summary" eyebrow={`${holdings.length} holdings`}>
      {holdings.length ? (
        <>
          <div className="table-wrap compact">
            <table>
              <thead>
                <tr>
                  <th>Sym</th>
                  <th>Shares</th>
                  <th>Cost</th>
                  <th>Current</th>
                  <th>Gain/Loss</th>
                </tr>
              </thead>
              <tbody>
                {holdings.map((holding) => (
                  <tr key={holding.symbol}>
                    <td>{holding.symbol}</td>
                    <td>{Number(holding.shares).toFixed(2)}</td>
                    <td>{currency(holding.purchase_price)}</td>
                    <td>{currency(holding.current_price)}</td>
                    <td className={Number(holding.gain_loss) >= 0 ? 'positive' : 'negative'}>
                      {currency(holding.gain_loss)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="summary-row">
            <span>Total Value {currency(totals.value)}</span>
            <span className={totals.gain >= 0 ? 'positive' : 'negative'}>Total Gain {currency(totals.gain)}</span>
          </div>
        </>
      ) : (
        <div className="empty-state">Add holdings from the portfolio page to track gains.</div>
      )}
    </Panel>
  )
}
