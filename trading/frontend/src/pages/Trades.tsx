import { useTrades, usePositions } from '../hooks/useTrades'

export function Trades() {
  const { data: trades, isLoading: tradesLoading } = useTrades()
  const { data: positions } = usePositions(false)

  if (tradesLoading) return <div className="loading">Loading trades...</div>

  const allTrades = trades || []
  const filled = allTrades.filter((t) => t.status === 'filled')
  const settled = allTrades.filter((t) => t.status === 'settled')
  const totalCost = [...filled, ...settled].reduce((sum, t) => sum + (t.poly_cost_usd || 0), 0)
  const realizedPnl = settled.reduce((sum, t) => sum + (t.realized_pnl || 0), 0)
  const activePositions = (positions || []).filter((p) => p.size > 0)
  const unrealizedPnl = activePositions.reduce((sum, p) => sum + (p.pnl || 0), 0)

  return (
    <div>
      <div className="header">
        <h1>Trades</h1>
      </div>

      <div className="summary-grid">
        <div className="summary-card">
          <span className="summary-value">{allTrades.length}</span>
          <span className="summary-label">Total Trades</span>
        </div>
        <div className="summary-card">
          <span className="summary-value">{filled.length + settled.length}</span>
          <span className="summary-label">Filled</span>
        </div>
        <div className="summary-card">
          <span className="summary-value">${totalCost.toFixed(2)}</span>
          <span className="summary-label">Total Cost</span>
        </div>
        <div className="summary-card">
          <span className={`summary-value ${realizedPnl >= 0 ? 'positive' : 'negative'}`}>
            ${realizedPnl.toFixed(2)}
          </span>
          <span className="summary-label">Realized P&L</span>
        </div>
      </div>

      {activePositions.length > 0 && (
        <>
          <div className="section-title">
            Active Positions ({activePositions.length})
            <span style={{ float: 'right', fontWeight: 400 }}>
              Unrealized: <span className={unrealizedPnl >= 0 ? 'positive' : 'negative'}>
                ${unrealizedPnl.toFixed(2)}
              </span>
            </span>
          </div>
          {activePositions.map((p) => (
            <div className="position-row" key={p.condition_id}>
              <span style={{ fontWeight: 600 }}>{p.outcome}</span>
              <span>{p.size.toFixed(2)} shares @ {p.avg_price.toFixed(2)}</span>
              <span className={p.pnl >= 0 ? 'positive' : 'negative'}>
                ${p.pnl.toFixed(2)}
              </span>
            </div>
          ))}
        </>
      )}

      <div className="section-title">Recent Trades</div>
      {allTrades.length === 0 ? (
        <div className="no-games">
          <p>No trades yet</p>
        </div>
      ) : (
        allTrades.map((t) => (
          <div
            className={`trade-card ${t.status === 'failed' ? 'trade-failed' : ''} ${t.status === 'settled' ? 'trade-settled' : ''}`}
            key={t.id}
          >
            <div className="trade-header">
              <span className="trade-question">{t.question}</span>
              <span className={`trade-status trade-status-${t.status}`}>{t.status}</span>
            </div>
            <div className="trade-details">
              <span>Side: {t.team_side}</span>
              <span>${t.size_usd.toFixed(2)}</span>
              {t.poly_fill_price != null && <span>@ {t.poly_fill_price.toFixed(3)}</span>}
              <span className={t.edge_pp >= 0 ? 'positive' : 'negative'}>
                {t.edge_pp > 0 ? '+' : ''}{t.edge_pp.toFixed(1)}pp
              </span>
            </div>
            <div className="trade-signal">
              <span>Model: {(t.model_prob * 100).toFixed(1)}%</span>
              <span>Market: {(t.market_prob * 100).toFixed(1)}%</span>
              {t.dry_run ? <span style={{ color: 'var(--yellow)' }}>DRY RUN</span> : null}
            </div>
            {t.realized_pnl != null && (
              <div className="trade-signal">
                <span className={t.realized_pnl >= 0 ? 'positive' : 'negative'}>
                  P&L: ${t.realized_pnl.toFixed(2)}
                </span>
              </div>
            )}
            <div className="trade-time">{new Date(t.created_at).toLocaleString()}</div>
          </div>
        ))
      )}
    </div>
  )
}
