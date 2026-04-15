import { Link } from 'react-router-dom'
import { useSports, usePredictions } from '../hooks/usePredictions'
import { usePositions } from '../hooks/useTrades'
import { GameCard } from '../components/GameCard'
import type { Settings } from '../types'

interface DashboardProps {
  settings: Settings
}

export function Dashboard({ settings }: DashboardProps) {
  const { data: sports, isLoading: sportsLoading } = useSports()
  const { data: positions } = usePositions()

  // Fetch today's predictions for each loaded sport
  const today = new Date().toISOString().slice(0, 10)
  const mlbPreds = usePredictions('mlb', today)
  const cricketPreds = usePredictions('cricket', today)

  if (sportsLoading) return <div className="loading">Loading sports...</div>

  const allSports = sports || []
  const totalPnl = positions?.reduce((sum, p) => sum + (p.pnl || 0), 0) ?? 0
  const activePositions = positions?.filter((p) => p.size > 0) ?? []

  return (
    <div>
      <div className="header">
        <h1>Delphi</h1>
        <div className="subtitle">Sports Prediction Platform</div>
      </div>

      {/* Sport cards */}
      <div className="sport-grid">
        {allSports.map((s) => (
          <Link to={`/sport/${s.slug}`} className="sport-card" key={s.slug}>
            <span className="sport-name">{s.name}</span>
            <div className="sport-status">
              <span
                style={{
                  width: 6,
                  height: 6,
                  borderRadius: '50%',
                  background: s.loaded ? 'var(--green)' : 'var(--red)',
                  display: 'inline-block',
                }}
              />
              {s.loaded ? (
                <span>
                  AUC {String(s.state_info.auc || '—')}
                  {s.state_info.n_predictions && ` \u00b7 ${s.state_info.n_predictions} predictions`}
                </span>
              ) : (
                <span>Not loaded</span>
              )}
            </div>
          </Link>
        ))}
      </div>

      {/* Active positions summary */}
      {activePositions.length > 0 && (
        <>
          <div className="section-title">Open Positions</div>
          <div className="summary-grid">
            <div className="summary-card">
              <span className="summary-value">{activePositions.length}</span>
              <span className="summary-label">Positions</span>
            </div>
            <div className="summary-card">
              <span className={`summary-value ${totalPnl >= 0 ? 'positive' : 'negative'}`}>
                ${totalPnl.toFixed(2)}
              </span>
              <span className="summary-label">Unrealized P&L</span>
            </div>
          </div>
        </>
      )}

      {/* Today's games across all sports */}
      {[
        { slug: 'mlb', name: 'MLB', preds: mlbPreds },
        { slug: 'cricket', name: 'T20 Cricket', preds: cricketPreds },
      ].map(({ slug, name, preds }) => {
        const games = preds.data?.games ?? []
        if (games.length === 0 && !preds.isLoading) return null
        return (
          <div key={slug}>
            <div className="section-title">
              <Link to={`/sport/${slug}`}>{name}</Link> &middot; {today}
            </div>
            {preds.isLoading && <div className="loading">Loading {name}...</div>}
            {games.slice(0, 5).map((g) => (
              <GameCard
                key={g.game_id}
                game={g}
                sport={slug}
                settings={settings}
                team1Label={preds.data?.team1_label ?? 'Home'}
                team2Label={preds.data?.team2_label ?? 'Away'}
              />
            ))}
            {games.length > 5 && (
              <div style={{ textAlign: 'center', marginBottom: 16 }}>
                <Link to={`/sport/${slug}?date=${today}`}>
                  View all {games.length} games &rarr;
                </Link>
              </div>
            )}
          </div>
        )
      })}
    </div>
  )
}
