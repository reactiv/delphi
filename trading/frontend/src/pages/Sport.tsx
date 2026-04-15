import { useParams, useSearchParams } from 'react-router-dom'
import { usePredictions } from '../hooks/usePredictions'
import { GameCard } from '../components/GameCard'
import { DateNav } from '../components/DateNav'
import type { Settings } from '../types'

interface SportProps {
  settings: Settings
}

export function Sport({ settings }: SportProps) {
  const { slug } = useParams<{ slug: string }>()
  const [searchParams, setSearchParams] = useSearchParams()
  const dateParam = searchParams.get('date') || undefined

  const { data, isLoading, error } = usePredictions(slug || '', dateParam)

  const handleDateChange = (newDate: string) => {
    setSearchParams({ date: newDate })
  }

  if (!slug) return <div className="error-banner">Unknown sport</div>
  if (isLoading) return <div className="loading">Loading predictions...</div>
  if (error) return <div className="error-banner">{String(error)}</div>
  if (!data) return null

  return (
    <div>
      <div className="header">
        <h1>{data.sport_name}</h1>
        <div className="subtitle">{data.date}</div>
        {data.state_info && (
          <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginTop: 8 }}>
            AUC {String(data.state_info.auc || '—')}
            {data.poly_active && ' \u00b7 Polymarket active'}
          </div>
        )}
      </div>

      <DateNav current={data.date} onChange={handleDateChange} />

      {data.error && <div className="error-banner">{data.error}</div>}

      {data.games.length === 0 ? (
        <div className="no-games">
          <h2>No games</h2>
          <p>No predictions available for {data.date}</p>
        </div>
      ) : (
        data.games.map((g) => (
          <GameCard
            key={g.game_id}
            game={g}
            sport={slug}
            settings={settings}
            team1Label={data.team1_label}
            team2Label={data.team2_label}
          />
        ))
      )}
    </div>
  )
}
