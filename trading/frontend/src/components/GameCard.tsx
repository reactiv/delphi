import { useState } from 'react'
import type { GamePrediction, Settings } from '../types'
import { api } from '../api/rest'
import { ModelBreakdown } from './ModelBreakdown'
import { PolyPrice } from './PolyPrice'
import { ProbBar } from './ProbBar'

interface GameCardProps {
  game: GamePrediction
  sport: string
  settings: Settings
  team1Label: string
  team2Label: string
}

export function GameCard({ game, sport, settings, team1Label, team2Label }: GameCardProps) {
  const [trading, setTrading] = useState(false)
  const [tradeResult, setTradeResult] = useState<string | null>(null)

  const confidenceBadge = game.confidence === 'full'
    ? 'tradeable'
    : game.confidence === 'no_sp' || game.confidence === 'partial' || game.confidence === 'pre_toss'
    ? 'caution'
    : 'low'

  const resultText = game.result === 'team1' ? game.team1.name : game.result === 'team2' ? game.team2.name : ''

  const handleTrade = async (side: string) => {
    setTrading(true)
    setTradeResult(null)
    try {
      const result = await api.placeTrade(sport, game.game_id, side)
      setTradeResult(result.success ? `Filled ${result.size_matched} @ ${result.avg_price?.toFixed(2)}` : result.error || 'Failed')
    } catch (e) {
      setTradeResult(String(e))
    } finally {
      setTrading(false)
    }
  }

  // Sport-specific extras
  const extra = game.extra
  const homeSp = extra.home_sp as { name: string; throws: string; rgs: number } | undefined
  const awaySp = extra.away_sp as { name: string; throws: string; rgs: number } | undefined
  const league = extra.league as string | undefined

  return (
    <div className="game-card">
      <div className="game-meta">
        <span className="venue">
          {league && <strong>{league} </strong>}
          {game.venue}
        </span>
        <span className={`badge ${confidenceBadge}`}>{game.confidence}</span>
      </div>

      {/* Matchup */}
      <div className="matchup">
        <div className="team home">
          <span className="team-abbr">{game.team1.abbr}</span>
          <span className="team-name">{game.team1.name}</span>
          <span className="team-elo">{team1Label} &middot; {game.team1.rating}</span>
        </div>
        <span className="vs">{resultText || 'vs'}</span>
        <div className="team away">
          <span className="team-abbr">{game.team2.abbr}</span>
          <span className="team-name">{game.team2.name}</span>
          <span className="team-elo">{team2Label} &middot; {game.team2.rating}</span>
        </div>
      </div>

      {/* Starting pitchers (MLB) */}
      {(homeSp || awaySp) && (
        <div className="sp-matchup">
          <div className="sp-info">
            {homeSp ? (
              <>
                <span className="sp-name">{homeSp.name}</span>
                <span className="sp-detail">{homeSp.throws} &middot; rGS {homeSp.rgs}</span>
              </>
            ) : <span className="sp-detail">TBD</span>}
          </div>
          <div className="sp-info away">
            {awaySp ? (
              <>
                <span className="sp-name">{awaySp.name}</span>
                <span className="sp-detail">{awaySp.throws} &middot; rGS {awaySp.rgs}</span>
              </>
            ) : <span className="sp-detail">TBD</span>}
          </div>
        </div>
      )}

      <ProbBar team1Prob={game.team1_win_prob} team2Prob={game.team2_win_prob} />

      {/* Polymarket prices */}
      <PolyPrice
        eventId={game.game_id}
        poly={game.poly}
        modelProb={game.team1_win_prob}
        onTrade={trading ? undefined : handleTrade}
        edgeThreshold={settings.edge_threshold_pp}
      />

      {tradeResult && (
        <div className="market-row" style={{ fontSize: '0.7rem' }}>
          {tradeResult}
        </div>
      )}

      {/* Position */}
      {game.positions.count > 0 && (
        <div className="position-row">
          <span>Position: {game.positions.total_size.toFixed(2)} shares</span>
          <span className={game.positions.pnl >= 0 ? 'positive' : 'negative'}>
            P&L: ${game.positions.pnl.toFixed(2)}
          </span>
        </div>
      )}

      <ModelBreakdown components={game.components} />
    </div>
  )
}
