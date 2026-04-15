import { usePrices } from '../hooks/usePrices'
import type { PolyData } from '../types'

interface PolyPriceProps {
  eventId: string
  poly: PolyData
  modelProb: number
  onTrade?: (side: string) => void
  edgeThreshold: number
}

export function PolyPrice({ eventId, poly, modelProb, onTrade, edgeThreshold }: PolyPriceProps) {
  const { price: livePrice } = usePrices(eventId)

  if (!poly.has_market) return null

  // Use live WS price if available, fall back to REST snapshot
  const bid = livePrice?.bid ?? poly.bid ?? 0
  const ask = livePrice?.ask ?? poly.ask ?? 0
  const mid = livePrice?.mid ?? poly.mid ?? 0
  const edge = mid > 0 ? (modelProb - mid) * 100 : (poly.edge ?? 0)
  const edgePositive = edge > 0
  const tradeable = Math.abs(edge) >= edgeThreshold
  const tradeSide = edge > 0 ? 'team1' : 'team2'

  return (
    <div className="market-row">
      <div className="market-prices">
        <span className="market-label">Poly</span>
        <span className="market-bid">{bid.toFixed(2)}</span>
        <span className="market-sep">/</span>
        <span className="market-ask">{ask.toFixed(2)}</span>
        <span className="market-mid">{(mid * 100).toFixed(0)}%</span>
      </div>
      <span className={`edge-badge ${edgePositive ? 'edge-positive' : 'edge-negative'}`}>
        {edgePositive ? '+' : ''}{edge.toFixed(1)}pp
      </span>
      {tradeable && onTrade && (
        <button className="trade-btn" onClick={() => onTrade(tradeSide)}>
          Trade
        </button>
      )}
    </div>
  )
}
