import type {
  AnalysisData,
  Position,
  PredictionsResponse,
  Settings,
  SportInfo,
  Trade,
} from '../types'

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init)
  if (!res.ok) {
    const body = await res.text()
    throw new Error(`${res.status}: ${body}`)
  }
  return res.json()
}

export const api = {
  getSports: () => fetchJson<SportInfo[]>('/api/sports'),

  getPredictions: (sport: string, date?: string) => {
    const params = date ? `?date=${date}` : ''
    return fetchJson<PredictionsResponse>(`/api/sports/${sport}/predictions${params}`)
  },

  getAnalysis: (sport: string) =>
    fetchJson<AnalysisData>(`/api/sports/${sport}/analysis`),

  getTrades: (sport?: string, limit = 100) => {
    const params = new URLSearchParams({ limit: String(limit) })
    if (sport) params.set('sport', sport)
    return fetchJson<Trade[]>(`/api/trades?${params}`)
  },

  getPositions: (activeOnly = true, sport?: string) => {
    const params = new URLSearchParams({ active_only: String(activeOnly) })
    if (sport) params.set('sport', sport)
    return fetchJson<Position[]>(`/api/positions?${params}`)
  },

  getSettings: () => fetchJson<Settings>('/api/settings'),

  updateSettings: (changes: Partial<Settings>) =>
    fetchJson<Settings>('/api/settings', {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(changes),
    }),

  placeTrade: (sport: string, eventId: string, side: string, sizeUsd?: number) => {
    const params = new URLSearchParams({ event_id: eventId, side })
    if (sizeUsd != null) params.set('size_usd', String(sizeUsd))
    return fetchJson<{
      trade_id: number
      success: boolean
      order_id: string
      size_matched: number
      avg_price: number
      edge_pp: number
      error: string | null
    }>(`/api/sports/${sport}/trade?${params}`, { method: 'POST' })
  },

  refreshSport: (sport: string) =>
    fetchJson<{ status: string }>(`/api/sports/${sport}/refresh`, { method: 'POST' }),
}
