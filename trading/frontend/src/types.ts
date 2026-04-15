export interface TeamInfo {
  name: string
  abbr: string
  rating: number
}

export interface Component {
  label: string
  value: number
}

export interface PolyData {
  has_market: boolean
  bid?: number
  ask?: number
  mid?: number
  home_prob?: number
  edge?: number
}

export interface TradesSummary {
  count: number
  filled: number
  total_cost: number
  realized_pnl: number
}

export interface PositionsSummary {
  count: number
  total_size: number
  total_value: number
  pnl: number
}

export interface GamePrediction {
  game_id: string
  date: string
  status: string
  venue: string
  team1: TeamInfo
  team2: TeamInfo
  team1_win_prob: number
  team2_win_prob: number
  components: Component[]
  confidence: string
  result: string
  extra: Record<string, unknown>
  poly: PolyData
  trades: TradesSummary
  positions: PositionsSummary
}

export interface PredictionsResponse {
  sport: string
  sport_name: string
  team1_label: string
  team2_label: string
  date: string
  state_info: Record<string, unknown>
  poly_active: boolean
  games: GamePrediction[]
  error?: string
}

export interface SportInfo {
  slug: string
  name: string
  loaded: boolean
  team1_label: string
  team2_label: string
  state_info: Record<string, unknown>
}

export interface Trade {
  id: number
  sport: string
  event_id: string
  condition_id: string
  question: string
  side: string
  team_side: string
  model_prob: number
  market_prob: number
  edge_pp: number
  size_usd: number
  limit_price: number
  dry_run: number
  status: string
  poly_order_id: string
  poly_size_matched: number
  poly_fill_price: number | null
  poly_cost_usd: number
  error: string | null
  settled_at: string | null
  settle_price: number | null
  realized_pnl: number | null
  created_at: string
}

export interface Position {
  condition_id: string
  sport: string
  event_id: string
  token_id: string
  outcome: string
  size: number
  avg_price: number
  current_price: number
  initial_value: number
  current_value: number
  pnl: number
  settled: number
}

export interface CalibrationBin {
  predicted: number
  actual: number
  count: number
}

export interface AnalysisData {
  auc: number
  log_loss: number | null
  n_predictions: number
  date_range: [string, string]
  calibration_bins: CalibrationBin[]
  recent_accuracy: { period: string; accuracy: number; n_games: number }[]
  edge_vs_market: { edge_pp: number; count: number; win_rate: number }[] | null
}

export interface Settings {
  bet_size_usd: number
  edge_threshold_pp: number
}

export interface PriceSnapshot {
  [eventId: string]: {
    bid: number
    ask: number
    mid: number
  }
}
