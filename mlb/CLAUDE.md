# MLB Prediction Pipeline

## Default Surface

This repository should default to the consolidated Elo path. If you are
orienting to the codebase, start here and stay here unless explicitly asked to
work on archived research.

Use these first:

- `scripts/elo_consolidated.py` — reference model and source of truth
- `scripts/elo_538_baseline.py` — baseline Elo implementation
- `src/mlb/server/` — FastAPI app, state build/load, sync entrypoint
- `src/mlb/polymarket/` — Polymarket integration used by the server
- `src/mlb/fetch_raw.py` and `src/mlb/parse_raw.py` — data ingest path
- `tests/test_prediction_parity.py` — verifies server parity with the reference model

Ignore by default:

- `deprecated/` — archived experiments, notes, tests, and artifacts
- `src/mlb/game_predict.py` and `src/mlb/walkforward.py` — older ensemble pipeline
- `src/mlb/generative/`, `src/mlb/npmr.py`, `src/mlb/skill.py`,
  `src/mlb/player_skill.py`, `src/mlb/player_skill_denoised.py`,
  `src/mlb/count_value.py` — research-only modelling paths
- `src/mlb/features.py`, `src/mlb/hierarchical_bayes.py`,
  `src/mlb/pitch_command.py`, `src/mlb/pitch_re.py`,
  `src/mlb/pitch_sequence.py`, `src/mlb/platoon.py`,
  `src/mlb/player_ratings.py`, `src/mlb/roster_projection.py`,
  `src/mlb/run_expectancy.py`, `src/mlb/run_value.py`,
  `src/mlb/starting_pitcher.py`, `src/mlb/statcast_features.py`,
  `src/mlb/stuff_model.py`, `src/mlb/xwoba_model.py` — historical feature work

## Quick Start

```bash
# Install dependencies
uv sync

# Run prediction server (serves on 0.0.0.0:8000)
uv run uvicorn mlb.server.app:app --host 0.0.0.0 --port 8000

# Sync latest data + rebuild model state (also available via POST /api/refresh)
uv run python -m mlb.server.sync --season 2026

# Run parity tests (verifies server matches reference model)
uv run python tests/test_prediction_parity.py

# Run the reference Elo model directly
uv run scripts/elo_consolidated.py
```

## Active Repo Map

```
src/mlb/
  config.py              # Paths, API keys, hyperparameters, season list
  fetch_raw.py           # BallDontLie API client — fetches games, PAs, stats
  parse_raw.py           # Raw JSON → parquet (games.parquet, plate_appearances_YYYY.parquet)

  server/                # ** Prediction server (FastAPI) **
    app.py               # Routes: predictions, markets, trades, WS prices
    state.py             # EloState class — build from history, predict_game(), save/load
    fetch_upcoming.py    # BDL: scheduled games + lineups + probable SPs + live odds
    sync.py              # Full pipeline: fetch → parse → rebuild state
    templates/index.html # Mobile-first game cards with model/poly/book prices
    static/style.css     # Dark theme responsive CSS

  polymarket/            # ** Polymarket integration **
    config.py            # PolyConfig: API URLs, trading creds, dry_run flag
    types.py             # PolyMarket, LivePrice, TradeResult dataclasses
    gamma.py             # Gamma API: market discovery via tag_slug=baseball
    clob_rest.py         # CLOB REST: midpoint, price, book queries
    ws_client.py         # CLOB WebSocket: streaming book updates, auto-reconnect
    book_state.py        # BookState: bid/ask dicts, snapshot + incremental updates
    price_manager.py     # PolyPriceManager: streams prices, fans out to browser WS
    executor.py          # MlbTradeExecutor: FOK orders via py-clob-client
    trade_tracker.py     # TradeTracker: position sync from Poly Data API, settlement
    db.py                # SQLite: market_mappings, trades (with signal context), positions

scripts/
  elo_consolidated.py    # ** Reference model ** — Consolidated Elo (AUC 0.6020)
  elo_538_baseline.py    # Base 538 Elo with SP + bullpen overlays
  error_analysis.py      # Model vs sportsbook diagnostic
  compare_all_markets.py # Benchmark against Polymarket + sportsbook
  scrape_sbr_odds.py     # Scrape closing moneylines from SportsBookReview

tests/
  test_prediction_parity.py  # Verifies server == reference model (6 tests)

data/
  raw/                   # BDL API JSON responses (games, plate_appearances, etc.)
  parsed/                # Parquet files (games.parquet, plate_appearances_YYYY.parquet)
  elo_state.pkl          # Serialized model state (loaded by server on startup)

deprecated/
  docs/                  # Archived notes and planning documents
  scripts/               # One-off experiment entrypoints
  tests/                 # Archived experimental tests
  research/              # Root-level research scripts
  artifacts/             # Outputs from archived experiments
```

## Model

Consolidated Elo system. Performance on 2021-2025 regular season:

| Metric | Model | Market |
|--------|-------|--------|
| AUC    | 0.6020 | 0.6008 |
| LL     | 0.6749 | ~0.6754 |

Components (cumulative):
1. Base 538 Elo (K=6, carry=80%)
2. SP rolling game score overlay (rGS, EWMA alpha=0.15)
3. Bullpen quality + fatigue
4. Credit split (full prediction feedback to Elo updates)
5. Handedness split (team Elo vs L/R pitchers)
6. IP-weighted rGS (short outings count less)
7. Venue offsets (Bayesian-shrunk park factors)
8. Lineup wOBA (deviation from team average)
9. Missing regulars (absent from >60% of last 20 games)
10. Platt scaling (walk-forward logistic recalibration)

## Server Architecture

```
BDL API ──→ fetch_upcoming.py ──→ ScheduledGame[] + GameOdds[]
                                      │
data/elo_state.pkl ──→ EloState ──────┤
                                      │
Gamma API ──→ gamma.py ──→ PolyMarket[]
                                      │
CLOB WS ──→ price_manager.py ────────┤
                                      ▼
                              predict_game() ──→ PredictionResult
                              + poly prices   ──→ edge vs market
                              + sportsbook    ──→ edge vs books
                                      │
                              app.py routes ──→ JSON / HTML / WS
```

State is built offline from all historical games (~30s). The server loads the
pickle on startup and predicts future games using frozen state with season-carry
regression for new seasons.

`POST /api/refresh` triggers: fetch new data → parse → rebuild state → hot-swap.

### API Routes

| Route | Method | Purpose |
|-------|--------|---------|
| `/` | GET | Predictions page (date nav, game cards with model/poly/book prices) |
| `/api/predictions` | GET | JSON predictions with poly + sportsbook data |
| `/api/refresh` | POST | Rebuild Elo state |
| `/api/state` | GET | Model metadata |
| `/api/markets` | GET | Polymarket market mappings (debug) |
| `/api/trades` | GET | Trade history from DB |
| `/api/positions` | GET | Positions synced from Poly Data API |
| `/api/trade` | POST | Place trade on Polymarket |
| `/ws/prices` | WS | Stream live Polymarket prices |

## Data Source

BallDontLie MLB API (GOAT tier, 600 req/min).
- Games: schedule, venue, box scores
- Plate appearances: Statcast-level pitch data
- Lineups: `GET /lineups?game_ids[]=...` returns batting order + `is_probable_pitcher`
- Key: configured in `config.py` (`BDL_API_KEY`)

## Sportsbook Odds

Closing moneylines scraped from SportsBookReview (SBR). SBR is a Next.js app
that embeds all odds data in a `__NEXT_DATA__` JSON blob per date page.

```bash
# Scrape a date range
uv run scripts/scrape_sbr_odds.py --start 2026-03-26 --end 2026-04-11

# Append new dates to master file
uv run scripts/scrape_sbr_odds.py --start 2026-04-12 --end 2026-04-15 --append
```

**Vig removal methodology** (must be done per-book, not on raw odds):
1. Convert each book's American moneyline → implied probability
2. Remove vig per book: `fair_home = p_home / (p_home + p_away)`
3. Take median across books → `market_prob`

Historical odds (2021-2025): `sportsbook_odds_all.csv` built from
`mlb_odds_dataset.json` (ArnavSaraogi/mlb-odds-scraper, same SBR source).
Books: FanDuel, DraftKings, BetMGM, Caesars, Bet365, BetRivers/Fanatics.

Market closing AUC on 2021-2025: 0.6008.

## Testing

Parity tests verify the server doesn't diverge from the reference model:
- **Loop parity**: 0.0 divergence across 28,310 games
- **predict_game unit test**: exact values with hand-constructed state
- **Platt parity**: <0.6% max error on recent seasons
- **Player ID smoke test**: BDL IDs found in model state
- **End-to-end**: app pipeline matches direct predict_game calls

## Polymarket Integration

Live prices and trading via Polymarket CLOB API.

### Market Discovery

Markets found via Gamma API: `GET /events?tag_slug=baseball&closed=false&limit=500`.
Slug format: `mlb-{away_abbr}-{home_abbr}-{YYYY-MM-DD}`. Matched to BDL games by
team ID pairs. Mappings persisted in `data/polymarket.db`.

### Price Streaming

WebSocket to `wss://ws-subscriptions-clob.polymarket.com/ws/market` with token IDs.
`PolyPriceManager` maintains `BookState` per token, broadcasts to browser clients
via `/ws/prices`. REST reconciliation every 120s.

### Edge Calculation

yes_token price = P(yes_team wins). Since yes_team is typically the away team
(first in slug), `poly_home_prob = 1 - midpoint`. Edge = model_prob - market_prob.

### Trade Tracking

Trades table records signal context at decision time:
- `model_prob`, `market_prob` (poly), `book_prob` (sportsbook), `edge_pp`
- Status lifecycle: pending → filled/failed → settled
- Fill details: `poly_order_id`, `poly_fill_price`, `poly_size_matched`
- Settlement: `settle_price` (0 or 1), `realized_pnl`

Positions synced from Poly Data API (`GET /positions?user={address}`) every 60s.
Settlements detected via Gamma API (`/markets?closed=true`) every 5min.

### Binary Market Structure

MLB game markets are standard binary markets (`neg_risk=false`) with complementary
order books. `clobTokenIds[0]` = YES token (first team in slug, typically away),
`clobTokenIds[1]` = NO token (other team). The CLOB mirrors liquidity between the
two tokens: NO best ask ≈ 1 - YES best bid, with identical depth. Both books are
liquid and tradeable. To back either team, BUY the corresponding token.

### Docker

```bash
# With VPN (Polymarket geo-restricted)
docker compose up --build -d    # NordVPN + backend on :8000

# Local (no VPN, may work depending on location)
uv run uvicorn mlb.server.app:app --host 0.0.0.0 --port 8000
```

Env vars: `NORDVPN_TOKEN`, `POLYMARKET_PRIVATE_KEY`, `POLYMARKET_FUNDER_ADDRESS`,
`POLY_DRY_RUN` (default true). See `.env.example`.

## Key Conventions

- Evaluation metric: ΔAUC over Elo baseline (not standalone AUC)
- Always cross-validate logistic blends (in-sample inflates ~0.03 AUC)
- Save model state to disk, don't retrain every run
- Platt scaling > linear shrinkage for calibration
- Raw Elo formula > wrapping good Elo in LGB with noisy features
