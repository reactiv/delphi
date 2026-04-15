# Multi-Sport Trading Platform

Unified prediction and trading interface for MLB and T20 Cricket.
Sport-agnostic platform with a provider abstraction — each sport
implements a provider that returns predictions in a common format.

## Quick Start

```bash
cp ../mlb/.env .env          # reuse MLB credentials
docker compose up --build -d # starts VPN + backend + frontend
```

- **Frontend**: `http://localhost:5173` (Vite dev server)
- **Backend API**: `http://localhost:8002/api/sports`

## Architecture

```
trading/
├── docker-compose.yml         # 3 containers: VPN + backend + frontend
├── Dockerfile                 # Python 3.11, uv, server deps
├── pyproject.toml
├── requirements.txt
├── frontend/                  # Vite + React + TypeScript SPA
│   ├── src/
│   │   ├── api/               # rest.ts (fetchJson), ws.ts (useWebSocket)
│   │   ├── hooks/             # usePredictions, usePrices, useTrades, useAnalysis
│   │   ├── components/        # GameCard, ProbBar, PolyPrice, etc.
│   │   ├── pages/             # Dashboard, Sport, Trades, Analysis, Settings
│   │   └── types.ts           # TypeScript interfaces
│   └── vite.config.ts         # Proxies /api and /ws to backend
└── src/trading/
    ├── config.py              # Paths, ACTIVE_SPORTS, FRONTEND_ORIGIN
    ├── providers/
    │   ├── base.py            # SportProvider protocol, GamePrediction, AnalysisData
    │   ├── mlb.py             # Wraps mlb.server.state + BDL API
    │   └── cricket.py         # Reads features/predictions parquet + cricket state
    ├── polymarket/            # Market discovery, price streaming, trade execution
    └── server/
        ├── app.py             # FastAPI, lifespan, CORS, Polymarket startup
        ├── shared_state.py    # Module-level state (providers, poly_manager)
        ├── settings.py        # Bet size, edge threshold (JSON persistence)
        └── routers/
            ├── predictions.py     # /api/sports, /api/sports/{slug}/predictions
            ├── trading_routes.py  # /api/sports/{slug}/trade, /api/trades, /api/positions
            ├── markets.py         # /api/markets, WS /ws/prices
            ├── analysis.py        # /api/sports/{slug}/analysis
            └── settings_routes.py # /api/settings (GET + PATCH)
```

### Provider Protocol

Each sport implements `SportProvider` (defined in `providers/base.py`):

- `load()` — initialise model state at startup
- `get_predictions(date)` → `list[GamePrediction]` — generic prediction objects
- `get_analysis()` → `AnalysisData | None` — model metrics (AUC, calibration, accuracy)
- `refresh()` — rebuild state from latest data
- `state_info()` — metadata (AUC, build time, etc.)

`GamePrediction` carries sport-generic fields (teams, probs, venue) plus a
`components` list for the model breakdown and an `extra` dict for sport-specific
data (starting pitchers for MLB, league name for cricket).

### Docker Setup

Three containers (polybot VPN pattern):

- **vpn**: NordVPN (NordLynx → Sweden) for Polymarket geo-restriction
- **backend**: `network_mode: service:vpn` — Polymarket calls go through VPN
- **frontend**: Vite dev server on default Docker network (no VPN)

Volume mounts: `.:/app`, `../mlb:/mlb`, `../cricket:/cricket`

Frontend proxies `/api/*` and `/ws/*` to the backend via Vite dev server proxy.
In production, `npm run build` generates `frontend/dist/` which the backend
serves via `StaticFiles`.

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/api/sports` | GET | List active sports with state info |
| `/api/sports/{slug}/predictions?date=` | GET | Predictions for a sport + date |
| `/api/sports/{slug}/state` | GET | Model metadata |
| `/api/sports/{slug}/refresh` | POST | Rebuild model state |
| `/api/sports/{slug}/analysis` | GET | Model performance metrics |
| `/api/sports/{slug}/trade` | POST | Place Polymarket trade |
| `/api/trades?sport=&limit=` | GET | Trade history |
| `/api/positions?active_only=` | GET | Open positions |
| `/api/markets` | GET | Polymarket market data |
| `/api/settings` | GET/PATCH | Bet size, edge threshold |
| `/ws/prices` | WS | Live Polymarket price stream |

## Frontend Pages

| Route | Page | Description |
|---|---|---|
| `/` | Dashboard | All sports, today's games, positions summary |
| `/sport/:slug` | Sport | Per-sport predictions with date nav |
| `/trades` | Trades | Trade history, open positions, P&L |
| `/analysis` | Analysis | Calibration plots, AUC, accuracy by sport |
| `/settings` | Settings | Bet size, edge threshold |

## Sport Providers

### MLB (`providers/mlb.py`)

- Loads `EloState` from `~/delphi/mlb/data/elo_state.pkl`
- Fetches today's games from BallDontLie API
- Predicts via `state.predict_game()` (Elo + SP + BP + lineup overlays)
- No model code duplication — imports from mlb package
- AUC 0.602 (walk-forward 2021-2025)

### T20 Cricket (`providers/cricket.py`)

- Loads `cricket_state.pkl` + `cricket_model.pkl` for live predictions
- Loads `predictions.parquet` for historical walk-forward predictions
- No model code duplication — uses pickled pipeline from cricket package
- AUC 0.625 (franchise-only, walk-forward 2018-2026)

### Adding a New Sport

1. Build prediction pipeline in `newsport/` directory
2. Create `providers/newsport.py` implementing `SportProvider`
3. Add slug to `ACTIVE_SPORTS` in `config.py`
4. Add import in `app.py` `_init_providers()`
5. Add Docker volume: `../newsport:/newsport`
6. Frontend auto-discovers via `/api/sports` — no changes needed

## Environment Variables

From `.env`:

| Variable | Purpose |
|---|---|
| `NORDVPN_TOKEN` | VPN for Polymarket geo-restriction |
| `POLYMARKET_PRIVATE_KEY` | Trading credentials |
| `POLYMARKET_FUNDER_ADDRESS` | Wallet address |
| `POLY_DRY_RUN` | `true` for paper trading |
| `BDL_API_KEY` | BallDontLie API (MLB data) |

From `docker-compose.yml`:

| Variable | Default | Purpose |
|---|---|---|
| `MLB_ROOT` | `/mlb` | MLB repo path in container |
| `CRICKET_ROOT` | `/cricket` | Cricket repo path in container |
| `FRONTEND_ORIGIN` | `http://localhost:5173` | CORS allowed origin |
