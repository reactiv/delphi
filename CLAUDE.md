# Delphi

Sports prediction and trading monorepo. Three projects:

```
delphi/
├── mlb/        # MLB prediction pipeline (Elo + overlays, AUC 0.602)
├── cricket/    # T20 cricket prediction pipeline (ball-Elo + LR, AUC 0.625)
└── trading/    # Unified server — serves both sports, trades on Polymarket
```

## How It Works

Each sport has its own prediction pipeline that processes raw data into
match-level features, trains a model via walk-forward evaluation, and
produces win probabilities. The `trading/` server presents both sports
through a single web UI with Polymarket trading integration.

### Data Flow

```
Cricsheet JSON ─→ cricket/parse ─→ cricket/features ─→ cricket/model ─→ predictions.parquet
                                                                              │
BDL API ────────→ mlb/parse_raw ─→ mlb/state.build_from_history ─→ elo_state.pkl
                                                                         │
                                                                    trading/server
                                                                    ├── /mlb      (live predictions from BDL API + elo_state.pkl)
                                                                    └── /cricket  (walk-forward predictions from parquet)
                                                                         │
                                                                    Polymarket CLOB
                                                                    (market discovery, price streaming, FOK trades)
```

### MLB Pipeline (`mlb/`)

- **Data**: BallDontLie API — games, plate appearances, Statcast pitches
- **Model**: 538-style Elo with overlays (starting pitcher, bullpen, lineup
  wOBA, missing regulars, venue, handedness splits). Platt-calibrated.
- **State**: `elo_state.pkl` — serialised ratings updated incrementally
- **Live**: fetches today's games + lineups from BDL, predicts in real-time
- **AUC**: 0.602 (walk-forward 2021-2025, 12k games)
- **Server**: originally standalone FastAPI on port 8000, now also served
  via the trading app

### Cricket Pipeline (`cricket/`)

- **Data**: Cricsheet.org — ball-by-ball JSON for 9,300+ T20 matches
- **Model**: Logistic regression on 8 features (team Elo, ball-by-ball player
  Elo for batting/bowling, rolling form, league bat-first rate, toss/home)
- **Key innovation**: ball-by-ball player Elo using DLS resource tables —
  ~150 rating updates per match vs 1 for innings-level metrics
- **Evaluation**: walk-forward by season (train on <Y, predict Y), franchise-only
- **AUC**: 0.625 (franchise leagues 2018-2026, 4,021 matches)
- **Per-league calibration**: shrinks predictions toward 0.5 by league-specific
  alpha to correct overconfidence in high-parity leagues (IPL, SA20)

### Trading Server (`trading/`)

- **Provider pattern**: `SportProvider` protocol — each sport implements
  `load()`, `get_predictions(date)`, `refresh()`. Returns `GamePrediction`
  objects the server renders without knowing the sport.
- **UI**: FastAPI + Jinja2, mobile-responsive dark theme (640px max-width)
- **Polymarket**: market discovery via Gamma API, live price streaming via
  CLOB WebSocket, fill-or-kill order execution (MLB only for now)
- **Docker**: NordVPN container (Sweden, for Polymarket geo) + backend
  routed through VPN. Mounts `../mlb` and `../cricket` as volumes.

## Running

```bash
# ── Cricket pipeline (offline, no API keys needed) ──
cd cricket
python3 -m src.cricket.parse       # Cricsheet JSON → parquet
python3 -m src.cricket.features    # build feature matrix
python3 -m src.cricket.model       # walk-forward evaluation

# ── MLB pipeline (needs BDL API key) ──
cd mlb
uv run python -m mlb.server.sync --season 2026   # fetch + rebuild

# ── Trading server (needs .env with API keys) ──
cd trading
cp ../mlb/.env .env
docker compose up --build -d       # starts on port 8002
```

## Ports

| Port | Service |
|------|---------|
| 8000 | MLB standalone server (from `mlb/docker-compose.yml`) |
| 8002 | Trading platform (both sports, from `trading/docker-compose.yml`) |

## Key Files

| File | What it does |
|------|-------------|
| `cricket/src/cricket/features.py` | Elo, ball-Elo, rolling stats, venue features |
| `cricket/src/cricket/model.py` | Walk-forward LR + per-league calibration |
| `mlb/src/mlb/server/state.py` | EloState: build, predict, serialise |
| `mlb/src/mlb/server/app.py` | Original MLB-only FastAPI server |
| `mlb/src/mlb/polymarket/` | CLOB client, price streaming, trade execution |
| `trading/src/trading/providers/base.py` | SportProvider protocol |
| `trading/src/trading/server/app.py` | Multi-sport FastAPI server |
