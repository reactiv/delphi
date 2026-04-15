# T20 Cricket Prediction Pipeline — Status Report

**Date**: 2026-04-11
**Performance**: AUC 0.628, LL 0.668 (walk-forward, 2018-2026, leakage-free)
**vs Elo baseline**: ΔAUC +0.000, ΔLL -0.002

---

## Architecture

```
Cricsheet.org (9,305 matches, 2.15M deliveries, 15+ T20 competitions)
    │
    ├── parse.py: JSON → games.parquet + deliveries.parquet
    │
    ├── features.py: expanding-window feature engineering
    │   ├── Elo ratings (K=20, 70% season carry)
    │   ├── Venue stats (avg score, bat-first win%)
    │   ├── Toss (winner batted first)
    │   ├── Rolling team form (5/10/20 game windows: win%, NRR, SR, economy)
    │   └── Player EWMA (batting SR halflife=80, bowling economy halflife=40)
    │
    └── model.py: walk-forward LightGBM (train on <season Y, predict season Y)
```

## Performance by Segment

| Segment | n | Model AUC | Elo AUC | Model LL | Elo LL |
|---|---|---|---|---|---|
| **All T20** | 6,744 | 0.628 | 0.628 | 0.668 | 0.670 |
| Franchise leagues | 2,531 | 0.539 | 0.561 | 0.711 | 0.688 |
| T20I international | 2,723 | 0.695 | 0.681 | 0.629 | 0.652 |

### Per-League

| League | n | Model AUC | Elo AUC |
|---|---|---|---|
| IPL | 534 | 0.523 | 0.501 |
| BBL | 419 | 0.571 | 0.565 |
| PSL | 246 | 0.579 | 0.537 |
| CPL | 256 | 0.590 | 0.606 |
| The Hundred | 158 | 0.539 | 0.593 |
| T20 Blast | 796 | 0.504 | 0.592 |
| SA20 | 122 | 0.502 | 0.480 |

### Per-Season

| Season | n | Model AUC | Elo AUC | Model LL | Elo LL |
|---|---|---|---|---|---|
| 2018 | 700 | 0.580 | 0.611 | 0.705 | 0.676 |
| 2019 | 693 | 0.642 | 0.598 | 0.658 | 0.680 |
| 2020 | 435 | 0.563 | 0.647 | 0.700 | 0.668 |
| 2021 | 837 | 0.609 | 0.632 | 0.683 | 0.671 |
| 2022 | 985 | 0.604 | 0.610 | 0.686 | 0.675 |
| 2023 | 935 | 0.652 | 0.615 | 0.645 | 0.669 |
| 2024 | 1,029 | 0.655 | 0.650 | 0.650 | 0.664 |
| 2025 | 1,081 | 0.664 | 0.658 | 0.645 | 0.658 |

## Leakage Audit

An opus-level critical audit found and fixed 7 bugs. Pre-fix AUC was 0.836 —
almost entirely fake signal.

### Bugs Fixed

| # | Severity | Issue | Impact |
|---|---|---|---|
| 1 | CRITICAL | Same-day game ordering in player EWMA | Future same-day performances leaked into pre-game ratings via nondeterministic sort |
| 2 | CRITICAL | Same-day game ordering in Elo | Team ratings incorporated results of same-day games played later |
| 3 | CRITICAL | Same-day game ordering in rolling stats | Team form stats included same-day future game results |
| 4 | MEDIUM-HIGH | Same-day ordering in venue stats | Same mechanism for venue expanding window |
| 5 | MEDIUM | Player EWMA NaN poisoning | Debutant who batted → NaN → entire team mean becomes NaN |
| 6 | MEDIUM | Player EWMA fallback to default | XI members who didn't bat/bowl got DEFAULT instead of career EWMA |
| 7 | LOW-MEDIUM | Elo season regression scope | Fired for ALL teams when any game's season changed, regressing other-league teams mid-season |

**Fix**: Secondary sort on match_id for deterministic ordering. Player EWMA
lookups from global state instead of per-match dictionary. Elo regression
scoped to only the two playing teams.

## Key Insight: Why This Is Hard

Elo is near coinflip for franchise T20 leagues (IPL: 0.501, SA20: 0.480)
because rosters completely reshuffle via auction/draft each season. Unlike MLB
where teams have year-to-year continuity, a franchise team's identity is
almost entirely its players, not its brand.

This means **player-level ratings are the only viable path to edge** on
franchise cricket. Team-level features (Elo, rolling form) are inherently
capped because the "team" changes composition every season.

International T20s are easier (Elo: 0.681) because national teams have
roster continuity and large quality gaps (India vs associates).

## Data Scale

- **Matches**: 9,305 (T20 only, 2005-2026)
- **Deliveries**: 2,155,239
- **Competitions**: 429 events across 15+ major leagues
- **Venues**: 487
- **Data source**: Cricsheet.org (free, open)

### What Cricsheet Has
- Ball-by-ball: batter, bowler, runs (batter/extras/total), wickets, extras breakdown
- Match-level: teams, venue, toss, result, date, playing XIs, officials, season
- Player registry with cross-platform IDs

### What Cricsheet Lacks (vs MLB's BallDontLie/Statcast)
- No ball speed, line, length, or trajectory
- No shot type or wagon wheel coordinates
- No Hawk-Eye tracking data
- No pitch map or swing/seam/spin metrics

This data is locked behind CricViz (enterprise, 55 data points/ball) and
Hawk-Eye (enterprise, 3D tracking). No free equivalent exists.

## Next Steps (Ranked by Expected Impact)

### 1. Better Player Ratings (HIGH)
Current EWMA is too blunt:
- **Shorter halflife**: 80 batting innings is ~40 matches (2 full IPL seasons).
  Most players show meaningful form shifts over 10-15 matches. Try 30 innings.
- **Multiple metrics**: Track batting average AND SR AND boundary%, bowling
  economy AND SR AND dot ball%. Different metrics capture different aspects.
- **Role-aware aggregation**: Top-order batters (1-4) matter more than #10/#11.
  Death bowlers (overs 16-20) matter more than part-time spinners. Weight by
  role impact, not equally.
- **Cross-league transfer**: When IPL buys a BBL star, propagate their BBL
  rating immediately. Current system does this via shared EWMA state but
  league-average defaults dilute it.

### 2. Leaner Model (HIGH)
LightGBM with 44 features is overfitting on low-signal data:
- Drop redundant rolling windows (keep 10 only, or use single EWMA)
- Try logistic regression on 10-15 strong features (the MLB pipeline found
  "Raw Elo formula > wrapping good Elo in LGB with noisy features")
- Or: aggressive LightGBM regularization (fewer trees, deeper min_child)

### 3. Cricket-Specific Features (MEDIUM)
- **Venue × innings**: dew factor (evening games in subcontinent), pitch
  deterioration, chase success rate per ground
- **Toss × venue**: toss is worth 2-5% win probability at some grounds, nothing
  at others. Interaction feature.
- **Bowler role decomposition**: powerplay specialist, middle-overs spinner,
  death bowler. Separate EWMA per role.
- **Rest/travel**: back-to-back games in leagues

### 4. Betting Odds Baseline (MEDIUM)
Betfair exchange historical data (free basic tier) would give the real market
benchmark. Elo is substantially weaker than the market — we need to know the
true target to beat.

### 5. Hierarchical Bayes Shrinkage (MEDIUM)
Same approach as MLB: James-Stein shrinkage on player ratings. High-sample
players keep their rating, low-sample players regress toward population mean.
Especially valuable for T20 where many players have <30 career innings.

## Comparison to MLB Pipeline

| Aspect | MLB | Cricket |
|---|---|---|
| Data source | BallDontLie API (Statcast-level, 4.6M pitches) | Cricsheet.org (event-level, 2.15M deliveries) |
| Ball tracking | Full (speed, spin, location, exit velo) | None (locked behind CricViz/Hawk-Eye) |
| Team continuity | High (same roster year-to-year) | Low for franchise leagues (auction/draft) |
| Elo baseline | AUC 0.602 (strong) | AUC 0.628 overall, 0.50 for franchise |
| Dominant signal | Player EWMA (re_model, meta coeff 0.16-0.24) | TBD — player ratings not yet strong enough |
| Model | 8 LightGBM base + logistic meta-learner | Single LightGBM (MVP) |
| Key insight | Denoising layers > standalone models | Player ratings > team ratings for franchise cricket |
