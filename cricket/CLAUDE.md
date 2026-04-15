# T20 Cricket Prediction Pipeline

## Quick Start

```bash
# Parse raw Cricsheet JSON → parquet
python3 -m src.cricket.parse

# Build features (Elo, venue, rolling form, player EWMA)
python3 -m src.cricket.features

# Walk-forward evaluation
python3 -m src.cricket.model
```

## Data

Source: [Cricsheet.org](https://cricsheet.org/) (free, open ball-by-ball data).

```
data/raw/         # ~9,600 Cricsheet JSON match files
data/parsed/
  games.parquet       # 9,305 T20 matches (2005-2026)
  deliveries.parquet  # 2,155,239 deliveries
  features.parquet    # Match-level feature matrix
  predictions.parquet # Walk-forward OOF predictions
data/odds/
  oddsportal_cricket.csv  # 1,035 IPL matches with closing odds (2010-2026)
  oddsportal_blast.csv    # 741 T20 Blast matches with closing odds (2018-2025)
  oddsportal_sa20.csv     # 123 SA20 matches with closing odds (2023-2026)
  bbl_odds.xlsx           # BBL closing odds from AusSportsBetting
```

Competitions: T20I, IPL, BBL, CPL, PSL, The Hundred, T20 Blast, SA20, MLC,
BPL, LPL, Super Smash, ILT20, and more.

Download fresh data: `bash scripts/download_cricsheet.sh`
Scrape IPL odds: `python scripts/scrape_oddsportal.py` (requires playwright)
Scrape Blast/SA20: `python scripts/scrape_oddsportal_cpl.py` (adapt league list)

## Model

Two models available: LR-lean (primary) and LightGBM-full (comparison).
Walk-forward by season (train on <Y, predict Y).

### Performance (2018-2026, leakage-free walk-forward)

**Primary metric: franchise leagues only.** International T20 results are
excluded from evaluation — AUC improvements there were inflated by
mismatch games (SA vs Canada, etc.) that don't reflect real predictive
difficulty. Evaluation defaults to `eval_filter="franchise"`.

**LR-lean (8 features) — franchise-only evaluation:**

| Metric | Model | Calibrated | Elo | Δ (cal vs Elo) |
|---|---|---|---|---|
| Franchise AUC (n=4,021) | 0.625 | **0.623** | 0.589 | **+0.034** |
| Franchise LL | 0.668 | **0.665** | 0.681 | **-0.016** |

Per-league calibration shrinks predictions toward 0.5 by a league-specific
alpha, fitted on prior seasons' OOF predictions (leakage-free). Corrects
overconfidence in high-parity leagues where training is dominated by
wider-spread leagues (T20 Blast, Syed Mushtaq Ali). Preserves AUC, improves
LL. Predictions saved as `model_prob_calibrated` alongside raw `model_prob`.

**Per-league AUC (franchise, 2018-2026):**

| League | n | Model AUC | Elo AUC | Market AUC |
|---|---|---|---|---|
| Syed Mushtaq Ali | 526 | **0.802** | 0.747 | — |
| BPL | 291 | 0.646 | **0.648** | — |
| CPL | 256 | **0.610** | 0.605 | — |
| T20 Blast | 925 | **0.620** | 0.595 | 0.597 |
| PSL | 246 | **0.580** | 0.537 | — |
| BBL | 419 | **0.597** | 0.565 | 0.600 |
| IPL | 534 | **0.553** | 0.501 | 0.531 |
| SA20 | 122 | 0.494 | 0.480 | 0.474 |

BBL improved from 0.590 to 0.597 via league-level bat-first rate feature
(replacing expanding-window venue stats that lagged BBL's structural shift
from 58% to 35% bat-first wins). Gap to market closed from -0.010 to -0.003.
IPL +0.005, CPL +0.004, PSL +0.003 as bonus. SMAT -0.012 (trade-off:
venue features were useful in this domestic tournament).

**Market odds benchmark (calibrated model LL vs closing odds LL):**
- T20 Blast (OddsPortal, n=683): Market LL 0.682, Cal Model 0.683 (gap: +0.002)
- IPL (OddsPortal, n=533): Market LL 0.692, Cal Model **0.692** (matches market)
- BBL (AusSportsBetting, n=419): Market LL **0.677**, Cal Model 0.685 (gap: +0.008)
- SA20 (OddsPortal, n=120): Market LL 0.712, Cal Model **0.710** (beats market)
- Model AUC beats market in IPL (+0.022), Blast (+0.023), SA20 (+0.020), loses in BBL (-0.003)

### Leakage Audit (completed)

An opus-level audit found and fixed 7 bugs:

1. **Same-day game ordering** (CRITICAL): Elo, player EWMA, rolling stats, and
   venue stats all sorted by date only. On double-header days, nondeterministic
   ordering leaked future same-day results into features. Fixed: secondary sort
   on match_id for deterministic ordering throughout.

2. **Player EWMA NaN poisoning** (MEDIUM): Debutant who batted got NaN as
   pre-game rating, poisoning entire team mean via np.mean. Players in XI who
   didn't bat/bowl fell back to default instead of their career EWMA. Fixed:
   lookup player EWMA directly from global state, default unknown to league avg.

3. **Elo season regression** (LOW-MEDIUM): Fired for ALL teams when any game's
   season changed, incorrectly regressing teams in other leagues mid-season.
   Fixed: only regress the two teams in the current game.

4. **Redundant feature**: toss_bat_first was identical to toss_winner_bat_first.
   Removed.

Pre-fix "AUC" was 0.836 — almost entirely fake signal from same-day leakage
and NaN-as-proxy artifacts. The honest number is 0.628.

### Features (8 in lean model, 98 in full feature matrix)

**LR-lean model (8 features):**
1. **elo_prob**: Team Elo win probability (K=20, 70% season carry)
2. **bat_elo_diff**: Ball-by-ball player batting Elo difference (DLS-based)
3. **bowl_elo_diff**: Ball-by-ball player bowling Elo difference (DLS-based)
4. **nrr_diff_10**: Rolling 10-game NRR difference
5. **win_pct_diff_10**: Rolling 10-game win% difference
6. **league_bat_first_rate**: Rolling 30-game per-league bat-first win rate
7. **toss_league_advantage**: Toss × league meta interaction
8. **team1_home**: Data-driven home team detection

Previous venue features (venue_bat_first_pct, venue_avg_score) replaced by
league-level equivalents. Expanding-window venue stats lagged structural meta
shifts by a decade of history (BBL bat-first rate dropped 58%→35% but feature
averaged 50%). Rolling 30-game league window adapts within a single season.
venue_avg_score was also redundant with ball-Elo's venue par.

**Ball-by-ball player Elo (key innovation):**
- Uses fitted Model B resource table (power-modified DLS, 6 params, c=0.85)
  - Better death-over calibration (+60%) and wicket values (+44%) vs standard DLS
  - Fitted on pre-2018 data in experiments/fit_smooth_resource.py
- Venue-adjusted par: 1st innings uses expanding-window venue average score
  (Bayesian shrinkage k=10 toward global mean) instead of fixed 160.
  Venue names normalised via venue_normalise.py to prevent fragmentation.
- Split wicket channel: run channel uses venue par (debiases for ground scoring);
  wicket channel uses global par (venue-independent, prevents bowler over-correction)
- Two-channel credit assignment:
  - **Runs**: sigmoid on per-ball expected (ball resource only, no wicket drop)
  - **Wickets**: additive bonus proportional to wicket resource value (K_wkt=3.0)
  - Separating channels avoids sigmoid compression of wicket credit, giving bowlers
    uncompressed credit for dismissals. Non-wicket balls are identical to pure sigmoid.
- Target-aware 2nd innings: par = first innings score (not venue par)
- Asymmetric K-factors: K_bat=4, K_bowl=2.5. Per-ball run outcomes carry
  little information about bowler quality in franchise T20 (split-half
  reliability ~0 within seasons). All useful bowling signal comes from the
  wicket channel. Lower bowling K reduces run-channel noise, letting wicket
  signal dominate. Confirmed via ablation: without wicket channel (wkt_k=0),
  K_bowl scan is flat — the asymmetric K effect depends entirely on wickets.
  Genuine reranking (r=0.83 between K=4 and K=2.5 ratings), not shrinkage.
- ~150 updates per match vs 1 for innings-level metrics
- Players start at 1500, converge to true skill level
- Team aggregation: mean of XI player ratings

### Key Conventions

- All features are expanding-window or rolling-window, no future leakage
- Games sorted by (date, match_id) for deterministic same-day ordering
- Unknown players get league-average defaults (SR=125, Econ=8.0)
- Target: `team1_won` (team batting first won)
- Evaluation: ΔAUC and ΔLL vs Elo baseline

## Experiment Results (Literature Review, 18 improvements tested)

See `docs/experiment_log.md` for full details and `docs/literature_review.md`
for the research survey.

### What Worked
1. **Ball-by-ball player Elo** (+0.019 AUC): DLS-based expected values,
   150 updates/match. Largest single improvement. Key for franchise leagues.
2. **Fitted resource table** (+0.021 IPL AUC): Power-modified DLS (Model B)
   with better death-over (+60%) and wicket (+44%) calibration. IPL 0.517→0.538.
   Overall franchise AUC neutral (within SE~0.01).
3. **Logistic regression + feature reduction** (+0.018 AUC): 9 features
   beats 44-feature LightGBM. LR is natively calibrated, doesn't overfit.
4. **Sigmoid outcome function** (+0.011 AUC): Fixes dots=wickets, 4s=6s, bowler bias.
5. **Venue × toss interaction** (+0.004 AUC): Captures dew factor signal.
6. **Target-aware 2nd innings** (+0.003 AUC): Chase par = actual target, not fixed 160.
7. **Wicket/run decomposition** (+0.001 AUC): Separate wicket credit from run credit.
   Sigmoid compresses wicket value through a nonlinear mapping — additive wicket
   bonus proportional to DLS resource value gives uncompressed bowler credit.
   Improves pacer rankings (median rank improved ~13%) and Blast/IPL AUC.
8. **Per-league calibration** (-0.002 LL): Shrink predictions toward 0.5 by a
   league-specific alpha fitted on prior seasons' OOF predictions. Training is
   dominated by wide-spread leagues (Blast 23%, SMAT 14%) causing overconfidence
   in parity leagues (IPL alpha~0.40, SA20~0.10, BBL~0.45). Closes LL gap with
   closing market odds: IPL now matches market LL, SA20 beats it. AUC preserved.
9. **Asymmetric K-factors** (+0.005 AUC): K_bat=4, K_bowl=2.5. Per-ball run
   outcomes contain no bowling skill signal in franchise T20 (split-half r≈0).
   All predictive bowling signal comes from the wicket channel (wkt_k=3.0).
   K=4 generates 3.7x the true talent spread in noise per BBL season, overwriting
   pre-season ratings by mid-season (bowl_elo AUC degrades 0.558→0.459).
   Reducing K_bowl to 2.5 halves the degradation (0.584→0.547). Effect confirmed
   as genuine reranking (r=0.83, not just variance shrinkage) and disappears
   without wicket channel (wkt_k=0 makes K_bowl scan flat). BBL +0.027, Blast
   +0.010, IPL +0.010. Sign test 7/7 improvements at p=0.008.
10. **League-level bat-first rate** (BBL +0.007 AUC): Replaced expanding-window
    venue_bat_first_pct and venue_avg_score with rolling 30-game per-league
    bat-first rate and league-level toss interaction. BBL underwent a structural
    shift from 58% bat-first wins (2019) to 35% (2024) but venue feature averaged
    50%, actively misleading the model (univariate AUC 0.462 — anti-predictive).
    League-level rolling window adapts within a single season. BBL gap to market
    closed from -0.010 to -0.003. IPL +0.005, CPL +0.004, PSL +0.003.
    SMAT -0.012 (venue features were useful for Indian domestic cricket).

### What Didn't Work
8. Bayesian shrinkage: Ball-Elo already regularizes implicitly
9. Role-weighted aggregation: Simple mean of XI is optimal
10. Glicko-2: Player-level signal dominates team-level
11. Phase-specific ratings: DLS table captures phase dynamics
12. cricWAR run values: Elo's opponent adjustment is strictly better
13. Centered linear outcome: Removes Jensen's inequality bias against high-variance
    players but doesn't improve AUC — sigmoid's compression acts as regularization
14. League scaling: Cancels in within-match differences
15. Recency decay: Ball-Elo K already adapts fast enough
16. Skill-only wickets (exclude run outs): Loses signal, bowler credit for run outs
    is small and partially valid (fielding pressure)
17. Empirical baselines replacing DLS: DLS is well-calibrated enough; empirical
    adds noise from expanding-window estimation

### Ground Impact Investigation (committed, AUC-neutral)

Extensive investigation into whether ground characteristics bias player
ball-Elo. Key findings:

- **Ground effect is real**: Visiting players show 0.13 runs/ball residual
  spread across IPL venues (ANOVA p=1e-8). 3.7x larger than home advantage.
- **Resource curve shapes are identical** across venue types (interaction p=0.74).
  Par-scaling (same shape, different total) is the correct model.
- **Venue-par debiases player ratings**: Kohli home-away gap reduces 22%
  (0.205→0.160). Dhoni fully corrected. Ashwin, Narine, Bravo improved.
- **Wicket channel asymmetry found**: Higher par inflates bowler wicket bonus,
  partially cancelling run-channel debiasing. Fix: use global par for wickets.
- **Venue EWMA tested but not committed**: More responsive venue estimates
  (halflife 15-75) consistently hurt AUC — estimation noise exceeds signal.
  Expanding window with shrinkage is optimal despite lag.
- **Overall AUC impact**: Neutral (within SE~0.01). Changes committed for
  rating fairness and IPL improvement, not overall AUC.
- **Venue normalisation**: 144 venue name variants mapped to canonical names
  across 487 venues. Prevents venue stats from resetting on name changes.

## What Needs Work

### 1. IPL is hardest (AUC 0.553, market 0.531)
Model now beats market in IPL (+0.022 AUC) but absolute accuracy is low.
Mega-auctions destroy team Elo every 2-3 years (squad retention drops to ~30%).
Player ball-Elo survives auctions but the team mean gets scrambled. Need
auction-aware season resets or mid-season adaptation.

### 2. Player Elo tuning
- Asymmetric K committed (K_bat=4, K_bowl=2.5). Further asymmetries possible:
  lower K_bowl in death overs (higher variance), league-aware K scaling.
- Additive wicket K (wkt_k=3.0, normalizer=10) could be further tuned per league.
  Wicket channel is now confirmed as sole source of bowling predictive signal —
  increasing wkt_k could help (but risk: over-credit dismissals).
- Season boundary handling: inflate uncertainty for franchise teams after auction
- Cross-format transfer: should IPL performance update a player's rating in BBL?
- Team aggregation: simple mean may underweight star players; top-3 or weighted
  mean could help, especially for IPL where squad talent is concentrated

### 3. Additional features
- **Rest days / travel**: back-to-back games in IPL
- **Weather data**: humidity proxy for dew (beyond venue×toss)
- **Squad announcements**: late changes not in historical playing XI data
- **Toss result**: available pre-match in live settings, large signal in subcontinent

### 4. Extras processing (+0.012 AUC) — not committed
Rewarding bowlers for wides gives consistent improvement but the signal is ~70%
from international mismatches. On franchise-only it's +0.006 with unclear
mechanism. Not pace/spin (clean features capture 0%). See `docs/extras_investigation.md`.

## Repo Map

```
src/cricket/
  parse.py        # Cricsheet JSON → games.parquet + deliveries.parquet
  features.py     # Feature engineering (Elo, Glicko-2, venue, rolling, ball-Elo, run values)
  model.py        # Walk-forward evaluation (LightGBM + Logistic Regression)

docs/
  literature_review.md       # Survey of open-source cricket models and research
  experiment_log.md          # Results of 18 improvement experiments
  extras_investigation.md    # Deep investigation of wides/extras signal

experiments/
  test_ball_elo.py           # Ball-Elo experiment harness (franchise-only eval)
  error_analysis_wides.py    # Error analysis: wides signal by league/player

scripts/
  download_cricsheet.sh      # Download all T20 data from Cricsheet
  scrape_oddsportal.py       # Scrape closing odds from OddsPortal (IPL + others)
```

## Data Sources (for future work)

| Source | Data | Cost | Notes |
|---|---|---|---|
| Cricsheet.org | Ball-by-ball, 21K+ matches, JSON | Free | **Primary source.** Updates IPL within 15-24h of match completion. Poll `recently_played_2_male_json.zip` daily. Same format as existing pipeline. |
| ESPN public API | Scorecards, playing XI, fixtures | Free | **No auth needed.** Two key endpoints (see below). No ball-by-ball (that's behind Akamai CDN, needs Playwright). |
| ESPNcricinfo Statsguru | Career stats, scorecards (via cricpy) | Free | |
| Sportmonks Cricket API | Live fixtures, squads, scoreboards | EUR 0-75/mo | |
| CricketData.org | Ball-by-ball, near-real-time | Free (100/day), $6/mo | Alternative if Cricsheet lag is ever a problem |
| Betfair Historical | Exchange odds (sharpest implied probs) | Free (basic) | |
| CricViz | 55 data points/ball (speed, line, length) | Enterprise only | |

### ESPN API Endpoints (verified working, public, no auth)

**Scoreboard / fixtures:**
```
https://site.web.api.espn.com/apis/site/v2/sports/cricket/{league_id}/scoreboard/{match_id}
```
- League ID doesn't matter (any ID works for any match). `8048` = IPL, `8043` = generic.
- Returns: teams, date/time, venue, day/night designation (`(N)`, `(D/N)`, or none in
  `competitions[0].shortDescription`), start time UTC.
- For fixtures by date: `scoreboard?dates=YYYYMMDD` returns all matches on that date.

**Match summary (scorecard + playing XI):**
```
https://site.web.api.espn.com/apis/site/v2/sports/cricket/8048/summary?event={match_id}
```
- Returns: full playing XI with ESPN player IDs, batting scorecard (runs, balls,
  4s, 6s, SR, dismissal), bowling figures (overs, maidens, conceded, wickets, econ),
  partnerships, match result, toss.
- **Playing XI available at toss time** (~30 min before match). Pre-toss: rosters
  are empty ("Scheduled" status).
- ESPN player IDs (e.g., Pant = 931581) need mapping to Cricsheet names for Elo lookup.

### Live Prediction Pipeline (designed, not yet built)

```
~12pm IST daily:  Poll Cricsheet recently_played_2 → ingest new matches → update player Elo
~6:30pm IST:      ESPN summary endpoint → get playing XI at toss
~6:31pm IST:      Run model with actual XI → generate prediction
~7:00pm IST:      Place bet before first ball (30-min window after toss)
```

Cricsheet's 15-24h lag is fine for daily IPL: evening match data arrives by next
morning, before the next evening's match. No paid API needed.

### Day/Night Data (scraped from ESPN)

```
data/odds/
  bbl_daynight.csv    # 596 BBL matches with day/night/D-N designation
  t20_daynight.csv    # ~2,500 IPL/PSL/CPL/BPL/LPL matches
```

Scraped via `scripts/scrape_bbl_daynight.py` and `scripts/scrape_daynight_fast.py`
using the ESPN scoreboard endpoint. BBL shows massive dew signal (day 72% bat-first
vs night 43%). IPL/PSL/CPL/BPL show no day/night bat-first split — nearly all games
are under lights so the D/N vs N coding doesn't capture dew. BBL day/night feature
(`is_night`) tested but not committed: +0.036 BBL AUC historically but anti-predictive
in 2023-2025 as BBL eliminated day games. See `docs/bbl_investigation.md`.
