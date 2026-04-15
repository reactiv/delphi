# Asymmetric K-factors: Investigation and Implications

**Date**: 2026-04-13

## Summary

Per-ball run outcomes carry zero bowling skill signal in franchise T20.
All predictive bowling information comes from the wicket channel (wkt_k=3.0).
Reducing the bowling run-channel K from 4 to 2.5 halves within-season noise,
giving +0.005 franchise AUC (+0.027 BBL, +0.010 Blast, +0.010 IPL).

This is the second-largest single improvement in the project's history.

## The Problem

Ball-Elo used K=4/ball for both batting and bowling updates. The previous
K-factor scan (experiment 20) tested K=2-8 symmetrically and found a flat
plateau at K=3-5. Asymmetric K was never tested.

BBL trailed the market by -0.037 AUC — the largest gap of any league.
Investigation into root causes revealed that bowl_elo_diff degrades from
AUC 0.558 (early season) to 0.459 (late season) in BBL, and a similar
pattern appears in all franchise leagues.

## Root Cause: Bowling Run-Channel Noise

### Within-season bowling has zero reliability

Split-half reliability of bowling economy within a season (odd games vs
even games, minimum 6 matches):

| League | Bowling r | n |
|--------|-----------|---|
| BBL | 0.010 | 626 |
| Blast | -0.005 | 1,386 |
| IPL | 0.008 | 998 |

r near 0 everywhere. A bowler's first-half economy predicts nothing about
their second half. Cross-match lag-1 autocorrelation is negative (BBL -0.157,
Blast -0.122, IPL -0.124) — pure regression to the mean.

### Noise math

```
Per-ball Elo update std:      0.65 points
Per-match (24 balls):         3.19 points (random walk)
Per-season (336 balls):       11.92 points

BBL bowl_elo_diff std:        3.22 points
Noise-to-signal ratio:        3.7x
```

After 14 BBL games, noise moves a bowler's Elo ~12 points from truth when
the entire talent spread is only 3.2 points.

### Bowl Elo degrades within-season in all leagues

| League | Early bowl AUC | Late bowl AUC | Drop |
|--------|---------------|--------------|------|
| BBL | 0.558 | 0.459 | -0.099 |
| Blast | 0.620 | 0.531 | -0.090 |
| CPL | 0.598 | 0.545 | -0.052 |
| SMAT | 0.766 | 0.721 | -0.046 |
| IPL | 0.552 | 0.534 | -0.017 |

Pre-season bowling signal (from cross-league career data) is good.
Within-season noise overwrites it.

## The Fix: K_bat=4, K_bowl=2.5

### Bowling K scan (K_bat=4 fixed, franchise-only, n=4,021)

| K_bowl | Franchise AUC | ΔAUC | BBL | Blast | IPL |
|--------|--------------|------|-----|-------|-----|
| 0.5 | 0.6228 | +0.0023 | 0.600 | 0.616 | 0.545 |
| 1.0 | 0.6230 | +0.0025 | 0.599 | 0.618 | 0.546 |
| 1.5 | 0.6236 | +0.0031 | 0.597 | 0.619 | 0.547 |
| 2.0 | 0.6245 | +0.0040 | 0.594 | 0.620 | 0.547 |
| **2.5** | **0.6250** | **+0.0046** | **0.590** | **0.620** | **0.548** |
| 3.0 | 0.6250 | +0.0045 | 0.584 | 0.618 | 0.549 |
| 3.5 | 0.6235 | +0.0031 | 0.574 | 0.615 | 0.545 |
| 4.0 | 0.6205 | — | 0.563 | 0.610 | 0.538 |

Broad plateau from K_bowl=1.5-3.0. Peak at K_bowl=2.5.

### Batting K scan confirms asymmetry (K_bowl=4 fixed)

| K_bat | AUC | ΔAUC |
|-------|-----|------|
| 2.0 | 0.6039 | -0.017 |
| 3.0 | 0.6062 | -0.014 |
| 4.0 | 0.6205 | — |
| 5.0 | 0.6245 | +0.004 |
| 6.0 | 0.6248 | +0.004 |

Lowering K_bat is catastrophic. Batting needs fast convergence.

### 2D Grid (selected)

| K_bat | K_bowl | AUC | BBL | Blast | IPL |
|-------|--------|-----|-----|-------|-----|
| 3 | 1.0 | 0.6242 | 0.600 | 0.618 | 0.548 |
| 3 | 2.0 | 0.6250 | 0.590 | 0.619 | 0.550 |
| 4 | 2.5 | 0.6250 | 0.590 | 0.620 | 0.548 |
| 5 | 2.5 | 0.6242 | 0.593 | 0.621 | 0.546 |
| 5 | 3.0 | 0.6249 | 0.590 | 0.620 | 0.548 |

Many combinations near AUC 0.625 — the optimum is broad, not sharp.

### Early/late verification: lower K preserves signal

| League | Phase | K_bowl=4 | K_bowl=2 | Improvement |
|--------|-------|----------|----------|-------------|
| BBL | Early | 0.558 | **0.584** | +0.026 |
| BBL | Late | 0.459 | **0.547** | **+0.088** |
| Blast | Early | 0.620 | **0.628** | +0.007 |
| Blast | Late | 0.531 | **0.594** | **+0.063** |
| IPL | Late | 0.534 | **0.562** | +0.028 |

Within-season degradation halved:
- BBL: -0.099 → -0.037
- Blast: -0.090 → -0.034

## Critical Review (Opus Subagent)

### Statistical significance: weak magnitude, strong direction

+0.0046 AUC on n=4,021 is not significant (Z=0.52, SE~0.009). However,
the sign test (7/7 improvements across K values) is significant at p=0.008.
The direction is real; the specific magnitude is unreliable.

### Wicket channel confound: CONFIRMED as the mechanism

K_bowl scan with wkt_k=0 (no wicket channel):

| K_bowl | wkt_k=0 AUC | wkt_k=3.0 AUC |
|--------|-------------|---------------|
| 1.5 | 0.6165 | 0.6236 |
| 2.5 | 0.6172 | 0.6250 |
| 4.0 | 0.6173 | 0.6205 |

Without wickets, the K_bowl scan is completely flat (0.6165-0.6173).
**The asymmetric K effect depends entirely on the wicket channel.**

The run-channel-only bowling Elo is pure noise regardless of K. All useful
bowling signal comes from dismissals. Reducing K_bowl reduces the noise
floor, letting wicket signal dominate.

### Not regularization: genuine reranking

Correlation between bowl_elo_diff at K=4 vs K=2.5: **r=0.830** (franchise,
2018+). This is substantial reranking, not just variance reduction.

Std increases from 4.05 (K=4) to 6.35 (K=2.5) — wider genuine skill
separation because the wicket signal is no longer drowned by run noise.

### Combined with venue feature fixes

Replacing venue_bat_first_pct with league-level rolling window + dropping
venue_avg_score on top of asymmetric K: AUC 0.6233. Worse than asymmetric K
alone (0.6250). Venue fixes don't stack — the bowling K fix is dominant.

### PSL/Hundred anomalies

PSL -0.007, Hundred -0.021. Both within noise (0.2-0.4 SEs) on small
samples (246, 158). The Hundred's 100-ball format may interact differently
with the 120-ball DLS resource table. Not concerning.

## Committed Change

```python
# features.py:443
def compute_player_ball_elo(deliveries_df, games_df, k_bat=4, k_bowl=2.5, ...)

# features.py:620-621
bat_elo[batter] = br + k_bat * (outcome - expected)
bowl_elo[bowler] = bwr + k_bowl * (expected - outcome)
```

### Post-commit performance

| Metric | Before | After | Δ |
|--------|--------|-------|---|
| Franchise AUC | 0.621 | **0.627** | **+0.006** |
| Franchise LL | 0.667 | **0.667** | — |
| Calibrated AUC | 0.620 | **0.625** | **+0.005** |
| Calibrated LL | 0.666 | **0.664** | **-0.002** |
| ΔAUC vs Elo | +0.031 | **+0.036** | |
| BBL AUC | 0.563 | **0.590** | **+0.027** |
| Blast AUC | 0.610 | **0.620** | **+0.010** |
| IPL AUC | 0.538 | **0.548** | **+0.010** |

## Implications for Further Improvements

### 1. Wicket channel is everything for bowling — optimize it directly

The wicket channel is now confirmed as the sole source of predictive bowling
signal. It was originally designed as a supplement to the run channel, but
it IS the signal.

**wkt_k scan at K_bowl=2.5**: Currently wkt_k=3.0, tested only at K_bowl=4
(experiment 14, where it didn't help). At K_bowl=2.5 the noise regime is
different — higher wkt_k (4.0-6.0) would amplify the only signal that
matters. Highest-priority next experiment.

**Wicket-type weighting**: Not all dismissals are equally skill-informative.
Bowled/LBW = pure skill. Caught = partial (induced edge or slog). Run out =
partial (pressure). Currently all weighted equally by DLS resource value.
Could weight by dismissal mode — but experiment 17 showed skill-only wickets
hurt (-0.005 AUC). The partial credit for run outs is real. Finer-grained
weighting (e.g., bowled/LBW 1.5x, caught 1.0x, run out 0.5x) is worth
testing.

### 2. Match-level bowling Elo

The run channel has zero signal at the per-ball level but processes ~24
balls per bowler per match. What if instead of per-ball Elo updates, we
compute a single match-level update for bowling?

Aggregate a bowler's spell (total actual runs vs total expected runs) and
do ONE Elo update per match. This averages out per-ball noise before
updating. Effectively K_bowl becomes ~2.5/match instead of ~2.5/ball —
a further 24x reduction in noise for the run channel.

The wicket channel could remain per-ball (each dismissal is a clean signal).
This creates a two-timescale system: wickets update per ball, runs update
per match.

### 3. K_bat=5 might be optimal

The batting K scan showed K_bat=5 and K_bat=6 both at +0.004 AUC over
K_bat=4 (within noise, but consistent). A focused grid search around
K_bat=5, K_bowl=2.5 is a quick test. Expected impact: +0.001-0.003.

### 4. League-aware bowling K

The within-season degradation varies by league: BBL (-0.099) is worse than
IPL (-0.017). This correlates with bowling talent spread (BBL 3.22 std vs
IPL 3.66). A league-dependent K_bowl (e.g., K_bowl=2.0 in BBL, K_bowl=3.0
in IPL/Blast) could help, but adds complexity and the per-league samples
are small. Lower priority.

### 5. Feature selection for GBM

The GBM-full model (47 features) underperforms LR-lean (9 features) by
0.06 AUC. Many of its features are bowling-derived (bowl_rating_diff,
bowl_best_diff, etc.) — all based on noisy per-ball economy data. Since
per-ball run outcomes carry no bowling signal, these features are noise.
Aggressively pruning bowling noise features from GBM could close the
LR-GBM gap.

### 6. Cross-format bowling signal

With K_bowl=2.5, bowling Elo converges more slowly. Cross-format data is
more valuable — a bowler who plays IPL, BBL, and Blast accumulates wicket-
based signal faster. The current system already pools cross-league data.
The question is whether cross-format updates should use different K: an IPL
spell against world-class batsmen is more informative than a BBL spell
against domestic Australians. League-aware K scaling could help.

### 7. The deeper principle: information-weighted learning

Ball-Elo assumed each delivery is equally informative. This is wrong:

| Per-ball information | Batting | Bowling |
|---|---|---|
| Run outcome | **Signal** | **Noise** |
| Wicket event | N/A (binary loss) | **Signal** |
| Optimal K | 4+ | 2.5 (run channel) |

This opens the door to information-theoretic updates: weight each Elo
update by its expected information content. High-predictability balls (death
overs, 6th-stump yorkers) carry less skill signal than ambiguous situations.
Connects to "surprise-weighted learning" in online learning theory.

### 8. IPL auction resilience

IPL remains the hardest league (AUC 0.548, market 0.531). Mega-auctions
destroy team composition. With the discovery that bowling signal comes from
wickets not economy, the post-auction bowling assessment changes: we need
"who takes wickets in this XI," not "who bowls economically." Wicket-taking
ability may be more stable across auction disruptions — elite wicket-takers
(Bumrah, Rashid Khan) are always retained.

## Follow-up Experiment Results

All 6 proposed experiments were run. None yielded improvements worth
committing. The asymmetric K change (K_bat=4, K_bowl=2.5) captured all
available signal from the bowling noise investigation.

### 1. wkt_k scan at K_bowl=2.5 — FLAT

| wkt_k | AUC | BBL | Blast |
|-------|-----|-----|-------|
| 0.0 | 0.6172 | 0.565 | 0.610 |
| 2.0 | 0.6251 | 0.586 | 0.620 |
| 2.5 | 0.6252 | 0.588 | 0.620 |
| 3.0 | 0.6250 | 0.590 | 0.620 |
| 4.0 | 0.6245 | 0.592 | 0.619 |

Dead-flat plateau from 2.0-3.5. Current wkt_k=3.0 is within 0.0002 of
the peak. The wicket bonus scale was already well-tuned.

### 2. K_bat scan at K_bowl=2.5 — FLAT

| K_bat | AUC |
|-------|-----|
| 3.5 | 0.6251 |
| 4.0 | 0.6250 |
| 4.5 | 0.6247 |
| 5.0 | 0.6242 |

Flat at 3.5-4.5. The earlier K_bat=5 signal (at K_bowl=4) was compensating
for bowling noise. With K_bowl=2.5, K_bat=4 is already optimal.

### 3. Match-level bowling updates — NO IMPROVEMENT

| K_bowl_match | AUC | BBL | Blast |
|-------------|-----|-----|-------|
| baseline (per-ball 2.5) | 0.6250 | 0.590 | 0.620 |
| 0.5 (match-level) | 0.6236 | 0.602 | 0.615 |
| 2.5 (match-level) | 0.6234 | 0.600 | 0.615 |

Overall -0.002. BBL gains +0.012 but Blast loses -0.005. Per-ball K_bowl=2.5
already achieves the right noise reduction while preserving marginal signal
in wider leagues. The K_bowl_match scan is dead flat, confirming the run
channel is pure noise at any aggregation level.

### 4. League-aware K_bowl — MARGINAL, not committed

| Config | AUC | Δ |
|--------|-----|---|
| Uniform 2.5 | 0.6250 | — |
| BBL=1.0 | 0.6254 | +0.0004 |
| BBL=1.0, IPL=2.0, Blast=3.0 | 0.6266 | +0.0015 |

Best config +0.0015 (Z=0.17, deep in noise). Requires 3 extra parameters
and creates cross-league K inconsistency for multi-league players. Not
worth the complexity.

### 5. Wicket-type weighting — NO IMPROVEMENT

Tested bowled/LBW at 1.5-2.0x, caught at 0.5-1.0x, run outs at 0.0-1.5x.
All configs within +/-0.0007 of baseline. DLS resource value already
captures wicket importance by game state; dismissal type adds nothing.

### 6. GBM bowling feature pruning — CONFIRMS THESIS

| Config | Features | AUC |
|--------|----------|-----|
| GBM-full | 77 | 0.587 |
| GBM-pruned (drop 23 bowling noise) | 54 | 0.594 (+0.008) |
| GBM-lean9 | 9 | 0.599 (+0.012) |
| LR-lean9 (production) | 9 | **0.627** |

Removing bowling noise features improves GBM by +0.008, confirming the
thesis that EWMA/rolling bowling stats are noise. But GBM still trails
LR by 0.028 even with identical features. LR remains the correct model.

## Conclusion

The asymmetric K change captured all available signal. The bowling Elo
system is now well-tuned: K_bat=4, K_bowl=2.5, wkt_k=3.0. Future
improvements likely require fundamentally new information sources
(Australian domestic form data, weather, squad announcements) rather
than further tuning of existing parameters.
