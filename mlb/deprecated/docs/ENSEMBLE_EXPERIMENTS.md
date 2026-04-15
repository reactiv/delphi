# Ensemble & Elo Improvement Experiments

## Ensemble: Market + Elo + Pipeline Models

### Experiment 1: Market + Elo538 Blend (floor)

Walk-forward logistic regression on logit(market) + logit(elo), plus simple weight sweep.

| Approach | Mean AUC | ΔAUC vs Market |
|----------|----------|----------------|
| Market alone | 0.5988 | — |
| Elo538 alone (K=6, SP+BP) | 0.5948 | -0.0040 |
| Simple 65/35 blend | **0.6005** | **+0.0017** |
| Logistic blend (CV) | 0.5999 | +0.0011 |

Market gets ~65% weight, Elo ~35%. Simple blend slightly beats learned blend (less overfit).
Evaluated on games with both signals (90-97% coverage per year, 69% for 2025).

### Experiment 2: Screen Pipeline Models (in-sample ceiling)

Each model trained via LGB **without market/elo features**. Grid-searched optimal 3-way
weights on the test set (in-sample — these are ceilings, not honest estimates).

| Model | Standalone AUC | ΔAUC over Mkt+Elo | Consistent? |
|-------|---------------|-------------------|-------------|
| sp_model (Stuff+/cmd/seq) | 0.561 | +0.0018 | 4/4 seasons |
| statcast | 0.554 | +0.0011 | 3/4 |
| rolling | 0.570 | +0.0010 | 1/4 (one big season) |
| re_model | 0.571 | +0.0003 | 1/4 |
| pskill | 0.579 | +0.0002 | 1/4 |
| tskill | 0.575 | +0.0001 | 0/4 |

### Experiment 3: Honest OOS sp_model Blend

Leave-one-out weight selection: for test year T, average optimal weights from all other years.

| Season | Mkt+Elo | 3-way (LOO) | Δ |
|--------|---------|-------------|---|
| 2021 | .6093 | .6099 | +.0006 |
| 2022 | .6226 | .6244 | +.0018 |
| 2023 | .5946 | .5943 | -.0003 |
| 2024 | .5991 | .6014 | +.0023 |
| 2025 | .5769 | .5777 | +.0008 |
| **Mean** | **.6018** | **.6028** | **+.0011** |

### Critical Evaluation (Opus review)

1. **+0.0011 ΔAUC is ~0.5 SE** — cannot reject the null
2. **Flat weight surface** — all reasonable weights give same AUC, optimization is over noise
3. **Multiple comparisons** — screened 6 models, tested the best, no correction
4. **Nested walk-forward leakage confirmed** in Stuff+ and xwOBA features
5. **2022 does heavy lifting** — drop it and Δ falls to +0.0009

### Conclusion

**Ship market + Elo at fixed weights (65/35).** No pipeline model adds statistically
significant signal over market + Elo.

---

## Elo Structural Improvements

Five confirmed improvements, each validated with held-out evaluation and Opus review.
All modify the Elo loop directly — no LGB, no market.

### Cumulative Results (2021-2025, 12,148 games)

| Step | AUC | LL | ΔAUC | Per-season |
|------|-----|-----|------|------------|
| 1. 538 Elo baseline | 0.5984 | 0.6777 | — | .6078 .6186 .5923 .5952 .5780 |
| 2. + Credit split | 0.5988 | 0.6775 | +0.0004 | .6088 .6188 .5920 .5962 .5783 |
| 3. + Handedness split | 0.5992 | 0.6772 | +0.0008 | .6093 .6178 .5932 .5964 .5793 |
| 4. + IP-weighted rGS | 0.5996 | 0.6770 | +0.0012 | .6091 .6182 .5944 .5961 .5803 |
| 5. + Venue offsets | 0.6001 | 0.6768 | +0.0017 | .6099 .6184 .5948 .5964 .5811 |
| 6. + Lineup wOBA | **0.6006** | **0.6767** | **+0.0022** | .6096 .6185 .5954 .5978 .5817 |
| Market closing odds | ~0.6008 | — | — | — |

**Total uplift: +0.0022 AUC. Gap to market: 0.0002 (92% closed).**

---

### Improvement 1: Credit Split (s=1)

**Problem:** Team Elo update uses `prob_team` (team-only margin), ignoring SP/BP overlays.
When a team's ace pitches well and wins, the team gets full credit AND the pitcher's rGS
goes up — double counting.

**Fix:** Use `prob_full` (including SP+BP) for the team Elo update:
```
update_prob = prob_full  (was: prob_team)
delta = K * MOV * (actual - update_prob)
```

**Result:** +0.0004 AUC. Both AUC and log loss improve.

**Validation:**
- Held-out → 2024-2025: +0.0006
- Held-out → 2021-2022: +0.0005
- NOT explained by flat K reduction (swept K 4-7, no improvement)
- Effect concentrates in extreme SP matchups (Δ=+0.0005 when |sp_adj|>25, Δ=0 when <10)
- Works at every K value in 2D sweep — shifts optimal K from 5.0 to 5.5
- Zero parameters

---

### Improvement 2: Handedness Split (hw=0.20)

**Problem:** All teams treated the same regardless of whether they face a LHP or RHP starter.
Some teams (e.g., heavy-RHH lineups) perform very differently vs LHP.

**Fix:** Maintain separate `elo_vs_LHP` and `elo_vs_RHP` per team. Blend 80% main + 20%
hand-specific for prediction.

**Result:** +0.0005 AUC. 5/5 seasons positive. Additive with credit split (+0.0010 combined).

---

### Improvement 3: IP-Weighted rGS EWMA

**Problem:** Bill James Game Score penalizes short outings via the `1.5 * outs` term. A pitcher
pulled after 3 dominant innings (GS=66) looks worse than the same per-inning performance over
6 IP (GS=84). This unfairly drags down rGS for pitchers on pitch counts, returning from injury,
or pulled for tactical reasons. 17% of starts are < 4 IP; 31% of short starts have GS >= 50.

**Fix:** Weight the EWMA update by innings pitched:
```
effective_alpha = RGS_ALPHA * min(outs / 18, 1.0)
```
Short outings get proportionally less influence on the pitcher's rolling rating.

**Result:** +0.0005 AUC. Both held-out directions positive (+0.0004 / +0.0002). Zero parameters.

---

### Improvement 4: Per-Venue Home Advantage Offsets

**Problem:** Flat HOME_ADV = 20 Elo points for all venues. But Coors Field, Dodger Stadium, etc.
have persistently different home effects. Venue year-to-year correlations: r = 0.5-0.8.

**Diagnosis (smoking gun):** Teams with extreme parks show systematic prediction bias:
- Home residual vs road residual: r = -0.367 (teams that outperform at home underperform on road)
- Coors Field: +6.5% too pessimistic at home, -6.5% too optimistic on road

**Fix:** Pre-compute per-venue home advantage offsets from historical Elo residuals. For test
year T, use mean venue bias from all years < T (strict prior, no leakage). Requires 2014-2018
historical data for stable estimates.

**Result:** +0.0005 AUC. 5/5 seasons positive. Both held-out directions positive.

Key offsets (Elo points added to HOME_ADV):
- Coors Field: +20 to +29
- PNC Park: +20
- Citizens Bank Park: +14
- Nationals Park: -14
- Guaranteed Rate Field: -17
- Minute Maid Park: -20

**Failed approaches (same problem, wrong method):**
- Online gradient learning (α * residual): competed with Elo, monotonically hurt
- Home/road Elo split: +0.0002 only (team splits not persistent, r ≈ 0.15 year-to-year)
- Per-team home bonus: null (residuals after Elo have zero year-to-year persistence)
- With only 2019+ data: 2021 offsets were stale (-0.0025); needed 2014+ history

---

### Improvement 5: Lineup wOBA Overlay (coeff=2)

**Problem:** The model tracks SP quality but ignores the other 8 batters. When a star hitter
is injured and replaced by a backup, team Elo doesn't adjust for weeks.

**Fix:** Per-batter EWMA wOBA (halflife=15 games, 50% season regression toward .310).
Lineup quality = mean batter wOBA for today's starting 9. Overlay = deviation from team average:
```
lineup_adj = coeff * ((home_dev - away_dev)) / 0.010
```
Same deviation structure as SP adjustment.

**Result:** +0.0005 AUC at coeff=2 (conservative). Monotonic improvement to coeff=5 (+0.0010).

**Validation:**
- r(lineup_woba_diff, home_win) = 0.094 — stable across all 5 seasons (0.06-0.12)
- Held-out → 2024-2025: +0.0010 (coeff=2) to +0.0022 (coeff=5)
- Held-out → 2021-2022: +0.0000 (coeff=2), -0.0004 (coeff=5)
- No confounds: r(lineup_dev, opp_elo) = -0.02, r(lineup_dev, sp_adj) = -0.04
- Additive with credit split (works at any credit_split setting)

**Why asymmetric held-out:** NOT a warmup issue (tested with 2015-2018 batter data, no change).
NOT an era effect (lineup variance std is identical 2021-2022 vs 2023-2025). The per-season
correlation is stable, so the signal exists in all years — the AUC improvement just varies.
Conservative coeff=2 is safe (never hurts either direction).

**Failed approach:** RAPM-style batter ratings (update from game residuals / 9): complete null.
Per-batter signal from binary W/L is too dilute. Must use individual offensive stats.

---

## Rejected Experiments

| Experiment | ΔAUC | Why rejected |
|------------|------|-------------|
| Probability shrinkage | 0.0000 | AUC invariant to monotone transforms (mathematical necessity) |
| SP handedness split (different RGS_COEFF) | +0.0000 | No signal |
| Lineup platoon score | 0.0000 | Interaction feature has no game-level signal |
| Barrel-rate Elo track | +0.0001 | Per-game BIP too noisy (CV ~73%) |
| Stuff+ rGS blend | +0.0002 | EWMA already denoises Game Score; Stuff+ is redundant |
| Opponent-adjusted GS | +0.0000 | Theoretically correct version (pitcher-only) is null |
| Contact-quality MOV | 0.0000 | Null |
| Off/Def Elo split | 0.0000 | No signal at any split_alpha |
| RAPM batter ratings | 0.0000 | 1/9 of binary W/L is too dilute |
| Normalized GS (per-out rate) | -0.0018 | Amplifies noise from short outings |
| Rest-day adjustment | 0.0000 | Previously tested in 538 baseline |
| Travel distance adjustment | 0.0000 | Previously tested in 538 baseline |

---

## Files

| File | Description |
|------|-------------|
| `scripts/ensemble_experiment.py` | Market+Elo+pipeline blending experiments |
| `scripts/elo_improvements.py` | Shrinkage, SP hand, platoon, handedness split |
| `scripts/elo_credit_split_exp.py` | Credit split experiment + validation |
| `scripts/elo_statcast_exp.py` | Barrel-rate Elo track experiment |
| `scripts/elo_stuff_rgs_exp.py` | Stuff+ rGS blend experiment |
| `scripts/elo_lineup_exp.py` | RAPM + lineup wOBA experiments |
| `scripts/elo_538_baseline.py` | Reference 538 Elo implementation |
| `ELO_538_BASELINE.md` | Full 538 baseline documentation |
| `src/mlb/config.py` | Elo params, extended to 2014-2025 |
| `src/mlb/game_predict.py` | compute_elo() with BP overlays |
| `src/mlb/walkforward.py` | 65/35 market+Elo blend |
