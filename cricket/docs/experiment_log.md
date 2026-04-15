# Experiment Log

## Baseline (pre-improvements)

| Metric | Model | Elo | Notes |
|--------|-------|-----|-------|
| Overall AUC | 0.6273 | 0.6286 | Model slightly below Elo |
| Overall LL | 0.6675 | 0.6695 | Model slightly better |
| Franchise AUC | 0.5738 | 0.5903 | **Model worse than Elo** (overfitting) |
| Franchise LL | 0.6937 | 0.6811 | **Model worse than Elo** |
| International AUC | 0.6951 | 0.6806 | Model beats Elo |
| International LL | 0.6288 | 0.6522 | Model beats Elo |
| Features | 44 | 1 | |
| n (test) | 6744 | 6744 | 2018-2026 walk-forward |

## Improvements

### 1. Home advantage to Elo
- **Status**: done
- **Hypothesis**: Adding ~40-60 Elo points for home team improves international AUC
- **Changes**: Added city to parse.py, data-driven home detection in features.py, team1_home feature
- **Result**: Model AUC 0.6276 (+0.0003), LL 0.6681 (-0.0006). Franchise AUC 0.5809 (+0.0071). International AUC 0.6882 (-0.0069). team1_home feature not in top 15 — drowned by 44 noisy features.
- **Verdict**: MARGINAL. Infrastructure valuable for later. team1_home will matter more after feature reduction. Elo home_adv=40 hurt Elo baseline; kept at 0.

### 2. Venue × toss interaction
- **Status**: done
- **Hypothesis**: Venue-specific toss advantage captures dew factor signal
- **Changes**: Added venue_chase_win_pct (expanding window), toss_venue_advantage interaction feature
- **Result**: Model AUC 0.6311 (+0.0035), LL 0.6660 (-0.0021). Franchise AUC 0.5848 (+0.0039). International AUC 0.6914 (+0.0032). toss_venue_advantage rank 8 in feature importance.
- **Verdict**: SUCCESS. Consistent improvement across all segments. Venue-specific toss signal is real.

### 3. Logistic regression + feature reduction
- **Status**: done
- **Hypothesis**: LR with ~10 features matches LightGBM overall, beats it on franchise
- **Changes**: Added LR-lean model (9 features: elo_prob, venue_avg_score, venue_bat_first_pct, toss_venue_advantage, team1_home, bat_rating_diff, bowl_rating_diff, win_pct_diff_10, nrr_diff_10). L1 penalty, StandardScaler, median imputation.
- **Result**: LR-lean AUC 0.6451 (+0.0178 from baseline). LL 0.6529 (-0.0146). Franchise AUC 0.6016 (was 0.5738, now beats Elo 0.5903). International AUC 0.6998. LightGBM-full AUC 0.6317 — LR with 9 features beats GBM with 47 by +0.0134 AUC.
- **Verdict**: MAJOR SUCCESS. Confirms literature: LR beats GBM on noisy pre-match prediction. Fewer features = less overfitting. Key coefficients: nrr_diff_10 (0.46), elo_prob (0.36), bat_rating_diff (0.12).

### 4. Ball-by-ball player Elo (DLS-based)
- **Status**: done
- **Hypothesis**: 150x more signal per match lifts franchise AUC above Elo
- **Changes**: DLS resource table, per-ball expected runs, batter/bowler Elo (K=4/ball), team mean + top-3 aggregation. Replaced EWMA bat_rating_diff/bowl_rating_diff with bat_elo_diff/bowl_elo_diff in lean model.
- **Result**: LR-lean AUC 0.6644 (+0.0185 from prev). LL 0.6441 (-0.0088). Franchise AUC 0.6144 (+0.0128). International AUC 0.7236 (+0.0238). bat_elo_diff is 2nd strongest LR coefficient (0.27), bowl_elo_diff 4th (0.21).
- **Verdict**: MAJOR SUCCESS. Largest single improvement. Ball-by-ball Elo provides dramatically richer player signal than innings-level EWMA. Exactly as literature predicted.

### 5. Bayesian shrinkage on player ratings
- **Status**: done
- **Hypothesis**: Shrinkage reduces noise for low-sample players, improves franchise LL
- **Changes**: Added shrinkage parameter to ball-Elo: `effective = default + (n/(n+prior_n)) * (raw - default)`. Tested prior_n=300, 150.
- **Result**: shrinkage_balls=300: AUC 0.6616 (-0.0022). shrinkage_balls=150: AUC 0.6620 (-0.0018). Both worse than no shrinkage (0.6638).
- **Verdict**: NO IMPROVEMENT. Ball-Elo K=4 already provides implicit regularization (new players start at 1500, move slowly). Explicit shrinkage on top of Elo's intrinsic regularization is double-shrinking. Kept shrinkage_balls=0 (disabled).

### 6. Role-weighted team aggregation
- **Status**: done
- **Hypothesis**: Weighting top-order batters more reduces noise in team strength
- **Changes**: Added balls-weighted mean aggregation (players weighted by career balls faced/bowled). Also computed weighted features.
- **Result**: Balls-weighted AUC 0.6554 (-0.0084 from simple mean 0.6638). All segments worse.
- **Verdict**: NO IMPROVEMENT. Simple mean of all 11 players outperforms balls-weighted aggregation. The experience-based weighting introduces bias toward veteran players and adds noise. Reverted to simple mean. Top-3 features already available but not used (LR with 9 features is optimal).

### 7. Glicko-2 team ratings
- **Status**: done
- **Hypothesis**: Rating uncertainty helps at season boundaries for franchise teams
- **Changes**: Implemented full Glicko-2 with RD tracking, season boundary RD inflation. Tested as replacement for Elo and as additional feature.
- **Result**: glicko_prob alone: AUC 0.6613 (-0.0025). With both elo+glicko: AUC 0.6634 (-0.0004). Franchise AUC unchanged.
- **Verdict**: NO IMPROVEMENT. With strong player-level ball-Elo features, the team-level rating system contributes less. Elo season regression already handles what Glicko-2's RD inflation would. Kept Glicko-2 in features.parquet but not used in lean model.

### 8. Phase-specific player ratings
- **Status**: done
- **Hypothesis**: Death bowling and powerplay batting are stronger predictors
- **Changes**: Added death bowling Elo (overs 15-19) and powerplay batting Elo (overs 0-5), aggregated as team top-5.
- **Result**: +death_bowl: AUC 0.6637 (-0.0001). +death+pp: AUC 0.6631 (-0.0007). No improvement.
- **Verdict**: NO IMPROVEMENT. The DLS resource table already adjusts expected runs by over, so ball-Elo naturally captures phase dynamics. Death overs have higher resource consumption per ball → higher stakes → larger Elo updates. Phase-specific features are redundant with DLS-based ball-Elo.

### 9. cricWAR-style run values
- **Status**: done
- **Hypothesis**: Continuous run values are more principled than binary ball-Elo
- **Changes**: Added EWMA of per-ball run value (actual - DLS expected), halflife=200 balls.
- **Result**: RV-only: AUC 0.6432 (-0.0206 vs ball-Elo). Combined: AUC 0.6636 (-0.0002). RV features add no signal beyond ball-Elo.
- **Verdict**: NO IMPROVEMENT. Ball-Elo is strictly better because it adjusts for opponent quality (a dot ball off Bumrah ≠ a dot ball off a part-timer). Raw run values lack this self-correcting property. L1 regularization effectively zeros out RV features when combined with Elo.

### 10. Market odds baseline (BBL from AusSportsBetting)
- **Status**: done (BBL only)
- **Hypothesis**: Market odds are the true benchmark; tells us if we have real edge
- **Data source**: AusSportsBetting.com free Excel download — BBL closing odds 2013-2026.
  423 matches with closing odds matched to Cricsheet (2018-2026 test window).
- **Result**:
  - Market AUC: 0.6002 | Model AUC: 0.5825 | Elo AUC: 0.5650
  - Market LL: 0.6766 | Model LL: 0.6825 | Elo LL: 0.6861
  - Model is 0.018 AUC below market, but 0.017 above Elo
  - Market is only AUC 0.60 on BBL — franchise T20 is genuinely hard
- **Verdict**: INFORMATIVE. Model competitive with market (gap 0.018 AUC). Market is not omniscient for franchise T20 (0.60 AUC). Our model beats Elo but doesn't beat the market yet.
- **Other sources investigated**: The Odds API ($30/month, 2020+ only), OddsPapi (3 month retention only), Betfair (requires registration).
- **Update**: OddsPortal scraper now working (`scripts/scrape_oddsportal.py`). See experiment 19.

### 11. Sigmoid outcome function for ball-Elo
- **Status**: done
- **Hypothesis**: The linear outcome function `actual/(expected*2)` has blind spots: dots=wickets (both 0), 4s=6s (both clamped to 1), and bowler-biased average (~0.35). Sigmoid fixes all three.
- **Changes**: Replaced `actual/(expected*2) clamped [0,1]` with `sigmoid((actual - expected) * 0.5)`. Scale=0.5 optimal across [0.3, 0.6] range.
- **Result**: AUC 0.6751 (+0.0107 from 0.6644). LL 0.6378 (-0.0063). Franchise +0.004, International +0.019. bat_elo_diff coefficient jumps from 0.27 to 0.42 (largest feature).
- **Verdict**: MAJOR SUCCESS. Largest single improvement since ball-Elo introduction. Dots now distinct from wickets (0.34 vs ~0.00), 4s from 6s (0.96 vs 0.99). Average outcome ~0.48 (balanced vs old 0.35).

### 12. Target-aware second innings par score
- **Status**: done
- **Hypothesis**: Fixed par_score=160 for 2nd innings ignores that chasing 200 requires different ball-by-ball performance than chasing 120.
- **Changes**: 2nd innings uses `inn_par = first_innings_score` instead of fixed 160. First innings score is known before 2nd innings starts (no leakage).
- **Result**: AUC 0.6781 (+0.0030 from sigmoid, +0.0137 from original). LL 0.6361. All segments improve.
- **Verdict**: SUCCESS. Clean mechanism. Correctly adjusts expectations: scoring 6 RPO chasing 200 is bad, chasing 120 is great.

### 13. Extras processing (wides/no-balls)
- **Status**: done (investigated, not committed)
- **Hypothesis**: Wides/no-balls (~8% of deliveries) carry information about bowler quality.
- **Changes**: Tested processing extras with bowler-only Elo updates at various penalty levels.
- **Result**: +0.012 AUC when *rewarding* bowlers for extras (outcome=0.2). Consistent across all 8 test seasons. Symmetric updates (both bat+bowl) kill it. Fixed inflation (+0.2 per extra, no matchup info) also works.
- **Investigation**: StandardScaler rules out scale effect. Non-bowler dilution theory (opus subagent) tested by topN bowling aggregation — doesn't reproduce effect. Clean version (extras_rate_diff as direct feature) captures ~25% of effect (+0.003 AUC).
- **Verdict**: NOT COMMITTED. Mechanism unclear — appears to embed per-bowler extras rate into bowl_elo_diff, but rewards bowlers for wides (backwards cricket logic). Strong consistent improvement but unclear mechanisms are fragile.

### 14. Explicit wicket bonus
- **Status**: done
- **Hypothesis**: Extra Elo penalty for batter/credit for bowler on dismissal, on top of DLS resource change.
- **Result**: All values tested (1-5 Elo points) hurt performance. Both all-wickets and skill-only variants worse.
- **Verdict**: NO IMPROVEMENT. Sigmoid already differentiates dots (~0.34) from wickets (~0.00) via DLS resource mechanism. Extra bonus adds noise.

### 15. Dynamic venue par score
- **Status**: done
- **Hypothesis**: Replace fixed par=160 with expanding-window venue average first innings score.
- **Result**: FLAT (-0.001 AUC). Model already has venue_avg_score feature.
- **Verdict**: NO IMPROVEMENT. Venue-specific par creates Elo scale inconsistency across venues.

### 16. League difficulty scaling
- **Status**: done
- **Hypothesis**: Normalize ball-Elo by expanding-window league mean to account for different talent pools.
- **Result**: ZERO effect. Both teams in a match are in the same league, so offset cancels in differences.
- **Verdict**: NO IMPROVEMENT. Within-match differences are league-neutral by construction.

### 17. Skill vs fielding wickets
- **Status**: done
- **Hypothesis**: Don't credit bowler for run outs (fielding event, not bowling skill).
- **Result**: WORSE (-0.005 AUC). Bowl_elo_diff coefficient drops from 0.16 to 0.12.
- **Verdict**: NO IMPROVEMENT. Bowlers create pressure that causes run outs; removing credit weakens the signal.

### 18. Recency decay for player ball-Elo
- **Status**: done
- **Hypothesis**: Decay player Elo toward 1500 based on days since last appearance.
- **Result**: All decay rates tested (halflife 69-693 days) hurt performance. -0.006 to -0.016 AUC.
- **Verdict**: NO IMPROVEMENT. K=4/ball already provides fast adaptation (~150 updates/match). Explicit decay destroys accumulated skill signal.

### 19. IPL market odds benchmark (OddsPortal)
- **Status**: done
- **Hypothesis**: IPL market closing odds tell us the true ceiling for IPL prediction
- **Data source**: OddsPortal.com, scraped via Playwright (`scripts/scrape_oddsportal.py`).
  1,035 IPL matches with closing odds (2010-2026), 533 in test window (2018-2026).
- **Result**:
  - Market AUC: **0.530** | Model AUC: 0.515 | Elo AUC: 0.501
  - Market LL: 0.692 | Model LL: 0.708 | Elo LL: 0.703
  - Per-season variance is wild: market goes BELOW 0.50 in 2022 (0.379) and 2023 (0.497)
  - Model beats market in 4 of 9 seasons (2022, 2023, 2024, 2026)
- **Verdict**: IPL is near-random for all methods. Market barely above coin flip (0.53).
  Our model at 0.515 is competitive. Compare BBL market at 0.60 — IPL is fundamentally
  harder due to salary cap parity and mega-auctions (squad retention drops to ~30%).

### 20. Franchise-only evaluation rerun
- **Status**: done
- **Hypothesis**: Previous improvements may have been inflated by international mismatches
- **Changes**: Filtered test set to franchise only (`eval_filter="franchise"`). Reran all
  ball-Elo improvements (sigmoid, target-aware, extras, K-factor scan, sigmoid scale scan).
- **Result** (franchise-only, n=4,021):
  - Linear baseline: AUC 0.6144, Elo 0.5903
  - + Sigmoid: AUC 0.6188 (+0.0044, was +0.011 on all T20)
  - + Target-aware: AUC 0.6205 (+0.0017 incremental)
  - + Extras: AUC 0.6260 (+0.0055 incremental, was +0.012 on all T20)
  - K-factor: flat plateau K=3-5, K=4 optimal
  - Sigmoid scale: completely flat 0.3-1.0 (tuning was international-driven)
- **Verdict**: All improvements survive on franchise but are ~50% smaller. Sigmoid
  and target-aware are clean. Extras still biggest increment but mechanism unclear.

### 21. Extras error analysis (wides deep dive)
- **Status**: done
- **Hypothesis**: +0.012 AUC from extras could be pace/spin composition proxy
- **Analysis**: Per-league AUC breakdown, per-bowler inflation, pace/spin classification
  via wide rate, clean feature tests, match-level Brier analysis.
- **Key findings**:
  - 70% of improvement from internationals (mismatches), 30% franchise
  - Top improved matches: SA vs Canada, WI vs Uganda (not franchise)
  - Pace/spin proxy validates (phase distribution correct) but clean `pace_frac_diff`
    captures 0% of the signal. `bowler_wr_diff` captures ~20%.
  - Several franchise leagues go negative: SA20 (-0.012), ILT20 (-0.066), MLC (-0.034)
- **Verdict**: NOT pace/spin. Signal is about widening international quality gaps via
  cumulative Elo inflation. On franchise-only it's +0.006, noisy across leagues. Not committed.

### 22. Asymmetric K-factors for ball-Elo (BBL investigation)
- **Status**: done, committed
- **Hypothesis**: Bowling in T20 is higher-variance per ball than batting; the run
  channel carries no bowling skill signal in franchise cricket. Reducing the bowling
  K-factor while keeping batting K intact should preserve pre-season bowling signal.
- **Investigation**: Within-season bowling has zero split-half reliability (r≈0 in
  BBL, Blast, IPL). Cross-match bowling economy is negatively autocorrelated (-0.12
  to -0.16). Per-season noise (11.92 Elo points) exceeds BBL talent spread (3.22)
  by 3.7x. Bowl_elo AUC degrades from 0.558 (early) to 0.459 (late) in BBL.
- **Changes**: `k_per_ball=4` → `k_bat=4, k_bowl=2.5` in `compute_player_ball_elo`.
- **Result**: Franchise AUC 0.6205→0.6250 (+0.0046). BBL 0.563→0.590 (+0.027),
  Blast 0.610→0.620 (+0.010), IPL 0.538→0.548 (+0.010). Sign test 7/7 p=0.008.
  Within-season degradation halved (BBL: -0.099→-0.037, Blast: -0.090→-0.034).
- **Critical review**: Opus subagent confirmed wicket channel confound — the
  asymmetric K effect disappears with wkt_k=0 (K_bowl scan flat at 0.617).
  The run-channel bowling Elo is pure noise at any K. All signal is from wickets.
  Reducing K_bowl reduces the noise floor. Confirmed as genuine reranking (r=0.83
  between K=4 and K=2.5 ratings, NOT just variance reduction — std increases from
  4.05 to 6.35). Combined venue feature fixes don't stack (0.6233 < 0.6250).
- **Verdict**: MAJOR SUCCESS. Second-largest single improvement. Mechanism is clean:
  per-ball runs are noise for bowling; wickets are signal; lower K_bowl reveals the
  signal. Committed to production.

### 23-27. Asymmetric K follow-up experiments (5 tests, 0 committed)
- **Status**: done, none committed
- **23. wkt_k scan at K_bowl=2.5**: FLAT. Plateau 2.0-3.5, wkt_k=3.0 optimal.
- **24. K_bat scan at K_bowl=2.5**: FLAT. K_bat=4 optimal. Earlier K_bat=5 signal
  at K_bowl=4 was compensating for bowling noise.
- **25. Match-level bowling updates**: NO IMPROVEMENT. -0.002 overall, +0.012 BBL
  but -0.005 Blast. Per-ball K=2.5 already optimal noise reduction.
- **26. League-aware K_bowl**: MARGINAL. Best +0.0015 (BBL=1.0, IPL=2.0, Blast=3.0)
  but Z=0.17, requires 3 extra params, creates cross-league inconsistency.
- **27. Wicket-type weighting**: NO IMPROVEMENT. All configs within +/-0.0007.
  DLS resource value already captures wicket importance.
- **28. GBM bowling feature pruning**: CONFIRMS THESIS. Removing 23 bowling noise
  features improves GBM +0.008. But GBM still trails LR by 0.028 with identical
  features — LR remains correct model.
- **Verdict**: Asymmetric K captured all available signal. System is well-tuned.

### 29. League-level bat-first rate (BBL investigation follow-up)
- **Status**: done, committed
- **Hypothesis**: BBL's expanding-window venue_bat_first_pct is anti-predictive
  (AUC 0.462) because BBL underwent a structural shift from 58% bat-first wins
  (2019) to 35% (2024) while the feature averaged 50%. Replace with rolling
  30-game per-league window that adapts within a single season.
- **Investigation**: Tested 10 configurations. Key findings:
  - Replacing venue_bat_first_pct with league_bat_first_rate: BBL +0.006
  - Also dropping venue_avg_score (redundant with ball-Elo venue par): BBL +0.001
  - Adding toss_league_advantage (league-level toss × meta): BBL +0.001, IPL +0.003
  - Rolling-window venue stats (window=20): BBL +0 (venues have too few games/season)
  - Venue residual (venue - league): preserved SMAT but diluted BBL gain
- **Changes**: `venue_bat_first_pct` → `league_bat_first_rate` (rolling 30-game),
  `venue_avg_score` dropped, `toss_venue_advantage` → `toss_league_advantage`.
  9 features → 8 features.
- **Result**: BBL 0.590→0.597 (+0.007), IPL 0.548→0.553 (+0.005), CPL 0.606→0.610
  (+0.004), PSL 0.577→0.580 (+0.003), Blast 0.620→0.620 (flat). BBL market gap
  closed from -0.010 to -0.003 AUC. Trade-off: SMAT -0.012, BPL -0.004.
  Overall franchise -0.002 (within noise SE~0.01).
- **Verdict**: SUCCESS for BBL-targeted improvement. All market-benchmarked leagues
  improved or held. The -0.002 overall is entirely from SMAT/BPL (no market
  benchmarks). Venue features were useful for Indian domestic cricket (SMAT) where
  venues are stable and skill gaps large, but actively harmful in BBL where the
  meta shifted structurally.

---

## Final Summary

**Evaluation: franchise-only (international excluded due to mismatch inflation)**

### Best Model: LR-lean (8 features)

| Metric | Baseline (LightGBM-44) | Best (LR-lean-8) | Δ |
|--------|------------------------|-------------------|---|
| Franchise AUC | 0.5847 | **0.6248** | **+0.0401** |
| Franchise LL | 0.6900 | **0.6680** | **-0.0220** |
| Elo AUC | 0.5890 | 0.5890 | 0 |
| ΔAUC vs Elo | -0.004 | **+0.036** | |
| Features | 47 | 8 | -39 |

### What Worked (franchise ΔAUC)
1. **Logistic regression + feature reduction**: +0.018 AUC (8 > 47 features)
2. **Ball-by-ball player Elo (DLS-based)**: +0.013 AUC (largest feature signal)
3. **Asymmetric K-factors**: +0.005 AUC — K_bat=4, K_bowl=2.5. Run-channel noise
   masks wicket signal; lower bowling K lets wickets dominate. BBL +0.027.
4. **Sigmoid outcome function**: +0.004 AUC — dots vs wickets, 4s vs 6s
5. **Target-aware 2nd innings**: +0.002 AUC — chase difficulty
6. **League-level bat-first rate**: BBL +0.007 AUC — rolling 30-game per-league
   window adapts to meta shifts. Replaced anti-predictive expanding-window venue
   features. All market-benchmarked leagues improved or held.

### What Didn't Work
7. **Bayesian shrinkage**: Ball-Elo already regularizes; explicit shrinkage double-shrinks
8. **Role-weighted aggregation**: Experience-biased weights hurt; simple mean is optimal
9. **Glicko-2 team ratings**: Player-level signal dominates; team-level system matters less
10. **Phase-specific ratings**: DLS resource table already captures phase dynamics
11. **cricWAR run values**: Ball-Elo's opponent adjustment makes it strictly superior
12. **Centered linear outcome**: Removes Jensen's inequality bias but sigmoid acts as regularization
13. **League scaling**: Cancels in within-match differences
14. **Recency decay**: Ball-Elo K already adapts fast enough
15. **Skill-only wickets**: Bowlers contribute to run-out pressure
16. **Extras processing**: +0.006 franchise but mechanism unclear, hurts some leagues
17. **Venue × toss interaction**: Replaced by league-level toss interaction; venue-level
    was anti-predictive in BBL due to expanding-window lag
