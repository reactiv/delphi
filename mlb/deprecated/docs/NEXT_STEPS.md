# MLB Model: Next Steps (Ranked by Expected Impact)

Current: 7-model ensemble, LL=0.6797, AUC=0.587, Δ=0.0115 over naive

These are baseball-specific improvements we're missing because the framework was ported from NBA. The NBA mental model — continuous team-vs-team interaction, symmetric players, stable game-to-game quality — hides several strong MLB-specific signals.

---

## 1. Platoon Advantage Quantification

**Expected impact: HIGH — probably the single biggest gain available**

The platoon effect (~30 OPS points for opposite-hand advantage) is one of the most reliable, persistent effects in baseball. It's a physics consequence of pitch angle and ball visibility, not a statistical artifact. Every serious MLB model includes it.

We have all the data: `batter_side` and `pitcher_hand` in every plate appearance, SP identity from per-game stats. We just never compute it.

**What to build:**
- For each game: identify SP handedness (already done in `starting_pitcher.py`)
- Compute % of opposing projected lineup that bats from the opposite side
- Compute SP's historical L/R split differential (ERA, K-rate, WHIP against same-hand vs opposite-hand)
- Features: `home_platoon_pct`, `away_platoon_pct`, `platoon_diff`

**Why we missed it:** NBA has no structural binary matchup advantage. There's no equivalent of "left-handed shooters hit better against right-handed defenders."

---

## 2. Pythagorean Expectation (Run Differential > W/L)

**Expected impact: HIGH — fixes a fundamental modeling error**

Our Elo model updates on W/L. Our rolling features track win streaks. But in MLB, a team's W/L record is an extremely noisy estimate of true quality. The Pythagorean formula — `RS^exp / (RS^exp + RA^exp)` where exp ≈ 1.83 — converts run differential into expected win%, and it's a much better true-talent estimator.

A team that goes 8-2 on a bunch of 2-1 wins is weaker than a team that goes 6-4 with +30 run differential. Teams that outperform their Pythagorean record consistently regress — this is one of the most robust findings in sabermetrics and a known market inefficiency.

**What to build:**
- Rolling Pythagorean win% per team (from cumulative RS/RA)
- Pythag residual: actual_win_pct - pythag_win_pct (teams with positive residual regress)
- Use pythag win% instead of actual win% for Elo updates
- Features: `home_pythag`, `away_pythag`, `pythag_diff`, `home_pythag_luck`, `away_pythag_luck`

**Why we missed it:** In NBA, actual W/L is a reasonable quality proxy because the better team wins ~65% of the time. In MLB, the noise is so high (better team wins ~57%) that you need the run-differential signal to see through it.

---

## 3. Bullpen Availability Modeling

**Expected impact: HIGH — captures a genuinely novel dynamic signal**

The bullpen is a depletable resource with no NBA equivalent. If the closer threw 30 pitches yesterday, the setup man pitched 3 of the last 4 days, and the long reliever went 3 innings two days ago — tonight's effective pitching quality drops dramatically. This changes every single day.

We treat pitching quality as a static team attribute. In reality it fluctuates daily based on recent reliever usage patterns.

**What to build:**
- Track each reliever's pitch counts and appearances over trailing 1/2/3/7 days
- Compute "availability score" per reliever: full availability (3+ days rest), partial (1-2 days), unavailable (pitched 2+ of last 3 days or 30+ pitches yesterday)
- Effective bullpen quality = Σ(reliever_quality × availability_weight) for non-SP pitchers
- Features: `home_bp_available_quality`, `away_bp_available_quality`, `bp_avail_diff`, `home_closer_available`, `away_closer_available`

**Why we missed it:** NBA teams don't have a depletable pitching resource. Player fatigue exists (back-to-backs) but it's binary and team-wide, not a complex per-player availability calculation.

---

## 4. FIP-Based SP Evaluation (Replace ERA)

**Expected impact: MEDIUM-HIGH — more stable SP quality estimate**

ERA depends heavily on defense and sequencing luck (BABIP). A SP can pitch well and have a 5.00 ERA because of defensive errors, or pitch badly and have a 3.00 ERA because of lucky double plays. FIP (Fielding Independent Pitching) isolates what the pitcher controls: K, BB, HR.

`FIP = (13×HR + 3×BB - 2×K) / IP + constant (~3.10)`

FIP is a much better predictor of future ERA than ERA itself. Our SP model currently uses raw ERA through the EWMA, inheriting all its noise.

**What to build:**
- Compute FIP per start from existing stats (K, BB, HR, IP — all available)
- Replace `sp_era_game` with `sp_fip_game` in the EWMA
- Add `sp_era_minus_fip` (luck indicator: positive = ERA worse than deserved, likely to improve)
- Features: `home_sp_ewma_fip`, `away_sp_ewma_fip`, `sp_diff_fip`, `home_sp_era_fip_gap`, `away_sp_era_fip_gap`

**Why we missed it:** NBA doesn't have a noisy outcome stat that needs filtering. Points scored is points scored — there's no "defensive-dependent" version of shooting percentage that needs correction.

---

## 5. wOBA-Weighted Rolling Features

**Expected impact: MEDIUM-HIGH — better batting quality measurement**

Our rolling features use raw counts (hits, HR, BB, K). But a single is worth ~0.88 runs and a HR is worth ~2.07 runs. wOBA (weighted On-Base Average) is the standard sabermetric approach: weight each outcome by its linear-weights run value.

`wOBA = (0.69×BB + 0.72×HBP + 0.88×1B + 1.24×2B + 1.56×3B + 2.07×HR) / PA`

This is strictly more informative than OBP or SLG because it uses proper run values rather than arbitrary weights.

**What to build:**
- Compute wOBA per team per game from existing box-score stats
- Rolling wOBA over 10/20/40 game windows (replace or supplement raw count features)
- SP-allowed wOBA (wOBA against) per start
- Features: `home_woba_r10`, `home_woba_r20`, `away_woba_r10`, `woba_diff_r20`, etc.

**Why we missed it:** NBA scoring doesn't need run-value weighting — a 2-pointer is always 2 points, a 3-pointer is always 3. Baseball has variable-value outcomes (single vs double vs HR) that need proper weighting.

---

## 6. SP Velocity Trend (Statcast Leading Indicator)

**Expected impact: MEDIUM — early warning signal**

We have 4.6M pitches with `release_speed`. A SP whose fastball velocity drops 1+ mph from their seasonal baseline is a leading indicator of:
- Fatigue (late-season workload)
- Developing injury (velocity drops before injury IL stint)
- Mechanical issues (tipping pitches often correlates with changed release)

This shows up in velocity 1-2 starts before it shows up in ERA, K-rate, or even FIP. It's pure physics signal.

**What to build:**
- Compute per-start average fastball velocity (filter to fastball pitch types)
- EWMA of fastball velo with short halflife (~3 starts)
- Velocity delta: current EWMA vs season-long average
- Features: `home_sp_velo_trend`, `away_sp_velo_trend`, `sp_velo_trend_diff`

**Why we missed it:** NBA has no tracking data in our pipeline. There's no "release speed" equivalent that predicts shooting decline before it shows up in FG%.

---

## 7. Lineup-SP Matchup Interaction

**Expected impact: MEDIUM — refines the SP signal**

Beyond platoon splits, specific batter-pitcher matchups matter. The BDL API has a `/players/versus` endpoint (GOAT tier) with career matchup stats. A lineup full of batters who historically crush this SP is a different situation than a lineup facing him for the first time.

Even without career matchups, we can approximate: SP's pitch mix (from Statcast) vs lineup's weaknesses (chase rate on breaking balls, whiff rate on fastballs, etc.).

**What to build:**
- Aggregate career matchup data from `/players/versus` for each game's lineup vs SP
- Weighted lineup matchup OPS/wOBA against this specific pitcher
- Fallback: SP's pitch type distribution vs lineup's aggregate performance against those pitch types
- Features: `home_lineup_vs_sp_ops`, `away_lineup_vs_sp_ops`, `matchup_ops_diff`

**Why we missed it:** NBA doesn't have discrete 1v1 matchups. Every possession involves all 5 players. MLB's serial plate appearance structure makes individual matchups quantifiable.

---

## 8. Run Differential Regression to the Mean

**Expected impact: MEDIUM — market inefficiency exploit**

Related to Pythagorean expectation: teams with extreme 1-run game records regress heavily. A team that's 20-8 in 1-run games is lucky, not clutch. Their "clutch" bullpen performance is mostly BABIP variance.

**What to build:**
- Track 1-run game record per team (rolling)
- Compute expected 1-run record (should be ~.500)
- Teams with extreme 1-run records are mispriced by markets
- Features: `home_1run_luck`, `away_1run_luck`

---

## 9. Day-After-Night and Schedule Fatigue

**Expected impact: MEDIUM-LOW — small but reliable**

Day game after night game is one of the most documented schedule effects in MLB. Teams playing at 1pm after a game that ended at 11pm perform measurably worse. West-to-East travel with a day game is particularly bad.

We have rest days but not the day/night split.

**What to build:**
- Detect day-after-night from game times (available in game `date` field)
- West→East travel detection from team locations
- Features: `home_day_after_night`, `away_day_after_night`, `travel_direction`

---

## 10. September Roster Expansion and Trade Deadline Effects

**Expected impact: LOW-MEDIUM — seasonal regime change**

MLB rosters expand in September (from 26 to 28 players). More importantly, the trade deadline in late July reshapes contending teams. A team that acquires two all-stars at the deadline is fundamentally different after July 31.

Our EWMA ratings will eventually capture this, but with a 50-PA halflife it takes weeks. A structural break feature could help.

**What to build:**
- Flag post-deadline games (game_date > July 31)
- Down-weight pre-deadline EWMA for teams that made major trades
- Detect roster turnover (new player IDs appearing) as a regime-change signal

---

## Implementation Priority

If I were to build these in order of impact-per-hour-of-effort:

| Priority | Feature | Effort | Expected AUC gain |
|----------|---------|--------|-------------------|
| 1 | Pythagorean expectation | Low | +0.003-0.005 |
| 2 | Platoon advantage | Medium | +0.003-0.005 |
| 3 | FIP-based SP evaluation | Low | +0.001-0.003 |
| 4 | wOBA-weighted features | Low | +0.001-0.002 |
| 5 | Bullpen availability | Medium | +0.002-0.004 |
| 6 | SP velocity trend | Medium | +0.001-0.002 |
| 7-10 | Rest | Medium-High | +0.001 each |

Items 1-4 could all be built in a single session and together might push AUC from 0.587 to 0.595+. The bullpen model is higher effort but captures a signal no other feature touches.
