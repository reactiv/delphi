# Ball-Elo Credit Assignment: Diagnosis and Proposed Fixes

## Context

Ball-by-ball player Elo is the single largest improvement in the pipeline
(+0.019 AUC). But error analysis on player rankings reveals systematic biases
in how credit is assigned per delivery. The top bowling rankings are dominated
by spinners; elite fast bowlers (Malinga, Boult, Steyn, Bravo) rate below
average. Power hitters like Gayle (rank 1073/1864 with 8417 balls) are rated
as average batters. The rating spread is narrow (batting std=10.9, bowling
std=9.0) relative to the default of 1500.

Evaluation scope: IPL, BBL, T20 Blast, CPL only.

---

## Root Cause: Jensen's Inequality in the Sigmoid

The outcome function `sigmoid((actual_runs - expected_runs) * 0.5)` creates a
**systematic mathematical bias against high-variance players**.

### The math

Sigmoid is concave for positive inputs. By Jensen's inequality,
`E[sigmoid(X)] < sigmoid(E[X])` when X is right-skewed. Cricket run scoring is
inherently right-skewed (bounded at 0, tail to 6), so higher variance in a
player's ball-outcome distribution → larger gap → more Elo penalty.

Per-ball credit in the current system (expected_runs ≈ 0.85):

| Outcome | actual - expected | sigmoid | Bowler Elo credit |
|---|---|---|---|
| Wicket (exp ~3.0) | -3.0 | 0.18 | +0.32K |
| Dot | -0.85 | 0.40 | +0.10K |
| Single | +0.15 | 0.52 | -0.02K |
| Four | +3.15 | 0.83 | -0.33K |
| Six | +5.15 | 0.93 | -0.43K |

A six costs the bowler 0.43K but a wicket only gains 0.32K. The downside
(boundaries) lands in the concave region where sigmoid spreads values out; the
upside (wickets) lands in the convex region where sigmoid compresses.

### Quantified impact

Computed expected Elo equilibria for realistic ball distributions:

**Bowling:**
- Middle-overs spinner: E[sigmoid] = 0.522, Jensen's gap = 0.019/ball → eq. +15.2 above mean
- Death-overs pacer: E[sigmoid] = 0.511, Jensen's gap = 0.041/ball → eq. +7.6 above mean
- **Systematic bias: ~7.6 Elo points** favoring spinners purely from nonlinearity

With bowling std of 9.0, this is nearly a full standard deviation of fake signal.

**Batting:**
- Power hitter (40% dots, 12% sixes): Jensen's gap = 0.043/ball
- Accumulator (25% dots, 4% sixes): Jensen's gap = 0.026/ball
- Power hitter's Elo suppressed by ~10 points vs equally productive accumulator

**Feedback loop:** underrated power hitters → pacers who face them get
insufficient opponent-quality adjustment → pacers further underrated → power
hitters scoring against underrated pacers get less credit → amplifies both
biases.

### Evidence from rankings

**Bowling — spinner dominance in top 50:**

| Player | Type | Bowl Elo | Rank | Balls |
|---|---|---|---|---|
| JJ Bumrah | Pace | 1532.7 | 1/1446 | 5,385 |
| SP Narine | Spin | 1527.2 | 2/1446 | 12,407 |
| Rashid Khan | Spin | 1524.7 | 3/1446 | 8,557 |
| AR Patel | Spin | 1522.4 | 5/1446 | 5,341 |
| Mujeeb Ur Rahman | Spin | 1522.1 | 6/1446 | 4,389 |

**Bowling — elite pacers rated average or below:**

| Player | Bowl Elo | Rank | Balls |
|---|---|---|---|
| SL Malinga | 1492.7 | 907/1446 | 5,059 |
| TA Boult | 1484.5 | 1277/1446 | 6,018 |
| DW Steyn | 1499.0 | 447/1446 | 3,721 |
| DJ Bravo | 1496.3 | 651/1446 | 9,682 |
| B Kumar | 1497.3 | 587/1446 | 6,166 |

Note: some of these players genuinely declined (Malinga, Boult). The Elo
correctly reflects current form, not peak. But the magnitude of the gap
between pacers and spinners is inflated by the Jensen bias.

**Batting — power hitters underrated:**

| Player | Bat Elo | Rank | Balls |
|---|---|---|---|
| CH Gayle | 1503.0 | 1073/1864 | 8,417 |
| MEK Hussey | 1498.7 | 1528/1864 | 2,727 |
| SK Raina | 1508.3 | 713/1864 | 5,612 |

---

## Proposed Fix 1: Linear Outcome Function

Replace sigmoid with a centered linear mapping. Linear functions satisfy
`E[f(X)] = f(E[X])` — no variance penalty.

```python
# Current (biased)
diff = (actual_runs - expected_runs) * 0.5
outcome = 1.0 / (1.0 + np.exp(-diff))

# Proposed (unbiased)
outcome = 0.5 + (actual_runs - expected_runs) * scale
outcome = max(0.02, min(0.98, outcome))
```

With scale ≈ 0.08, the outcome mapping becomes:

| Outcome | Expected ~0.85 | Expected ~1.3 (death) |
|---|---|---|
| Wicket (exp ~3.0) | 0.26 | — |
| Wicket (exp ~5.0) | — | 0.10 |
| Dot | 0.43 | 0.40 |
| Single | 0.51 | 0.49 |
| Four | 0.75 | 0.72 |
| Six | 0.91 | 0.88 |

This preserves all three fixes the sigmoid originally provided:
1. Dots (0.43) ≠ wickets (0.26) — differentiated by expected_runs
2. Fours (0.75) ≠ sixes (0.91) — no capping
3. Mean outcome ≈ 0.5 — centered by construction

**Tension:** large scale gives good differentiation but clips extreme wickets
(early-innings dismissals have expected_runs ~10+). This motivates fix 2.

### Parameters to tune
- `scale`: controls outcome sensitivity (search 0.05–0.12)
- Clip bounds: soft floor/ceiling to avoid degenerate Elo updates

---

## Proposed Fix 2: Wicket/Run Decomposition

The current system entangles two distinct signals into one DLS resource number:
- **Runs scored** (0, 1, 2, 4, 6) — batter scoring vs typical ball
- **Wicket taken** (yes/no) — bowler dismissed the batter

The DLS resource drop on a wicket ball includes both the normal per-ball
consumption AND the wicket's resource cost, then the combined value is
compressed through the outcome function. Separating them gives explicit,
tuneable credit for each dimension.

```python
# CHANNEL 1: Runs (every ball)
# Expected runs for a NON-WICKET ball at this game state
ball_resource = DLS(overs_rem, wkts) - DLS(overs_rem - 1/6, wkts)
exp_runs = ball_resource * par / 100

run_outcome = 0.5 + (actual_runs - exp_runs) * run_scale
run_outcome = clip(run_outcome, 0.05, 0.95)

# CHANNEL 2: Wicket (only on dismissals)
if is_wicket:
    wkt_resource = DLS(overs_rem_after, wkts) - DLS(overs_rem_after, wkts + 1)
    wkt_value = wkt_resource * par / 100
    wkt_outcome = 0.5 - wkt_value * wkt_scale
    wkt_outcome = max(0.05, wkt_outcome)

    outcome = w_run * run_outcome + w_wkt * wkt_outcome
else:
    outcome = run_outcome
```

### Why this matters

- **Run scale can be aggressive** (good four/six differentiation) without
  worrying about clipping the wicket channel
- **Wicket credit scales with DLS value** — death wickets (high resource cost)
  get more credit than powerplay wickets
- **Economy vs wickets tradeoff is tuneable** via `w_run` and `w_wkt` rather
  than emerging implicitly from sigmoid compression
- Each channel is linear → no Jensen bias in either

### Parameters to tune
- `run_scale`: sensitivity of run outcome (~0.10)
- `wkt_scale`: sensitivity of wicket outcome (~0.03)
- `w_run`, `w_wkt`: relative channel weights (start 0.5/0.5, search)

---

## Proposed Fix 3: Empirical Baselines

The DLS table is a theoretical model for generic T20 cricket. Modern franchise
death overs average 9–10 RPO; the DLS table implies ~7–8 RPO at death with
typical wicket states. This miscalibration systematically undercredits death
bowlers — conceding 8.5 RPO at the death looks like underperformance against
a 7 RPO baseline when it's actually excellent.

Replace DLS expected values with expanding-window empirical means per
(over, wickets) state, using DLS as a Bayesian prior for early matches:

```python
# Accumulate per-state statistics
empirical_sum[over][wkts] += actual_runs
empirical_count[over][wkts] += 1

# Blended expected (DLS prior fades as data grows)
prior_weight = 500
dls_expected = DLS_resource_per_ball(over, wkts) * par / 100
expected = (dls_expected * prior_weight + empirical_sum[over][wkts]) \
         / (prior_weight + empirical_count[over][wkts])
```

### What this fixes
- **Death-over calibration**: expected runs at death reflects actual 9–10 RPO,
  not theoretical 7–8
- **Era adjustment**: expanding window naturally adapts to modern scoring rates
- **Phase accuracy**: each (over, wickets) state has its own baseline
- **No leakage**: expanding window only uses past data

### Optional extension: league-specific baselines

Franchise leagues have higher scoring rates than most T20Is. Could maintain
separate empirical tables per league tier, though this reduces sample size
per bucket.

---

## Proposed Fix 4: Enable Shrinkage

Already implemented in `compute_player_ball_elo()` via `shrinkage_balls`
parameter, currently set to 0. Setting it to ~200 balls pulls low-sample
players toward the default (1500), removing noise.

Current small-sample anomalies:
- V Suryavanshi: bat Elo rank #12 with 170 balls
- Priyansh Arya: bat Elo rank #24 with 424 balls
- NB Singh: bowl Elo rank #7 with 180 balls

Formula (already in code):
```python
weight = balls / (balls + shrinkage_balls)
effective_elo = default + weight * (raw_elo - default)
```

At shrinkage_balls=200: a player with 200 balls has 50% shrinkage, 600 balls
has 25%, 1000+ balls has <17%.

---

## Implementation Plan

Each fix is independently testable. Order by expected impact on franchise AUC:

| # | Change | Complexity | Expected impact |
|---|---|---|---|
| 1 | Linear outcome (replace sigmoid) | One-line swap + scale tuning | Highest — removes systematic bias |
| 2 | Wicket/run decomposition | Moderate refactor of outcome calc | High — proper wicket credit |
| 3 | Empirical baselines | New expanding-window tracker | Medium — better phase calibration |
| 4 | Enable shrinkage | Set parameter to 200 | Low — reduces noise |

### Evaluation criteria

For each change, measure:
1. **Franchise AUC** (IPL, BBL, Blast, CPL) — primary metric
2. **Player ranking sanity** — do elite pacers rank appropriately?
3. **Rating spread** — does std increase? (wider spread = more signal)
4. **Pace/spin balance** — ratio of pacers in top 50 bowlers

### Risk

The sigmoid gave +0.011 AUC when introduced. That gain likely came from fixing
the bowler-biased mean (~0.35 → ~0.48), not from the nonlinearity. A properly
centered linear function should capture the same benefit. But if AUC drops,
the sigmoid was providing useful nonlinear compression that the model learned
to exploit, and we'd need to investigate further.
