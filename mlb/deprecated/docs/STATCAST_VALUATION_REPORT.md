# Valuing Individual Baseball Actions Using Statcast Pitch-Level Data

**Comprehensive Research Report for MLB Game Prediction Pipeline**
**Date: 2026-03-27**

---

## Table of Contents

1. [Batter Valuation Methods](#1-batter-valuation-methods)
2. [Pitcher Valuation Methods](#2-pitcher-valuation-methods)
3. [Fielding and Baserunning Valuation](#3-fielding-and-baserunning-valuation)
4. [Pitch-Level State Value Models](#4-pitch-level-state-value-models)
5. [Integration into Prediction Pipeline](#5-integration-into-prediction-pipeline)
6. [Specific Formulas and Implementations](#6-specific-formulas-and-implementations)
7. [Prioritized Implementation Roadmap](#7-prioritized-implementation-roadmap)

---

## 1. Batter Valuation Methods

### 1.1 Expected Stats (xBA, xwOBA, xSLG)

**Methodology:** MLB's expected statistics use a K-Nearest Neighbors (KNN) regression on batted ball characteristics. For each batted ball, the model finds the ~400 most similar historical batted balls (by Euclidean distance in exit-velocity/launch-angle space) and averages their actual wOBA outcomes.

**xwOBA Calculation:**
- **Primary inputs:** Exit velocity (mph) + launch angle (degrees)
- **Secondary input:** Sprint speed (added in 2019 for "topped" or "weakly hit" balls only)
- **KNN parameters:** k=11 in open-source reproductions (Nestico); MLB's proprietary model uses ~400 neighbors
- **Non-batted-ball events:** Strikeouts, walks, and HBP are handled as binary outcomes (probability 0 or 1) and folded in using standard wOBA weights
- **Spray angle:** Deliberately excluded (Tom Tango finding: adds noise, not signal)
- **Open-source reproduction:** R-squared of 0.96 vs MLB's official xwOBA (github.com/tnestico/xwoba)

**xwOBA formula structure:**
```
xwOBA = (wBB * uBB + wHBP * HBP + xwOBACON * BIP) / (AB + uBB + SF + HBP)

where xwOBACON = KNN_predict(exit_velocity, launch_angle) for each batted ball
```

**2024 wOBA linear weights (from FanGraphs Guts!):**

| Event | Weight |
|-------|--------|
| uBB   | 0.707  |
| HBP   | 0.739  |
| 1B    | 0.902  |
| 2B    | 1.280  |
| 3B    | 1.620  |
| HR    | 2.070  |

League wOBA: 0.317, wOBA Scale: 1.25

**Data required from our columns:** `exit_velocity`, `launch_angle`, `expected_batting_average` (already computed by Statcast)
**Do we have it:** YES -- `expected_batting_average` is already in the pitch data. We also have `exit_velocity` and `launch_angle` to compute xwOBA ourselves.
**Predictive lift:** MODERATE. Year-to-year R-squared for xSLG ~0.30, slightly better than actual stats for batted-ball outcomes. Key insight: expected stats are *descriptive* (measuring quality of contact) more than *predictive* (forecasting future performance).
**Implementation complexity:** LOW if using Statcast's pre-computed xBA; MEDIUM to build our own KNN model.

### 1.2 Barrel Rate and Quality of Contact

**Definition:** A "barrel" is a batted ball with exit velocity >= 98 mph and a launch angle in an optimal range (the exact LA window widens as EV increases):
- At 98 mph: launch angle 26-30 degrees
- Each additional 1 mph of EV widens the LA window by 2 degrees (1 up, 1 down)
- At 116+ mph: launch angle 8-50 degrees

**Key metrics:**
- **Barrel%:** Barrels per batted ball event. League average ~7-8%.
- **Hard Hit%:** Balls hit >= 95 mph exit velocity. League average ~36%.
- **EV50/EV90:** 50th and 90th percentile exit velocities. EV90 is more stable year-to-year than max EV.

**Predictive value:**
- Barrel rate to future HR: r = 0.609 (strong)
- Barrel rate to same-season HR: r = 0.775 (very strong)
- Exit velocity stabilizes at ~40 batted balls (~18 games)
- Barrel% stabilizes at ~50 batted ball events

**Data required:** `exit_velocity`, `launch_angle`, `is_barrel` (pre-computed)
**Do we have it:** YES
**Predictive lift:** HIGH for power metrics (HR rate, SLG)
**Implementation complexity:** LOW -- `is_barrel` flag is already present

### 1.3 Swing Decision Models

**Key metrics and their computation:**

| Metric | Definition | Formula |
|--------|-----------|---------|
| Chase Rate | Swings at pitches outside zone | Swings on out-of-zone / Out-of-zone pitches |
| Zone Contact% | Contact on pitches in zone | Contact in zone / Swings in zone |
| Whiff Rate | Swings and misses per swing | Swinging strikes / Total swings |
| CSW% | Called strikes + whiffs per pitch | (Called strikes + swinging strikes) / Total pitches |
| O-Swing% | Swing rate outside zone | Same as chase rate |
| Z-Contact% | Contact rate in zone | Contact in zone / Swings in zone |

**Zone determination:** The `strike_zone` column and `plate_x`/`plate_z` coordinates define the zone. Standard zone: -0.83 to 0.83 feet horizontal, ~1.5 to 3.5 feet vertical (batter-specific).

**Swing decision by pitch type:** Break down chase rate and whiff rate by pitch type (fastball vs slider vs changeup etc.) to identify specific vulnerability patterns.

**Data required:** `pitch_call` (to determine swing/take/contact), `plate_x`, `plate_z`, `strike_zone`, `pitch_type_code`
**Do we have it:** YES
**Predictive lift:** HIGH -- plate discipline stabilizes at 50-100 PA, faster than outcome stats
**Implementation complexity:** MEDIUM -- requires classifying each pitch as in/out of zone and each swing outcome

### 1.4 Bat Speed and Its Predictive Value

**New Statcast metrics (2024-2025):**
- **Bat Speed:** Speed of bat at contact point (mph). Average ~72 mph.
- **Squared Up Rate:** How often batter makes contact with optimal bat-to-ball angle
- **Blast%:** Swings that are both fast AND squared up. Batters hit .563 / slug 1.182 on blasts vs .231 / .295 on non-blasts.
- **Swing Length:** Distance bat travels through the zone (shorter = more contact ability)
- **Swords:** Swings where bat speed < 65 mph AND the batter misses (poor contact attempts)

**2025 additions:** Attack angle, ideal attack angle, attack direction, swing path

**Predictive value:** Bat speed is one of the fastest-stabilizing metrics -- a handful of tracked swings reveals useful patterns. Strong signal for predicting power output in the middle-to-late season. Must be contextualized by pitch type and count.

**Data required:** `bat_speed`
**Do we have it:** YES (though may be null for some pitches -- bat speed is only measured on swings with contact or near-contact)
**Predictive lift:** MODERATE-HIGH for power prediction; fast stabilization is very useful for early-season projections
**Implementation complexity:** LOW -- single column, just needs aggregation

### 1.5 Combined Batter Rating

**Recommended composite batter quality score combining contact quality + plate discipline:**

```
BatterQ = w1 * norm(barrel_rate)
        + w2 * norm(avg_exit_velocity)
        + w3 * norm(chase_rate_inv)      # lower chase = better
        + w4 * norm(zone_contact_rate)
        + w5 * norm(bat_speed)
        + w6 * norm(whiff_rate_inv)      # lower whiff = better

where norm() = percentile rank (0-100 scale)
```

Let the XGBoost game prediction model learn the weights, but start with equal weights as features.

---

## 2. Pitcher Valuation Methods

### 2.1 Stuff+ Models

**Overview:** Stuff+ rates the quality of each pitch based solely on physical characteristics, ignoring location and outcome. Scale: 100 = average, 10 points = 1 standard deviation at the pitch level.

**Model architecture:**
- **Algorithm:** XGBoost gradient-boosted trees (captures nonlinear interactions)
- **Target variable:** Run value per pitch (FanGraphs version) or CSW binary outcome (Driveline/independent versions)
- **Training approach:** Single unified model for all pitch types (not separate models per pitch type), which allows cross-type comparison

**Features (16 predictors in the Salorio implementation):**

| Feature | Description | Our Column |
|---------|-------------|------------|
| Velocity | Release speed in mph | `release_speed` |
| Induced vertical break | Gravity-independent vertical movement | `induced_vertical_break` |
| Horizontal movement | Horizontal break in inches | `horizontal_movement` |
| Spin rate | RPM | `spin_rate` |
| Spin axis | Angle of spin axis | Not directly available* |
| Release extension | Distance from rubber at release | `release_extension` |
| Vertical release point | Height at release | `release_pos_z` |
| Horizontal release point | Lateral position at release | `release_pos_x` |
| Velo diff from primary FB | Velocity gap to fastball | Computed from `release_speed` |
| V-break diff from primary FB | Movement gap to fastball | Computed from `induced_vertical_break` |
| H-movement diff from primary FB | Horizontal gap | Computed from `horizontal_movement` |
| Adjusted horizontal movement | Flip sign for LHP | Computed |
| Adjusted horizontal release | Flip sign for LHP | Computed |
| Adjusted spin axis | Flip for LHP | Computed |
| Plate speed | Speed at plate | `plate_speed` |
| Approach angle (VAA/HAA) | Vertical/horizontal approach angles | Derivable from release + plate positions |

*Spin axis can be approximated from horizontal_movement + induced_vertical_break using atan2.*

**Feature importances (ranked):**
1. Velocity (most important)
2. Adjusted horizontal release point
3. Spin rate
4. Induced vertical break
5. Release extension
6. Movement differentials from primary fastball

**Accuracy metrics:**
- Year-to-year stickiness R-squared: 0.60-0.70 (depending on minimum pitch threshold)
- Stabilization: Median 72 pitches; sliders fastest (31 pitches), off-speed slowest (~61 pitches)
- Outperforms FanGraphs Stuff+ for predicting FIP in large samples

**Pitch-type-specific Stuff+ averages (FanGraphs):**

| Pitch Type | Avg Stuff+ | Std Dev |
|------------|-----------|---------|
| Four-Seam  | 99.2      | 18.3    |
| Slider     | 110.8     | 15.6    |
| Curveball  | 105.5     | 16.8    |
| Sinker     | 92.5      | 13.6    |
| Changeup   | 87.2      | 16.4    |

**Data required:** `release_speed`, `spin_rate`, `induced_vertical_break`, `horizontal_movement`, `release_extension`, `release_pos_x`, `release_pos_z`, `pitch_type_code`
**Do we have it:** YES -- all features available
**Predictive lift:** HIGH -- Stuff+ is one of the best predictors of pitcher performance, especially with small samples
**Implementation complexity:** MEDIUM-HIGH -- requires XGBoost model training, feature engineering for pitcher-level differentials, handedness adjustments

### 2.2 Stuff+ / Location+ / Pitching+ Decomposition (FanGraphs PitchingBot)

**Three complementary models on the same scale (100 = average, 10 pts = 1 SD):**

**Stuff+ (physical characteristics only):**
- Inputs: Velocity, movement, spin rate, release point, axis differential (seam-shifted wake)
- Excludes: Location, count, batter info
- Trained against run values using decision tree models
- Secondary pitches evaluated relative to pitcher's primary fastball (arsenal effect)

**Location+ (placement only):**
- Inputs: Pitch location (plate_x, plate_z), count, pitch type
- Excludes: All physical characteristics
- Count-adjusted: Same location valued differently in 2-0 vs 1-2 counts
- Captures command quality independent of stuff

**Pitching+ (combined overall quality):**
- Inputs: Physical characteristics + location + count + batter handedness
- NOT a simple weighted average of Stuff+ and Location+
- A third model that captures interactions (e.g., a mediocre fastball located perfectly is different from a great fastball located poorly)

**Post-aggregation standard deviations:**

| Metric     | SP    | RP    |
|------------|-------|-------|
| Stuff+     | 12.16 | 17.02 |
| Location+  | 3.34  | 5.87  |
| Pitching+  | 4.94  | 6.61  |

Note: Location+ has much smaller spread than Stuff+, meaning command differences between pitchers are smaller than stuff differences.

**Data required:** Everything from Stuff+ plus `plate_x`, `plate_z`, `balls`, `strikes` (for count), batter handedness (from PA data `batter_side`)
**Do we have it:** YES
**Predictive lift:** VERY HIGH -- Pitching+ combines the two most important aspects of pitching
**Implementation complexity:** HIGH -- three separate models plus feature engineering

### 2.3 CSW Rate (Called Strikes + Whiffs)

**Formula:**
```
CSW% = (Called Strikes + Swinging Strikes) / Total Pitches
```

Including: called strikes, swinging strikes, blocked swinging strikes, swinging pitchouts, foul tips into glove. Excluding: foul balls.

**Key benchmarks:**
- League average: ~27-28%
- Elite: 30%+
- Poor: < 25%

**Predictive power:**
- CSW to SIERA: R-squared = 0.64 (strong)
- More predictive than Swinging Strike Rate (SwStr%)
- More descriptive than Whiff Rate (Whiff%)
- High CSW often precedes improvements in strikeout rate

**Data required:** `pitch_call` column (to classify called strikes and swinging strikes)
**Do we have it:** YES
**Predictive lift:** MODERATE-HIGH -- simple but effective
**Implementation complexity:** LOW -- just classify pitch_call outcomes and compute rate

### 2.4 Pitch Tunneling and Deception

**Concept:** Pitches that look identical to the batter through the "tunnel point" (~23 feet from home plate) but diverge afterward are harder to hit.

**Three-component deception score (from academic research):**

```
Deception = 5.665 * Unpredictability + 2.191 * Indistinguishability + 6.876 * Unexpectedness
```

Where:
- **Unpredictability:** Entropy of pitch type selection (more varied arsenal = harder to guess)
- **Indistinguishability:** How similar pitches look at the tunnel/commit point (~170ms before contact)
- **Unexpectedness:** How different the outcome is from what the trajectory suggested

**Simpler tunnel metrics:**
- **Release Point Consistency:** Std dev of release_pos_x and release_pos_z across pitch types (lower = better tunneling)
- **Velocity Separation:** Speed gap between fastball and off-speed (bigger gap = more effective)
- **Break-to-Tunnel Ratio:** Distance between pitches at plate / distance at commit point

**Tunnel point calculation:**
```
For each pitch pair (e.g., fastball then slider from same pitcher):
1. Model trajectory: x(t), y(t), z(t) using release position, velocity, acceleration
2. Find position at "commit point" (~23 ft from plate, or ~170ms before arrival)
3. Tunnel distance = Euclidean distance between pitch positions at commit point
4. Plate distance = Euclidean distance at plate crossing
5. Tunnel ratio = plate_distance / tunnel_distance (higher = better deception)
```

**Data required:** `release_pos_x`, `release_pos_y`, `release_pos_z`, `release_speed`, `plate_x`, `plate_z`, `horizontal_movement`, `vertical_movement`, `pitch_type_code`
**Do we have it:** YES
**Predictive lift:** LOW-MODERATE as a standalone metric; better as feature in pitcher model
**Implementation complexity:** HIGH -- requires trajectory modeling and sequential pitch pairing

### 2.5 Combined Pitcher Rating

**Recommended approach for our pipeline:**

```
PitcherQ = w1 * Stuff+ (per pitch type, usage-weighted)
         + w2 * CSW%
         + w3 * norm(release_point_consistency)
         + w4 * norm(velocity_separation)
         + w5 * norm(K_rate)
         + w6 * norm(BB_rate_inv)
```

Better approach: Train an XGBoost model with all these as features, targeting run value per pitch, then use the model's predictions as the composite rating.

---

## 3. Fielding and Baserunning Valuation

### 3.1 Separating Fielding from Pitcher/Batter Credit

**Outs Above Average (OAA) methodology:**

For **outfielders:**
1. Measure distance fielder must cover, time available, and direction
2. Compute Catch Probability based on comparable plays
3. Credit = actual outcome - expected outcome
   - Catch made with 75% catch probability: +0.25 credit
   - Catch missed with 75% catch probability: -0.75 credit

For **infielders:**
1. Account for distance to ball, time available, distance to base
2. Include fielder positioning (Statcast tracks exact positions)
3. Credit/debit based on expected conversion rate

**What we can do with hit_coordinate_x/y:**
- Build a simple "expected hit" model: given exit_velocity, launch_angle, and (hit_coordinate_x, hit_coordinate_y) spray location, predict whether the ball should be an out
- Compare actual outcomes to expected outcomes to estimate team fielding quality
- **Key limitation:** Without fielder positioning data, we can only estimate team-level fielding, not individual player fielding

**Implementation approach:**
```python
# KNN or logistic regression model
features = [exit_velocity, launch_angle, spray_angle]
where spray_angle = atan2(hit_coordinate_y, hit_coordinate_x) * 180 / pi
target = is_out (binary)

# Team fielding value = sum(actual_outs - predicted_outs) per game
```

**Data required:** `exit_velocity`, `launch_angle`, `hit_coordinate_x`, `hit_coordinate_y`, `is_ball_in_play_out` (from PA data)
**Do we have it:** YES (hit coordinates and BIP outcomes available)
**Predictive lift:** LOW for game prediction (fielding is relatively stable and explains only ~3-5% of team variance)
**Implementation complexity:** MEDIUM

### 3.2 Sprint Speed and Baserunning

**Sprint Speed definition:** Fastest one-second window during a competitive run, measured in feet per second.
- Elite: 30+ ft/sec ("Bolt")
- Above Average: 28-30 ft/sec
- Average: 27 ft/sec
- Below Average: 24-27 ft/sec
- Poor: < 24 ft/sec

**Baserunning Run Value framework:**
- Stolen base attempt: +0.2 runs (success) / -0.45 runs (caught stealing)
- Extra base taken: Run value based on probability-adjusted credit

**What we can compute:** We do NOT have sprint speed directly in our pitch data. However, we can approximate baserunning quality from:
- Stolen base attempts and success rate (from PA-level context changes)
- Whether runners advance extra bases (requires play-by-play detail beyond our PA data)

**Data required:** Sprint speed data would need to be fetched separately; not in pitch/PA columns
**Do we have it:** NO (not directly in our data)
**Predictive lift:** LOW for game prediction (baserunning is a small component of total offense)
**Implementation complexity:** LOW if ignoring, MEDIUM if fetching sprint speed data separately

---

## 4. Pitch-Level State Value Models

### 4.1 Run Expectancy by Count (RE288)

**Framework:** Extend the traditional 24 base-out states (RE24) by the 12 possible ball-strike counts, creating 288 states (24 base-out * 12 counts = 288).

**Count run value framework:**

Each count has an expected run value relative to the 0-0 count. The value of each pitch is the change in run expectancy it causes.

**Approximate count run values (relative to 0-0 baseline, bases empty, 0 outs):**

| Count | Direction from 0-0 | Approx Value |
|-------|-------------------|--------------|
| 0-0   | Baseline           | 0.000        |
| 1-0   | Hitter advantage   | +0.037       |
| 0-1   | Pitcher advantage  | -0.039       |
| 2-0   | Strong hitter      | +0.073       |
| 1-1   | Neutral-slight P   | -0.020       |
| 0-2   | Strong pitcher     | -0.087       |
| 3-0   | Max hitter         | +0.117       |
| 2-1   | Slight hitter      | +0.014       |
| 1-2   | Pitcher count      | -0.067       |
| 3-1   | Hitter count       | +0.068       |
| 2-2   | Neutral-slight P   | -0.042       |
| 3-2   | Full count         | +0.023       |

*Note: These are approximate values from composite sources and should be recomputed from your own data for accuracy. The actual values depend on base-out state -- the above are averages across all base-out states.*

**Key insight from research:** The value of throwing a strike on the first pitch is approximately 0.07 runs (from -0.039 to +0.037 swing). First-pitch strike percentage is one of the most impactful pitcher skills.

### 4.2 Pitch-Level Credit Assignment

**Method:** Each pitch changes the count and therefore changes the expected PA outcome. The run value of each pitch equals:

```
RV(pitch_i) = RE(state_after_pitch_i) - RE(state_before_pitch_i)
```

Where state = (balls, strikes, outs, runners, inning, score).

**For non-terminal pitches (count changes):**
```
RV(ball) = RE(balls+1, strikes, base_out) - RE(balls, strikes, base_out)
RV(called_strike) = RE(balls, strikes+1, base_out) - RE(balls, strikes, base_out)
RV(foul_with_2_strikes) = 0  (count doesn't change)
RV(swinging_strike) = RE(balls, strikes+1, base_out) - RE(balls, strikes, base_out)
```

**For terminal pitches (PA ends):**
```
RV(strikeout_pitch) = RE(base_out_after_K) - RE(balls, strikes, base_out_before)
   = RE(outs+1, same_runners) + 0 - RE(current)

RV(ball_four) = RE(base_out_after_BB) - RE(balls, strikes, base_out_before)

RV(hit_into_play) = [RE(new_base_out) + runs_scored] - RE(current_state)
```

**For batted balls, the wOBA-based linear weight of the outcome:**
- Out: approximately -0.28 runs
- Single: approximately +0.46 runs
- Double: approximately +0.78 runs
- Triple: approximately +1.12 runs
- Home run: approximately +1.38 runs (above average PA)

### 4.3 Pitch-Level Win Probability

**Extension of WPA to pitch level:**

Win Probability (WP) is a function of: (inning, half, outs, runners, score differential, count).

```
WPA(pitch) = WP(state_after) - WP(state_before)
```

**Limitations for prediction:**
- WPA is NOT predictive of future performance (it's context-dependent)
- WPA is useful for descriptive analysis but should NOT be used as a feature in game prediction models
- Use run values instead -- they're context-neutral and more stable

### 4.4 Accumulating Pitch-Level Credits to Player-Game Values

**Current pipeline operates at PA level.** To move to pitch level:

```python
# For each pitch in a PA:
pitch_rv = RE_288[balls_after, strikes_after, base_out] - RE_288[balls_before, strikes_before, base_out]

# For terminal pitch, add PA outcome run value:
if is_terminal:
    pitch_rv += terminal_event_run_value  # wOBA linear weight of outcome

# Accumulate to player-game:
batter_game_rv = sum(pitch_rv for all pitches faced by batter in game)
pitcher_game_rv = -sum(pitch_rv for all pitches thrown by pitcher in game)
```

**Advantage over PA-level:** Pitch-level credit can separate a batter who worked a 10-pitch walk (good plate discipline, many high-leverage pitches) from one who walked on 4 pitches (less impact). It also properly credits pitchers for getting ahead in the count even when they eventually give up a hit.

**Data required:** `balls`, `strikes`, `pitch_call`, `pitch_number` per PA, plus all base-out state info
**Do we have it:** YES -- all needed for RE288 computation
**Predictive lift:** MODERATE improvement over PA-level (more granular = less noise)
**Implementation complexity:** MEDIUM -- extend existing `run_expectancy.py` to include count in state features

---

## 5. Integration into Prediction Pipeline

### 5.1 Translating Metrics to Pre-Game Ratings

For game prediction, we need **pre-game** player ratings that represent expected performance. Each metric must be converted to a rolling estimate.

**Recommended player rating features for game prediction:**

**Batter ratings (per player):**
| Feature | Source | Stability |
|---------|--------|-----------|
| EWMA exit velocity | Pitch data: `exit_velocity` | Very stable (40 BIP) |
| EWMA barrel rate | Pitch data: `is_barrel` | Stable (50 BIP) |
| EWMA bat speed | Pitch data: `bat_speed` | Fast stabilizing |
| EWMA chase rate | Derived from `plate_x/z` | Stable (50-100 PA) |
| EWMA whiff rate | Derived from `pitch_call` | Stable (100 PA) |
| EWMA K rate | PA data: `result` | Stable (60 PA) |
| EWMA BB rate | PA data: `result` | Stable (120 PA) |
| EWMA xwOBA | From our model or `expected_batting_average` proxy | Moderate (200 PA) |
| EWMA run value per PA | From run_value.py | Moderate (150 PA) |

**Pitcher ratings (per player):**
| Feature | Source | Stability |
|---------|--------|-----------|
| Stuff+ (overall) | Built model | Very stable (72 pitches) |
| Stuff+ by pitch type | Built model per pitch type | Varies (31-61 pitches) |
| EWMA CSW% | Derived from `pitch_call` | Stable (100 pitches) |
| EWMA K rate | PA data | Stable (70 BF) |
| EWMA BB rate | PA data | Moderate (170 BF) |
| EWMA pitch velocity | `release_speed` by pitch type | Very stable |
| Release point consistency | Std dev of `release_pos_x/z` | Stable (50 pitches) |
| EWMA run value per BF | From run_value.py | Moderate |

### 5.2 Metric Stability and Predictiveness

**Year-to-year R-squared for key metrics (from FanGraphs/research):**

| Metric | Batter Y2Y R-sq | Pitcher Y2Y R-sq | Notes |
|--------|-----------------|-------------------|-------|
| K rate | 0.70 | 0.80 | Most stable outcome stat |
| BB rate | 0.55 | 0.50 | Very stable |
| Barrel rate | 0.50 | N/A | Strong power predictor |
| Exit velocity | 0.55 | N/A | Fast stabilizing |
| HR/FB | 0.30 | 0.15 | Moderate for batters, unstable for pitchers |
| BABIP | 0.15 | 0.05 | Very noisy (luck-driven) |
| Batting avg | 0.25 | 0.20 | Noisy |
| Stuff+ | N/A | 0.60-0.70 | Very stable, excellent predictor |
| CSW% | N/A | 0.55 | Good stability |
| ERA | N/A | 0.15 | Very noisy |
| FIP | N/A | 0.40 | Better than ERA |

**Key takeaway:** Process metrics (exit velocity, barrel rate, K%, Stuff+) are far more stable and predictive than outcome metrics (BA, ERA, BABIP). Prioritize process metrics in the prediction pipeline.

### 5.3 Recommended EWMA Halflifes

EWMA halflife should be inversely related to metric stability. More stable metrics benefit from longer windows (more data), while volatile metrics need shorter windows (recency).

**Halflifes expressed in the natural unit of each metric:**

| Metric Category | Unit | Recommended Halflife | Rationale |
|----------------|------|---------------------|-----------|
| **Batter contact quality** (EV, barrel rate, bat speed) | Batted ball events | 80-120 BIP (~40-60 games) | Very stable, longer window captures true talent |
| **Batter plate discipline** (chase rate, whiff rate, K%, BB%) | Plate appearances | 100-150 PA (~40-60 games) | Moderately stable |
| **Batter outcome stats** (AVG, SLG, wOBA) | Plate appearances | 50-80 PA (~20-30 games) | Less stable, need recency |
| **SP Stuff+** | Pitches | 300-500 pitches (~4-6 starts) | Very stable once computed |
| **SP CSW%** | Pitches | 200-400 pitches (~3-5 starts) | Moderately stable |
| **SP K/BB rates** | Batters faced | 80-120 BF (~4-6 starts) | Stable |
| **SP ERA/run rates** | Innings | 30-50 IP (~5-8 starts) | Less stable |
| **RP Stuff+** | Pitches | 150-250 pitches (~10-15 appearances) | Same stability as SP |
| **RP K/BB rates** | Batters faced | 40-80 BF (~10-20 appearances) | Less data per outing |

**Mapping to current config.py:**
- `EWMA_HALFLIFE_BATTER = 50` PA -- reasonable for outcome stats; consider separate halflifes for contact quality (longer) vs outcomes (current)
- `EWMA_HALFLIFE_SP = 5` starts -- reasonable; translate to ~500 pitches for Stuff+
- `EWMA_HALFLIFE_RP = 15` appearances -- reasonable; translate to ~250 pitches for Stuff+

### 5.4 Handling Missing Data

**Statcast field availability:**

| Column | Missing Rate | Reason | Handling |
|--------|-------------|--------|----------|
| `exit_velocity` | ~35% | Only on batted balls (not swinging strikes, called strikes, etc.) | Only aggregate over BIP events |
| `launch_angle` | ~35% | Same as EV | Same |
| `bat_speed` | ~50-60% | Only on tracked swings (newer metric, not all swings captured) | Use available data; fall back to EV-based metrics |
| `spin_rate` | ~5% | Occasional tracker failures | Impute with pitch-type mean |
| `hit_coordinate_x/y` | ~65% | Only on BIP | Only aggregate over BIP |
| `expected_batting_average` | ~35% | Only on BIP | Same as EV |
| `release_speed` | ~1-2% | Rare tracker failures | Impute with pitcher-pitch-type mean |
| `plate_x/z` | ~2-3% | Rare tracker failures | Impute or drop |

**Recommended strategy:**
1. Compute metrics only over events where the relevant data exists (don't impute batted ball metrics)
2. Track the sample size alongside the metric (a barrel rate from 10 BIP is less reliable than from 100 BIP)
3. For EWMA ratings, weight by confidence: blend toward population mean when sample is small (Bayesian shrinkage)
4. For Stuff+ model: pitches missing spin_rate or movement data (~5%) can be dropped from training without meaningful bias

### 5.5 Avoiding Feature Redundancy

**High correlation groups (pick one from each):**

| Group | Metrics | Recommendation |
|-------|---------|----------------|
| Contact quality | EV, hard_hit%, barrel%, xSLG | Use **barrel%** (most predictive) + **avg EV** (most stable) |
| Plate discipline | chase%, O-swing%, Z-contact%, whiff% | Use **chase%** + **whiff%** (complementary: one measures decision, other measures execution) |
| Strikeout proxy | K%, CSW%, whiff%, SwStr% | Use **K%** (outcome) + **CSW%** (process) |
| Power | ISO, HR/FB, barrel%, SLG | Use **barrel%** + **ISO** |
| Pitching quality | Stuff+, CSW%, FIP, xERA | Use **Stuff+** (process) + **K%-BB%** (outcome) |
| Velocity | release_speed, plate_speed | Use **release_speed** only |

**Final recommended feature set for game prediction (non-redundant):**

Batter features (9): avg_exit_velocity, barrel_rate, bat_speed, chase_rate, whiff_rate, k_rate, bb_rate, run_value_per_pa, xwoba_on_contact

Pitcher features (8): stuff_plus, csw_rate, k_rate, bb_rate, velocity_by_pitch_type, release_point_consistency, run_value_per_bf, pitch_usage_entropy

---

## 6. Specific Formulas and Implementations

### 6.1 xwOBA from Exit Velocity + Launch Angle

```python
from sklearn.neighbors import KNeighborsRegressor

def build_xwoba_model(historical_bip: pd.DataFrame) -> KNeighborsRegressor:
    """
    historical_bip must have: exit_velocity, launch_angle, woba_value
    woba_value = linear weight of the actual outcome (0 for out, 0.90 for 1B, etc.)
    """
    X = historical_bip[['exit_velocity', 'launch_angle']].values
    y = historical_bip['woba_value'].values

    model = KNeighborsRegressor(n_neighbors=11, metric='euclidean')
    model.fit(X, y)
    return model

def compute_xwoba(pitch_data, model, woba_weights):
    """
    For each batted ball, predict expected wOBA value.
    For non-BIP (K, BB, HBP), use actual event weights.
    """
    bip = pitch_data[pitch_data['exit_velocity'].notna()].copy()
    bip['xwoba_value'] = model.predict(bip[['exit_velocity', 'launch_angle']].values)

    # Non-BIP events
    pitch_data.loc[pitch_data['result'] == 'strikeout', 'xwoba_value'] = 0
    pitch_data.loc[pitch_data['result'] == 'walk', 'xwoba_value'] = woba_weights['BB']
    pitch_data.loc[pitch_data['result'] == 'hit_by_pitch', 'xwoba_value'] = woba_weights['HBP']

    return pitch_data
```

### 6.2 Stuff+ Model Implementation

```python
import xgboost as xgb
import numpy as np

STUFF_FEATURES = [
    'release_speed', 'induced_vertical_break', 'horizontal_movement',
    'spin_rate', 'release_extension', 'release_pos_x', 'release_pos_z',
    'plate_speed',
    # Computed features (relative to pitcher's primary fastball):
    'velo_diff_from_fb', 'ivb_diff_from_fb', 'hmov_diff_from_fb',
    # Handedness-adjusted:
    'adj_horizontal_movement', 'adj_release_pos_x',
]

def compute_pitcher_fastball_baselines(pitches: pd.DataFrame) -> pd.DataFrame:
    """Compute each pitcher's average fastball characteristics."""
    fb_mask = pitches['pitch_type_code'].isin(['FF', 'SI', 'FC'])
    fb_stats = pitches[fb_mask].groupby('pitcher_id').agg(
        fb_velo=('release_speed', 'mean'),
        fb_ivb=('induced_vertical_break', 'mean'),
        fb_hmov=('horizontal_movement', 'mean'),
    ).reset_index()
    return fb_stats

def prepare_stuff_features(pitches: pd.DataFrame,
                           pitcher_hand: pd.Series) -> pd.DataFrame:
    """Build Stuff+ feature matrix."""
    df = pitches.copy()

    # Compute differentials from primary fastball
    fb_baselines = compute_pitcher_fastball_baselines(df)
    df = df.merge(fb_baselines, on='pitcher_id', how='left')

    df['velo_diff_from_fb'] = df['release_speed'] - df['fb_velo']
    df['ivb_diff_from_fb'] = df['induced_vertical_break'] - df['fb_ivb']
    df['hmov_diff_from_fb'] = df['horizontal_movement'] - df['fb_hmov']

    # Handedness adjustment (flip horizontal for LHP)
    is_left = (pitcher_hand == 'L').astype(int)
    df['adj_horizontal_movement'] = df['horizontal_movement'] * np.where(is_left, -1, 1)
    df['adj_release_pos_x'] = df['release_pos_x'] * np.where(is_left, -1, 1)

    return df

def train_stuff_model(pitches: pd.DataFrame,
                      run_values: pd.Series) -> xgb.XGBRegressor:
    """
    Train Stuff+ model.
    Target: run value per pitch (from RE288 framework)
    Sign convention: negative run value = good for pitcher
    """
    model = xgb.XGBRegressor(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
    )

    X = pitches[STUFF_FEATURES]
    y = run_values  # Negate so higher = better for pitcher

    model.fit(X, -y)

    return model

def scale_to_stuff_plus(raw_predictions: np.ndarray) -> np.ndarray:
    """Convert raw predictions to 100-centered scale with 10-pt SD."""
    mean = raw_predictions.mean()
    std = raw_predictions.std()
    return 100 + (raw_predictions - mean) / std * 10
```

### 6.3 Run Value Per Pitch Framework

```python
# RE288 state: (balls, strikes, outs, runner_on_1st, runner_on_2nd, runner_on_3rd)

def build_re288_matrix(pa_data: pd.DataFrame, pitch_data: pd.DataFrame) -> dict:
    """
    Build empirical run expectancy for all 288 ball-strike-base-out states.

    For each state, compute: E[runs from here to end of half-inning]
    """
    # Group pitches into states
    states = {}
    for (balls, strikes, outs, r1, r2, r3), group in pitch_data.groupby(
        ['balls', 'strikes', 'outs', 'runner_on_first', 'runner_on_second', 'runner_on_third']
    ):
        # Look up how many runs scored from this point to end of half-inning
        remaining_runs = group['runs_rest_of_inning'].values
        states[(balls, strikes, outs, r1, r2, r3)] = remaining_runs.mean()

    return states

def pitch_run_value(state_before: tuple, state_after: tuple,
                    runs_scored: float, re_matrix: dict) -> float:
    """
    Run value of a single pitch.

    state = (balls, strikes, outs, r1, r2, r3)
    """
    re_before = re_matrix.get(state_before, 0)
    re_after = re_matrix.get(state_after, 0)
    return runs_scored + re_after - re_before

# Example:
# 0-0 count, bases empty, 0 outs → pitcher throws strike → 0-1 count
# RV = 0 + RE(0,1,0,0,0,0) - RE(0,0,0,0,0,0)
# RV ≈ 0 + 0.439 - 0.477 = -0.038 (good for pitcher, bad for batter)
```

### 6.4 RE24 Matrix (2022 season, from Bayesball)

Base-out states (rows = outs, columns = runner configuration):

```
Runners:  ---   --3   -2-   -23   1--   1-3   12-   123
0 outs:  0.477 1.231 1.092 2.000 0.863 1.765 1.443 2.396
1 out:   0.256 0.973 0.672 1.398 0.505 1.147 0.901 1.524
2 outs:  0.097 0.378 0.306 0.548 0.207 0.500 0.436 0.768
```

**Linear weights for terminal events (relative to average PA, ~2022):**
| Outcome | Run Value Above Average |
|---------|------------------------|
| Strikeout | -0.28 |
| Generic out (non-K) | -0.26 |
| Walk (uBB) | +0.33 |
| HBP | +0.35 |
| Single | +0.46 |
| Double | +0.78 |
| Triple | +1.12 |
| Home Run | +1.38 |
| GIDP | -0.85 |

### 6.5 CSW% Implementation

```python
def compute_csw(pitch_data: pd.DataFrame) -> pd.DataFrame:
    """Compute CSW% for each pitcher."""
    csw_events = {
        'called_strike', 'swinging_strike', 'swinging_strike_blocked',
        'foul_tip',  # only foul tips that result in strike 3
    }

    pitch_data['is_csw'] = pitch_data['pitch_call'].str.lower().isin(csw_events).astype(int)

    csw = pitch_data.groupby('pitcher_id').agg(
        csw_count=('is_csw', 'sum'),
        total_pitches=('is_csw', 'count'),
    ).reset_index()

    csw['csw_rate'] = csw['csw_count'] / csw['total_pitches']
    return csw
```

### 6.6 Chase Rate and Plate Discipline

```python
def compute_plate_discipline(pitch_data: pd.DataFrame) -> pd.DataFrame:
    """Compute swing decision metrics from pitch-level data."""
    df = pitch_data.copy()

    # Define zone (standard: plate_x within -0.83 to 0.83 ft,
    # plate_z within batter-specific zone from strike_zone column)
    df['in_zone'] = (
        (df['plate_x'].abs() <= 0.83) &
        (df['plate_z'] >= df['strike_zone_bottom']) &
        (df['plate_z'] <= df['strike_zone_top'])
    ).astype(int)
    # If using single strike_zone flag:
    # df['in_zone'] = df['strike_zone'].astype(int)

    # Define swing
    swing_calls = {'swinging_strike', 'foul', 'foul_tip', 'hit_into_play',
                   'swinging_strike_blocked', 'foul_bunt', 'missed_bunt'}
    df['is_swing'] = df['pitch_call'].str.lower().isin(swing_calls).astype(int)

    # Define contact
    contact_calls = {'foul', 'foul_tip', 'hit_into_play', 'foul_bunt'}
    df['is_contact'] = df['pitch_call'].str.lower().isin(contact_calls).astype(int)

    # Define whiff
    df['is_whiff'] = (
        df['is_swing'] & ~df['is_contact']
    ).astype(int)

    # Aggregate per batter
    metrics = df.groupby('batter_id').agg(
        # Chase rate: swings outside zone / pitches outside zone
        out_zone_pitches=('in_zone', lambda x: (x == 0).sum()),
        out_zone_swings=('in_zone', lambda x: ((x == 0) & (df.loc[x.index, 'is_swing'] == 1)).sum()),
        # Zone contact: contact in zone / swings in zone
        in_zone_swings=('in_zone', lambda x: ((x == 1) & (df.loc[x.index, 'is_swing'] == 1)).sum()),
        in_zone_contact=('in_zone', lambda x: ((x == 1) & (df.loc[x.index, 'is_contact'] == 1)).sum()),
        # Overall whiff rate
        total_swings=('is_swing', 'sum'),
        total_whiffs=('is_whiff', 'sum'),
        total_pitches=('is_swing', 'count'),
    ).reset_index()

    metrics['chase_rate'] = metrics['out_zone_swings'] / metrics['out_zone_pitches'].clip(lower=1)
    metrics['zone_contact_rate'] = metrics['in_zone_contact'] / metrics['in_zone_swings'].clip(lower=1)
    metrics['whiff_rate'] = metrics['total_whiffs'] / metrics['total_swings'].clip(lower=1)

    return metrics
```

### 6.7 Spray Angle from Hit Coordinates

```python
import numpy as np

def compute_spray_angle(hit_x, hit_y):
    """
    Convert hit coordinates to spray angle.
    Convention: 0 = straight center, positive = pull side, negative = opposite field
    hit_coordinate_x/y: Baseball Savant coordinate system (home plate = origin)
    """
    # Standard conversion -- adjust signs based on actual coordinate system
    angle_rad = np.arctan2(hit_x, hit_y)
    angle_deg = np.degrees(angle_rad)
    return angle_deg

def build_expected_hit_model(historical_bip: pd.DataFrame):
    """
    Build model to predict out probability from batted ball characteristics.
    Used for team fielding estimation.
    """
    from sklearn.neighbors import KNeighborsClassifier

    features = ['exit_velocity', 'launch_angle', 'spray_angle']
    X = historical_bip[features].dropna()
    y = historical_bip.loc[X.index, 'is_out'].astype(int)

    model = KNeighborsClassifier(n_neighbors=50, weights='distance')
    model.fit(X, y)
    return model
```

---

## 7. Prioritized Implementation Roadmap

### Phase 1: High-Impact, Low Complexity (Do First)

| Item | Expected Lift | Complexity | Data Ready |
|------|--------------|------------|------------|
| CSW% per pitcher | HIGH | LOW | YES |
| Barrel rate per batter | HIGH | LOW | YES (`is_barrel`) |
| Average exit velocity per batter | HIGH | LOW | YES |
| K% and BB% (pitch-level computation) | HIGH | LOW | YES |
| First-pitch strike % per pitcher | MODERATE | LOW | YES |
| Bat speed average per batter | MODERATE | LOW | YES |

### Phase 2: High-Impact, Medium Complexity

| Item | Expected Lift | Complexity | Data Ready |
|------|--------------|------------|------------|
| Chase rate + whiff rate per batter | HIGH | MEDIUM | YES |
| RE288 (count-aware run expectancy) | HIGH | MEDIUM | YES |
| Pitch-level run values | HIGH | MEDIUM | YES |
| xwOBA (KNN model) | MODERATE | MEDIUM | YES |
| Pitch velocity by type per pitcher | MODERATE | LOW-MED | YES |
| Release point consistency per pitcher | MODERATE | MEDIUM | YES |

### Phase 3: High-Impact, High Complexity

| Item | Expected Lift | Complexity | Data Ready |
|------|--------------|------------|------------|
| Stuff+ model (XGBoost) | VERY HIGH | HIGH | YES |
| Location+ model | HIGH | HIGH | YES |
| Pitch tunneling metrics | MODERATE | HIGH | YES |
| Team fielding model (hit coordinates) | LOW-MOD | MEDIUM | YES |

### Phase 4: Nice-to-Have

| Item | Expected Lift | Complexity | Data Ready |
|------|--------------|------------|------------|
| Pitching+ (combined model) | HIGH | VERY HIGH | YES |
| Sprint speed / baserunning | LOW | MEDIUM | NO (need separate data) |
| Individual fielder OAA | LOW | VERY HIGH | NO (need positioning) |
| Pitch sequencing model | MODERATE | VERY HIGH | YES |

---

## Key Recommendations

1. **Start with Phase 1 features immediately.** They require minimal code and directly map to columns we already have. CSW%, barrel rate, and average EV are among the most predictive Statcast metrics.

2. **Extend run_expectancy.py to RE288.** Adding count (balls, strikes) to the state features is straightforward and enables pitch-level credit assignment. This is the single highest-ROI change to the existing pipeline.

3. **Build a Stuff+ model as the centerpiece pitcher rating.** With 4.6M pitches and all the necessary Statcast features, we have ample data. Use XGBoost with ~15 features, targeting pitch-level run value. This will be far more predictive than any box-score-based pitcher metric.

4. **Use separate EWMA halflifes for process vs outcome metrics.** Process metrics (EV, barrel rate, Stuff+, chase rate) should use longer halflifes (more data), while outcome metrics (runs, ERA) should use shorter halflifes (recency matters more for noisy stats).

5. **Avoid redundant features.** The recommended non-redundant feature set has 9 batter features and 8 pitcher features -- enough signal without multicollinearity problems.

---

## Sources

- [Expected wOBA (xwOBA) Glossary - MLB.com](http://m.mlb.com/glossary/statcast/expected-woba)
- [Modelling xwOBA with KNN - Thomas Nestico](https://medium.com/@thomasjamesnestico/modelling-xwoba-with-knn-9b004e93861a)
- [xwOBA GitHub Implementation](https://github.com/tnestico/xwoba)
- [Stuff+, Location+, and Pitching+ Primer - FanGraphs](https://library.fangraphs.com/pitching/stuff-location-and-pitching-primer/)
- [PitchingBot Pitch Modeling Primer - FanGraphs](https://library.fangraphs.com/pitching/pitchingbot-pitch-modeling-primer/)
- [Introducing My Stuff+ Model - Adam Salorio](https://medium.com/@adamsalorio/introducing-my-stuff-model-2840f196cf01)
- [Revisiting Stuff+ - Driveline Baseball](https://www.drivelinebaseball.com/2024/05/revisiting-stuff-plus/)
- [Stuff+ Pitch Design - Driveline Baseball](https://www.drivelinebaseball.com/2021/12/what-is-stuff-quantifying-pitches-with-pitch-models/)
- [June 2024 Stuff Update - Bradley Greenberg](https://medium.com/@bradleyjg03/june-2024-stuff-update-30d0da845316)
- [Rethinking True Run Value of a Pitch - Driveline](https://www.drivelinebaseball.com/2021/09/rethinking-the-true-run-value-of-a-pitch-with-a-pitch-model/)
- [Pitch Type Linear Weights - FanGraphs](https://library.fangraphs.com/offense/pitch-type-linear-weights/)
- [CSW Rate Introduction - Pitcher List](https://pitcherlist.com/csw-rate-an-intro-to-an-important-new-metric/)
- [Quantifying Pitcher Deception - Towards Data Science](https://towardsdatascience.com/quantifying-pitcher-deception-7fb2288661c8/)
- [Pitch Tunneling Integration Approach - FantraxHQ](https://fantraxhq.com/introducing-tdr-an-integration-based-approach-to-pitch-tunneling/)
- [Outs Above Average - MLB.com](https://www.mlb.com/glossary/statcast/outs-above-average)
- [Sprint Speed - MLB.com](https://www.mlb.com/glossary/statcast/sprint-speed)
- [New Statcast Swing Metrics 2025 - MLB.com](https://www.mlb.com/news/new-statcast-swing-metrics-2025)
- [Bat Tracking Metrics Analysis - Bluebird Banter](https://www.bluebirdbanter.com/2025/2/18/24365555/a-look-at-statcasts-new-bat-tracking-metrics)
- [Sample Size Stabilization - FanGraphs](https://library.fangraphs.com/principles/sample-size/)
- [wOBA Primer - FanGraphs](https://library.fangraphs.com/offense/woba/)
- [Linear Weights - FanGraphs](https://library.fangraphs.com/principles/linear-weights/)
- [FanGraphs Guts! Tool](https://www.fangraphs.com/tools/guts)
- [RE24 - FanGraphs](https://library.fangraphs.com/misc/re24/)
- [WPA - FanGraphs](https://library.fangraphs.com/misc/wpa/)
- [Run Expectancy Matrix for 2020s - FanGraphs](https://blogs.fangraphs.com/the-run-expectancy-matrix-reloaded-for-the-2020s/)
- [Run Values by Pitch Count - TangoTiger](https://tangotiger.com/index.php/site/article/run-values-by-pitch-count)
- [Balls and Strikes Effects - Analyzing Baseball Data with R](https://beanumber.github.io/abdwr3e/06-pitchcount.html)
- [Runs Expectancy - Bayesball](https://bayesball.github.io/BLOG/Runs_Expectancy.html)
- [Using Statcast to Predict Future Results - FanGraphs Community](https://community.fangraphs.com/using-statcast-data-to-predict-future-results/)
- [Statcast Correlations - EvAnalytics](https://evanalytics.com/mlb/research/statcast-correlations)
- [Expected Outs Difference - Ben Wiener](https://blog.benwiener.com/baseball/2024/03/03/team-fielding.html)
- [Exploring Offensive Performance Methodology 2025 - Adam Salorio](https://adamsalorio.substack.com/p/exploring-key-metrics-and-methodology-2b7)
- [StuffPro and PitchPro - Baseball Prospectus](https://www.baseballprospectus.com/news/article/89245/stuffpro-pitchpro-introduction-new-pitch-metrics-bp/)
