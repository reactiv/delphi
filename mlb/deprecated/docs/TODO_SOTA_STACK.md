# SOTA Stack Implementation TODO

Ranked by low-hanging fruit first (effort vs impact). Each item includes
diagnostic checks to verify correctness before wiring into the ensemble.

---

## 1. xwOBA Model (Expected Contact Quality) ✅ DONE
**Effort: LOW | Data: Ready | Layer: Per-ball expected value**
**Module: `xwoba_model.py`**

Train XGBoost on exit_velocity + launch_angle (+ bat_speed) to predict
wOBA-weighted outcome per batted ball. We already have all columns.

### Diagnostics — RESULTS
- [x] xwOBA vs API xBA correlation: **r=0.958** (excellent agreement)
- [x] Top xwOBA batters: Aaron Judge, Mike Trout, Shohei Ohtani, Yordan Alvarez,
      Giancarlo Stanton, Bryce Harper — all elite sluggers ✓
- [x] Training R²=0.40 (reasonable for individual batted balls)
- [x] Year-to-year stability: xwOBA R²=0.116 vs actual wOBA R²=0.032
      → xwOBA is **3.6x more stable** ✓
- [x] Feature importance: launch_angle 53.5%, exit_velocity 45.7%, bat_speed 0.8%
- [x] Meta-learner coefficient: +0.046 (positive ensemble contribution)

---

## 2. Pitch Command Model (xCTRL-lite) ✅ DONE
**Effort: MEDIUM-LOW | Data: Ready (plate_x, plate_z) | Layer: Intent/execution**
**Module: `pitch_command.py`**

For each pitcher × pitch_type × count bucket, compute the centroid location
(mean plate_x, plate_z). Command error = distance from centroid per pitch.
Also compute edge% (pitches on the zone border).

### Diagnostics — RESULTS
- [x] Top command: Trevor Williams, Michael Pineda, Bailey Ober — known command pitchers ✓
- [x] Worst command: Dillon Maples, Rex Brothers, Jace Fry — known wild relievers ✓
- [x] Command error vs BB rate: **r=0.565** (strong positive — wild pitchers walk more) ✓
- [x] Edge% vs K-rate: r=-0.119 (slightly negative — makes sense: K pitchers
      overpower rather than paint corners)
- [x] Year-to-year command stability: **R²=0.234** (stable process metric) ✓
- [x] Produces 12 features (4 metrics × home/away/diff)

---

## 3. Pitch Sequence Features (Tactical Predictability) ✅ DONE
**Effort: MEDIUM | Data: Ready | Layer: Sequence context**
**Module: `pitch_sequence.py`**

Pitch mix entropy, tunneling distance between consecutive pitches, transition
matrix entropy, count-conditional pitch selection.

### Diagnostics — RESULTS
- [x] Highest entropy: Edward Cabrera, Shane McClanahan, Lance McCullers Jr. — known multi-pitch ✓
- [x] Lowest entropy: Alex Colome (99% FB!), Jose Alvarado (98% FB), Tim Hill,
      Kenley Jansen — known single-pitch relievers ✓
- [x] Best tunneling: Jake Odorizzi, Lance Lynn, Kyle Hendricks, Marcus Stroman
      — known deception/movement pitchers (not power arms) ✓
- [x] FB% by count: 3-0 = 94.5% FB, 0-2 = 46.1% FB — **perfect baseball pattern** ✓
- [x] Entropy vs FB%: **r=-0.618** (diverse pitchers use less fastball) ✓
- [x] Year-to-year pitch mix entropy: **R²=0.657** (very stable repertoire metric) ✓
- [x] Produces 15 features (5 metrics × home/away/diff)

---

## 4. Stuff+ Arsenal Context Upgrade
**Effort: MEDIUM | Data: Ready | Layer: Enhanced expected value**

Current Stuff+ treats each pitch independently. Upgrade to include:
- Pitch type (a 95mph sinker ≠ 95mph four-seam)
- Arsenal diversity bonus (more pitch types = harder to sit on one)
- Velocity spread within arsenal

### Diagnostics
- [ ] Arsenal-aware Stuff+ should improve pitch-level R² over current model
- [ ] Pitchers with diverse arsenals (6+ types) should get a boost
- [ ] Pitch-type-specific ratings should make sense: sliders rated by sweep,
      changeups by velo differential and fade
- [ ] Year-to-year stability should improve (arsenal context is more stable
      than single-pitch physics)

---

## 5. Hierarchical Bayesian Player Ratings ✅ DONE
**Effort: HIGH | Data: Ready | Layer: Stable matchup ratings**
**Module: `hierarchical_bayes.py`**

Empirical Bayes shrinkage (James-Stein) + Ridge regression matchup model
(batter + pitcher + handedness interaction). No MCMC needed.

### Diagnostics — RESULTS
- [x] Shrinkage scales with PA: 10-50 PA → 24% retained, 400-700 PA → 87% retained ✓
- [x] Year-to-year R²: raw=0.097 → shrunk=0.125 → Ridge=0.133 — **+28% improvement** ✓
      Shrinkage beats raw in ALL 6 season pairs tested
- [x] Top batters: Aaron Judge, Shohei Ohtani, Juan Soto, Ronald Acuna Jr. ✓
- [x] Bottom batters: weak-hitting catchers/utility players ✓
- [x] Low-PA players correctly pulled to mean (Greg Allen: 14 PA, -0.051→0.239) ✓
- [x] Platoon effect: +0.016 wOBA for opposite-hand, stable across 3 years ✓
- [x] Ridge matchup model captures batter + pitcher + handedness jointly

---

## Implementation Status

```
1. xwOBA          ✅ DONE — xwoba_model.py (r=0.958 vs API, Judge/Trout/Ohtani at top)
2. Pitch command   ✅ DONE — pitch_command.py (r=0.565 with BB rate, R²=0.234 YoY)
3. Sequences       ✅ DONE — pitch_sequence.py (R²=0.657 YoY entropy, FB% by count validated)
4. Integration     ✅ DONE — denoise at source: HB→re_model, cmd+seq+stuff→sp_model, xwOBA→advanced
5. Stuff+ upgrade  ✅ DONE — pitch_type_enc is #1 feature, arsenal_size #5; AUC 0.5905→0.5914
6. Hierarchical    ✅ DONE — hierarchical_bayes.py (+28% YoY R² over raw, Ridge matchup model)
```

---

## Integration Learnings & Next Steps

### Problem: new features as standalone base models hurt the ensemble

First attempt gave each new module its own LightGBM base model. Results:
- `xwoba` standalone AUC: 0.515, meta coeff: +0.046
- `pitch_intel` standalone AUC: 0.524, meta coeff: +0.020
- **Full walkforward: LL=0.6809, AUC=0.5824** (was LL=0.6797, AUC=0.587)
- Worse overall: too many weak models dilute the meta-learner signal

### Better: combine into a single pitch_analytics model

Combined SP + Stuff+ + xwOBA + command + sequence → 75 features in one model:
- `pitch_analytics` standalone AUC: 0.5524 (much stronger than individual models)
- Meta coeff: +0.029
- **2024 fold: LL=0.6787, AUC=0.5935** (encouraging, needs full eval)

### Resolution: Denoise at the source ✅

Option A won. New signals folded into existing strong models, not standalone:

- **re_model** += hierarchical Bayes shrunk ratings (6 cols)
  → AUC improved, meta coeff doubled from ~0.11 to 0.16-0.21
- **sp_model** += command + sequence + Stuff+ (30 cols)
  → AUC improved ~+0.01, process+deception+physics alongside outcomes
- **advanced** += xwOBA features (6 cols)
  → xwOBA luck residual as regression signal

Removed standalone stuff_plus and pitch_analytics base models.
Went from 10 base models → 8 (cleaner meta-learner signal).

### Full 5-fold results

| Metric        | Old Baseline | Denoised Integration | Change     |
|---------------|-------------|---------------------|------------|
| Weighted LL   | 0.6797      | **0.6785**          | -0.0012 ✓  |
| Weighted AUC  | 0.5870      | **0.5899**          | +0.0029 ✓  |

Improved in 4/5 folds. Biggest gain: 2022 (+0.017 AUC).

### Key insight

These models are **denoising layers**, not independent predictors. They make
existing signals more accurate:
- xwOBA strips BABIP luck from batting stats
- Command separates pitcher skill from outcome variance
- Hierarchical Bayes strips small-sample noise from player ratings
- Sequence entropy captures tactical info orthogonal to stuff quality

The right architecture is inline signal processing, not competing base models.
