# Autoresearch Ideas — RE Multi-Season (CONVERGED)

## Final Result: AUC 0.5871 (up from 0.5687 baseline, +0.0184, +3.2%)
## 59 experiments, 12 keeps, 47 discards

## What worked (5 principles):
1. **New granularity** — per-pitch count-skill was the breakthrough (+52% of total gains)
2. **Robust loss** — CatBoost Huber loss handles fat-tailed run targets
3. **Reduce complexity** — simpler models generalize better with limited training data
4. **Careful extraction** — only tune signals already validated as real
5. **Ensemble averaging** — both CatBoost and LightGBM benefit from multi-seed averaging

## Session is FULLY converged
- 59 experiments total
- Diagnostic analysis confirms model is well-calibrated
- LightGBM early-stopping finds appropriate iteration counts per fold
- Prediction spread varies by fold (0.06-0.10 std) due to training set size
- Home advantage declining (pred ~0.54 vs actual ~0.52 in recent years) — calibration issue but doesn't affect AUC

## Why further gains are unlikely within current paradigm:
- No more untried granularities within state-value-delta (per-PA ✅, per-pitch ✅)
- All model complexity/regularization sweet spots found
- All aggregation strategies exhausted
- Ensemble averaging applied to both models
- Feature set is balanced (removing any feature hurts)

## Future ideas (require different scope):
- **Full ensemble evaluation** — measure RE improvement in context of other base models
- **WPA target** — fundamentally different V(state), major pipeline refactor
- **Cross-model features** — feed count-skill into other models (if diversity rules allow)
