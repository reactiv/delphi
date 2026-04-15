"""Grid search for optimal Elo parameters, measured by log-loss on 2023-2025."""
import numpy as np
import pandas as pd
from itertools import product
from sklearn.metrics import log_loss
import time

# Load games
games = pd.read_parquet("data/parsed/games.parquet")
games = games.sort_values("game_date").reset_index(drop=True)
print(f"Total games: {len(games)}")
print(f"Seasons: {sorted(games['season'].unique())}")
print(f"Games per season:")
print(games.groupby("season").size())

EVAL_SEASONS = {2023, 2024, 2025}


def run_elo(games_df, K, HOME_ADV, MEAN_REVERT, mov_a=2.2, mov_b=0.001, use_mov=True):
    """Run Elo computation, return log-loss on eval seasons."""
    elo_ratings = {}
    prev_season = None
    n = len(games_df)
    elo_probs = np.zeros(n)
    home_wins = games_df["home_win"].values
    seasons = games_df["season"].values
    home_ids = games_df["home_team_id"].values.astype(int)
    away_ids = games_df["away_team_id"].values.astype(int)
    run_diffs = games_df["run_diff"].values

    for i in range(n):
        season = seasons[i]
        if prev_season is not None and season != prev_season:
            for tid in elo_ratings:
                elo_ratings[tid] = 1500 + MEAN_REVERT * (elo_ratings[tid] - 1500)
        prev_season = season

        h_id = home_ids[i]
        a_id = away_ids[i]
        elo_h = elo_ratings.get(h_id, 1500.0)
        elo_a = elo_ratings.get(a_id, 1500.0)

        # Prediction
        exp_h = 1.0 / (1.0 + 10 ** ((elo_a - elo_h - HOME_ADV) / 400.0))
        elo_probs[i] = exp_h

        # Update
        actual_h = home_wins[i]
        rd = abs(run_diffs[i])

        if use_mov:
            mov_mult = np.log(max(rd, 1) + 1) * (mov_a / (mov_a + mov_b * abs(elo_h - elo_a)))
        else:
            mov_mult = 1.0

        elo_ratings[h_id] = elo_h + K * mov_mult * (actual_h - exp_h)
        elo_ratings[a_id] = elo_a + K * mov_mult * (exp_h - actual_h)

    # Evaluate on eval seasons only
    mask = np.isin(seasons, list(EVAL_SEASONS))
    y_true = home_wins[mask]
    y_prob = np.clip(elo_probs[mask], 1e-7, 1 - 1e-7)

    ll = log_loss(y_true, y_prob)
    acc = np.mean((y_prob >= 0.5) == y_true)
    return ll, acc


# ── Current defaults ──
print("\n=== Current defaults ===")
ll_default, acc_default = run_elo(games, K=5.0, HOME_ADV=24.0, MEAN_REVERT=0.6,
                                   mov_a=2.2, mov_b=0.001, use_mov=True)
print(f"  K=5.0, HOME_ADV=24.0, MEAN_REVERT=0.6, MOV(2.2, 0.001)")
print(f"  Log-loss: {ll_default:.6f}, Accuracy: {acc_default:.4f}")

# ── No-MOV baseline ──
print("\n=== No-MOV baseline (same K/HA/MR) ===")
ll_nomov, acc_nomov = run_elo(games, K=5.0, HOME_ADV=24.0, MEAN_REVERT=0.6, use_mov=False)
print(f"  Log-loss: {ll_nomov:.6f}, Accuracy: {acc_nomov:.4f}")


# ── Grid search: MOV-enabled ──
print("\n=== Grid Search (with MOV) ===")
K_vals = [2, 3, 4, 5, 6, 7, 8, 10, 12, 15]
HA_vals = [15, 18, 20, 22, 24, 26, 28, 30, 33, 35]
MR_vals = [0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8]
mov_a_vals = [1.5, 2.0, 2.2, 2.5, 3.0]
mov_b_vals = [0.0005, 0.001, 0.002, 0.004]

# Phase 1: Fix MOV params at default, search K/HA/MR
print(f"\nPhase 1: Search K/HA/MR (fix MOV defaults) — {len(K_vals)*len(HA_vals)*len(MR_vals)} combos")
t0 = time.time()
results_p1 = []
for K in K_vals:
    for HA in HA_vals:
        for MR in MR_vals:
            ll, acc = run_elo(games, K, HA, MR, mov_a=2.2, mov_b=0.001, use_mov=True)
            results_p1.append((K, HA, MR, ll, acc))

results_p1.sort(key=lambda x: x[3])
print(f"  Done in {time.time()-t0:.1f}s")
print(f"\n  Top 10:")
for K, HA, MR, ll, acc in results_p1[:10]:
    print(f"    K={K:5.1f}  HA={HA:5.1f}  MR={MR:.2f}  LL={ll:.6f}  Acc={acc:.4f}")

best_K, best_HA, best_MR = results_p1[0][0], results_p1[0][1], results_p1[0][2]

# Phase 2: Fine-tune MOV params with best K/HA/MR
print(f"\nPhase 2: Search MOV params with K={best_K}, HA={best_HA}, MR={best_MR}")
results_p2 = []
for ma in mov_a_vals:
    for mb in mov_b_vals:
        ll, acc = run_elo(games, best_K, best_HA, best_MR, mov_a=ma, mov_b=mb, use_mov=True)
        results_p2.append((ma, mb, ll, acc))

results_p2.sort(key=lambda x: x[2])
print(f"  Top 5:")
for ma, mb, ll, acc in results_p2[:5]:
    print(f"    mov_a={ma:.1f}  mov_b={mb:.4f}  LL={ll:.6f}  Acc={acc:.4f}")

best_mov_a, best_mov_b = results_p2[0][0], results_p2[0][1]

# Phase 3: No-MOV grid search for comparison
print(f"\nPhase 3: No-MOV grid search — {len(K_vals)*len(HA_vals)*len(MR_vals)} combos")
t0 = time.time()
results_nomov = []
for K in K_vals:
    for HA in HA_vals:
        for MR in MR_vals:
            ll, acc = run_elo(games, K, HA, MR, use_mov=False)
            results_nomov.append((K, HA, MR, ll, acc))

results_nomov.sort(key=lambda x: x[3])
print(f"  Done in {time.time()-t0:.1f}s")
print(f"\n  Top 10 (No-MOV):")
for K, HA, MR, ll, acc in results_nomov[:10]:
    print(f"    K={K:5.1f}  HA={HA:5.1f}  MR={MR:.2f}  LL={ll:.6f}  Acc={acc:.4f}")

# Phase 4: Fine grid around best MOV params
print(f"\n=== Phase 4: Fine grid around best ===")
best_ll_mov = results_p2[0][2]
best_ll_nomov = results_nomov[0][3]

if best_ll_mov < best_ll_nomov:
    print("MOV model is better — fine-tuning around MOV best")
    # Fine grid
    K_fine = np.arange(max(best_K-2, 1), best_K+3, 0.5)
    HA_fine = np.arange(max(best_HA-4, 10), best_HA+5, 1.0)
    MR_fine = np.arange(max(best_MR-0.1, 0.1), min(best_MR+0.15, 0.95), 0.025)

    print(f"  Fine grid: {len(K_fine)}x{len(HA_fine)}x{len(MR_fine)} = {len(K_fine)*len(HA_fine)*len(MR_fine)} combos")
    results_fine = []
    t0 = time.time()
    for K in K_fine:
        for HA in HA_fine:
            for MR in MR_fine:
                ll, acc = run_elo(games, K, HA, MR, mov_a=best_mov_a, mov_b=best_mov_b, use_mov=True)
                results_fine.append((K, HA, MR, ll, acc))
    results_fine.sort(key=lambda x: x[3])
    print(f"  Done in {time.time()-t0:.1f}s")
    print(f"\n  Top 10 (fine):")
    for K, HA, MR, ll, acc in results_fine[:10]:
        print(f"    K={K:5.1f}  HA={HA:5.1f}  MR={MR:.3f}  LL={ll:.6f}  Acc={acc:.4f}")

    final_K, final_HA, final_MR = results_fine[0][0], results_fine[0][1], results_fine[0][2]
    final_ll, final_acc = results_fine[0][3], results_fine[0][4]
    use_mov_final = True
    final_mov_a, final_mov_b = best_mov_a, best_mov_b
else:
    print("No-MOV model is better — fine-tuning around No-MOV best")
    bK, bHA, bMR = results_nomov[0][0], results_nomov[0][1], results_nomov[0][2]
    K_fine = np.arange(max(bK-2, 1), bK+3, 0.5)
    HA_fine = np.arange(max(bHA-4, 10), bHA+5, 1.0)
    MR_fine = np.arange(max(bMR-0.1, 0.1), min(bMR+0.15, 0.95), 0.025)

    print(f"  Fine grid: {len(K_fine)}x{len(HA_fine)}x{len(MR_fine)} = {len(K_fine)*len(HA_fine)*len(MR_fine)} combos")
    results_fine = []
    t0 = time.time()
    for K in K_fine:
        for HA in HA_fine:
            for MR in MR_fine:
                ll, acc = run_elo(games, K, HA, MR, use_mov=False)
                results_fine.append((K, HA, MR, ll, acc))
    results_fine.sort(key=lambda x: x[3])
    print(f"  Done in {time.time()-t0:.1f}s")
    print(f"\n  Top 10 (fine):")
    for K, HA, MR, ll, acc in results_fine[:10]:
        print(f"    K={K:5.1f}  HA={HA:5.1f}  MR={MR:.3f}  LL={ll:.6f}  Acc={acc:.4f}")

    final_K, final_HA, final_MR = results_fine[0][0], results_fine[0][1], results_fine[0][2]
    final_ll, final_acc = results_fine[0][3], results_fine[0][4]
    use_mov_final = False
    final_mov_a, final_mov_b = 2.2, 0.001

# Also fine-tune MOV a/b on the fine winner if MOV is used
if use_mov_final:
    print(f"\n=== Phase 5: Fine-tune MOV coefficients ===")
    ma_fine = np.arange(max(best_mov_a-0.5, 0.5), best_mov_a+0.6, 0.1)
    mb_fine = [0.0002, 0.0005, 0.001, 0.0015, 0.002, 0.003, 0.005]
    results_mov_fine = []
    for ma in ma_fine:
        for mb in mb_fine:
            ll, acc = run_elo(games, final_K, final_HA, final_MR, mov_a=ma, mov_b=mb, use_mov=True)
            results_mov_fine.append((ma, mb, ll, acc))
    results_mov_fine.sort(key=lambda x: x[2])
    print(f"  Top 5:")
    for ma, mb, ll, acc in results_mov_fine[:5]:
        print(f"    mov_a={ma:.2f}  mov_b={mb:.4f}  LL={ll:.6f}  Acc={acc:.4f}")
    final_mov_a, final_mov_b = results_mov_fine[0][0], results_mov_fine[0][1]
    final_ll, final_acc = results_mov_fine[0][2], results_mov_fine[0][3]

print("\n" + "="*60)
print("FINAL RESULTS")
print("="*60)
print(f"\nCurrent defaults:  LL={ll_default:.6f}  Acc={acc_default:.4f}")
print(f"  K=5.0, HOME_ADV=24.0, MEAN_REVERT=0.6, MOV(2.2, 0.001)")
print(f"\nOptimal params:    LL={final_ll:.6f}  Acc={final_acc:.4f}")
print(f"  K={final_K:.1f}, HOME_ADV={final_HA:.1f}, MEAN_REVERT={final_MR:.3f}")
if use_mov_final:
    print(f"  MOV(a={final_mov_a:.2f}, b={final_mov_b:.4f})")
else:
    print(f"  No MOV multiplier (simple W/L)")
print(f"\nImprovement: {ll_default - final_ll:.6f} log-loss ({(ll_default - final_ll)/ll_default*100:.2f}%)")
print(f"Best no-MOV:       LL={best_ll_nomov:.6f}")
print(f"Best MOV:          LL={best_ll_mov:.6f}")
