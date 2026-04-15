#!/usr/bin/env python3
"""Optimize Elo structural parameters via gradient descent (PyTorch) — v2.

Focuses on the 7 parameters with NO strong prior (overlay coefficients,
EWMA alphas, RGS season regression). Game Score weights are
FIXED at Bill James values — 5 years of data can't improve on 50+ years
of baseball intuition.

Uses a proper train/val/test split:
  - For each test year Y: train on years < Y-1, val on Y-1, test on Y
  - Early stopping on val AUC (patience-based)
  - Best checkpoint selected by val AUC, evaluated on test

The Elo loop runs through ALL years chronologically (states must accumulate),
but only the loss mask determines which games contribute to training loss.

Usage:
    uv run scripts/elo_torch_tune_v2.py
    uv run scripts/elo_torch_tune_v2.py --epochs 300 --lr 0.01 --patience 30
"""
from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from mlb import config

# ── Fixed Game Score weights (Bill James — NOT optimized) ──
SP_GS_W = torch.tensor([47.4, 1.5, 1.0, -2.39, -2.39, -5.11], dtype=torch.float64)
BP_GS_W = torch.tensor([47.4, 1.5, 1.0, -2.39, -2.39, -5.11], dtype=torch.float64)

HOME_ADV = 20.0   # Fixed — insensitive in [20, 28] range
K = 6.0           # Fixed — team Elo trajectory is non-differentiable
SEASON_CARRY = 0.80  # Fixed — same reason (Elo stored as floats)


def _compute_gs(stats: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return weights[0] + (stats * weights[1:]).sum()


def _compute_bp_gs(stats: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    raw_gs = weights[0] + (stats * weights[1:]).sum()
    outs = stats[0]
    if outs > 0:
        return raw_gs * 9.0 / outs
    return torch.tensor(50.0, dtype=torch.float64)


def _mov_multiplier(elo_margin: float, run_diff: float) -> float:
    expected = (abs(elo_margin) ** 3 * 5.47e-08
                + abs(elo_margin) ** 2 * 8.96e-06
                + abs(elo_margin) * 2.45e-03 + 3.4)
    adjusted = ((abs(run_diff) + 1) ** 0.7) * 1.41
    return adjusted / expected if expected > 0 else 1.0


class EloParams(torch.nn.Module):
    """Learnable Elo structural parameters (weak-prior only).

    7 parameters total:
      - 3 EWMA alphas (sigmoid to keep in [0, 1])
      - 3 overlay coefficients (unconstrained)
      - rgs_season_regress (sigmoid to keep in [0, 1])

    K and season_carry are FIXED because team Elo is stored as plain floats
    (non-differentiable) — gradients can't flow through them.
    """

    def __init__(self):
        super().__init__()

        # EWMA alphas (logit-parameterized). Init from hand-tuned values.
        # sp_alpha=0.15 → logit ≈ -1.73
        self.sp_alpha_logit = torch.nn.Parameter(torch.tensor(-1.73, dtype=torch.float64))
        # team_sp_alpha=0.08 → logit ≈ -2.44
        self.team_sp_alpha_logit = torch.nn.Parameter(torch.tensor(-2.44, dtype=torch.float64))
        # bp_alpha=0.06 → logit ≈ -2.75
        self.bp_alpha_logit = torch.nn.Parameter(torch.tensor(-2.75, dtype=torch.float64))

        # Overlay coefficients (unconstrained)
        self.sp_coeff = torch.nn.Parameter(torch.tensor(3.5, dtype=torch.float64))
        self.bp_quality_coeff = torch.nn.Parameter(torch.tensor(0.75, dtype=torch.float64))
        self.bp_fatigue_coeff = torch.nn.Parameter(torch.tensor(-0.7, dtype=torch.float64))

        # RGS season regression (sigmoid-parameterized)
        # rgs_season_regress=0.40 → logit ≈ -0.405
        self.regress_logit = torch.nn.Parameter(torch.tensor(-0.405, dtype=torch.float64))

    @property
    def sp_alpha(self) -> torch.Tensor:
        return torch.sigmoid(self.sp_alpha_logit)

    @property
    def team_sp_alpha(self) -> torch.Tensor:
        return torch.sigmoid(self.team_sp_alpha_logit)

    @property
    def bp_alpha(self) -> torch.Tensor:
        return torch.sigmoid(self.bp_alpha_logit)

    @property
    def rgs_regress(self) -> torch.Tensor:
        return torch.sigmoid(self.regress_logit)


def run_elo(
    params: EloParams,
    games_data: list[dict],
    loss_mask: np.ndarray,
    eval_mask: np.ndarray | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Run Elo loop with differentiable structural parameters.

    Args:
        params: Learnable parameters
        games_data: List of per-game dicts (sorted chronologically)
        loss_mask: Which games contribute to training loss
        eval_mask: Which games to collect for evaluation (optional)

    Returns:
        (train_probs, train_targets, eval_probs, eval_targets)
    """
    sp_alpha = params.sp_alpha
    team_sp_alpha = params.team_sp_alpha
    bp_alpha = params.bp_alpha
    rgs_regress = params.rgs_regress

    elo: dict[int, float] = {}
    pitcher_rgs: dict[int, torch.Tensor] = {}
    team_rgs: dict[int, torch.Tensor] = {}
    team_bp_rgs: dict[int, torch.Tensor] = {}
    sp_default = torch.tensor(45.0, dtype=torch.float64)
    prev_season = None

    train_probs, train_targets = [], []
    eval_probs, eval_targets = [], []

    for i, g in enumerate(games_data):
        yr = g["season"]

        # Season reset — differentiable through season_carry and rgs_regress
        if prev_season is not None and yr != prev_season:
            for t in elo:
                elo[t] = elo[t] * SEASON_CARRY + 1500 * (1 - SEASON_CARRY)
            new_pitcher_rgs = {}
            for p, v in pitcher_rgs.items():
                new_pitcher_rgs[p] = 50.0 + (1 - rgs_regress) * (v - 50.0)
            pitcher_rgs = new_pitcher_rgs
            new_team_rgs = {}
            for t, v in team_rgs.items():
                new_team_rgs[t] = 50.0 + (1 - rgs_regress) * (v - 50.0)
            team_rgs = new_team_rgs
            new_bp_rgs = {}
            for t, v in team_bp_rgs.items():
                new_bp_rgs[t] = 50.0 + (1 - rgs_regress) * (v - 50.0)
            team_bp_rgs = new_bp_rgs
        prev_season = yr

        h_id, a_id = g["home_team_id"], g["away_team_id"]
        elo_h = elo.get(h_id, 1500.0)
        elo_a = elo.get(a_id, 1500.0)

        margin_team = elo_h + HOME_ADV - elo_a

        # SP overlay (differentiable through coeff + alphas)
        sp_adj = torch.tensor(0.0, dtype=torch.float64)
        h_sp, a_sp = g["home_sp"], g["away_sp"]
        if h_sp is not None and a_sp is not None:
            h_rgs = pitcher_rgs.get(h_sp, sp_default)
            a_rgs = pitcher_rgs.get(a_sp, sp_default)
            h_team_rgs = team_rgs.get(h_id, torch.tensor(50.0, dtype=torch.float64))
            a_team_rgs = team_rgs.get(a_id, torch.tensor(50.0, dtype=torch.float64))
            sp_adj = params.sp_coeff * ((h_rgs - h_team_rgs) - (a_rgs - a_team_rgs))

        # BP quality overlay
        h_bp = team_bp_rgs.get(h_id, torch.tensor(50.0, dtype=torch.float64))
        a_bp = team_bp_rgs.get(a_id, torch.tensor(50.0, dtype=torch.float64))
        bp_adj = params.bp_quality_coeff * ((h_bp - 50.0) - (a_bp - 50.0))

        # BP fatigue overlay
        fat_diff = g["home_bp_fatigue"] - g["away_bp_fatigue"]
        bp_adj = bp_adj + params.bp_fatigue_coeff * fat_diff

        # Win probability
        total_margin = margin_team + sp_adj + bp_adj
        prob = torch.sigmoid(total_margin * np.log(10) / 400.0)

        if g["home_win"] is not None:
            if loss_mask[i]:
                train_probs.append(prob)
                train_targets.append(g["home_win"])
            if eval_mask is not None and eval_mask[i]:
                eval_probs.append(prob)
                eval_targets.append(g["home_win"])

        # ── Update team Elo (FIXED, non-differentiable) ──
        actual = g["home_win"] if g["home_win"] is not None else 0.5
        prob_team = 1 / (1 + 10 ** (-margin_team / 400))
        rd = g["run_diff_abs"]
        mov_mult = _mov_multiplier(margin_team, rd)
        delta = K * mov_mult * (actual - prob_team)
        elo[h_id] = elo_h + delta
        elo[a_id] = elo_a - delta

        # ── Update pitcher rGS (differentiable through alphas) ──
        if h_sp is not None and g["hsp_stats"] is not None:
            gs = _compute_gs(g["hsp_stats"], SP_GS_W)
            if h_sp in pitcher_rgs:
                pitcher_rgs[h_sp] = (1 - sp_alpha) * pitcher_rgs[h_sp] + sp_alpha * gs
            else:
                pitcher_rgs[h_sp] = 0.5 * sp_default + 0.5 * gs
            if h_id in team_rgs:
                team_rgs[h_id] = (1 - team_sp_alpha) * team_rgs[h_id] + team_sp_alpha * gs
            else:
                team_rgs[h_id] = gs

        if a_sp is not None and g["asp_stats"] is not None:
            gs = _compute_gs(g["asp_stats"], SP_GS_W)
            if a_sp in pitcher_rgs:
                pitcher_rgs[a_sp] = (1 - sp_alpha) * pitcher_rgs[a_sp] + sp_alpha * gs
            else:
                pitcher_rgs[a_sp] = 0.5 * sp_default + 0.5 * gs
            if a_id in team_rgs:
                team_rgs[a_id] = (1 - team_sp_alpha) * team_rgs[a_id] + team_sp_alpha * gs
            else:
                team_rgs[a_id] = gs

        # ── Update bullpen rGS ──
        if g["hrp_stats"] is not None:
            bp_gs = _compute_bp_gs(g["hrp_stats"], BP_GS_W)
            if h_id in team_bp_rgs:
                team_bp_rgs[h_id] = (1 - bp_alpha) * team_bp_rgs[h_id] + bp_alpha * bp_gs
            else:
                team_bp_rgs[h_id] = bp_gs

        if g["arp_stats"] is not None:
            bp_gs = _compute_bp_gs(g["arp_stats"], BP_GS_W)
            if a_id in team_bp_rgs:
                team_bp_rgs[a_id] = (1 - bp_alpha) * team_bp_rgs[a_id] + bp_alpha * bp_gs
            else:
                team_bp_rgs[a_id] = bp_gs

    train_p = torch.stack(train_probs) if train_probs else torch.tensor([], dtype=torch.float64)
    train_t = torch.tensor(train_targets, dtype=torch.float64) if train_targets else torch.tensor([], dtype=torch.float64)
    eval_p = torch.stack(eval_probs) if eval_probs else None
    eval_t = torch.tensor(eval_targets, dtype=torch.float64) if eval_targets else None
    return train_p, train_t, eval_p, eval_t


# ── Data extraction (reused from v1) ──

def extract_game_stats(games: pd.DataFrame, pa: pd.DataFrame) -> pd.DataFrame:
    """Extract per-game pitcher stats for SP and bullpen."""
    first_pa = pa[pa["inning"] == 1].sort_values(["game_id", "half_inning", "pa_number"])
    starters = first_pa.groupby(["game_id", "half_inning"]).first()["pitcher_id"].reset_index()
    starters = starters.pivot(index="game_id", columns="half_inning", values="pitcher_id")
    starters = starters.rename(columns={"top": "home_sp", "bottom": "away_sp"})
    games = games.merge(starters, on="game_id", how="left")

    hit_results = {"Single", "Double", "Triple", "Home Run"}
    out_results = {"Strikeout", "Lineout", "Flyout", "Groundout", "Pop Out",
                   "GIDP", "Double Play", "Forceout", "Sac Fly", "Sac Bunt",
                   "Fielders Choice", "Fielders Choice Out", "Bunt Groundout",
                   "Bunt Pop Out", "Bunt Lineout", "Field Out", "Batter Out",
                   "Double Play", "Triple Play", "Strikeout Double Play",
                   "Sac Bunt Double Play", "Sac Fly Double Play", "Runner Double Play"}

    pa = pa.copy()
    pa["is_out"] = pa["result"].isin(out_results).astype(int)
    pa["is_k"] = pa["result"].str.startswith("Strikeout").astype(int)
    pa["is_bb"] = pa["result"].isin({"Walk", "Intent Walk", "Hit By Pitch"}).astype(int)
    pa["is_hit"] = pa["result"].isin(hit_results).astype(int)
    pa["is_hr"] = (pa["result"] == "Home Run").astype(int)

    sp_lookup = games[["game_id", "home_sp", "away_sp"]].dropna(subset=["home_sp", "away_sp"])
    pa_with_sp = pa.merge(sp_lookup, on="game_id")

    pa_with_sp["is_home_sp"] = ((pa_with_sp["half_inning"] == "top") &
                                 (pa_with_sp["pitcher_id"] == pa_with_sp["home_sp"]))
    pa_with_sp["is_away_sp"] = ((pa_with_sp["half_inning"] == "bottom") &
                                 (pa_with_sp["pitcher_id"] == pa_with_sp["away_sp"]))
    pa_with_sp["is_home_rp"] = ((pa_with_sp["half_inning"] == "top") &
                                 (pa_with_sp["pitcher_id"] != pa_with_sp["home_sp"]))
    pa_with_sp["is_away_rp"] = ((pa_with_sp["half_inning"] == "bottom") &
                                 (pa_with_sp["pitcher_id"] != pa_with_sp["away_sp"]))

    stat_cols = ["is_out", "is_k", "is_bb", "is_hit", "is_hr", "num_pitches"]

    def _agg_stats(mask, prefix):
        subset = pa_with_sp[mask].groupby("game_id")[stat_cols].sum().reset_index()
        subset.columns = ["game_id"] + [f"{prefix}_{c}" for c in stat_cols]
        return subset

    home_sp = _agg_stats(pa_with_sp["is_home_sp"], "hsp")
    away_sp = _agg_stats(pa_with_sp["is_away_sp"], "asp")
    home_rp = _agg_stats(pa_with_sp["is_home_rp"], "hrp")
    away_rp = _agg_stats(pa_with_sp["is_away_rp"], "arp")

    for df in [home_sp, away_sp, home_rp, away_rp]:
        games = games.merge(df, on="game_id", how="left")

    bp_outs_h = pa_with_sp[pa_with_sp["is_home_rp"]].groupby("game_id")["is_out"].sum()
    bp_outs_a = pa_with_sp[pa_with_sp["is_away_rp"]].groupby("game_id")["is_out"].sum()

    games = games.sort_values("game_date")
    team_recent: dict[int, list[tuple]] = {}
    h_fat, a_fat = [], []
    for _, row in games.iterrows():
        gid, gd = row["game_id"], row["game_date"]
        h_id, a_id = int(row["home_team_id"]), int(row["away_team_id"])
        for tid, fat_list in [(h_id, h_fat), (a_id, a_fat)]:
            recent = team_recent.get(tid, [])
            total = sum(o for d, o in recent if 0 < (gd - d).days <= 3)
            fat_list.append(total)
            outs = bp_outs_h.get(gid, 0) if tid == h_id else bp_outs_a.get(gid, 0)
            recent.append((gd, float(outs)))
            team_recent[tid] = [(d, o) for d, o in recent if (gd - d).days <= 5]

    games["home_bp_fatigue"] = h_fat
    games["away_bp_fatigue"] = a_fat
    return games


def prepare_game_data(games: pd.DataFrame) -> list[dict]:
    """Convert games DataFrame to list of dicts with torch tensors."""
    stat_cols_sp = ["is_out", "is_k", "is_bb", "is_hit", "is_hr"]
    data = []

    for _, row in games.iterrows():
        d = {
            "season": row["season"],
            "home_team_id": int(row["home_team_id"]),
            "away_team_id": int(row["away_team_id"]),
            "home_win": float(row["home_win"]) if pd.notna(row["home_win"]) else None,
            "run_diff_abs": abs(row["run_diff"]) if pd.notna(row["run_diff"]) else 0,
            "season_type": row["season_type"],
            "home_bp_fatigue": float(row.get("home_bp_fatigue", 0)),
            "away_bp_fatigue": float(row.get("away_bp_fatigue", 0)),
        }

        h_sp = row.get("home_sp")
        a_sp = row.get("away_sp")
        d["home_sp"] = int(h_sp) if pd.notna(h_sp) else None
        d["away_sp"] = int(a_sp) if pd.notna(a_sp) else None

        for prefix, key in [("hsp", "hsp_stats"), ("asp", "asp_stats"),
                            ("hrp", "hrp_stats"), ("arp", "arp_stats")]:
            cols = [f"{prefix}_{c}" for c in stat_cols_sp]
            if all(c in row.index and pd.notna(row[c]) for c in cols):
                d[key] = torch.tensor([float(row[c]) for c in cols], dtype=torch.float64)
            else:
                d[key] = None

        data.append(d)
    return data


def _build_masks(game_data: list[dict], train_seasons: set[int],
                 val_season: int, test_season: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build boolean masks for train/val/test from season assignments.

    Only regular-season games with known outcomes are included.
    """
    train_mask = np.array([
        g["season"] in train_seasons
        and g["season_type"] == "regular"
        and g["home_win"] is not None
        for g in game_data
    ])
    val_mask = np.array([
        g["season"] == val_season
        and g["season_type"] == "regular"
        and g["home_win"] is not None
        for g in game_data
    ])
    test_mask = np.array([
        g["season"] == test_season
        and g["season_type"] == "regular"
        and g["home_win"] is not None
        for g in game_data
    ])
    return train_mask, val_mask, test_mask


def train_fold(
    game_data: list[dict],
    train_seasons: set[int],
    val_season: int,
    test_season: int,
    epochs: int,
    lr: float,
    patience: int,
) -> dict:
    """Train one fold: optimize on train, early-stop on val, report test."""
    train_mask, val_mask, test_mask = _build_masks(
        game_data, train_seasons, val_season, test_season)

    n_train = train_mask.sum()
    n_val = val_mask.sum()
    n_test = test_mask.sum()
    print(f"\n  Train: {n_train} games ({sorted(train_seasons)})")
    print(f"  Val:   {n_val} games ({val_season})")
    print(f"  Test:  {n_test} games ({test_season})")

    model = EloParams()
    model.double()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_auc = 0.0
    best_state = None
    best_epoch = 0
    no_improve = 0

    for epoch in range(epochs):
        optimizer.zero_grad()
        train_p, train_t, val_p, val_t = run_elo(
            model, game_data, loss_mask=train_mask, eval_mask=val_mask)

        if len(train_p) == 0:
            print("  WARNING: no training games — skipping fold")
            return {"test_auc": None, "val_auc": None, "best_epoch": 0}

        loss = F.binary_cross_entropy(train_p, train_t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        scheduler.step()

        # Evaluate on val
        with torch.no_grad():
            if val_p is not None and len(val_p) > 0:
                val_auc = roc_auc_score(val_t.numpy(), val_p.detach().numpy())
                train_auc = roc_auc_score(train_t.detach().numpy(), train_p.detach().numpy())
            else:
                val_auc = 0.0
                train_auc = 0.0

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_epoch = epoch + 1
            no_improve = 0
        else:
            no_improve += 1

        if (epoch + 1) % 25 == 0 or epoch == 0:
            print(f"    Epoch {epoch+1:>4}: train={train_auc:.4f}  val={val_auc:.4f}  "
                  f"best_val={best_val_auc:.4f}@{best_epoch}  lr={scheduler.get_last_lr()[0]:.5f}")

        if no_improve >= patience:
            print(f"    Early stop at epoch {epoch+1} (patience={patience}, best@{best_epoch})")
            break

    # Load best val checkpoint and evaluate on test
    model.load_state_dict(best_state)

    with torch.no_grad():
        _, _, test_p, test_t = run_elo(
            model, game_data, loss_mask=np.zeros(len(game_data), dtype=bool), eval_mask=test_mask)

        test_auc = roc_auc_score(test_t.numpy(), test_p.numpy()) if test_p is not None else None

        # Also get val AUC at best checkpoint
        _, _, val_p, val_t = run_elo(
            model, game_data, loss_mask=np.zeros(len(game_data), dtype=bool), eval_mask=val_mask)
        val_auc_final = roc_auc_score(val_t.numpy(), val_p.numpy()) if val_p is not None else None

    print(f"\n  Best checkpoint @ epoch {best_epoch}:")
    print(f"    Val AUC:  {val_auc_final:.4f}")
    print(f"    Test AUC: {test_auc:.4f}")
    _print_params(model)

    return {
        "test_auc": test_auc,
        "val_auc": val_auc_final,
        "best_epoch": best_epoch,
        "params": {k: v.clone() for k, v in model.state_dict().items()},
    }


def _print_params(model: EloParams):
    print(f"    SP alpha:        {model.sp_alpha.item():.4f}  (init 0.1500)")
    print(f"    Team SP alpha:   {model.team_sp_alpha.item():.4f}  (init 0.0800)")
    print(f"    BP alpha:        {model.bp_alpha.item():.4f}  (init 0.0600)")
    print(f"    SP coeff:        {model.sp_coeff.item():.3f}  (init 3.500)")
    print(f"    BP qual coeff:   {model.bp_quality_coeff.item():.3f}  (init 0.750)")
    print(f"    BP fat coeff:    {model.bp_fatigue_coeff.item():.3f}  (init -0.700)")
    print(f"    RGS regress:     {model.rgs_regress.item():.4f}  (init 0.4000)")


def main():
    parser = argparse.ArgumentParser(description="Elo structural param optimization (v2)")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--patience", type=int, default=40,
                        help="Early stopping patience (epochs without val improvement)")
    args = parser.parse_args()

    print("Loading data...")
    games = pd.read_parquet(config.PARSED_DIR / "games.parquet")
    games["game_date"] = pd.to_datetime(games["game_date"])
    pa_files = sorted(config.PARSED_DIR.glob("plate_appearances_*.parquet"))
    pa = pd.concat([pd.read_parquet(f) for f in pa_files], ignore_index=True)

    print("Extracting per-game stats...")
    games = extract_game_stats(games, pa)
    games = games.sort_values("game_date")

    print("Preparing tensors...")
    game_data = prepare_game_data(games)
    seasons = sorted({g["season"] for g in game_data})
    print(f"  {len(game_data)} total games across seasons {seasons}")

    # ── Evaluate hand-tuned baseline ──
    print("\n" + "=" * 60)
    print("HAND-TUNED BASELINE (no optimization)")
    print("=" * 60)
    baseline_model = EloParams()
    baseline_model.double()
    for yr in seasons:
        yr_mask = np.array([
            g["season"] == yr and g["season_type"] == "regular" and g["home_win"] is not None
            for g in game_data
        ])
        if yr_mask.sum() > 100:
            with torch.no_grad():
                _, _, p, t = run_elo(
                    baseline_model, game_data,
                    loss_mask=np.zeros(len(game_data), dtype=bool),
                    eval_mask=yr_mask)
                if p is not None:
                    auc = roc_auc_score(t.numpy(), p.numpy())
                    print(f"  {yr}: AUC={auc:.4f} ({yr_mask.sum()} games)")

    # ── Rolling train/val/test folds ──
    # Fold structure: train on years < val, val on val_year, test on test_year
    folds = []
    for test_yr in seasons:
        val_yr = test_yr - 1
        if val_yr not in seasons:
            continue
        train_yrs = {y for y in seasons if y < val_yr}
        if not train_yrs:
            continue
        folds.append((train_yrs, val_yr, test_yr))

    print(f"\n{'=' * 60}")
    print(f"TORCH OPTIMIZATION ({len(folds)} folds, {args.epochs} max epochs, "
          f"patience={args.patience})")
    print(f"{'=' * 60}")
    print(f"  7 learnable params: 3 alphas, 3 overlay coeffs, RGS regress")
    print(f"  Fixed: K={K}, season_carry={SEASON_CARRY}, HOME_ADV={HOME_ADV}")
    print(f"  GS weights: FIXED at Bill James")

    results = []
    for train_yrs, val_yr, test_yr in folds:
        print(f"\n--- Fold: test={test_yr}, val={val_yr}, train={sorted(train_yrs)} ---")
        result = train_fold(
            game_data, train_yrs, val_yr, test_yr,
            epochs=args.epochs, lr=args.lr, patience=args.patience)
        result["test_year"] = test_yr
        result["val_year"] = val_yr
        results.append(result)

    # ── Summary ──
    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print(f"{'=' * 60}")
    print(f"{'Test Year':>10} {'Val AUC':>10} {'Test AUC':>10} {'Best Epoch':>12}")
    print("-" * 45)
    test_aucs = []
    for r in results:
        v = f"{r['val_auc']:.4f}" if r['val_auc'] else "N/A"
        t = f"{r['test_auc']:.4f}" if r['test_auc'] else "N/A"
        print(f"{r['test_year']:>10} {v:>10} {t:>10} {r['best_epoch']:>12}")
        if r['test_auc'] is not None:
            test_aucs.append(r['test_auc'])

    if test_aucs:
        mean_test = np.mean(test_aucs)
        print(f"\n  Mean test AUC: {mean_test:.4f}")
        print(f"  Hand-tuned:    0.5992")
        print(f"  Delta:         {mean_test - 0.5992:+.4f}")


if __name__ == "__main__":
    main()
