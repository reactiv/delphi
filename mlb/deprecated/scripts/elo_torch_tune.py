#!/usr/bin/env python3
"""Optimize Elo overlay weights via gradient descent (PyTorch).

The team Elo trajectory is FIXED (non-differentiable). We only optimize
the overlay parameters: Game Score weights, EWMA alphas, and overlay
coefficients for SP and bullpen adjustments.

The Elo loop is unrolled like an RNN — each game's pitcher/bullpen state
depends on all prior games through EWMA chains, and autograd backprops
through the full sequence.

Performance (~3.4s/epoch, ~2GB RAM, 15 learnable parameters):
  In-sample:  AUC 0.5982 → 0.6006 (+0.0024) after 150 epochs
  CV (LOYO):  Mean AUC 0.5989 — no meaningful gain over hand-tuned 0.5992
  Verdict:    Bill James GS weights are near-optimal; directional insights
              (Ks worth 2x, walks 50% worse) but doesn't generalize OOS.

Usage:
    uv run scripts/elo_torch_tune.py
    uv run scripts/elo_torch_tune.py --epochs 200 --lr 0.01
    uv run scripts/elo_torch_tune.py --venue-hfa --venue-l2 0.001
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

# ── Fixed Elo parameters (not optimized) ──
K = 6.0
HOME_ADV = 20.0
SEASON_CARRY = 0.80
RGS_SEASON_REGRESS = 0.4


def _mov_multiplier(elo_margin: float, run_diff: float) -> float:
    expected = (abs(elo_margin)**3 * 5.47e-08
                + abs(elo_margin)**2 * 8.96e-06
                + abs(elo_margin) * 2.45e-03 + 3.4)
    adjusted = ((abs(run_diff) + 1) ** 0.7) * 1.41
    return adjusted / expected if expected > 0 else 1.0


def extract_game_stats(games: pd.DataFrame, pa: pd.DataFrame) -> pd.DataFrame:
    """Extract per-game pitcher stats for SP and bullpen.

    Returns games with columns:
      home_sp_stats / away_sp_stats: [outs, Ks, BBs, hits, HRs, pitches]
      home_bp_stats / away_bp_stats: [outs, Ks, BBs, hits, HRs, pitches]
      home_bp_fatigue / away_bp_fatigue: reliever outs in last 3 days
    """
    # Identify starters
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

    # Map PA to SP/RP
    sp_lookup = games[["game_id", "home_sp", "away_sp"]].dropna(subset=["home_sp", "away_sp"])
    pa_with_sp = pa.merge(sp_lookup, on="game_id")

    # Home SP pitches to top half, away SP to bottom half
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

    # Bullpen fatigue (precompute — not differentiable, just an input)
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


class EloOverlay(torch.nn.Module):
    """Learnable Elo overlay parameters.

    Optimizes Game Score weights, EWMA alphas, overlay coefficients,
    and per-venue home field advantage offsets.
    Team Elo trajectory is fixed and passed in as input.
    """

    def __init__(self, venue_list: list[str] | None = None):
        super().__init__()

        # SP Game Score: GS = w[0] + w[1]*outs + w[2]*Ks + w[3]*BBs + w[4]*hits + w[5]*HRs
        self.sp_gs_w = torch.nn.Parameter(torch.tensor(
            [47.4, 1.5, 1.0, -2.39, -2.39, -5.11], dtype=torch.float64))

        # BP Game Score (same structure, separate weights)
        self.bp_gs_w = torch.nn.Parameter(torch.tensor(
            [47.4, 1.5, 1.0, -2.39, -2.39, -5.11], dtype=torch.float64))

        # EWMA alphas (stored as logits, sigmoid-transformed to [0, 1])
        self.sp_alpha_logit = torch.nn.Parameter(torch.tensor(-1.73, dtype=torch.float64))
        self.team_sp_alpha_logit = torch.nn.Parameter(torch.tensor(-2.44, dtype=torch.float64))
        self.bp_alpha_logit = torch.nn.Parameter(torch.tensor(-2.75, dtype=torch.float64))

        # Overlay coefficients
        self.sp_coeff = torch.nn.Parameter(torch.tensor(3.5, dtype=torch.float64))
        self.bp_quality_coeff = torch.nn.Parameter(torch.tensor(0.75, dtype=torch.float64))
        self.bp_fatigue_coeff = torch.nn.Parameter(torch.tensor(-0.7, dtype=torch.float64))

        # Default rGS for unknown pitchers
        self.sp_default = torch.nn.Parameter(torch.tensor(45.0, dtype=torch.float64))

        # Per-venue HFA offsets (initialized to 0 = no adjustment beyond HOME_ADV)
        self.venue_list = venue_list or []
        self.venue_to_idx = {v: i for i, v in enumerate(self.venue_list)}
        if self.venue_list:
            self.venue_hfa = torch.nn.Parameter(
                torch.zeros(len(self.venue_list), dtype=torch.float64))

    def compute_gs(self, stats: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Compute game score from stat vector [outs, Ks, BBs, hits, HRs].

        stats: shape (5,) — raw counts
        weights: shape (6,) — [intercept, w_outs, w_Ks, w_BBs, w_hits, w_HRs]
        """
        return weights[0] + (stats * weights[1:]).sum()

    def compute_bp_gs(self, stats: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Compute bullpen GS normalized to per-9-outs scale."""
        raw_gs = weights[0] + (stats * weights[1:]).sum()
        outs = stats[0]
        if outs > 0:
            return raw_gs * 9.0 / outs
        return torch.tensor(50.0, dtype=torch.float64)


def run_differentiable_elo(
    model: EloOverlay,
    games_data: list[dict],
    eval_mask: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run Elo loop with differentiable overlays.

    Args:
        model: EloOverlay with learnable parameters
        games_data: List of per-game dicts (pre-extracted, sorted by date)
        eval_mask: Boolean array — which games to include in loss

    Returns:
        (probs, targets) tensors for games where eval_mask is True
    """
    sp_alpha = torch.sigmoid(model.sp_alpha_logit)
    team_sp_alpha = torch.sigmoid(model.team_sp_alpha_logit)
    bp_alpha = torch.sigmoid(model.bp_alpha_logit)

    elo: dict[int, float] = {}
    pitcher_rgs: dict[int, torch.Tensor] = {}
    team_rgs: dict[int, torch.Tensor] = {}
    team_bp_rgs: dict[int, torch.Tensor] = {}
    prev_season = None

    probs_list = []
    targets_list = []

    for i, g in enumerate(games_data):
        yr = g["season"]

        # Season reset
        if prev_season is not None and yr != prev_season:
            for t in elo:
                elo[t] = elo[t] * SEASON_CARRY + 1500 * (1 - SEASON_CARRY)
            new_pitcher_rgs = {}
            for p, v in pitcher_rgs.items():
                new_pitcher_rgs[p] = 50.0 + (1 - RGS_SEASON_REGRESS) * (v - 50.0)
            pitcher_rgs = new_pitcher_rgs
            new_team_rgs = {}
            for t, v in team_rgs.items():
                new_team_rgs[t] = 50.0 + (1 - RGS_SEASON_REGRESS) * (v - 50.0)
            team_rgs = new_team_rgs
            new_bp_rgs = {}
            for t, v in team_bp_rgs.items():
                new_bp_rgs[t] = 50.0 + (1 - RGS_SEASON_REGRESS) * (v - 50.0)
            team_bp_rgs = new_bp_rgs
        prev_season = yr

        h_id, a_id = g["home_team_id"], g["away_team_id"]
        elo_h = elo.get(h_id, 1500.0)
        elo_a = elo.get(a_id, 1500.0)

        # Fixed team margin + learnable venue HFA offset
        venue_hfa = torch.tensor(0.0, dtype=torch.float64)
        if hasattr(model, "venue_hfa") and g["venue_idx"] >= 0:
            venue_hfa = model.venue_hfa[g["venue_idx"]]
        margin_team = elo_h + HOME_ADV + venue_hfa - elo_a

        # SP overlay (differentiable)
        sp_adj = torch.tensor(0.0, dtype=torch.float64)
        h_sp, a_sp = g["home_sp"], g["away_sp"]
        if h_sp is not None and a_sp is not None:
            h_rgs = pitcher_rgs.get(h_sp, model.sp_default)
            a_rgs = pitcher_rgs.get(a_sp, model.sp_default)
            h_team_rgs = team_rgs.get(h_id, torch.tensor(50.0, dtype=torch.float64))
            a_team_rgs = team_rgs.get(a_id, torch.tensor(50.0, dtype=torch.float64))
            sp_adj = model.sp_coeff * ((h_rgs - h_team_rgs) - (a_rgs - a_team_rgs))

        # BP quality overlay (differentiable)
        bp_adj = torch.tensor(0.0, dtype=torch.float64)
        h_bp = team_bp_rgs.get(h_id, torch.tensor(50.0, dtype=torch.float64))
        a_bp = team_bp_rgs.get(a_id, torch.tensor(50.0, dtype=torch.float64))
        bp_adj = model.bp_quality_coeff * ((h_bp - 50.0) - (a_bp - 50.0))

        # BP fatigue overlay (differentiable through coeff only)
        fat_diff = g["home_bp_fatigue"] - g["away_bp_fatigue"]
        bp_adj = bp_adj + model.bp_fatigue_coeff * fat_diff

        # Win probability
        total_margin = margin_team + sp_adj + bp_adj
        prob = torch.sigmoid(total_margin * np.log(10) / 400.0)

        if eval_mask[i] and g["home_win"] is not None:
            probs_list.append(prob)
            targets_list.append(g["home_win"])

        # ── Update team Elo (FIXED, not differentiable) ──
        actual = g["home_win"] if g["home_win"] is not None else 0.5
        prob_team = 1 / (1 + 10 ** (-margin_team / 400))
        rd = g["run_diff_abs"]
        mov_mult = _mov_multiplier(margin_team, rd)
        delta = K * mov_mult * (actual - prob_team)
        elo[h_id] = elo_h + delta
        elo[a_id] = elo_a - delta

        # ── Update pitcher rGS (differentiable through GS weights + alpha) ──
        if h_sp is not None and g["hsp_stats"] is not None:
            gs = model.compute_gs(g["hsp_stats"], model.sp_gs_w)
            if h_sp in pitcher_rgs:
                pitcher_rgs[h_sp] = (1 - sp_alpha) * pitcher_rgs[h_sp] + sp_alpha * gs
            else:
                pitcher_rgs[h_sp] = 0.5 * model.sp_default + 0.5 * gs
            if h_id in team_rgs:
                team_rgs[h_id] = (1 - team_sp_alpha) * team_rgs[h_id] + team_sp_alpha * gs
            else:
                team_rgs[h_id] = gs

        if a_sp is not None and g["asp_stats"] is not None:
            gs = model.compute_gs(g["asp_stats"], model.sp_gs_w)
            if a_sp in pitcher_rgs:
                pitcher_rgs[a_sp] = (1 - sp_alpha) * pitcher_rgs[a_sp] + sp_alpha * gs
            else:
                pitcher_rgs[a_sp] = 0.5 * model.sp_default + 0.5 * gs
            if a_id in team_rgs:
                team_rgs[a_id] = (1 - team_sp_alpha) * team_rgs[a_id] + team_sp_alpha * gs
            else:
                team_rgs[a_id] = gs

        # ── Update bullpen rGS (differentiable) ──
        if g["hrp_stats"] is not None:
            bp_gs = model.compute_bp_gs(g["hrp_stats"], model.bp_gs_w)
            if h_id in team_bp_rgs:
                team_bp_rgs[h_id] = (1 - bp_alpha) * team_bp_rgs[h_id] + bp_alpha * bp_gs
            else:
                team_bp_rgs[h_id] = bp_gs

        if g["arp_stats"] is not None:
            bp_gs = model.compute_bp_gs(g["arp_stats"], model.bp_gs_w)
            if a_id in team_bp_rgs:
                team_bp_rgs[a_id] = (1 - bp_alpha) * team_bp_rgs[a_id] + bp_alpha * bp_gs
            else:
                team_bp_rgs[a_id] = bp_gs

    probs = torch.stack(probs_list)
    targets = torch.tensor(targets_list, dtype=torch.float64)
    return probs, targets


def prepare_game_data(games: pd.DataFrame, venue_to_idx: dict[str, int] | None = None) -> list[dict]:
    """Convert games DataFrame to list of dicts with torch tensors."""
    stat_cols_sp = ["is_out", "is_k", "is_bb", "is_hit", "is_hr"]
    data = []

    for _, row in games.iterrows():
        venue = row.get("venue")
        d = {
            "season": row["season"],
            "home_team_id": int(row["home_team_id"]),
            "away_team_id": int(row["away_team_id"]),
            "home_win": float(row["home_win"]) if pd.notna(row["home_win"]) else None,
            "run_diff_abs": abs(row["run_diff"]) if pd.notna(row["run_diff"]) else 0,
            "season_type": row["season_type"],
            "home_bp_fatigue": float(row.get("home_bp_fatigue", 0)),
            "away_bp_fatigue": float(row.get("away_bp_fatigue", 0)),
            "venue_idx": venue_to_idx.get(venue, -1) if venue_to_idx and pd.notna(venue) else -1,
        }

        # SP stats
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


def main():
    parser = argparse.ArgumentParser(description="Optimize Elo overlay via gradient descent")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--eval-seasons", type=int, nargs="*", default=[2021, 2022, 2023, 2024, 2025])
    parser.add_argument("--venue-hfa", action="store_true", help="Learn per-venue HFA offsets")
    parser.add_argument("--venue-l2", type=float, default=0.01, help="L2 reg weight for venue HFA")
    args = parser.parse_args()

    print("Loading data...")
    games = pd.read_parquet(config.PARSED_DIR / "games.parquet")
    games["game_date"] = pd.to_datetime(games["game_date"])
    pa_files = sorted(config.PARSED_DIR.glob("plate_appearances_*.parquet"))
    pa = pd.concat([pd.read_parquet(f) for f in pa_files], ignore_index=True)

    print("Extracting per-game stats...")
    games = extract_game_stats(games, pa)
    games = games.sort_values("game_date")

    # Build venue list for learnable HFA
    venue_list = None
    venue_to_idx = None
    if args.venue_hfa:
        # Only include venues with enough games (>= 50 regular season)
        reg = games[games["season_type"] == "regular"]
        venue_counts = reg["venue"].value_counts()
        venue_list = sorted(venue_counts[venue_counts >= 50].index.tolist())
        venue_to_idx = {v: i for i, v in enumerate(venue_list)}
        print(f"  {len(venue_list)} venues with >= 50 games for HFA learning")

    print("Preparing tensors...")
    game_data = prepare_game_data(games, venue_to_idx)

    # Eval mask: regular season games in eval seasons with known outcomes
    eval_mask = np.array([
        g["season"] in args.eval_seasons
        and g["season_type"] == "regular"
        and g["home_win"] is not None
        for g in game_data
    ])
    n_eval = eval_mask.sum()
    print(f"  {len(game_data)} total games, {n_eval} in eval set")

    # Initialize model
    model = EloOverlay(venue_list=venue_list or [])
    model.double()

    # Print initial state
    print("\n=== Initial parameters ===")
    _print_params(model)

    # Evaluate baseline
    with torch.no_grad():
        probs, targets = run_differentiable_elo(model, game_data, eval_mask)
        loss = F.binary_cross_entropy(probs, targets)
        auc = roc_auc_score(targets.numpy(), probs.numpy())
    print(f"\nBaseline: AUC={auc:.4f}  LL={loss.item():.6f}")

    # Optimize
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_auc = auc
    best_state = {k: v.clone() for k, v in model.state_dict().items()}

    print(f"\nOptimizing ({args.epochs} epochs, lr={args.lr})...")
    print(f"{'Epoch':>5} {'Loss':>10} {'AUC':>8} {'ΔAUC':>8} {'LR':>8}")
    print("-" * 45)

    for epoch in range(args.epochs):
        optimizer.zero_grad()
        probs, targets = run_differentiable_elo(model, game_data, eval_mask)
        loss = F.binary_cross_entropy(probs, targets)
        # L2 regularization on venue HFA offsets
        if args.venue_hfa and hasattr(model, "venue_hfa"):
            loss = loss + args.venue_l2 * (model.venue_hfa ** 2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        scheduler.step()

        with torch.no_grad():
            auc = roc_auc_score(targets.detach().numpy(), probs.detach().numpy())

        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if (epoch + 1) % 10 == 0 or epoch == 0:
            lr = scheduler.get_last_lr()[0]
            print(f"{epoch+1:>5} {loss.item():>10.6f} {auc:>8.4f} {auc-0.5992:>+8.4f} {lr:>8.5f}")

    # Load best
    model.load_state_dict(best_state)

    print(f"\n=== Best AUC: {best_auc:.4f} (Δ={best_auc-0.5992:+.4f} vs hand-tuned) ===")
    print("\n=== Optimized parameters ===")
    _print_params(model)

    # Per-season breakdown
    print("\nPer-season AUC:")
    with torch.no_grad():
        probs, targets = run_differentiable_elo(model, game_data, eval_mask)

    seasons = np.array([g["season"] for g in game_data])[eval_mask]
    # Only include games that had outcomes
    valid_idx = np.array([g["home_win"] is not None for g in game_data])[eval_mask]

    for yr in args.eval_seasons:
        yr_mask = (seasons == yr) & valid_idx
        if yr_mask.sum() > 100:
            yr_auc = roc_auc_score(targets[yr_mask].numpy(), probs[yr_mask].numpy())
            print(f"  {yr}: AUC={yr_auc:.4f}")

    # Compare GS formulas
    print("\n=== Game Score formula comparison ===")
    print(f"{'Component':>12} {'Bill James':>12} {'Optimized':>12} {'Change':>10}")
    print("-" * 50)
    names = ["Intercept", "Outs", "Strikeouts", "Walks", "Hits", "Home Runs"]
    init = [47.4, 1.5, 1.0, -2.39, -2.39, -5.11]
    opt = model.sp_gs_w.detach().numpy()
    for n, i, o in zip(names, init, opt):
        print(f"{n:>12} {i:>12.2f} {o:>12.2f} {o-i:>+10.2f}")

    # Venue HFA offsets
    if args.venue_hfa and hasattr(model, "venue_hfa"):
        hfa = model.venue_hfa.detach().numpy()
        print(f"\n=== Per-venue HFA offsets (Elo pts, + = stronger HFA) ===")
        venue_hfa_list = [(venue_list[i], hfa[i]) for i in range(len(venue_list))]
        venue_hfa_list.sort(key=lambda x: -x[1])
        for venue, offset in venue_hfa_list:
            if abs(offset) > 0.5:
                print(f"  {offset:>+6.1f}  {venue}")
        print(f"  Mean: {hfa.mean():+.2f}, Std: {hfa.std():.2f}, "
              f"Range: [{hfa.min():+.1f}, {hfa.max():+.1f}]")


def _print_params(model: EloOverlay):
    sp_alpha = torch.sigmoid(model.sp_alpha_logit).item()
    team_sp_alpha = torch.sigmoid(model.team_sp_alpha_logit).item()
    bp_alpha = torch.sigmoid(model.bp_alpha_logit).item()

    print(f"  SP GS weights:  {model.sp_gs_w.detach().numpy()}")
    print(f"  BP GS weights:  {model.bp_gs_w.detach().numpy()}")
    print(f"  SP alpha:       {sp_alpha:.4f}")
    print(f"  Team SP alpha:  {team_sp_alpha:.4f}")
    print(f"  BP alpha:       {bp_alpha:.4f}")
    print(f"  SP coeff:       {model.sp_coeff.item():.3f}")
    print(f"  BP qual coeff:  {model.bp_quality_coeff.item():.3f}")
    print(f"  BP fat coeff:   {model.bp_fatigue_coeff.item():.3f}")
    print(f"  SP default rGS: {model.sp_default.item():.2f}")


if __name__ == "__main__":
    main()
