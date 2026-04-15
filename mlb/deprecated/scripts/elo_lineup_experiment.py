#!/usr/bin/env python3
"""Experiment: lineup quality deviation overlay for Elo.

The existing roster continuity feature (counting missing regulars) failed at
ΔAUC = -0.0030 because it treats all absences equally. This experiment tests
a QUALITY-WEIGHTED deviation: how much wOBA is today's lineup gaining/losing
relative to this team's typical lineup?

This is NOT the same as the offensive wOBA overlay (which was collinear with
team Elo). This captures DEVIATION from the team's own baseline — orthogonal
to team strength level.

Three variants tested:
  A. Quality-weighted lineup deviation (wOBA gap)
  B. Star absence detection (top-3 batter missing, quality-weighted)
  C. Combined A + B

Usage:
    uv run scripts/elo_lineup_experiment.py
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from mlb import config

# ── Elo parameters (from tuned baseline) ──
K = 6.0
HOME_ADV = 20.0
SEASON_CARRY = 0.80
RGS_COEFF = 3.5
RGS_ALPHA = 0.15
RGS_TEAM_ALPHA = 0.08
RGS_DEFAULT = 45.0
RGS_SEASON_REGRESS = 0.4
BP_QUALITY_COEFF = 0.75
BP_ALPHA = 0.06
BP_FATIGUE_COEFF = -0.7

# Linear weights for wOBA (simplified, from Fangraphs 2021-2024 avg)
WOBA_WEIGHTS = {
    "Walk": 0.69, "Intent Walk": 0.69, "Hit By Pitch": 0.72,
    "Single": 0.88, "Double": 1.27, "Triple": 1.62, "Home Run": 2.10,
}
# Non-AB events that still count as PA
WOBA_PA_RESULTS = (
    set(WOBA_WEIGHTS.keys())
    | {"Strikeout", "Lineout", "Flyout", "Groundout", "Pop Out",
       "GIDP", "Double Play", "Forceout", "Fielders Choice",
       "Fielders Choice Out", "Bunt Groundout", "Bunt Pop Out",
       "Bunt Lineout", "Field Out", "Batter Out", "Triple Play",
       "Strikeout Double Play", "Sac Fly Double Play",
       "Runner Double Play", "Double Play"}
    # Exclude sac bunts — not a PA for wOBA purposes
)

BATTER_ALPHA = 0.04  # EWMA decay for per-batter wOBA (per game)


def _mov_multiplier(elo_margin: float, run_diff: float) -> float:
    expected = (abs(elo_margin) ** 3 * 5.47e-08
                + abs(elo_margin) ** 2 * 8.96e-06
                + abs(elo_margin) * 2.45e-03 + 3.4)
    adjusted = ((abs(run_diff) + 1) ** 0.7) * 1.41
    return adjusted / expected if expected > 0 else 1.0


def precompute_batter_features(
    games: pd.DataFrame, pa: pd.DataFrame
) -> pd.DataFrame:
    """Add per-game lineup deviation features to games.

    For each game, computes:
      - home_lineup_dev / away_lineup_dev: wOBA gap vs team's expected lineup
      - home_star_missing / away_star_missing: weighted quality of absent top-3 batters
    """
    print("  Computing per-game batter wOBA...")
    # Compute per-batter per-game wOBA
    pa = pa.copy()
    pa["woba_value"] = pa["result"].map(WOBA_WEIGHTS).fillna(0.0)
    pa["is_woba_pa"] = pa["result"].isin(WOBA_PA_RESULTS).astype(int)

    # Map batters to teams: home bats bottom, away bats top
    game_teams = pd.concat([
        games[["game_id", "home_team_id", "game_date"]].rename(
            columns={"home_team_id": "team_id"}).assign(half="bottom"),
        games[["game_id", "away_team_id", "game_date"]].rename(
            columns={"away_team_id": "team_id"}).assign(half="top"),
    ])

    pa_team = pa.merge(game_teams, left_on=["game_id", "half_inning"],
                       right_on=["game_id", "half"])

    # Per-batter per-game stats
    batter_game = pa_team.groupby(["game_id", "team_id", "batter_id", "game_date"]).agg(
        woba_sum=("woba_value", "sum"),
        woba_pa=("is_woba_pa", "sum"),
    ).reset_index()
    batter_game["game_woba"] = np.where(
        batter_game["woba_pa"] > 0,
        batter_game["woba_sum"] / batter_game["woba_pa"],
        0.0,
    )

    # Get STARTING lineup only (inning 1 batters) — NOT pinch-hitters
    # Using all-game PAs would leak in-game decisions (pinch-hitting is
    # endogenous to game state and unknowable pre-game)
    first_inning = pa_team[pa_team["inning"] == 1]
    game_lineups = first_inning.groupby(["game_id", "team_id"])["batter_id"].apply(set).reset_index()
    game_lineups = game_lineups.rename(columns={"batter_id": "lineup_set"})

    # Sort chronologically
    batter_game = batter_game.sort_values("game_date")
    game_lineups = game_lineups.merge(
        games[["game_id", "game_date"]].drop_duplicates(), on="game_id"
    ).sort_values("game_date")

    print("  Computing rolling batter quality + lineup deviations...")

    # Rolling per-batter wOBA (EWMA)
    batter_ewma: dict[int, float] = {}  # batter_id -> rolling wOBA

    # Per-team: track recent lineup compositions and batter qualities
    team_roster_quality: dict[int, dict[int, float]] = defaultdict(dict)
    # team_id -> {batter_id -> last known ewma wOBA}

    team_recent_lineups: dict[int, list[set]] = defaultdict(list)
    # team_id -> [set of batter_ids for last N games]

    LINEUP_WINDOW = 30  # games to define "typical lineup"

    # Pre-compute: update batter EWMAs game by game
    # We need to process in chronological order
    game_dates = games[["game_id", "game_date"]].drop_duplicates().sort_values("game_date")
    game_order = game_dates["game_id"].tolist()

    # Index batter_game by game_id for fast lookup
    bg_by_game = batter_game.groupby("game_id")

    # Index game_lineups by (game_id, team_id)
    lineup_by_game = {}
    for _, row in game_lineups.iterrows():
        lineup_by_game[(row["game_id"], row["team_id"])] = row["lineup_set"]

    # Results: per-game per-team lineup deviation and star absence
    lineup_dev_map: dict[tuple, float] = {}  # (game_id, team_id) -> wOBA deviation
    star_missing_map: dict[tuple, float] = {}  # (game_id, team_id) -> weighted star absence

    for gid in game_order:
        if gid not in bg_by_game.groups:
            continue
        game_batters = bg_by_game.get_group(gid)

        for tid in game_batters["team_id"].unique():
            tid = int(tid)
            team_batters = game_batters[game_batters["team_id"] == tid]
            today_lineup = lineup_by_game.get((gid, tid), set())

            if not today_lineup:
                lineup_dev_map[(gid, tid)] = 0.0
                star_missing_map[(gid, tid)] = 0.0
                continue

            # ── PRE-GAME: compute lineup deviation using current EWMAs ──
            recent_lineups = team_recent_lineups[tid]
            roster_q = team_roster_quality[tid]

            if len(recent_lineups) >= 10:
                # Identify "regulars" — batters in >= 50% of recent games
                from collections import Counter
                freq = Counter()
                for past_lineup in recent_lineups[-LINEUP_WINDOW:]:
                    freq.update(past_lineup)
                n_games = min(len(recent_lineups), LINEUP_WINDOW)
                threshold = n_games * 0.5

                regulars = {b for b, count in freq.items() if count >= threshold}

                if regulars and roster_q:
                    # Expected lineup quality (mean wOBA of regulars)
                    reg_wobas = [roster_q.get(b, 0.320) for b in regulars]
                    expected_q = np.mean(reg_wobas) if reg_wobas else 0.320

                    # Today's lineup quality (mean wOBA of today's batters)
                    today_wobas = [roster_q.get(b, 0.320) for b in today_lineup]
                    actual_q = np.mean(today_wobas) if today_wobas else 0.320

                    lineup_dev_map[(gid, tid)] = actual_q - expected_q

                    # Star absence: identify top-3 batters by wOBA among regulars
                    reg_ranked = sorted(regulars, key=lambda b: roster_q.get(b, 0.320), reverse=True)
                    top_3 = set(reg_ranked[:3])
                    missing_stars = top_3 - today_lineup
                    if missing_stars:
                        # Weighted by quality gap: star's wOBA - league avg
                        star_gap = sum(roster_q.get(b, 0.320) - 0.320 for b in missing_stars)
                        star_missing_map[(gid, tid)] = star_gap
                    else:
                        star_missing_map[(gid, tid)] = 0.0
                else:
                    lineup_dev_map[(gid, tid)] = 0.0
                    star_missing_map[(gid, tid)] = 0.0
            else:
                lineup_dev_map[(gid, tid)] = 0.0
                star_missing_map[(gid, tid)] = 0.0

            # ── POST-GAME: update batter EWMAs ──
            for _, brow in team_batters.iterrows():
                bid = int(brow["batter_id"])
                gw = brow["game_woba"]
                pa_count = brow["woba_pa"]
                if pa_count >= 2:  # need at least 2 PA for meaningful update
                    if bid in batter_ewma:
                        batter_ewma[bid] = (1 - BATTER_ALPHA) * batter_ewma[bid] + BATTER_ALPHA * gw
                    else:
                        # Bayesian prior: ~100 PA at league avg .320
                        # First game gets small weight relative to prior
                        prior_pa = 100
                        batter_ewma[bid] = (prior_pa * 0.320 + pa_count * gw) / (prior_pa + pa_count)
                    roster_q[bid] = batter_ewma[bid]

            # Update lineup history
            recent_lineups.append(today_lineup)

    # Merge features into games
    games = games.copy()
    games["home_lineup_dev"] = games.apply(
        lambda r: lineup_dev_map.get((r["game_id"], int(r["home_team_id"])), 0.0), axis=1)
    games["away_lineup_dev"] = games.apply(
        lambda r: lineup_dev_map.get((r["game_id"], int(r["away_team_id"])), 0.0), axis=1)
    games["home_star_missing"] = games.apply(
        lambda r: star_missing_map.get((r["game_id"], int(r["home_team_id"])), 0.0), axis=1)
    games["away_star_missing"] = games.apply(
        lambda r: star_missing_map.get((r["game_id"], int(r["away_team_id"])), 0.0), axis=1)

    # Diagnostics
    reg = games[games["season_type"] == "regular"]
    dev = reg["home_lineup_dev"].abs()
    star = reg["home_star_missing"].abs()
    print(f"  Lineup dev: mean={dev.mean():.4f}, p75={dev.quantile(0.75):.4f}, "
          f"p95={dev.quantile(0.95):.4f}, nonzero={100*(dev>0).mean():.0f}%")
    print(f"  Star missing: mean={star.mean():.4f}, p75={star.quantile(0.75):.4f}, "
          f"nonzero={100*(star>0).mean():.0f}%")

    return games


def precompute_sp_bp(games: pd.DataFrame, pa: pd.DataFrame) -> pd.DataFrame:
    """Compute SP game score and bullpen features (reused from baseline)."""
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
                   "Triple Play", "Strikeout Double Play",
                   "Sac Bunt Double Play", "Sac Fly Double Play", "Runner Double Play"}

    pa_c = pa.copy()
    pa_c["is_out"] = pa_c["result"].isin(out_results).astype(int)
    pa_c["is_k"] = pa_c["result"].str.startswith("Strikeout").astype(int)
    pa_c["is_bb"] = pa_c["result"].isin({"Walk", "Intent Walk", "Hit By Pitch"}).astype(int)
    pa_c["is_hit"] = pa_c["result"].isin(hit_results).astype(int)
    pa_c["is_hr"] = (pa_c["result"] == "Home Run").astype(int)

    sp_lookup = games[["game_id", "home_sp", "away_sp"]].dropna(subset=["home_sp", "away_sp"])
    pa_sp = pa_c.merge(sp_lookup, on="game_id")

    # SP game scores
    for side, sp_col, half in [("home", "home_sp", "top"), ("away", "away_sp", "bottom")]:
        mask = (pa_sp["half_inning"] == half) & (pa_sp["pitcher_id"] == pa_sp[sp_col])
        sp_stats = pa_sp[mask].groupby("game_id").agg(
            outs=("is_out", "sum"), ks=("is_k", "sum"), bbs=("is_bb", "sum"),
            hits=("is_hit", "sum"), hrs=("is_hr", "sum")).reset_index()
        sp_stats["runs_est"] = 0.13 * (sp_stats["hits"] + sp_stats["bbs"]) + 0.37 * sp_stats["hrs"]
        sp_stats[f"{side}_gs"] = (47.4 + 1.5 * sp_stats["outs"] + sp_stats["ks"]
                                  - 2 * sp_stats["bbs"] - 2 * sp_stats["hits"]
                                  - 3 * sp_stats["runs_est"] - 4 * sp_stats["hrs"])
        games = games.merge(sp_stats[["game_id", f"{side}_gs"]], on="game_id", how="left")

    # Bullpen game scores (per-9 normalized)
    for side, sp_col, half in [("home", "home_sp", "top"), ("away", "away_sp", "bottom")]:
        mask = (pa_sp["half_inning"] == half) & (pa_sp["pitcher_id"] != pa_sp[sp_col])
        rp_stats = pa_sp[mask].groupby("game_id").agg(
            outs=("is_out", "sum"), ks=("is_k", "sum"), bbs=("is_bb", "sum"),
            hits=("is_hit", "sum"), hrs=("is_hr", "sum")).reset_index()
        rp_stats["runs_est"] = 0.13 * (rp_stats["hits"] + rp_stats["bbs"]) + 0.37 * rp_stats["hrs"]
        raw_gs = (47.4 + 1.5 * rp_stats["outs"] + rp_stats["ks"]
                  - 2 * rp_stats["bbs"] - 2 * rp_stats["hits"]
                  - 3 * rp_stats["runs_est"] - 4 * rp_stats["hrs"])
        rp_stats[f"{side}_bp_gs"] = np.where(rp_stats["outs"] > 0, raw_gs * 9.0 / rp_stats["outs"], 50.0)
        games = games.merge(rp_stats[["game_id", f"{side}_bp_gs"]], on="game_id", how="left")

    # Bullpen fatigue (outs in last 3 days)
    bp_outs = {}
    for side, sp_col, half, tid_col in [
        ("home", "home_sp", "top", "home_team_id"),
        ("away", "away_sp", "bottom", "away_team_id"),
    ]:
        mask = (pa_sp["half_inning"] == half) & (pa_sp["pitcher_id"] != pa_sp[sp_col])
        outs = pa_sp[mask].groupby("game_id")["is_out"].sum()
        bp_outs[side] = outs

    games = games.sort_values("game_date")
    team_recent: dict[int, list[tuple]] = {}
    h_fat, a_fat = [], []
    for _, row in games.iterrows():
        gid, gd = row["game_id"], row["game_date"]
        h_id, a_id = int(row["home_team_id"]), int(row["away_team_id"])
        for tid, fat_list, side in [(h_id, h_fat, "home"), (a_id, a_fat, "away")]:
            recent = team_recent.get(tid, [])
            total = sum(o for d, o in recent if 0 < (gd - d).days <= 3)
            fat_list.append(total)
            outs = bp_outs[side].get(gid, 0)
            recent.append((gd, float(outs)))
            team_recent[tid] = [(d, o) for d, o in recent if (gd - d).days <= 5]

    games["home_bp_fatigue"] = h_fat
    games["away_bp_fatigue"] = a_fat
    return games


def run_elo(
    games: pd.DataFrame,
    lineup_dev_coeff: float = 0.0,
    star_missing_coeff: float = 0.0,
) -> pd.DataFrame:
    """Run full Elo with SP + BP baseline + optional lineup overlays."""
    result = games.sort_values("game_date").copy()

    elo: dict[int, float] = {}
    pitcher_rgs: dict[int, float] = {}
    team_rgs: dict[int, float] = {}
    team_bp_rgs: dict[int, float] = {}
    prev_season = None

    probs = np.zeros(len(result))

    for pos, (idx, row) in enumerate(result.iterrows()):
        yr = row["season"]

        if prev_season is not None and yr != prev_season:
            for t in elo:
                elo[t] = elo[t] * SEASON_CARRY + 1500 * (1 - SEASON_CARRY)
            for p in pitcher_rgs:
                pitcher_rgs[p] = 50 + (1 - RGS_SEASON_REGRESS) * (pitcher_rgs[p] - 50)
            for t in team_rgs:
                team_rgs[t] = 50 + (1 - RGS_SEASON_REGRESS) * (team_rgs[t] - 50)
            for t in team_bp_rgs:
                team_bp_rgs[t] = 50 + (1 - RGS_SEASON_REGRESS) * (team_bp_rgs[t] - 50)
        prev_season = yr

        h_id = int(row["home_team_id"])
        a_id = int(row["away_team_id"])
        elo_h = elo.get(h_id, 1500.0)
        elo_a = elo.get(a_id, 1500.0)

        margin = elo_h + HOME_ADV - elo_a

        # SP overlay
        sp_adj = 0.0
        h_sp = row.get("home_sp")
        a_sp = row.get("away_sp")
        if pd.notna(h_sp) and pd.notna(a_sp):
            h_rgs = pitcher_rgs.get(h_sp, RGS_DEFAULT)
            a_rgs = pitcher_rgs.get(a_sp, RGS_DEFAULT)
            h_team_rgs = team_rgs.get(h_id, 50.0)
            a_team_rgs = team_rgs.get(a_id, 50.0)
            sp_adj = RGS_COEFF * ((h_rgs - h_team_rgs) - (a_rgs - a_team_rgs))

        # BP quality overlay
        h_bp = team_bp_rgs.get(h_id, 50.0)
        a_bp = team_bp_rgs.get(a_id, 50.0)
        bp_adj = BP_QUALITY_COEFF * ((h_bp - 50.0) - (a_bp - 50.0))

        # BP fatigue overlay
        fat_diff = row.get("home_bp_fatigue", 0) - row.get("away_bp_fatigue", 0)
        bp_adj += BP_FATIGUE_COEFF * fat_diff

        # ── Lineup deviation overlay ──
        lineup_adj = 0.0
        if lineup_dev_coeff != 0.0:
            h_dev = row.get("home_lineup_dev", 0.0)
            a_dev = row.get("away_lineup_dev", 0.0)
            # wOBA deviation is in [-.05, +.05] range; scale to Elo pts
            lineup_adj = lineup_dev_coeff * (h_dev - a_dev)

        # ── Star absence overlay ──
        star_adj = 0.0
        if star_missing_coeff != 0.0:
            h_star = row.get("home_star_missing", 0.0)
            a_star = row.get("away_star_missing", 0.0)
            # Negative: missing star quality hurts. a_star hurts away team = helps home.
            star_adj = star_missing_coeff * (a_star - h_star)

        total_margin = margin + sp_adj + bp_adj + lineup_adj + star_adj
        prob = 1 / (1 + 10 ** (-total_margin / 400))
        probs[pos] = prob

        # Elo update (fixed, not affected by overlays)
        prob_team = 1 / (1 + 10 ** (-margin / 400))
        actual = float(row["home_win"]) if pd.notna(row["home_win"]) else 0.5
        rd = abs(row["run_diff"]) if pd.notna(row["run_diff"]) else 0
        mov_mult = _mov_multiplier(margin, rd)
        delta = K * mov_mult * (actual - prob_team)
        elo[h_id] = elo_h + delta
        elo[a_id] = elo_a - delta

        # Update pitcher rGS
        for sp_id, gs_col, tid in [(h_sp, "home_gs", h_id), (a_sp, "away_gs", a_id)]:
            if pd.notna(sp_id):
                gs = row.get(gs_col)
                if pd.notna(gs):
                    if sp_id in pitcher_rgs:
                        pitcher_rgs[sp_id] = (1 - RGS_ALPHA) * pitcher_rgs[sp_id] + RGS_ALPHA * gs
                    else:
                        pitcher_rgs[sp_id] = 0.5 * RGS_DEFAULT + 0.5 * gs
                    if tid in team_rgs:
                        team_rgs[tid] = (1 - RGS_TEAM_ALPHA) * team_rgs[tid] + RGS_TEAM_ALPHA * gs
                    else:
                        team_rgs[tid] = gs

        # Update bullpen rGS
        for tid, bp_col in [(h_id, "home_bp_gs"), (a_id, "away_bp_gs")]:
            bp_gs = row.get(bp_col)
            if pd.notna(bp_gs):
                if tid in team_bp_rgs:
                    team_bp_rgs[tid] = (1 - BP_ALPHA) * team_bp_rgs[tid] + BP_ALPHA * bp_gs
                else:
                    team_bp_rgs[tid] = bp_gs

    result["elo_prob"] = probs
    return result


def evaluate(games: pd.DataFrame, label: str, seasons=range(2021, 2026)) -> float:
    valid = games[games["season"].isin(seasons) & games["home_win"].notna()
                  & (games["season_type"] == "regular")]
    if len(valid) == 0:
        return 0.0

    y = valid["home_win"].values
    p = valid["elo_prob"].clip(0.01, 0.99)
    auc = roc_auc_score(y, p)

    per_yr = []
    for yr in seasons:
        g = valid[valid["season"] == yr]
        if len(g) > 100:
            per_yr.append(roc_auc_score(g["home_win"].values, g["elo_prob"].clip(0.01, 0.99)))
        else:
            per_yr.append(float("nan"))

    yr_str = " ".join(f"{a:.4f}" for a in per_yr)
    print(f"  {label:40s}  {yr_str}  ALL={auc:.4f}")
    return auc


def main():
    print("Loading data...")
    games = pd.read_parquet(config.PARSED_DIR / "games.parquet")
    games["game_date"] = pd.to_datetime(games["game_date"])
    pa_files = sorted(config.PARSED_DIR.glob("plate_appearances_*.parquet"))
    pa = pd.concat([pd.read_parquet(f) for f in pa_files], ignore_index=True)

    print("Precomputing SP + BP features...")
    games = precompute_sp_bp(games, pa)

    print("Precomputing lineup features...")
    games = precompute_batter_features(games, pa)

    print(f"\n{'':>42}  {'2021':>6} {'2022':>6} {'2023':>6} {'2024':>6} {'2025':>6}  {'ALL':>10}")
    print("-" * 105)

    # Baseline (no lineup overlay)
    out = run_elo(games)
    baseline = evaluate(out, "Baseline (SP + BP)")

    # Coefficient sweep (in-sample, to understand landscape)
    print("\n  In-sample coefficient sweep:")
    for coeff in [400, 600, 800, 1000, 1200, 1500]:
        out = run_elo(games, lineup_dev_coeff=coeff)
        auc = evaluate(out, f"A: Lineup dev (coeff={coeff})")

    # ── Walk-forward CV: select coeff on train years, evaluate on test year ──
    print(f"\n{'=' * 105}")
    print("WALK-FORWARD CV (select coeff on train, evaluate on test)")
    print(f"{'=' * 105}")

    coeff_grid = [200, 400, 600, 800, 1000, 1200]
    test_results = []

    for test_yr in [2023, 2024, 2025]:
        train_seasons = list(range(2021, test_yr))

        # Select best coeff on training years
        best_coeff = 0
        best_train_auc = 0.0
        for coeff in coeff_grid:
            out = run_elo(games, lineup_dev_coeff=coeff)
            valid = out[out["season"].isin(train_seasons) & out["home_win"].notna()
                        & (out["season_type"] == "regular")]
            if len(valid) > 100:
                train_auc = roc_auc_score(valid["home_win"].values,
                                          valid["elo_prob"].clip(0.01, 0.99))
                if train_auc > best_train_auc:
                    best_train_auc = train_auc
                    best_coeff = coeff

        # Evaluate on test year with selected coeff
        out = run_elo(games, lineup_dev_coeff=best_coeff)
        test_valid = out[out["season"].eq(test_yr) & out["home_win"].notna()
                         & (out["season_type"] == "regular")]
        test_auc = roc_auc_score(test_valid["home_win"].values,
                                 test_valid["elo_prob"].clip(0.01, 0.99))

        # Baseline test AUC
        out_base = run_elo(games, lineup_dev_coeff=0)
        base_valid = out_base[out_base["season"].eq(test_yr) & out_base["home_win"].notna()
                              & (out_base["season_type"] == "regular")]
        base_auc = roc_auc_score(base_valid["home_win"].values,
                                 base_valid["elo_prob"].clip(0.01, 0.99))

        delta = test_auc - base_auc
        test_results.append((test_yr, best_coeff, test_auc, base_auc, delta))
        print(f"  Test {test_yr}: coeff={best_coeff:>5} selected on {train_seasons}  "
              f"test={test_auc:.4f}  base={base_auc:.4f}  ΔAUC={delta:+.4f}")

    mean_delta = np.mean([r[4] for r in test_results])
    print(f"\n  Mean walk-forward ΔAUC: {mean_delta:+.4f}")

    # ── Orthogonality diagnostic ──
    print(f"\n{'=' * 105}")
    print("ORTHOGONALITY DIAGNOSTIC")
    print(f"{'=' * 105}")
    reg = games[games["season_type"] == "regular"].copy()
    reg["lineup_diff"] = reg["home_lineup_dev"] - reg["away_lineup_dev"]
    reg["elo_diff"] = 0.0  # need to compute from Elo run
    out_base = run_elo(games, lineup_dev_coeff=0)
    reg_base = out_base[out_base["season_type"] == "regular"].copy()
    # elo_prob encodes the margin — convert back
    reg_base["elo_logit"] = np.log(reg_base["elo_prob"].clip(1e-6, 1-1e-6) /
                                    (1 - reg_base["elo_prob"].clip(1e-6, 1-1e-6)))
    merged = reg[["game_id", "lineup_diff"]].merge(
        reg_base[["game_id", "elo_logit"]], on="game_id")
    corr = merged["lineup_diff"].corr(merged["elo_logit"])
    print(f"  Correlation(lineup_dev_diff, elo_logit): {corr:.4f}")
    print(f"  (|corr| < 0.05 = highly orthogonal, > 0.15 = concerning)")

    print(f"\n  Baseline AUC: {baseline:.4f}")
    print(f"  Market AUC:   0.6008")


if __name__ == "__main__":
    main()
