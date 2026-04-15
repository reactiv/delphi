"""Game prediction: team features, Elo, rest/schedule, park factors.

MLB port of vaep/game_predict.py. Key differences:
- Starting pitcher is known pre-game (strongest single feature)
- Lineup structure: 9 batters + SP + bullpen
- Park factors matter (no NBA equivalent)
- Lower K for Elo (162 games, noisier outcomes)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score, accuracy_score

from mlb import config


# ── Elo Ratings ──

def add_starter_ids(games: pd.DataFrame, pa: pd.DataFrame) -> pd.DataFrame:
    """Extract starting pitcher IDs and game stats from PA data, merge onto games.

    Starting pitcher = pitcher who faced the first batter in inning 1.
    Top of 1st (half_inning='top'): home team fields → HOME starter pitching.
    Bottom of 1st (half_inning='bottom'): away team fields → AWAY starter pitching.

    Also computes per-game SP stats for game score calculation:
    outs, strikeouts, walks, hits, runs (approximated), home runs.
    """
    if len(pa) == 0 or "pitcher_id" not in pa.columns:
        return games

    # Identify starters: pitcher who faced the first batter in inning 1
    first_pa = pa[pa["inning"] == 1].sort_values(["game_id", "half_inning", "pa_number"])
    starters = first_pa.groupby(["game_id", "half_inning"]).first()["pitcher_id"].reset_index()
    starters = starters.pivot(index="game_id", columns="half_inning", values="pitcher_id")
    rename = {}
    if "top" in starters.columns:
        rename["top"] = "home_starter_id"
    elif 0 in starters.columns:
        rename[0] = "home_starter_id"
    if "bottom" in starters.columns:
        rename["bottom"] = "away_starter_id"
    elif 1 in starters.columns:
        rename[1] = "away_starter_id"
    starters = starters.rename(columns=rename)

    # Compute SP game stats from PAs where pitcher_id matches the starter
    # First, tag each PA with who the starter was for that half-inning
    pa_with_starter = pa.merge(
        starters.reset_index().melt(id_vars="game_id", value_name="starter_id",
                                     var_name="side"),
        left_on=["game_id"],
        right_on=["game_id"],
        how="inner",
    )
    # Keep only PAs where this pitcher IS the starter for their side
    # home starter pitches in half_inning='top', away starter in 'bottom'
    side_map = {"home_starter_id": "top", "away_starter_id": "bottom"}
    sp_pa_parts = []
    for side_col, hi_val in side_map.items():
        mask = (pa_with_starter["side"] == side_col) & \
               (pa_with_starter["half_inning"] == hi_val) & \
               (pa_with_starter["pitcher_id"] == pa_with_starter["starter_id"])
        sp_pa_parts.append(pa_with_starter[mask])
    sp_pa = pd.concat(sp_pa_parts, ignore_index=True)

    # Classify PA outcomes
    out_results = {"Strikeout", "Lineout", "Flyout", "Groundout", "Pop Out",
                   "GIDP", "Double Play", "Forceout", "Sac Fly", "Sac Bunt",
                   "Fielders Choice"}
    hit_results = {"Single", "Double", "Triple", "Home Run"}
    run_results = {"Home Run"}  # We'll approximate runs from context

    sp_pa = sp_pa.copy()
    sp_pa["is_out"] = sp_pa["result"].isin(out_results).astype(int)
    sp_pa["is_strikeout"] = (sp_pa["result"] == "Strikeout").astype(int)
    sp_pa["is_walk"] = sp_pa["result"].isin({"Walk", "Intent Walk", "Hit By Pitch"}).astype(int)
    sp_pa["is_hit"] = sp_pa["result"].isin(hit_results).astype(int)
    sp_pa["is_hr"] = (sp_pa["result"] == "Home Run").astype(int)
    # Approximate runs: HR = 1 run minimum, plus estimate from GIDP with runners
    # This is rough but better than using total team runs
    sp_pa["is_bip_out"] = sp_pa["is_ball_in_play_out"].fillna(0).astype(int) if "is_ball_in_play_out" in sp_pa.columns else 0

    # Aggregate per game per side
    sp_stats = sp_pa.groupby(["game_id", "side"]).agg(
        sp_outs=("is_out", "sum"),
        sp_strikeouts=("is_strikeout", "sum"),
        sp_walks=("is_walk", "sum"),
        sp_hits=("is_hit", "sum"),
        sp_homeruns=("is_hr", "sum"),
        sp_pas=("result", "count"),
    ).reset_index()

    # Approximate runs: use a simple linear model from the SP's batters faced stats.
    # runs ≈ 0.13 * (hits + walks) + 0.37 * HR  (fitted from league averages:
    # ~30% of baserunners score, HR always scores at least 1)
    sp_stats["sp_runs"] = 0.13 * (sp_stats["sp_hits"] + sp_stats["sp_walks"]) + 0.37 * sp_stats["sp_homeruns"]

    # Pivot to get home_sp_* and away_sp_* columns
    home_stats = sp_stats[sp_stats["side"] == "home_starter_id"].drop(columns=["side"])
    away_stats = sp_stats[sp_stats["side"] == "away_starter_id"].drop(columns=["side"])
    home_stats = home_stats.rename(columns={c: f"home_{c}" for c in home_stats.columns if c != "game_id"})
    away_stats = away_stats.rename(columns={c: f"away_{c}" for c in away_stats.columns if c != "game_id"})

    # Drop existing columns to avoid conflicts
    drop_cols = [c for c in games.columns if c in starters.columns or
                 c.startswith("home_sp_") or c.startswith("away_sp_") or
                 c in ["home_starter_id", "away_starter_id"]]
    if drop_cols:
        games = games.drop(columns=drop_cols)

    result = games.merge(starters, on="game_id", how="left")
    result = result.merge(home_stats, on="game_id", how="left")
    result = result.merge(away_stats, on="game_id", how="left")

    return result


def _game_score(row) -> float:
    """Compute modified Bill James Game Score for a starting pitcher.

    Uses plate appearance data aggregated to game level. Falls back to a
    rough estimate from runs/hits if detailed stats aren't available.
    """
    # If we have detailed stats (set by the caller)
    outs = row.get("sp_outs", np.nan)
    if pd.notna(outs):
        ks = row.get("sp_strikeouts", 0)
        bbs = row.get("sp_walks", 0)
        hits = row.get("sp_hits", 0)
        runs = row.get("sp_runs", 0)
        hrs = row.get("sp_homeruns", 0)
        return 47.4 + 1.5 * outs + ks - 2 * bbs - 2 * hits - 3 * runs - 4 * hrs
    return np.nan


def compute_elo(games: pd.DataFrame,
                K: float = config.ELO_K,
                HOME_ADV: float = config.ELO_HOME_ADV,
                MEAN_REVERT: float = config.ELO_MEAN_REVERT) -> pd.DataFrame:
    """Compute 538-style Elo with SP + bullpen overlays.

    Tuned parameters (see ELO_538_BASELINE.md):
      K=6.0, carry=80%, RGS_COEFF=3.5, +bullpen quality/fatigue

    SP/bullpen adjustments are pre-game overlays — they shift elo_prob
    but do NOT modify the team Elo update itself (team Elo absorbs
    everything, matching 538's design).

    Requires home_starter_id / away_starter_id columns from add_starter_ids().
    Bullpen features (home_bp_gs, home_bp_fatigue) are optional.
    """
    RGS_COEFF = config.ELO_RGS_COEFF
    RGS_ALPHA = config.ELO_RGS_ALPHA
    RGS_TEAM_ALPHA = config.ELO_RGS_TEAM_ALPHA
    RGS_DEFAULT = config.ELO_RGS_DEFAULT
    RGS_SEASON_REGRESS = config.ELO_RGS_SEASON_REGRESS
    BP_QUALITY_COEFF = config.ELO_BP_QUALITY_COEFF
    BP_QUALITY_ALPHA = config.ELO_BP_QUALITY_ALPHA
    BP_FATIGUE_COEFF = config.ELO_BP_FATIGUE_COEFF

    has_sp = "home_starter_id" in games.columns and "away_starter_id" in games.columns
    has_bp = "home_bp_gs" in games.columns

    result = games.sort_values("game_date").copy()
    elo_ratings = {}
    elo_home_arr = np.zeros(len(result))
    elo_away_arr = np.zeros(len(result))

    # Pitcher rolling game scores
    pitcher_rgs: dict[int, float] = {}
    team_rgs: dict[int, float] = {}
    team_bp_rgs: dict[int, float] = {}
    sp_adj_home_arr = np.zeros(len(result))
    sp_adj_away_arr = np.zeros(len(result))
    bp_adj_arr = np.zeros(len(result))

    prev_season = None

    for pos, (idx, row) in enumerate(result.iterrows()):
        # Season reset
        if prev_season is not None and row["season"] != prev_season:
            for tid in elo_ratings:
                elo_ratings[tid] = 1500 + MEAN_REVERT * (elo_ratings[tid] - 1500)
            for pid in pitcher_rgs:
                pitcher_rgs[pid] = 50.0 + (1 - RGS_SEASON_REGRESS) * (pitcher_rgs[pid] - 50.0)
            for tid in team_rgs:
                team_rgs[tid] = 50.0 + (1 - RGS_SEASON_REGRESS) * (team_rgs[tid] - 50.0)
            for tid in team_bp_rgs:
                team_bp_rgs[tid] = 50.0 + (1 - RGS_SEASON_REGRESS) * (team_bp_rgs[tid] - 50.0)
        prev_season = row["season"]

        h_id = int(row["home_team_id"])
        a_id = int(row["away_team_id"])
        elo_h = elo_ratings.get(h_id, 1500.0)
        elo_a = elo_ratings.get(a_id, 1500.0)

        elo_home_arr[pos] = elo_h
        elo_away_arr[pos] = elo_a

        # SP adjustment: pitcher rGS relative to team rGS
        if has_sp:
            h_sp = row.get("home_starter_id")
            a_sp = row.get("away_starter_id")

            h_sp_rgs = pitcher_rgs.get(h_sp, RGS_DEFAULT) if pd.notna(h_sp) else RGS_DEFAULT
            a_sp_rgs = pitcher_rgs.get(a_sp, RGS_DEFAULT) if pd.notna(a_sp) else RGS_DEFAULT
            h_team_rgs = team_rgs.get(h_id, 50.0)
            a_team_rgs = team_rgs.get(a_id, 50.0)

            sp_adj_h = RGS_COEFF * (h_sp_rgs - h_team_rgs)
            sp_adj_a = RGS_COEFF * (a_sp_rgs - a_team_rgs)
            sp_adj_home_arr[pos] = sp_adj_h
            sp_adj_away_arr[pos] = sp_adj_a

        # Bullpen overlays (quality + fatigue)
        bp_adj = 0.0
        if has_bp:
            h_bp = team_bp_rgs.get(h_id, 50.0)
            a_bp = team_bp_rgs.get(a_id, 50.0)
            bp_adj += BP_QUALITY_COEFF * ((h_bp - 50.0) - (a_bp - 50.0))
            h_fat = row.get("home_bp_fatigue", 0)
            a_fat = row.get("away_bp_fatigue", 0)
            bp_adj += BP_FATIGUE_COEFF * (h_fat - a_fat)
        bp_adj_arr[pos] = bp_adj

        # Update team Elo after game (absorbs everything, matching 538)
        elo_margin = elo_h + HOME_ADV - elo_a
        exp_h = 1.0 / (1.0 + 10 ** (-elo_margin / 400.0))
        actual_h = float(row["home_win"])
        run_diff = abs(row["run_diff"])

        # 538 MOV formula: adjusted_margin / expected_margin
        expected_margin = (abs(elo_margin)**3 * 5.47e-08
                           + abs(elo_margin)**2 * 8.96e-06
                           + abs(elo_margin) * 2.45e-03 + 3.4)
        adjusted_margin = ((run_diff + 1) ** 0.7) * 1.41
        mov_mult = adjusted_margin / expected_margin if expected_margin > 0 else 1.0
        elo_ratings[h_id] = elo_h + K * mov_mult * (actual_h - exp_h)
        elo_ratings[a_id] = elo_a + K * mov_mult * (exp_h - actual_h)

        # Update pitcher rGS using actual SP game stats (Bill James Game Score)
        if has_sp:
            h_sp = row.get("home_starter_id")
            a_sp = row.get("away_starter_id")
            if pd.notna(h_sp) and pd.notna(a_sp):
                for sp_id, prefix in [(h_sp, "home"), (a_sp, "away")]:
                    outs = row.get(f"{prefix}_sp_outs", np.nan)
                    if pd.notna(outs):
                        ks = row.get(f"{prefix}_sp_strikeouts", 0) or 0
                        bbs = row.get(f"{prefix}_sp_walks", 0) or 0
                        hits = row.get(f"{prefix}_sp_hits", 0) or 0
                        runs = row.get(f"{prefix}_sp_runs", 0) or 0
                        hrs = row.get(f"{prefix}_sp_homeruns", 0) or 0
                        gs = 47.4 + 1.5 * outs + ks - 2 * bbs - 2 * hits - 3 * runs - 4 * hrs
                        gs = np.clip(gs, 0, 110)
                    else:
                        runs_col = "away_runs" if prefix == "home" else "home_runs"
                        ra = row.get(runs_col, 4.5) or 4.5
                        gs = np.clip(50 + 5 * (4.5 - ra), 10, 90)

                    if sp_id in pitcher_rgs:
                        pitcher_rgs[sp_id] = (1 - RGS_ALPHA) * pitcher_rgs[sp_id] + RGS_ALPHA * gs
                    else:
                        pitcher_rgs[sp_id] = 0.5 * RGS_DEFAULT + 0.5 * gs

                    tid = h_id if prefix == "home" else a_id
                    if tid in team_rgs:
                        team_rgs[tid] = (1 - RGS_TEAM_ALPHA) * team_rgs[tid] + RGS_TEAM_ALPHA * gs
                    else:
                        team_rgs[tid] = gs

        # Update bullpen rolling quality
        if has_bp:
            for tid, bp_col in [(h_id, "home_bp_gs"), (a_id, "away_bp_gs")]:
                bp_gs = row.get(bp_col)
                if pd.notna(bp_gs):
                    if tid in team_bp_rgs:
                        team_bp_rgs[tid] = (1 - BP_QUALITY_ALPHA) * team_bp_rgs[tid] + BP_QUALITY_ALPHA * bp_gs
                    else:
                        team_bp_rgs[tid] = bp_gs

    result["elo_home"] = elo_home_arr
    result["elo_away"] = elo_away_arr
    result["elo_diff"] = elo_home_arr - elo_away_arr

    if has_sp:
        result["sp_adj_home"] = sp_adj_home_arr
        result["sp_adj_away"] = sp_adj_away_arr
        result["sp_adj_diff"] = sp_adj_home_arr - sp_adj_away_arr
    result["bp_adj_diff"] = bp_adj_arr

    # Full Elo prob: team diff + SP overlay + bullpen overlay + home advantage
    overlay = result.get("sp_adj_diff", 0) + result["bp_adj_diff"]
    adj_diff = result["elo_diff"] + overlay
    result["elo_prob"] = 1.0 / (1.0 + 10 ** (-(adj_diff + HOME_ADV) / 400.0))

    # ── Elo velocity and volatility features ──
    # Track per-team Elo history for momentum signals
    team_elo_history: dict[int, list[float]] = {}  # team_id -> recent Elo values
    MOMENTUM_WINDOW = 15  # games

    elo_velocity_home = np.zeros(len(result))
    elo_velocity_away = np.zeros(len(result))
    elo_volatility_home = np.zeros(len(result))
    elo_volatility_away = np.zeros(len(result))

    for pos, (idx, row) in enumerate(result.iterrows()):
        h_id = int(row["home_team_id"])
        a_id = int(row["away_team_id"])

        # Snapshot velocity and volatility BEFORE this game
        for tid, vel_arr, vol_arr in [(h_id, elo_velocity_home, elo_volatility_home),
                                       (a_id, elo_velocity_away, elo_volatility_away)]:
            hist = team_elo_history.get(tid, [])
            if len(hist) >= 3:
                recent = hist[-MOMENTUM_WINDOW:]
                # Velocity: Elo change over window (rate of improvement/decline)
                vel_arr[pos] = recent[-1] - recent[0]
                # Volatility: std of Elo changes (noisy teams = less predictable)
                if len(recent) >= 3:
                    changes = np.diff(recent)
                    vol_arr[pos] = float(np.std(changes))

        # Update histories with current Elo (AFTER snapshot)
        team_elo_history.setdefault(h_id, []).append(elo_home_arr[pos])
        team_elo_history.setdefault(a_id, []).append(elo_away_arr[pos])
        # Keep bounded
        for tid in [h_id, a_id]:
            if len(team_elo_history[tid]) > MOMENTUM_WINDOW + 5:
                team_elo_history[tid] = team_elo_history[tid][-(MOMENTUM_WINDOW + 5):]

    result["elo_velocity_home"] = elo_velocity_home
    result["elo_velocity_away"] = elo_velocity_away
    result["elo_velocity_diff"] = elo_velocity_home - elo_velocity_away
    result["elo_volatility_home"] = elo_volatility_home
    result["elo_volatility_away"] = elo_volatility_away
    result["elo_volatility_diff"] = elo_volatility_home - elo_volatility_away

    return result


# ── Bullpen Game Score Features (for Elo overlay) ──

def compute_bullpen_game_scores(games: pd.DataFrame, pa: pd.DataFrame) -> pd.DataFrame:
    """Add per-game bullpen game score and fatigue features for the Elo overlay.

    Returns games with home_bp_gs, away_bp_gs (bullpen quality per game)
    and home_bp_fatigue, away_bp_fatigue (reliever outs in last 3 days).

    Requires home_starter_id / away_starter_id from add_starter_ids().
    """
    if "home_starter_id" not in games.columns or len(pa) == 0:
        return games

    # Identify reliever PAs (not by the starter)
    sp_map = pd.concat([
        games[["game_id", "home_team_id", "home_starter_id"]].rename(
            columns={"home_starter_id": "sp_id", "home_team_id": "team_id"}
        ).assign(half_inning="top"),
        games[["game_id", "away_team_id", "away_starter_id"]].rename(
            columns={"away_starter_id": "sp_id", "away_team_id": "team_id"}
        ).assign(half_inning="bottom"),
    ])

    hit_results = {"Single", "Double", "Triple", "Home Run"}
    out_results = {"Strikeout", "Lineout", "Flyout", "Groundout", "Pop Out",
                   "GIDP", "Double Play", "Forceout", "Sac Fly", "Sac Bunt",
                   "Fielders Choice"}

    pa_rp = pa.merge(sp_map, on=["game_id", "half_inning"])
    pa_rp = pa_rp[pa_rp["pitcher_id"] != pa_rp["sp_id"]].copy()
    pa_rp["is_out"] = pa_rp["result"].isin(out_results).astype(int)
    pa_rp["is_k"] = (pa_rp["result"] == "Strikeout").astype(int)
    pa_rp["is_bb"] = pa_rp["result"].isin({"Walk", "Intent Walk", "Hit By Pitch"}).astype(int)
    pa_rp["is_hit"] = pa_rp["result"].isin(hit_results).astype(int)
    pa_rp["is_hr"] = (pa_rp["result"] == "Home Run").astype(int)

    # Bullpen game score per game per team
    rp_stats = pa_rp.groupby(["game_id", "half_inning", "team_id"]).agg(
        outs=("is_out", "sum"), ks=("is_k", "sum"), bbs=("is_bb", "sum"),
        hits=("is_hit", "sum"), hrs=("is_hr", "sum"),
    ).reset_index()

    rp_stats["runs_est"] = 0.13 * (rp_stats["hits"] + rp_stats["bbs"]) + 0.37 * rp_stats["hrs"]
    rp_stats["raw_gs"] = (47.4 + 1.5 * rp_stats["outs"] + rp_stats["ks"]
                          - 2 * rp_stats["bbs"] - 2 * rp_stats["hits"]
                          - 3 * rp_stats["runs_est"] - 4 * rp_stats["hrs"])
    # Normalize to per-9-outs scale
    rp_stats["bp_gs"] = np.where(rp_stats["outs"] > 0,
                                  rp_stats["raw_gs"] * 9 / rp_stats["outs"], 50.0)

    home_bp = rp_stats[rp_stats["half_inning"] == "top"][["game_id", "bp_gs"]].rename(
        columns={"bp_gs": "home_bp_gs"})
    away_bp = rp_stats[rp_stats["half_inning"] == "bottom"][["game_id", "bp_gs"]].rename(
        columns={"bp_gs": "away_bp_gs"})

    result = games.merge(home_bp, on="game_id", how="left")
    result = result.merge(away_bp, on="game_id", how="left")

    # Bullpen fatigue: reliever outs in last 3 days per team
    bp_outs = pa_rp.groupby(["game_id", "team_id"])["is_out"].sum().reset_index()
    bp_outs = bp_outs.rename(columns={"is_out": "bp_outs"})
    bp_outs = bp_outs.merge(games[["game_id", "game_date"]].drop_duplicates(), on="game_id")
    bp_outs = bp_outs.sort_values("game_date")

    team_recent: dict[int, list[tuple]] = {}
    fatigue_map: dict[tuple, float] = {}

    for _, row in bp_outs.iterrows():
        tid = int(row["team_id"])
        gd = row["game_date"]
        gid = row["game_id"]

        recent = team_recent.get(tid, [])
        total = sum(o for d, o in recent if 0 < (gd - d).days <= 3)
        fatigue_map[(gid, tid)] = total

        recent.append((gd, row["bp_outs"]))
        team_recent[tid] = [(d, o) for d, o in recent if (gd - d).days <= 5]

    result["home_bp_fatigue"] = result.apply(
        lambda r: fatigue_map.get((r["game_id"], int(r["home_team_id"])), 0), axis=1)
    result["away_bp_fatigue"] = result.apply(
        lambda r: fatigue_map.get((r["game_id"], int(r["away_team_id"])), 0), axis=1)
    return result


# ── Rest / Schedule Features ──

def compute_rest_days(games: pd.DataFrame) -> pd.DataFrame:
    """Compute rest days, back-to-back, travel, series position features."""
    result = games.sort_values("game_date").copy()

    # Build all team appearances with a side tag to rejoin correctly
    home = result[["game_date", "home_team_id"]].rename(columns={"home_team_id": "tid"})
    home["_side"] = "home"
    away = result[["game_date", "away_team_id"]].rename(columns={"away_team_id": "tid"})
    away["_side"] = "away"
    all_apps = pd.concat([home, away]).sort_values("game_date")
    all_apps["prev_date"] = all_apps.groupby("tid")["game_date"].shift(1)
    all_apps["rest"] = (
        pd.to_datetime(all_apps["game_date"]) - pd.to_datetime(all_apps["prev_date"])
    ).dt.days.fillna(4)

    # Rejoin using the original DataFrame index (preserved through concat)
    result["home_rest"] = all_apps.loc[all_apps["_side"] == "home", "rest"].reindex(result.index).values
    result["away_rest"] = all_apps.loc[all_apps["_side"] == "away", "rest"].reindex(result.index).values
    result["home_b2b"] = (result["home_rest"] <= 1).astype(int)
    result["away_b2b"] = (result["away_rest"] <= 1).astype(int)
    result["rest_diff"] = result["home_rest"] - result["away_rest"]

    # Series position: detect consecutive games between same teams
    result["_matchup"] = result.apply(
        lambda r: tuple(sorted([r["home_team_id"], r["away_team_id"]])), axis=1
    )
    result["_new_series"] = (result["_matchup"] != result["_matchup"].shift(1)).astype(int)
    result["series_game"] = result.groupby(
        result["_new_series"].cumsum()
    ).cumcount() + 1
    result.drop(columns=["_matchup", "_new_series"], inplace=True)

    return result


# ── Park Factors ──

def compute_park_factors(games: pd.DataFrame) -> pd.DataFrame:
    """Estimate park run factors from historical data, walk-forward safe.

    For each game, park factor is computed from games strictly BEFORE that game.
    This avoids using future data (including test-season outcomes).
    """
    result = games.sort_values("game_date").copy()

    park_factors = np.ones(len(result))

    # Track cumulative stats per venue and league-wide
    venue_totals = {}   # venue -> (sum_runs, count)
    league_sum = 0.0
    league_count = 0

    # Track per-season venue stats for prior-season park factors
    season_venue_totals = {}  # (season, venue) -> (sum_runs, count)
    season_league = {}        # season -> (sum_runs, count)
    prior_park_factor = {}    # venue -> park_factor from last completed season

    prev_season = None

    for pos, (idx, row) in enumerate(result.iterrows()):
        venue = row["venue"]
        season = row["season"]

        # At season boundary, compute prior-season park factors
        if prev_season is not None and season != prev_season:
            s_league_sum, s_league_count = season_league.get(prev_season, (0, 0))
            if s_league_count >= 30:
                s_league_rpg = s_league_sum / s_league_count
                for v in set(k[1] for k in season_venue_totals if k[0] == prev_season):
                    sv_sum, sv_count = season_venue_totals.get((prev_season, v), (0, 0))
                    if sv_count >= 10:
                        raw_pf = (sv_sum / sv_count) / s_league_rpg
                        prior_park_factor[v] = (raw_pf * sv_count + 1.0 * 30) / (sv_count + 30)
        prev_season = season

        # Compute park factor from data BEFORE this game
        if league_count >= 30:
            league_rpg = league_sum / league_count
            v_sum, v_count = venue_totals.get(venue, (0.0, 0))
            if v_count >= 10:
                venue_rpg = v_sum / v_count
                raw_pf = venue_rpg / league_rpg
                # Regress toward prior-season factor (or 1.0 if no prior)
                prior = prior_park_factor.get(venue, 1.0)
                park_factors[pos] = (raw_pf * v_count + prior * 30) / (v_count + 30)
            elif venue in prior_park_factor:
                # Not enough current-season data: use prior-season park factor
                park_factors[pos] = prior_park_factor[venue]

        # Update cumulative stats with this game's outcome
        total_runs = row["total_runs"]
        league_sum += total_runs
        league_count += 1
        v_sum, v_count = venue_totals.get(venue, (0.0, 0))
        venue_totals[venue] = (v_sum + total_runs, v_count + 1)

        # Update per-season stats
        sv_sum, sv_count = season_venue_totals.get((season, venue), (0.0, 0))
        season_venue_totals[(season, venue)] = (sv_sum + total_runs, sv_count + 1)
        sl_sum, sl_count = season_league.get(season, (0.0, 0))
        season_league[season] = (sl_sum + total_runs, sl_count + 1)

    result["park_factor"] = park_factors
    return result


def compute_venue_hfa(games: pd.DataFrame) -> pd.DataFrame:
    """Compute venue-specific home field advantage residual, walk-forward safe.

    For each game, computes how much more the home team wins at this venue
    *beyond what Elo predicts*. This isolates the true venue effect (altitude,
    dimensions, crowd, turf) from team quality which Elo already captures.

    Requires elo_prob to already be computed on the games DataFrame.

    The residual is shrunk toward 0 with Bayesian regression (PRIOR_N
    pseudo-games at residual=0). This prevents overfitting on small venue
    samples while preserving real venue effects like Coors Field.
    """
    result = games.sort_values("game_date").copy()
    venue_hfa = np.full(len(result), 0.0)

    if "elo_prob" not in result.columns:
        result["venue_hfa"] = venue_hfa
        return result

    # Cumulative venue residual stats: venue -> (sum_of_residuals, count)
    venue_resid_sum: dict[str, float] = {}
    venue_resid_n: dict[str, int] = {}

    # Prior-season venue residuals for cross-season regression
    season_venue_resid_sum: dict[tuple, float] = {}
    season_venue_resid_n: dict[tuple, int] = {}
    prior_venue_resid: dict[str, float] = {}

    # Moderate shrinkage: ~150 pseudo-games at residual=0
    # With 400 games (5 seasons), data gets ~73% weight
    # With 80 games (1 season), data gets ~35% weight
    PRIOR_N = 150

    prev_season = None

    for pos, (idx, row) in enumerate(result.iterrows()):
        venue = row["venue"]
        season = row["season"]
        hw = row["home_win"]
        elo_p = row["elo_prob"]

        # At season boundary, snapshot prior-season venue residuals
        if prev_season is not None and season != prev_season:
            for v in set(k[1] for k in season_venue_resid_sum if k[0] == prev_season):
                sv_sum = season_venue_resid_sum.get((prev_season, v), 0.0)
                sv_n = season_venue_resid_n.get((prev_season, v), 0)
                if sv_n >= 20:
                    prior_venue_resid[v] = sv_sum / sv_n
        prev_season = season

        # Compute venue HFA residual from past data
        vsum = venue_resid_sum.get(venue, 0.0)
        vn = venue_resid_n.get(venue, 0)
        if vn >= 15:
            raw_resid = vsum / vn
            prior = prior_venue_resid.get(venue, 0.0)
            venue_hfa[pos] = (raw_resid * vn + prior * PRIOR_N) / (vn + PRIOR_N)
        elif venue in prior_venue_resid:
            venue_hfa[pos] = prior_venue_resid[venue] * 0.5  # extra shrinkage

        # Update cumulative stats AFTER computing feature
        if pd.notna(hw) and pd.notna(elo_p):
            residual = hw - elo_p
            venue_resid_sum[venue] = vsum + residual
            venue_resid_n[venue] = vn + 1

            season_venue_resid_sum[(season, venue)] = season_venue_resid_sum.get((season, venue), 0.0) + residual
            season_venue_resid_n[(season, venue)] = season_venue_resid_n.get((season, venue), 0) + 1

    result["venue_hfa"] = venue_hfa
    return result


# ── Team Features from Player Ratings ──

def compute_game_features(games: pd.DataFrame,
                           ratings: pd.DataFrame,
                           player_game_rv: pd.DataFrame,
                           projected_assignments: pd.DataFrame | None = None,
                           statcast_ratings: pd.DataFrame | None = None,
                           ) -> pd.DataFrame:
    """Compute team-level features from player ratings.

    Uses projected rosters (from roster_projection module) rather than
    actual PA data, so the model can price games before lineups are posted.

    Key MLB-specific features:
    - Starting pitcher rating (projected from rotation cycle)
    - Lineup aggregate batting ratings (projected top-9)
    - Bullpen quality (non-starter pitching ratings)
    """
    result = games.copy()

    # Build player-team-game mapping from projected assignments
    if projected_assignments is not None and len(projected_assignments) > 0:
        ptg = projected_assignments.copy()
    else:
        # Fallback: no team assignment available
        ptg = pd.DataFrame(columns=["game_id", "player_id", "is_home", "is_sp"])

    feat_list = []

    for _, row in result.iterrows():
        gid = row["game_id"]
        game_ratings = ratings[ratings["game_id"] == gid]

        if len(game_ratings) == 0:
            feat_list.append(_empty_feats())
            continue

        # Split into home/away using projected assignments
        game_ptg = ptg[ptg["game_id"] == gid]
        home_pids = game_ptg[game_ptg["is_home"] == 1]["player_id"].unique() if len(game_ptg) > 0 else []
        away_pids = game_ptg[game_ptg["is_home"] == 0]["player_id"].unique() if len(game_ptg) > 0 else []

        home_r = game_ratings[game_ratings["player_id"].isin(home_pids)]
        away_r = game_ratings[game_ratings["player_id"].isin(away_pids)]

        # Projected SP
        home_sp_ids = game_ptg[(game_ptg["is_home"] == 1) & (game_ptg["is_sp"] == 1)]["player_id"].values
        away_sp_ids = game_ptg[(game_ptg["is_home"] == 0) & (game_ptg["is_sp"] == 1)]["player_id"].values

        feats = _compute_team_feats(home_r, away_r, home_sp_ids, away_sp_ids,
                                     game_ratings, gid, statcast_ratings)
        feat_list.append(feats)

    feat_df = pd.DataFrame(feat_list, index=result.index)
    return pd.concat([result, feat_df], axis=1)


def _empty_feats() -> dict:
    return {
        # Batting lineup
        "home_bat_mean": 0, "away_bat_mean": 0, "bat_diff": 0,
        "home_bat_max": 0, "away_bat_max": 0, "bat_max_diff": 0,
        "home_bat_top3": 0, "away_bat_top3": 0, "bat_top3_diff": 0,
        "home_bat_std": 0, "away_bat_std": 0,
        # Starting pitcher
        "home_sp_rating": 0, "away_sp_rating": 0, "sp_diff": 0,
        # Bullpen
        "home_bp_mean": 0, "away_bp_mean": 0, "bp_diff": 0,
        # Combined
        "home_total_mean": 0, "away_total_mean": 0, "total_diff": 0,
        "home_count_bat": 0, "away_count_bat": 0, "count_bat_diff": 0,
        "home_count_bat_max": 0, "away_count_bat_max": 0, "count_bat_max_diff": 0,
        "home_count_bat_top3": 0, "away_count_bat_top3": 0, "count_bat_top3_diff": 0,
        "home_sp_count_skill": 0, "away_sp_count_skill": 0, "sp_count_diff": 0,
        "home_bp_count_skill": 0, "away_bp_count_skill": 0, "bp_count_diff": 0,
        # Statcast
        "home_sc_exit_velo": 0, "away_sc_exit_velo": 0,
        "home_sc_whiff_rate": 0, "away_sc_whiff_rate": 0,
    }


def _compute_team_feats(home_r, away_r, home_sp_ids, away_sp_ids,
                         all_ratings, gid, statcast_ratings) -> dict:
    def _safe_mean(s):
        return s.mean() if len(s) > 0 else 0.0

    feats = {}

    # Batting lineup ratings (exclude projected SP from batting aggregates)
    sp_set = set(home_sp_ids) | set(away_sp_ids)
    home_bat = home_r[
        (home_r["batting_rating"] != 0) & (~home_r["player_id"].isin(sp_set))
    ]["batting_rating"]
    away_bat = away_r[
        (away_r["batting_rating"] != 0) & (~away_r["player_id"].isin(sp_set))
    ]["batting_rating"]

    feats["home_bat_mean"] = _safe_mean(home_bat)
    feats["away_bat_mean"] = _safe_mean(away_bat)
    feats["bat_diff"] = feats["home_bat_mean"] - feats["away_bat_mean"]

    feats["home_bat_max"] = home_bat.max() if len(home_bat) > 0 else 0
    feats["away_bat_max"] = away_bat.max() if len(away_bat) > 0 else 0
    feats["bat_max_diff"] = feats["home_bat_max"] - feats["away_bat_max"]

    h_sorted = np.sort(home_bat.values)[-3:] if len(home_bat) >= 3 else home_bat.values
    a_sorted = np.sort(away_bat.values)[-3:] if len(away_bat) >= 3 else away_bat.values
    feats["home_bat_top3"] = h_sorted.mean() if len(h_sorted) > 0 else 0
    feats["away_bat_top3"] = a_sorted.mean() if len(a_sorted) > 0 else 0
    feats["bat_top3_diff"] = feats["home_bat_top3"] - feats["away_bat_top3"]

    feats["home_bat_std"] = home_bat.std() if len(home_bat) > 1 else 0
    feats["away_bat_std"] = away_bat.std() if len(away_bat) > 1 else 0

    # Starting pitcher ratings (from projected SP identity)
    home_sp_r = home_r[home_r["player_id"].isin(home_sp_ids)]["pitching_rating"]
    away_sp_r = away_r[away_r["player_id"].isin(away_sp_ids)]["pitching_rating"]

    feats["home_sp_rating"] = home_sp_r.max() if len(home_sp_r) > 0 else 0
    feats["away_sp_rating"] = away_sp_r.max() if len(away_sp_r) > 0 else 0
    feats["sp_diff"] = feats["home_sp_rating"] - feats["away_sp_rating"]

    # Bullpen = pitchers on team who are NOT the projected SP
    home_pitch = home_r[
        (home_r["pitching_rating"] != 0) & (~home_r["player_id"].isin(home_sp_ids))
    ]["pitching_rating"]
    away_pitch = away_r[
        (away_r["pitching_rating"] != 0) & (~away_r["player_id"].isin(away_sp_ids))
    ]["pitching_rating"]

    feats["home_bp_mean"] = _safe_mean(home_pitch)
    feats["away_bp_mean"] = _safe_mean(away_pitch)
    feats["bp_diff"] = feats["home_bp_mean"] - feats["away_bp_mean"]

    # Combined team strength
    feats["home_total_mean"] = _safe_mean(home_r["total_rating"])
    feats["away_total_mean"] = _safe_mean(away_r["total_rating"])
    feats["total_diff"] = feats["home_total_mean"] - feats["away_total_mean"]

    # Count-management skill (wOBA-delta per pitch)
    if "count_bat_rating" in home_r.columns:
        home_cnt_bat = home_r[~home_r["player_id"].isin(sp_set)]["count_bat_rating"]
        away_cnt_bat = away_r[~away_r["player_id"].isin(sp_set)]["count_bat_rating"]
        feats["home_count_bat"] = _safe_mean(home_cnt_bat)
        feats["away_count_bat"] = _safe_mean(away_cnt_bat)
        feats["count_bat_diff"] = feats["home_count_bat"] - feats["away_count_bat"]

        # Top count-skill batter
        feats["home_count_bat_max"] = home_cnt_bat.max() if len(home_cnt_bat) > 0 else 0
        feats["away_count_bat_max"] = away_cnt_bat.max() if len(away_cnt_bat) > 0 else 0
        feats["count_bat_max_diff"] = feats["home_count_bat_max"] - feats["away_count_bat_max"]

        # Top-3 count-skill batters
        h_cnt_top3 = np.sort(home_cnt_bat.values)[-3:] if len(home_cnt_bat) >= 3 else home_cnt_bat.values
        a_cnt_top3 = np.sort(away_cnt_bat.values)[-3:] if len(away_cnt_bat) >= 3 else away_cnt_bat.values
        feats["home_count_bat_top3"] = h_cnt_top3.mean() if len(h_cnt_top3) > 0 else 0
        feats["away_count_bat_top3"] = a_cnt_top3.mean() if len(a_cnt_top3) > 0 else 0
        feats["count_bat_top3_diff"] = feats["home_count_bat_top3"] - feats["away_count_bat_top3"]

        home_sp_cnt = home_r[home_r["player_id"].isin(home_sp_ids)]["count_pitch_rating"]
        away_sp_cnt = away_r[away_r["player_id"].isin(away_sp_ids)]["count_pitch_rating"]
        feats["home_sp_count_skill"] = home_sp_cnt.max() if len(home_sp_cnt) > 0 else 0
        feats["away_sp_count_skill"] = away_sp_cnt.max() if len(away_sp_cnt) > 0 else 0
        feats["sp_count_diff"] = feats["home_sp_count_skill"] - feats["away_sp_count_skill"]

        # Bullpen count-management skill
        home_bp_cnt = home_r[
            (~home_r["player_id"].isin(home_sp_ids)) & (home_r["count_pitch_rating"] != 0)
        ]["count_pitch_rating"]
        away_bp_cnt = away_r[
            (~away_r["player_id"].isin(away_sp_ids)) & (away_r["count_pitch_rating"] != 0)
        ]["count_pitch_rating"]
        feats["home_bp_count_skill"] = _safe_mean(home_bp_cnt)
        feats["away_bp_count_skill"] = _safe_mean(away_bp_cnt)
        feats["bp_count_diff"] = feats["home_bp_count_skill"] - feats["away_bp_count_skill"]
    else:
        feats["home_count_bat"] = 0
        feats["away_count_bat"] = 0
        feats["count_bat_diff"] = 0
        feats["home_count_bat_max"] = 0
        feats["away_count_bat_max"] = 0
        feats["count_bat_max_diff"] = 0
        feats["home_count_bat_top3"] = 0
        feats["away_count_bat_top3"] = 0
        feats["count_bat_top3_diff"] = 0
        feats["home_sp_count_skill"] = 0
        feats["away_sp_count_skill"] = 0
        feats["sp_count_diff"] = 0
        feats["home_bp_count_skill"] = 0
        feats["away_bp_count_skill"] = 0
        feats["bp_count_diff"] = 0

    # Statcast features
    feats["home_sc_exit_velo"] = 0
    feats["away_sc_exit_velo"] = 0
    feats["home_sc_whiff_rate"] = 0
    feats["away_sc_whiff_rate"] = 0

    if statcast_ratings is not None and len(statcast_ratings) > 0:
        game_sc = statcast_ratings[statcast_ratings["game_id"] == gid]
        if len(game_sc) > 0:
            home_sc = game_sc[game_sc["player_id"].isin(
                home_r["player_id"].values if len(home_r) > 0 else []
            )]
            away_sc = game_sc[game_sc["player_id"].isin(
                away_r["player_id"].values if len(away_r) > 0 else []
            )]
            if "sc_exit_velo" in home_sc.columns:
                feats["home_sc_exit_velo"] = _safe_mean(home_sc["sc_exit_velo"])
                feats["away_sc_exit_velo"] = _safe_mean(away_sc["sc_exit_velo"])
            if "sc_whiff_rate" in home_sc.columns:
                feats["home_sc_whiff_rate"] = _safe_mean(home_sc["sc_whiff_rate"])
                feats["away_sc_whiff_rate"] = _safe_mean(away_sc["sc_whiff_rate"])

    return feats


# ── Evaluation ──

def evaluate(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    return {
        "log_loss": log_loss(y_true, y_prob),
        "auc": roc_auc_score(y_true, y_prob),
        "acc": accuracy_score(y_true, (y_prob >= 0.5).astype(int)),
    }
