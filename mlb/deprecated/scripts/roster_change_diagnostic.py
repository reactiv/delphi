#!/usr/bin/env python3
"""Diagnose whether roster changes predict model errors.

We can infer from PA data:
  1. Lineup composition changes (new batter IDs vs recent lineups)
  2. Key player absences (high-wOBA batters missing)
  3. SP changes (new pitcher, long absence, debut)

If these correlate with model residuals, they're exploitable signals.

Usage:
    uv run scripts/roster_change_diagnostic.py
"""
from __future__ import annotations

import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mlb import config
from elo_538_baseline import compute_sp_game_scores, compute_bullpen_features, run_elo_538
from elo_consolidated import (
    run_elo_consolidated, compute_sp_outs, compute_pitcher_handedness,
    extract_starting_lineups, precompute_lineup_overlays, compute_venue_offsets,
    eval_per_season, TEST_SEASONS,
    BATTER_WOBA_DEFAULT,
)
from error_analysis import ABBR_MAP


def compute_roster_signals(games: pd.DataFrame, pa: pd.DataFrame,
                           lineups: dict) -> pd.DataFrame:
    """Compute per-game roster change signals for both teams.

    Returns DataFrame with game_id and signal columns.
    """
    sorted_games = games.sort_values("game_date").copy()

    # Track per-team state
    # Recent lineups: {team_id: deque of last N lineup sets}
    from collections import deque
    LOOKBACK = 20
    team_recent_lineups: dict[int, deque] = defaultdict(lambda: deque(maxlen=LOOKBACK))
    team_recent_sps: dict[int, deque] = defaultdict(lambda: deque(maxlen=LOOKBACK))

    # Track per-player wOBA (reuse the same EWMA approach)
    batter_woba: dict[int, float] = {}
    HALFLIFE = 15
    alpha = 1 - 0.5 ** (1 / HALFLIFE)

    # Build per-game batter wOBA from PA data
    pa_w = pa.copy()
    WOBA_MAP = {
        "Walk": 0.69, "Intent Walk": 0.69, "Hit By Pitch": 0.72,
        "Single": 0.87, "Double": 1.22, "Triple": 1.58, "Home Run": 2.01,
        "Strikeout": 0, "Groundout": 0, "Flyout": 0, "Lineout": 0,
        "Pop Out": 0, "GIDP": 0, "Double Play": 0, "Forceout": 0,
        "Sac Fly": 0, "Sac Bunt": 0, "Fielders Choice": 0,
    }
    pa_w["woba"] = pa_w["result"].map(WOBA_MAP)
    pa_w = pa_w.dropna(subset=["woba"])
    bgw = pa_w.groupby(["game_id", "batter_id"])["woba"].mean().to_dict()

    # SP tracking
    sp_last_start: dict[int, int] = {}  # pitcher_id -> game_number
    sp_career_starts: dict[int, int] = defaultdict(int)  # pitcher_id -> total starts

    prev_season = None
    signals = []

    for game_num, (_, row) in enumerate(sorted_games.iterrows()):
        gid = row["game_id"]
        yr = row["season"]
        h_id, a_id = int(row["home_team_id"]), int(row["away_team_id"])

        if prev_season is not None and yr != prev_season:
            # Season reset: clear recent lineups but keep player wOBA
            for t in team_recent_lineups:
                team_recent_lineups[t].clear()
            for t in team_recent_sps:
                team_recent_sps[t].clear()
            for b in batter_woba:
                batter_woba[b] = 0.5 * BATTER_WOBA_DEFAULT + 0.5 * batter_woba[b]
        prev_season = yr

        h_lineup, a_lineup = lineups.get(gid, ([], []))

        rec = {"game_id": gid, "season": yr}

        for side, tid, lineup, sp_col in [
            ("home", h_id, h_lineup, "home_sp"),
            ("away", a_id, a_lineup, "away_sp"),
        ]:
            recent = team_recent_lineups[tid]

            # Signal 1: Lineup continuity — fraction of batters seen in last N games
            if len(recent) >= 5 and len(lineup) >= 7:
                recent_batters = set()
                for prev_lineup in recent:
                    recent_batters.update(prev_lineup)
                overlap = sum(1 for b in lineup if b in recent_batters)
                continuity = overlap / len(lineup)
                # Also: number of "new faces" (never seen in recent games)
                new_faces = sum(1 for b in lineup if b not in recent_batters)
            else:
                continuity = 1.0
                new_faces = 0

            # Signal 2: Lineup quality change
            if len(recent) >= 5 and len(lineup) >= 7:
                current_woba = np.mean([batter_woba.get(b, BATTER_WOBA_DEFAULT)
                                        for b in lineup])
                # Average wOBA of recent lineups
                recent_wobas = []
                for prev_lineup in recent:
                    if len(prev_lineup) >= 7:
                        recent_wobas.append(
                            np.mean([batter_woba.get(b, BATTER_WOBA_DEFAULT)
                                     for b in prev_lineup])
                        )
                if recent_wobas:
                    avg_recent_woba = np.mean(recent_wobas)
                    woba_change = current_woba - avg_recent_woba
                else:
                    woba_change = 0.0
            else:
                current_woba = BATTER_WOBA_DEFAULT
                woba_change = 0.0

            # Signal 3: SP freshness / debut
            sp_id = row.get(sp_col)
            if pd.notna(sp_id):
                sp_id = int(sp_id)
                games_since_last = game_num - sp_last_start.get(sp_id, game_num)
                is_debut = sp_career_starts[sp_id] == 0
                career_starts = sp_career_starts[sp_id]

                # Update SP tracking
                sp_last_start[sp_id] = game_num
                sp_career_starts[sp_id] += 1
            else:
                games_since_last = 0
                is_debut = False
                career_starts = 0

            # Signal 4: Missing top batters
            # Check if any of the team's most frequent recent batters are absent
            if len(recent) >= 10 and len(lineup) >= 7:
                # Count frequency of each batter in recent lineups
                freq: dict[int, int] = defaultdict(int)
                for prev_lineup in recent:
                    for b in prev_lineup:
                        freq[b] += 1
                # "Regulars" = appeared in >60% of recent games
                threshold = len(recent) * 0.6
                regulars = {b for b, c in freq.items() if c >= threshold}
                missing_regulars = regulars - set(lineup)
                n_missing_regulars = len(missing_regulars)
                # Quality of missing regulars
                if missing_regulars:
                    missing_quality = np.mean([batter_woba.get(b, BATTER_WOBA_DEFAULT)
                                               for b in missing_regulars])
                else:
                    missing_quality = 0.0
            else:
                n_missing_regulars = 0
                missing_quality = 0.0

            rec[f"{side}_continuity"] = continuity
            rec[f"{side}_new_faces"] = new_faces
            rec[f"{side}_woba_change"] = woba_change
            rec[f"{side}_sp_games_since"] = games_since_last
            rec[f"{side}_sp_debut"] = int(is_debut)
            rec[f"{side}_sp_career_starts"] = career_starts
            rec[f"{side}_missing_regulars"] = n_missing_regulars
            rec[f"{side}_missing_quality"] = missing_quality

            # Update lineup history
            if len(lineup) >= 7:
                team_recent_lineups[tid].append(lineup)
            # Update recent SPs
            if pd.notna(row.get(sp_col)):
                team_recent_sps[tid].append(int(row[sp_col]))

        signals.append(rec)

        # Post-game: update batter wOBA
        for lineup in [h_lineup, a_lineup]:
            for bid in lineup:
                gw = bgw.get((gid, bid))
                if gw is not None:
                    if bid in batter_woba:
                        batter_woba[bid] = (1 - alpha) * batter_woba[bid] + alpha * gw
                    else:
                        batter_woba[bid] = 0.5 * BATTER_WOBA_DEFAULT + 0.5 * gw

    return pd.DataFrame(signals)


def main():
    print("Loading data...")
    games = pd.read_parquet(config.PARSED_DIR / "games.parquet")
    games["game_date"] = pd.to_datetime(games["game_date"])
    pa_files = sorted(config.PARSED_DIR.glob("plate_appearances_*.parquet"))
    pa = pd.concat([pd.read_parquet(f) for f in pa_files], ignore_index=True)

    print("Computing features...")
    games = compute_sp_game_scores(games, pa)
    games = compute_bullpen_features(games, pa)
    sp_outs_map = compute_sp_outs(games, pa)
    pitcher_hand = compute_pitcher_handedness(pa)
    lineups = extract_starting_lineups(pa)
    lineup_overlays = precompute_lineup_overlays(games, lineups, pa)
    games_basic = run_elo_538(games.copy(), use_sp=True, use_bullpen=True)
    games_v = games.merge(games_basic[["game_id", "elo_prob"]], on="game_id", how="left")
    venue_offsets = compute_venue_offsets(games_v, prior_n=100)

    print("Running consolidated Elo...")
    result = run_elo_consolidated(
        games, pitcher_hand=pitcher_hand, sp_outs_map=sp_outs_map,
        venue_offsets=venue_offsets, lineup_overlays=lineup_overlays,
        credit_split=1.0, hand_weight=0.20,
        ip_weight_rgs=True, use_venue=True, lineup_coeff=2.0,
    )

    print("Computing roster change signals...")
    signals = compute_roster_signals(games, pa, lineups)

    # Merge signals with results
    df = result.merge(signals, on="game_id", suffixes=("", "_sig"))
    df = df[df["season"].isin(TEST_SEASONS) & (df["season_type"] == "regular")
            & df["home_win"].notna()].copy()

    # Compute residual (positive = home won more than predicted)
    df["residual"] = df["home_win"] - df["elo_prob"]

    # Compute differential signals (home - away)
    df["continuity_diff"] = df["home_continuity"] - df["away_continuity"]
    df["new_faces_diff"] = df["home_new_faces"] - df["away_new_faces"]
    df["woba_change_diff"] = df["home_woba_change"] - df["away_woba_change"]
    df["sp_debut_any"] = df["home_sp_debut"] | df["away_sp_debut"]
    df["missing_reg_diff"] = df["home_missing_regulars"] - df["away_missing_regulars"]

    print(f"\nAnalyzing {len(df)} games...")

    # ═══════════════════════════════════════════════════════
    # 1. Correlations between signals and residuals
    # ═══════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("SIGNAL CORRELATIONS WITH MODEL RESIDUAL")
    print("=" * 80)
    print("  (positive r = when signal is high, home team outperforms model)\n")

    signal_cols = [
        ("continuity_diff", "Lineup continuity (home-away)"),
        ("new_faces_diff", "New faces (home-away)"),
        ("woba_change_diff", "wOBA change (home-away)"),
        ("missing_reg_diff", "Missing regulars (home-away)"),
        ("home_sp_debut", "Home SP debut"),
        ("away_sp_debut", "Away SP debut"),
        ("home_sp_career_starts", "Home SP career starts"),
        ("away_sp_career_starts", "Away SP career starts"),
        ("home_missing_regulars", "Home missing regulars"),
        ("away_missing_regulars", "Away missing regulars"),
        ("home_woba_change", "Home wOBA change"),
        ("away_woba_change", "Away wOBA change"),
    ]

    for col, label in signal_cols:
        valid = df[df[col].notna() & (df[col] != 0)] if col not in ["home_sp_career_starts", "away_sp_career_starts", "continuity_diff"] else df[df[col].notna()]
        r = valid["residual"].corr(valid[col])
        n = len(valid)
        # t-statistic
        if abs(r) > 0 and n > 2:
            t = r * np.sqrt((n - 2) / (1 - r**2))
        else:
            t = 0
        sig = "***" if abs(t) > 3.29 else "**" if abs(t) > 2.58 else "*" if abs(t) > 1.96 else ""
        print(f"  {label:<35s}  r={r:+.4f}  t={t:+.2f}  n={n:>5d}  {sig}")

    # ═══════════════════════════════════════════════════════
    # 2. Bucketed analysis: games with roster changes
    # ═══════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("IMPACT OF LINEUP CHANGES ON MODEL ACCURACY")
    print("=" * 80)

    # Join with odds
    odds = pd.read_csv(config.PROJECT_ROOT / "sportsbook_odds_all.csv")
    odds["date"] = pd.to_datetime(odds["date"])
    odds["home_abbr"] = odds["home_abbr"].replace(ABBR_MAP)
    odds["away_abbr"] = odds["away_abbr"].replace(ABBR_MAP)
    df2 = df.merge(
        odds[["date", "home_abbr", "away_abbr", "market_prob"]],
        left_on=["game_date", "home_team_abbr", "away_team_abbr"],
        right_on=["date", "home_abbr", "away_abbr"], how="inner",
    )
    df2 = df2[df2["market_prob"].notna()].copy()

    # Bucket by max new faces (either team)
    df2["max_new_faces"] = df2[["home_new_faces", "away_new_faces"]].max(axis=1)
    df2["max_missing_reg"] = df2[["home_missing_regulars", "away_missing_regulars"]].max(axis=1)

    print(f"\n  By max new faces (either team):")
    print(f"    {'Bucket':<20s} {'N':>5s}  {'ModAUC':>7s} {'MktAUC':>7s} {'Δ':>8s}  {'ModBrier':>8s} {'MktBrier':>8s}")
    for label, lo, hi in [("0 new faces", 0, 0), ("1 new face", 1, 1),
                           ("2 new faces", 2, 2), ("3+ new faces", 3, 99)]:
        mask = (df2["max_new_faces"] >= lo) & (df2["max_new_faces"] <= hi)
        sdf = df2[mask]
        if len(sdf) < 100:
            continue
        y = sdf["home_win"].values
        m_auc = roc_auc_score(y, sdf["elo_prob"].clip(0.01, 0.99))
        c_auc = roc_auc_score(y, sdf["market_prob"].clip(0.01, 0.99))
        m_brier = ((sdf["elo_prob"].values - y) ** 2).mean()
        c_brier = ((sdf["market_prob"].values - y) ** 2).mean()
        print(f"    {label:<20s} {len(sdf):>5d}  {m_auc:7.4f} {c_auc:7.4f} {m_auc-c_auc:+8.4f}  "
              f"{m_brier:8.4f} {c_brier:8.4f}")

    print(f"\n  By max missing regulars (either team):")
    print(f"    {'Bucket':<20s} {'N':>5s}  {'ModAUC':>7s} {'MktAUC':>7s} {'Δ':>8s}  {'ModBrier':>8s} {'MktBrier':>8s}")
    for label, lo, hi in [("0 missing", 0, 0), ("1 missing", 1, 1),
                           ("2 missing", 2, 2), ("3+ missing", 3, 99)]:
        mask = (df2["max_missing_reg"] >= lo) & (df2["max_missing_reg"] <= hi)
        sdf = df2[mask]
        if len(sdf) < 100:
            continue
        y = sdf["home_win"].values
        m_auc = roc_auc_score(y, sdf["elo_prob"].clip(0.01, 0.99))
        c_auc = roc_auc_score(y, sdf["market_prob"].clip(0.01, 0.99))
        m_brier = ((sdf["elo_prob"].values - y) ** 2).mean()
        c_brier = ((sdf["market_prob"].values - y) ** 2).mean()
        print(f"    {label:<20s} {len(sdf):>5d}  {m_auc:7.4f} {c_auc:7.4f} {m_auc-c_auc:+8.4f}  "
              f"{m_brier:8.4f} {c_brier:8.4f}")

    # ═══════════════════════════════════════════════════════
    # 3. SP debut / low experience impact
    # ═══════════════════════════════════════════════════════
    print(f"\n  By SP experience:")
    df2["min_sp_starts"] = df2[["home_sp_career_starts", "away_sp_career_starts"]].min(axis=1)
    print(f"    {'Bucket':<20s} {'N':>5s}  {'ModAUC':>7s} {'MktAUC':>7s} {'Δ':>8s}")
    for label, lo, hi in [("Debut (0 starts)", 0, 0), ("1-5 starts", 1, 5),
                           ("6-15 starts", 6, 15), ("16-30 starts", 16, 30),
                           ("31+ starts", 31, 9999)]:
        mask = (df2["min_sp_starts"] >= lo) & (df2["min_sp_starts"] <= hi)
        sdf = df2[mask]
        if len(sdf) < 50:
            continue
        y = sdf["home_win"].values
        m_auc = roc_auc_score(y, sdf["elo_prob"].clip(0.01, 0.99))
        c_auc = roc_auc_score(y, sdf["market_prob"].clip(0.01, 0.99))
        print(f"    {label:<20s} {len(sdf):>5d}  {m_auc:7.4f} {c_auc:7.4f} {m_auc-c_auc:+8.4f}")

    # ═══════════════════════════════════════════════════════
    # 4. wOBA change as predictor
    # ═══════════════════════════════════════════════════════
    print(f"\n" + "=" * 80)
    print("wOBA CHANGE AS RESIDUAL PREDICTOR")
    print("=" * 80)

    # When home team's lineup got better (positive woba_change) but model
    # doesn't fully account for it, residuals should be positive
    df2["woba_change_abs_max"] = df2[["home_woba_change", "away_woba_change"]].abs().max(axis=1)

    print(f"\n  By absolute wOBA change magnitude:")
    print(f"    {'Bucket':<25s} {'N':>5s}  {'Avg|change|':>12s}  {'AvgResid':>9s}  {'ModAUC':>7s} {'MktAUC':>7s} {'Δ':>8s}")
    for label, lo, hi in [("Tiny (<0.002)", 0, 0.002), ("Small (0.002-0.005)", 0.002, 0.005),
                           ("Medium (0.005-0.010)", 0.005, 0.010),
                           ("Large (0.010-0.020)", 0.010, 0.020),
                           ("Huge (>0.020)", 0.020, 1.0)]:
        mask = (df2["woba_change_abs_max"] >= lo) & (df2["woba_change_abs_max"] < hi)
        sdf = df2[mask]
        if len(sdf) < 100:
            continue
        y = sdf["home_win"].values
        avg_change = sdf["woba_change_abs_max"].mean()
        avg_resid = sdf["residual"].mean()
        m_auc = roc_auc_score(y, sdf["elo_prob"].clip(0.01, 0.99))
        c_auc = roc_auc_score(y, sdf["market_prob"].clip(0.01, 0.99))
        print(f"    {label:<25s} {len(sdf):>5d}  {avg_change:12.4f}  {avg_resid:+9.4f}  "
              f"{m_auc:7.4f} {c_auc:7.4f} {m_auc-c_auc:+8.4f}")

    # ═══════════════════════════════════════════════════════
    # 5. Jun-Jul specific: do roster changes explain the gap?
    # ═══════════════════════════════════════════════════════
    print(f"\n" + "=" * 80)
    print("JUN-JUL: DO ROSTER CHANGES EXPLAIN THE GAP?")
    print("=" * 80)

    df2["month"] = df2["game_date"].dt.month

    for period, months in [("Apr-May", [3, 4, 5]), ("Jun-Jul", [6, 7]), ("Aug-Sep", [8, 9, 10])]:
        sdf = df2[df2["month"].isin(months)]
        if len(sdf) < 200:
            continue
        avg_new = sdf["max_new_faces"].mean()
        avg_missing = sdf["max_missing_reg"].mean()
        avg_woba_ch = sdf["woba_change_abs_max"].mean()
        print(f"  {period}: avg new_faces={avg_new:.2f}  avg missing_reg={avg_missing:.2f}  "
              f"avg |wOBA_change|={avg_woba_ch:.4f}")

    # Do games with high roster change have worse model performance specifically in Jun-Jul?
    jj = df2[df2["month"].isin([6, 7])].copy()
    rest = df2[~df2["month"].isin([6, 7])].copy()

    print(f"\n  Jun-Jul games with high roster change (new_faces >= 2):")
    for label, data in [("Jun-Jul", jj), ("Rest of year", rest)]:
        high_change = data[data["max_new_faces"] >= 2]
        low_change = data[data["max_new_faces"] == 0]
        if len(high_change) < 100 or len(low_change) < 100:
            continue
        for clabel, sdf in [("  High change", high_change), ("  Low change", low_change)]:
            y = sdf["home_win"].values
            m_auc = roc_auc_score(y, sdf["elo_prob"].clip(0.01, 0.99))
            c_auc = roc_auc_score(y, sdf["market_prob"].clip(0.01, 0.99))
            print(f"    {label} {clabel}: n={len(sdf):>4d}  ModAUC={m_auc:.4f}  "
                  f"MktAUC={c_auc:.4f}  Δ={m_auc-c_auc:+.4f}")

    print("\nDone.")


if __name__ == "__main__":
    main()
