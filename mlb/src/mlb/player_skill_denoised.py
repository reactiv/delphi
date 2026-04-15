"""Denoised PandaSkill: credit allocation with physics-based contributions.

Replaces raw box-score shares with denoised contribution metrics:
- Batters: xwOBA (contact quality), run value, plate discipline
- Pitchers: Stuff+, command error, xwOBA-against
- Target: Pythagorean win probability (not binary W/L)

This integrates xwOBA, Stuff+, pitch command, and hierarchical Bayes
as INPUT DENOISING rather than standalone predictors.

Pipeline:
1. Compute denoised per-player-per-game contributions from pitch data
2. Compute share-of-team for each contribution metric
3. Train PScore model: denoised shares → Pythagorean win%
4. Update OpenSkill FFA ratings from PScores
5. Aggregate to team features for game prediction
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, mean_squared_error
from openskill.models import PlackettLuce

from mlb.xwoba_model import _map_pa_to_woba
from mlb.stuff_model import prepare_stuff_features, STUFF_FEATURES
from mlb.pitch_command import compute_pitcher_command_metrics, COMMAND_METRICS
from mlb.hierarchical_bayes import compute_shrunk_ratings


# ── Denoised contribution features ──

def compute_batter_contributions(pitches: pd.DataFrame,
                                  pa: pd.DataFrame,
                                  xwoba_model=None) -> pd.DataFrame:
    """Compute denoised per-batter-per-game contributions from pitch data.

    Returns one row per (game_id, batter_id, team_name) with:
    - xwoba: expected wOBA from batted ball physics (denoised batting quality)
    - actual_woba: raw wOBA from outcomes (for comparison)
    - chase_rate: swing rate on pitches outside zone (plate discipline)
    - whiff_rate: swinging strike rate (contact ability)
    - n_pa: plate appearances (for weighting)
    """
    # Batted ball quality (xwOBA)
    bb = pitches[pitches["exit_velocity"].notna()].copy()
    bb = bb.merge(pa[["game_id", "pa_number", "result"]], on=["game_id", "pa_number"], how="left")
    bb["woba_value"] = _map_pa_to_woba(bb["result"])

    if xwoba_model is not None:
        features = xwoba_model._xwoba_features
        if "bat_speed" in features:
            bb["bat_speed"] = pd.to_numeric(bb["bat_speed"], errors="coerce")
            bb["bat_speed"] = bb["bat_speed"].fillna(bb["bat_speed"].median())
        X = bb[features].values
        valid = ~np.isnan(X).any(axis=1)
        bb["xwoba"] = np.nan
        if valid.sum() > 0:
            bb.loc[valid, "xwoba"] = xwoba_model.predict(X[valid]).clip(0, 2.5)
    else:
        bb["xwoba"] = bb["woba_value"]  # fallback to actual

    batter_bb = bb.groupby(["game_id", "batter_id"]).agg(
        xwoba=("xwoba", "mean"),
        actual_woba=("woba_value", "mean"),
        n_batted_balls=("xwoba", "count"),
    ).reset_index()

    # Plate discipline from all pitches
    from mlb.statcast_features import _is_in_zone, _is_swing, _is_swinging_strike
    df = pitches.copy()
    df["bat_speed"] = pd.to_numeric(df["bat_speed"], errors="coerce")
    in_zone = _is_in_zone(df["strike_zone"])
    is_swing = _is_swing(df["bat_speed"])
    is_ss = _is_swinging_strike(df["pitch_call"], df["bat_speed"])
    df["out_of_zone"] = (~in_zone & df["strike_zone"].notna()).astype(int)
    df["chase"] = (df["out_of_zone"] & is_swing).astype(int)
    df["is_whiff"] = is_ss.astype(int)
    df["is_swing"] = is_swing.astype(int)

    discipline = df.groupby(["game_id", "batter_id"]).agg(
        chases=("chase", "sum"),
        out_of_zone_pitches=("out_of_zone", "sum"),
        total_whiffs=("is_whiff", "sum"),
        total_swings=("is_swing", "sum"),
        total_pitches=("pitch_call", "count"),
    ).reset_index()
    discipline["chase_rate"] = discipline["chases"] / discipline["out_of_zone_pitches"].clip(lower=1)
    discipline["whiff_rate"] = discipline["total_whiffs"] / discipline["total_swings"].clip(lower=1)

    # Merge
    result = batter_bb.merge(
        discipline[["game_id", "batter_id", "chase_rate", "whiff_rate", "total_pitches"]],
        on=["game_id", "batter_id"], how="outer"
    )

    # Count PAs
    pa_counts = pa.groupby(["game_id", "batter_id"]).size().reset_index(name="n_pa")
    result = result.merge(pa_counts, on=["game_id", "batter_id"], how="left")
    result["n_pa"] = result["n_pa"].fillna(0).astype(int)

    return result


def compute_pitcher_contributions(pitches: pd.DataFrame,
                                   stuff_model=None) -> pd.DataFrame:
    """Compute denoised per-pitcher-per-game contributions from pitch data.

    Returns one row per (game_id, pitcher_id) with:
    - stuff_plus: pitch quality from physics (denoised pitcher stuff)
    - command_error: execution vs intent (denoised command)
    - edge_pct: % of pitches on zone edge
    - zone_command: % of intended zone pitches that hit zone
    - n_pitches: total pitches (for weighting)
    """
    # Stuff+ per pitch → aggregate per game
    if stuff_model is not None:
        featured = prepare_stuff_features(pitches)
        if len(featured) > 0:
            features = stuff_model._stuff_features
            X = featured[features].values
            valid = ~np.isnan(X).any(axis=1)
            featured["stuff_raw"] = np.nan
            if valid.sum() > 0:
                featured.loc[valid, "stuff_raw"] = stuff_model.predict(X[valid])

            # Scale to Stuff+
            mean_pred = featured["stuff_raw"].mean()
            std_pred = featured["stuff_raw"].std()
            if std_pred < 1e-6:
                std_pred = 1.0
            featured["stuff_plus"] = 100 + (featured["stuff_raw"] - mean_pred) / std_pred * 10

            stuff_game = featured.groupby(["game_id", "pitcher_id"]).agg(
                stuff_plus=("stuff_plus", "mean"),
            ).reset_index()
        else:
            stuff_game = pd.DataFrame(columns=["game_id", "pitcher_id", "stuff_plus"])
    else:
        stuff_game = pd.DataFrame(columns=["game_id", "pitcher_id", "stuff_plus"])

    # Command metrics
    cmd_game = compute_pitcher_command_metrics(pitches)

    # Pitch counts
    pitch_counts = pitches.groupby(["game_id", "pitcher_id"]).size().reset_index(name="n_pitches")

    # Merge all
    result = pitch_counts.copy()
    if len(stuff_game) > 0:
        result = result.merge(stuff_game, on=["game_id", "pitcher_id"], how="left")
    else:
        result["stuff_plus"] = np.nan

    if len(cmd_game) > 0:
        result = result.merge(
            cmd_game[["game_id", "pitcher_id", "command_error", "edge_pct", "zone_command"]],
            on=["game_id", "pitcher_id"], how="left"
        )
    else:
        for col in ["command_error", "edge_pct", "zone_command"]:
            result[col] = np.nan

    return result


# ── Share-of-team computation ──

BATTER_CONTRIB_COLS = ["xwoba", "chase_rate", "whiff_rate"]
PITCHER_CONTRIB_COLS = ["stuff_plus", "command_error", "edge_pct", "zone_command"]


def compute_denoised_shares(batter_contrib: pd.DataFrame,
                             pitcher_contrib: pd.DataFrame,
                             player_stats: pd.DataFrame,
                             games: pd.DataFrame) -> pd.DataFrame:
    """Compute share-of-team denoised contributions.

    Maps batters and pitchers to their teams, computes team totals,
    then each player's share.
    """
    # Get team assignment from player_game_stats
    team_map = player_stats[["player_id", "game_id", "team_name"]].drop_duplicates()

    # ── Batter shares ──
    bat = batter_contrib.merge(
        team_map.rename(columns={"player_id": "batter_id"}),
        on=["game_id", "batter_id"], how="left"
    )

    # Team totals for normalization
    for col in BATTER_CONTRIB_COLS:
        team_total = bat.groupby(["game_id", "team_name"])[col].transform("mean")
        bat[f"{col}_share"] = bat[col] / team_total.clip(lower=0.001)
        # Clamp to reasonable range
        bat[f"{col}_share"] = bat[f"{col}_share"].clip(0, 5).fillna(1.0)

    # Add n_pa share (how much of team's PA did this batter get)
    team_pa = bat.groupby(["game_id", "team_name"])["n_pa"].transform("sum")
    bat["pa_share"] = bat["n_pa"] / team_pa.clip(lower=1)

    # ── Pitcher shares ──
    pit = pitcher_contrib.merge(
        team_map.rename(columns={"player_id": "pitcher_id"}),
        on=["game_id", "pitcher_id"], how="left"
    )

    # Pitch count share
    team_pitches = pit.groupby(["game_id", "team_name"])["n_pitches"].transform("sum")
    pit["pitches_share"] = pit["n_pitches"] / team_pitches.clip(lower=1)

    # Stuff+ and command as raw values (not shares — they're already rate stats)
    # But normalize to mean=0, std=1 within each game for comparability
    for col in PITCHER_CONTRIB_COLS:
        if col in pit.columns:
            game_mean = pit.groupby("game_id")[col].transform("mean")
            game_std = pit.groupby("game_id")[col].transform("std").clip(lower=0.001)
            pit[f"{col}_norm"] = ((pit[col] - game_mean) / game_std).fillna(0)

    # ── Add W/L and Pythagorean ──
    bat = bat.merge(
        games[["game_id", "home_team_name", "away_team_name", "home_win",
               "home_runs", "away_runs", "season"]],
        on="game_id", how="left"
    )
    bat["win"] = np.where(
        bat["team_name"] == bat["home_team_name"],
        bat["home_win"],
        1 - bat["home_win"]
    )

    # Pythagorean win probability for this game
    rs = np.where(bat["team_name"] == bat["home_team_name"],
                  bat["home_runs"], bat["away_runs"]).astype(float)
    ra = np.where(bat["team_name"] == bat["home_team_name"],
                  bat["away_runs"], bat["home_runs"]).astype(float)
    # Single-game Pythagorean (using exponent 1.83)
    rs_exp = np.power(np.clip(rs, 0.1, None), 1.83)
    ra_exp = np.power(np.clip(ra, 0.1, None), 1.83)
    bat["pythag_win"] = rs_exp / (rs_exp + ra_exp)

    # Merge pitcher data onto batter rows (for combined model)
    # Each batter gets their team's pitching stats as context
    pit_team = pit.groupby(["game_id", "team_name"]).agg(
        team_stuff_plus=("stuff_plus", "mean"),
        team_command_error=("command_error", "mean"),
        team_edge_pct=("edge_pct", "mean"),
    ).reset_index()

    bat = bat.merge(pit_team, on=["game_id", "team_name"], how="left")

    return bat, pit


# ── PScore model ──

DENOISED_BATTER_FEATURES = [
    "xwoba_share", "chase_rate_share", "whiff_rate_share", "pa_share",
]

DENOISED_PITCHER_FEATURES = [
    "team_stuff_plus", "team_command_error", "team_edge_pct",
]

ALL_PSCORE_FEATURES = DENOISED_BATTER_FEATURES + DENOISED_PITCHER_FEATURES

PSCORE_PARAMS = {
    "max_depth": 3,
    "n_estimators": 100,
    "learning_rate": 0.05,
    "reg_alpha": 5.0,
    "reg_lambda": 10.0,
    "colsample_bytree": 0.7,
    "subsample": 0.7,
    "eval_metric": "rmse",  # regression for Pythagorean
    "verbosity": 0,
    "n_jobs": -1,
    "random_state": 42,
}


def train_denoised_pscore(bat: pd.DataFrame,
                           train_seasons: list[int],
                           val_season: int | None = None):
    """Train PScore model: denoised shares → Pythagorean win probability."""
    train = bat[bat["season"].isin(train_seasons) & bat["pythag_win"].notna()].copy()
    if len(train) < 100:
        return None

    available = [c for c in ALL_PSCORE_FEATURES if c in train.columns]
    X_train = train[available].fillna(0).values
    y_train = train["pythag_win"].values

    model = xgb.XGBRegressor(**PSCORE_PARAMS)
    model.fit(X_train, y_train)
    model._pscore_features = available

    train_pred = model.predict(X_train).clip(0, 1)
    train_r2 = 1 - np.sum((y_train - train_pred)**2) / np.sum((y_train - y_train.mean())**2)

    if val_season:
        val = bat[bat["season"] == val_season].dropna(subset=["pythag_win"])
        if len(val) > 0:
            X_val = val[available].fillna(0).values
            y_val = val["pythag_win"].values
            val_pred = model.predict(X_val).clip(0, 1)
            val_r2 = 1 - np.sum((y_val - val_pred)**2) / np.sum((y_val - y_val.mean())**2)
            print(f"    Denoised PScore: train R²={train_r2:.4f}, val R²={val_r2:.4f}")
        else:
            print(f"    Denoised PScore: train R²={train_r2:.4f}")
    else:
        print(f"    Denoised PScore: train R²={train_r2:.4f}")

    return model


def compute_denoised_pscores(bat: pd.DataFrame, model) -> pd.DataFrame:
    """Compute denoised PScore = percentile rank of model prediction within each game."""
    df = bat.copy()
    available = model._pscore_features
    X = df[available].fillna(0).values
    df["pscore_raw"] = model.predict(X).clip(0, 1)
    df["pscore"] = df.groupby("game_id")["pscore_raw"].transform(
        lambda x: rankdata(x, method="average") / len(x)
    )
    return df


# ── Player Rating Tracker (same FFA as original) ──

class DenoisedPlayerTracker:
    def __init__(self, mu=25.0, sigma=25.0/3.0, beta=25.0/6.0, tau=25.0/300.0):
        self.model = PlackettLuce(mu=mu, sigma=sigma, beta=beta, tau=tau)
        self.default_mu = mu
        self.default_sigma = sigma
        self.ratings: dict[int, object] = {}

    def _get_rating(self, pid: int):
        if pid not in self.ratings:
            self.ratings[pid] = self.model.rating()
        return self.ratings[pid]

    def snapshot(self, pid: int) -> tuple[float, float, float]:
        r = self._get_rating(pid)
        return r.mu, r.sigma, r.ordinal()

    def update_ffa(self, player_ids: list[int], scores: list[float]):
        if len(player_ids) < 2:
            return
        teams = [[self._get_rating(pid)] for pid in player_ids]
        try:
            result = self.model.rate(teams, scores=scores)
            for pid, updated in zip(player_ids, result):
                self.ratings[pid] = updated[0]
        except Exception:
            pass

    def season_reset(self, factor=0.6):
        for pid in list(self.ratings.keys()):
            r = self.ratings[pid]
            new_mu = self.default_mu + factor * (r.mu - self.default_mu)
            new_sigma = max(r.sigma, self.default_sigma * 0.7)
            self.ratings[pid] = self.model.rating(mu=new_mu, sigma=new_sigma)


# ── Team aggregation ──

def _aggregate(snapshots: list[tuple[float, float, float]]) -> dict:
    if not snapshots:
        return {"mu_mean": 25.0, "mu_top3": 25.0, "mu_max": 25.0,
                "mu_std": 0.0, "ordinal_sum": 0.0}
    mus = np.array([s[0] for s in snapshots])
    ordinals = np.array([s[2] for s in snapshots])
    top3 = np.sort(mus)[-3:] if len(mus) >= 3 else mus
    return {
        "mu_mean": float(np.mean(mus)),
        "mu_top3": float(np.mean(top3)),
        "mu_max": float(np.max(mus)),
        "mu_std": float(np.std(mus)) if len(mus) > 1 else 0.0,
        "ordinal_sum": float(np.sum(ordinals)),
    }


# ── Full Pipeline ──

def compute_denoised_skill_features(games: pd.DataFrame,
                                     player_stats: pd.DataFrame,
                                     pitches: pd.DataFrame,
                                     pa: pd.DataFrame,
                                     test_season: int,
                                     xwoba_model=None,
                                     stuff_model=None) -> pd.DataFrame:
    """Full denoised PandaSkill pipeline.

    Walk-forward safe: PScore trained on seasons < test_season.
    """
    games = games.sort_values("game_date").copy()

    # ── Step 1: Compute denoised contributions ──
    print("  Computing denoised batter contributions...")
    batter_contrib = compute_batter_contributions(pitches, pa, xwoba_model)

    print("  Computing denoised pitcher contributions...")
    pitcher_contrib = compute_pitcher_contributions(pitches, stuff_model)

    # ── Step 2: Compute shares ──
    print("  Computing denoised share-of-team features...")
    bat, pit = compute_denoised_shares(batter_contrib, pitcher_contrib,
                                        player_stats, games)

    if len(bat) == 0:
        print("  No denoised share data — skipping")
        return games

    # ── Step 3: Train PScore ──
    all_seasons = sorted(bat["season"].dropna().unique())
    train_seasons = [s for s in all_seasons if s < test_season]
    if len(train_seasons) < 1:
        print("  Not enough training seasons for denoised PScore")
        return games

    val_season = train_seasons[-1] if len(train_seasons) > 1 else None
    pscore_train = train_seasons[:-1] if val_season else train_seasons

    print("  Training denoised PScore model...")
    model = train_denoised_pscore(bat, pscore_train, val_season)
    if model is None:
        print("  Denoised PScore training failed")
        return games

    # ── Step 4: Compute PScores ──
    print("  Computing denoised PScores...")
    bat = compute_denoised_pscores(bat, model)

    # Build game → player lookup
    game_players = {}
    for _, row in bat.iterrows():
        gid = row["game_id"]
        if gid not in game_players:
            game_players[gid] = []
        game_players[gid].append((
            int(row["batter_id"]),
            str(row.get("team_name", "")),
            float(row["pscore"]),
        ))

    # Build projected rosters (top-9 by recent PA)
    print("  Building projected rosters...")
    bat_sorted = bat.merge(
        games[["game_id", "game_date"]].drop_duplicates(), on="game_id"
    ).sort_values("game_date")

    recent_pa = {}
    team_roster = {}

    for gid in bat_sorted["game_id"].unique():
        game_bat = bat_sorted[bat_sorted["game_id"] == gid]
        for team in game_bat["team_name"].dropna().unique():
            all_candidates = {}
            for (pid, tn), pa_count in recent_pa.items():
                if tn == team:
                    all_candidates[pid] = pa_count
            top9 = sorted(all_candidates.items(), key=lambda x: -x[1])[:9]
            team_roster[(team, gid)] = [pid for pid, _ in top9]

        for _, row in game_bat.iterrows():
            key = (int(row["batter_id"]), str(row.get("team_name", "")))
            n = row.get("n_pa", 1) or 1
            recent_pa[key] = recent_pa.get(key, 0) * 0.9 + n

    # ── Step 5: FFA ratings ──
    print("  Running denoised FFA ratings...")
    tracker = DenoisedPlayerTracker()

    agg_keys = ["mu_mean", "mu_top3", "mu_max", "mu_std", "ordinal_sum"]
    features = {f"dpskill_{k}_{s}": np.zeros(len(games))
                for k in agg_keys for s in ("home", "away")}
    features["dpskill_win_prob"] = np.full(len(games), 0.5)

    prev_season = None

    for pos, (idx, row) in enumerate(games.iterrows()):
        if prev_season is not None and row["season"] != prev_season:
            tracker.season_reset()
        prev_season = row["season"]

        gid = row["game_id"]
        home_name = row["home_team_name"]
        away_name = row["away_team_name"]

        home_roster = team_roster.get((home_name, gid), [])
        away_roster = team_roster.get((away_name, gid), [])

        home_snap = [tracker.snapshot(pid) for pid in home_roster]
        away_snap = [tracker.snapshot(pid) for pid in away_roster]

        home_agg = _aggregate(home_snap)
        away_agg = _aggregate(away_snap)

        for k in agg_keys:
            features[f"dpskill_{k}_home"][pos] = home_agg[k]
            features[f"dpskill_{k}_away"][pos] = away_agg[k]

        if home_roster and away_roster:
            try:
                h_ratings = [tracker._get_rating(pid) for pid in home_roster]
                a_ratings = [tracker._get_rating(pid) for pid in away_roster]
                probs = tracker.model.predict_win([h_ratings, a_ratings])
                features["dpskill_win_prob"][pos] = probs[0]
            except Exception:
                pass

        # Update with actual game data
        actual = game_players.get(gid, [])
        all_pids = [pid for pid, _, _ in actual]
        all_scores = [ps for _, _, ps in actual]
        if len(all_pids) >= 2:
            tracker.update_ffa(all_pids, all_scores)

    # Attach to games
    for col, vals in features.items():
        games[col] = vals

    for k in agg_keys:
        games[f"dpskill_{k}_diff"] = games[f"dpskill_{k}_home"] - games[f"dpskill_{k}_away"]

    n_feats = len(features) + len(agg_keys)
    print(f"  Added {n_feats} denoised player-skill features")

    return games


def get_denoised_skill_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("dpskill_")]


# ── Diagnostics ──

def run_diagnostics(games: pd.DataFrame, player_stats: pd.DataFrame,
                     pitches: pd.DataFrame, pa: pd.DataFrame) -> dict:
    """Compare original vs denoised PandaSkill."""
    print("\n" + "=" * 60)
    print("DENOISED PANDASKILL DIAGNOSTICS")
    print("=" * 60)

    # Player names
    name_map = dict(zip(player_stats["player_id"], player_stats["player_name"]))

    # ── 1. Compute denoised contributions for latest season ──
    games_sorted = games.sort_values("game_date").copy()
    latest = int(games_sorted["season"].max())

    # Train xwOBA and Stuff+ models for diagnostics (use all pre-latest data)
    print(f"\n  Training xwOBA model for diagnostics...")
    from mlb.xwoba_model import train_xwoba_model
    from mlb.stuff_model import train_stuff_model
    train_gids = set(games[games["season"] < latest]["game_id"])
    xwoba_mdl, _ = train_xwoba_model(pitches, pa, train_gids)
    stuff_mdl = train_stuff_model(pitches, pa, train_gids)

    print(f"\n  Computing contributions for {latest}...")
    batter_contrib = compute_batter_contributions(pitches, pa, xwoba_mdl)
    pitcher_contrib = compute_pitcher_contributions(pitches, stuff_mdl)

    # Batter xwOBA vs actual wOBA
    bat_season = batter_contrib.merge(
        games[["game_id", "season"]].drop_duplicates(), on="game_id"
    )
    bat_latest = bat_season[bat_season["season"] == latest]
    bat_agg = bat_latest.groupby("batter_id").agg(
        xwoba=("xwoba", "mean"),
        actual_woba=("actual_woba", "mean"),
        n_pa=("n_pa", "sum"),
    ).reset_index()
    bat_qualified = bat_agg[bat_agg["n_pa"] >= 200]

    print(f"\n  1. Batter xwOBA vs actual wOBA ({latest}, 200+ PA):")
    if len(bat_qualified) > 10:
        corr = np.corrcoef(bat_qualified["xwoba"], bat_qualified["actual_woba"])[0, 1]
        print(f"     Correlation: r={corr:.3f}")

        # Luckiest (actual >> xwOBA)
        bat_qualified = bat_qualified.copy()
        bat_qualified["luck"] = bat_qualified["actual_woba"] - bat_qualified["xwoba"]
        lucky = bat_qualified.nlargest(5, "luck")
        unlucky = bat_qualified.nsmallest(5, "luck")

        print(f"\n     Luckiest batters (actual >> expected):")
        for _, row in lucky.iterrows():
            name = name_map.get(row["batter_id"], f"ID:{int(row['batter_id'])}")
            print(f"       {name:>25s}  actual={row['actual_woba']:.3f}  expected={row['xwoba']:.3f}  luck={row['luck']:+.3f}")

        print(f"\n     Unluckiest batters (actual << expected):")
        for _, row in unlucky.iterrows():
            name = name_map.get(row["batter_id"], f"ID:{int(row['batter_id'])}")
            print(f"       {name:>25s}  actual={row['actual_woba']:.3f}  expected={row['xwoba']:.3f}  luck={row['luck']:+.3f}")

    # ── 2. Pitcher stuff + command ──
    pit_season = pitcher_contrib.merge(
        games[["game_id", "season"]].drop_duplicates(), on="game_id"
    )
    pit_latest = pit_season[pit_season["season"] == latest]
    pit_agg = pit_latest.groupby("pitcher_id").agg(
        stuff_plus=("stuff_plus", "mean"),
        command_error=("command_error", "mean"),
        n_pitches=("n_pitches", "sum"),
    ).reset_index()
    pit_qualified = pit_agg[pit_agg["n_pitches"] >= 500]

    print(f"\n  2. Pitcher Stuff+ vs Command ({latest}, 500+ pitches):")
    if len(pit_qualified) > 10:
        # Best combo: high stuff, low command error
        pit_qualified = pit_qualified.copy()
        pit_qualified["composite"] = (
            (pit_qualified["stuff_plus"] - 100) / 10  # SD units
            - (pit_qualified["command_error"] - pit_qualified["command_error"].mean()) / pit_qualified["command_error"].std()
        )
        best = pit_qualified.nlargest(10, "composite")
        print(f"\n     Best Stuff+ × Command composite:")
        print(f"     {'Name':>25s}  {'Stuff+':>7s}  {'CmdErr':>7s}  {'Composite':>10s}")
        for _, row in best.iterrows():
            name = name_map.get(row["pitcher_id"], f"ID:{int(row['pitcher_id'])}")
            print(f"     {name:>25s}  {row['stuff_plus']:7.1f}  {row['command_error']:.3f}  {row['composite']:+10.2f}")

    # ── 3. Denoised shares distribution ──
    bat_shares, pit_shares = compute_denoised_shares(
        batter_contrib, pitcher_contrib, player_stats, games
    )
    bat_latest_shares = bat_shares[bat_shares["season"] == latest]
    print(f"\n  3. Denoised share feature distributions ({latest}):")
    for col in DENOISED_BATTER_FEATURES + DENOISED_PITCHER_FEATURES:
        if col in bat_latest_shares.columns:
            vals = bat_latest_shares[col].dropna()
            print(f"     {col:>25s}: mean={vals.mean():.3f}  std={vals.std():.3f}")

    # ── 4. PScore model comparison ──
    print(f"\n  4. PScore model: Pythagorean target vs binary W/L target")

    all_seasons = sorted(bat_shares["season"].dropna().unique())
    if len(all_seasons) >= 3:
        train_s = [s for s in all_seasons if s < latest]
        val_s = train_s[-1] if len(train_s) > 1 else None
        train_only = train_s[:-1] if val_s else train_s

        # Denoised + Pythagorean
        model_dn = train_denoised_pscore(bat_shares, train_only, val_s)

        # Original-style: raw shares + binary W/L
        from mlb.player_skill import BATTING_SHARE_COLS, train_pscore_model
        bat_orig = compute_share_features_fallback(player_stats, games)
        if bat_orig is not None and len(bat_orig) > 0:
            print("    Original PScore (raw shares → W/L):")
            model_orig = train_pscore_model(bat_orig, train_only, val_s)

    print("\n" + "=" * 60)
    return {}


def compute_share_features_fallback(player_stats, games):
    """Fallback: compute original share features for comparison."""
    try:
        from mlb.player_skill import compute_share_features
        return compute_share_features(player_stats, games)
    except Exception:
        return None
