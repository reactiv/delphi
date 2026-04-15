"""PandaSkill-inspired player ratings for MLB.

Port of NBA src/player_skill.py. Pipeline:
1. Train weak XGBoost on share-of-team stats → predict W/L
2. Compute PScore percentile ranks within each game
3. Update OpenSkill FFA ratings (each player is 1-person team)
4. Aggregate to team-level features for game prediction

MLB adaptations:
- Separate batting and pitching share stats
- 18 players per game (not 10) — larger FFA
- SP gets special treatment (already handled in starting_pitcher.py)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from openskill.models import PlackettLuce


# ── Share-of-team stats for PScore model ──

BATTING_SHARE_COLS = [
    "hits_share", "hr_share", "rbi_share", "bb_share",
    "k_share", "total_bases_share", "runs_share", "stolen_bases_share",
]


def compute_share_features(player_stats: pd.DataFrame,
                            games: pd.DataFrame) -> pd.DataFrame:
    """Compute share-of-team batting stats for each player-game.

    share = player_stat / team_total_stat for that game.
    """
    bat = player_stats[
        player_stats["plate_appearances"].notna() &
        (player_stats["plate_appearances"] > 0)
    ].copy()

    # Need team assignment — use team_name
    stat_cols = ["hits", "hr", "rbi", "bb", "k", "total_bases", "runs", "stolen_bases"]

    # Team totals per game
    team_totals = bat.groupby(["game_id", "team_name"])[stat_cols].sum()
    team_totals.columns = [f"{c}_team" for c in stat_cols]
    team_totals = team_totals.reset_index()

    bat = bat.merge(team_totals, on=["game_id", "team_name"], how="left")

    for c in stat_cols:
        team_col = f"{c}_team"
        share_col = f"{c}_share"
        bat[share_col] = bat[c].fillna(0) / bat[team_col].clip(lower=1)

    # Add win/loss from games
    bat = bat.merge(
        games[["game_id", "home_team_name", "home_win"]],
        on="game_id", how="left"
    )
    bat["win"] = np.where(
        bat["team_name"] == bat["home_team_name"],
        bat["home_win"],
        1 - bat["home_win"]
    )

    return bat


# ── PScore Model ──

PSCORE_PARAMS = {
    "max_depth": 2,
    "n_estimators": 50,
    "learning_rate": 0.05,
    "reg_alpha": 10.0,
    "reg_lambda": 20.0,
    "colsample_bytree": 0.5,
    "subsample": 0.5,
    "eval_metric": "logloss",
    "verbosity": 0,
    "n_jobs": -1,
    "random_state": 42,
}


def train_pscore_model(bat: pd.DataFrame,
                        train_seasons: list[int],
                        val_season: int | None = None) -> xgb.XGBClassifier:
    """Train weak XGBoost to predict win from share-of-team stats."""
    train = bat[bat["season"].isin(train_seasons) & bat["win"].notna()].copy()
    X_train = train[BATTING_SHARE_COLS].fillna(0).values
    y_train = train["win"].astype(int).values

    model = xgb.XGBClassifier(**PSCORE_PARAMS)
    model.fit(X_train, y_train)

    train_auc = roc_auc_score(y_train, model.predict_proba(X_train)[:, 1])

    if val_season:
        val = bat[bat["season"] == val_season].dropna(subset=["win"])
        X_val = val[BATTING_SHARE_COLS].fillna(0).values
        y_val = val["win"].astype(int).values
        val_auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
        print(f"    PScore: train AUC={train_auc:.4f}, val AUC={val_auc:.4f}")
    else:
        print(f"    PScore: train AUC={train_auc:.4f}")

    return model


def compute_pscores(bat: pd.DataFrame, model: xgb.XGBClassifier) -> pd.DataFrame:
    """Compute PScore = percentile rank of model prediction within each game."""
    df = bat.copy()
    X = df[BATTING_SHARE_COLS].fillna(0).values
    df["pscore_raw"] = model.predict_proba(X)[:, 1]
    df["pscore"] = df.groupby("game_id")["pscore_raw"].transform(
        lambda x: rankdata(x, method="average") / len(x)
    )
    return df


# ── Player Rating Tracker ──

class PlayerRatingTracker:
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


# ── Team Aggregation ──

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

def compute_player_skill_features(games: pd.DataFrame,
                                    player_stats: pd.DataFrame,
                                    test_season: int,
                                    actual_assignments: pd.DataFrame | None = None) -> pd.DataFrame:
    """Full PandaSkill pipeline for MLB.

    Walk-forward safe: PScore trained on seasons < test_season.
    """
    games = games.sort_values("game_date").copy()

    # Compute share features
    print("  Computing share-of-team features...")
    bat = compute_share_features(player_stats, games)

    # Train PScore on prior seasons
    all_seasons = sorted(bat["season"].unique())
    train_seasons = [s for s in all_seasons if s < test_season]
    if len(train_seasons) < 1:
        print("  Not enough training seasons for PScore")
        return games

    val_season = train_seasons[-1] if len(train_seasons) > 1 else None
    pscore_train = train_seasons[:-1] if val_season else train_seasons

    print("  Training PScore model...")
    model = train_pscore_model(bat, pscore_train, val_season)

    print("  Computing PScores...")
    bat = compute_pscores(bat, model)

    # Build game → player lookup
    game_players = {}
    for _, row in bat.iterrows():
        gid = row["game_id"]
        if gid not in game_players:
            game_players[gid] = []
        game_players[gid].append((
            int(row["player_id"]),
            str(row["team_name"]),
            float(row["pscore"]),
        ))

    # Build rosters: actual (from assignments) or projected (top-9 by recent PA)
    team_roster = {}  # (team_name, game_id) -> [player_ids]

    if actual_assignments is not None and len(actual_assignments) > 0:
        print("  Using actual rosters...")
        # Convert actual_assignments to team_roster format
        # Need team_name, not just is_home — merge with games
        aa = actual_assignments[actual_assignments["is_sp"] == 0].merge(
            games[["game_id", "home_team_name", "away_team_name"]].drop_duplicates(),
            on="game_id",
        )
        for _, row in aa.iterrows():
            team = row["home_team_name"] if row["is_home"] == 1 else row["away_team_name"]
            key = (team, int(row["game_id"]))
            team_roster.setdefault(key, []).append(int(row["player_id"]))
    else:
        print("  Building projected rosters...")
        bat_sorted = bat.merge(
            games[["game_id", "game_date"]].drop_duplicates(), on="game_id"
        ).sort_values("game_date")

        recent_pa = {}  # (player_id, team_name) -> recent PA count

        for gid in bat_sorted["game_id"].unique():
            game_bat = bat_sorted[bat_sorted["game_id"] == gid]
            for team in game_bat["team_name"].unique():
                # Get recent players for this team
                candidates = {pid: recent_pa.get((pid, team), 0)
                              for pid in game_bat[game_bat["team_name"] == team]["player_id"].unique()}
                # Also include players from prior games
                all_candidates = {}
                for (pid, tn), pa_count in recent_pa.items():
                    if tn == team:
                        all_candidates[pid] = pa_count
                # Top 9 by recent PA
                top9 = sorted(all_candidates.items(), key=lambda x: -x[1])[:9]
                team_roster[(team, gid)] = [pid for pid, _ in top9]

            # Update recent PA counts
            for _, row in game_bat.iterrows():
                key = (int(row["player_id"]), str(row["team_name"]))
                pa = row.get("plate_appearances", 1) or 1
                # Exponential decay of old counts
                recent_pa[key] = recent_pa.get(key, 0) * 0.9 + pa

    # Process games chronologically
    print("  Running player FFA ratings...")
    tracker = PlayerRatingTracker()

    agg_keys = ["mu_mean", "mu_top3", "mu_max", "mu_std", "ordinal_sum"]
    features = {f"pskill_{k}_{s}": np.zeros(len(games))
                for k in agg_keys for s in ("home", "away")}
    features["pskill_win_prob"] = np.full(len(games), 0.5)

    prev_season = None

    for pos, (idx, row) in enumerate(games.iterrows()):
        if prev_season is not None and row["season"] != prev_season:
            tracker.season_reset()
        prev_season = row["season"]

        gid = row["game_id"]
        home_name = row["home_team_name"]
        away_name = row["away_team_name"]

        # Aggregate from projected rosters
        home_roster = team_roster.get((home_name, gid), [])
        away_roster = team_roster.get((away_name, gid), [])

        home_snap = [tracker.snapshot(pid) for pid in home_roster]
        away_snap = [tracker.snapshot(pid) for pid in away_roster]

        home_agg = _aggregate(home_snap)
        away_agg = _aggregate(away_snap)

        for k in agg_keys:
            features[f"pskill_{k}_home"][pos] = home_agg[k]
            features[f"pskill_{k}_away"][pos] = away_agg[k]

        # Win probability
        if home_roster and away_roster:
            try:
                h_ratings = [tracker._get_rating(pid) for pid in home_roster]
                a_ratings = [tracker._get_rating(pid) for pid in away_roster]
                probs = tracker.model.predict_win([h_ratings, a_ratings])
                features["pskill_win_prob"][pos] = probs[0]
            except Exception:
                pass

        # Update with actual game players
        actual = game_players.get(gid, [])
        all_pids = [pid for pid, _, _ in actual]
        all_scores = [ps for _, _, ps in actual]
        if len(all_pids) >= 2:
            tracker.update_ffa(all_pids, all_scores)

    # Attach to games
    for col, vals in features.items():
        games[col] = vals

    # Differentials
    for k in agg_keys:
        games[f"pskill_{k}_diff"] = games[f"pskill_{k}_home"] - games[f"pskill_{k}_away"]

    n_feats = len(features) + len(agg_keys)
    print(f"  Added {n_feats} player-skill features")

    return games


def get_player_skill_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("pskill_")]
