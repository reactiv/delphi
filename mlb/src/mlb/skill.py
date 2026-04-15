"""OpenSkill-based team ratings for MLB prediction.

Direct port of src/skill.py adapted for MLB column names.
Implements outcome, MOV, and daily FFA rating approaches.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from openskill.models import PlackettLuce


class TeamRatingTracker:
    def __init__(self, mu=25.0, sigma=25.0/2.5, beta=25.0/4.0, tau=25.0/175.0):
        self.model = PlackettLuce(mu=mu, sigma=sigma, beta=beta, tau=tau)
        self.default_mu = mu
        self.default_sigma = sigma
        self.ratings: dict[int, object] = {}

    def _get_rating(self, team_id: int):
        if team_id not in self.ratings:
            self.ratings[team_id] = self.model.rating()
        return self.ratings[team_id]

    def _set_rating(self, team_id: int, rating):
        self.ratings[team_id] = rating

    def snapshot(self, team_id: int) -> tuple[float, float, float]:
        r = self._get_rating(team_id)
        return r.mu, r.sigma, r.ordinal()

    def season_reset(self, regression_factor: float = 0.6):
        """MLB uses stronger regression (0.6 vs 0.7) — 162 games gives better estimates."""
        for tid in list(self.ratings.keys()):
            r = self.ratings[tid]
            new_mu = self.default_mu + regression_factor * (r.mu - self.default_mu)
            new_sigma = max(r.sigma, self.default_sigma * 0.8)
            self.ratings[tid] = self.model.rating(mu=new_mu, sigma=new_sigma)


def _update_outcome(tracker, home_id, away_id, home_win):
    r_home = tracker._get_rating(home_id)
    r_away = tracker._get_rating(away_id)
    ranks = [1, 2] if home_win else [2, 1]
    result = tracker.model.rate([[r_home], [r_away]], ranks=ranks)
    tracker._set_rating(home_id, result[0][0])
    tracker._set_rating(away_id, result[1][0])


def _update_mov(tracker, home_id, away_id, home_runs, away_runs):
    r_home = tracker._get_rating(home_id)
    r_away = tracker._get_rating(away_id)
    result = tracker.model.rate([[r_home], [r_away]],
                                 scores=[int(home_runs), int(away_runs)])
    tracker._set_rating(home_id, result[0][0])
    tracker._set_rating(away_id, result[1][0])


def _update_daily_ffa(tracker, day_games, score_type="margin"):
    if len(day_games) == 0:
        return
    entries = []
    for _, row in day_games.iterrows():
        h_id = int(row["home_team_id"])
        a_id = int(row["away_team_id"])
        h_runs = row["home_runs"]
        a_runs = row["away_runs"]
        if score_type == "offense":
            entries.append((h_id, h_runs))
            entries.append((a_id, a_runs))
        elif score_type == "defense":
            entries.append((h_id, -a_runs))
            entries.append((a_id, -h_runs))
        else:
            entries.append((h_id, h_runs - a_runs))
            entries.append((a_id, a_runs - h_runs))

    if len(entries) < 2:
        return
    entries.sort(key=lambda x: -x[1])
    teams = [[tracker._get_rating(tid)] for tid, _ in entries]
    scores = [s for _, s in entries]
    result = tracker.model.rate(teams, scores=scores)
    for (tid, _), updated in zip(entries, result):
        tracker._set_rating(tid, updated[0])


METHODS = ["outcome", "mov", "ffa"]


def compute_skill_features(games: pd.DataFrame,
                            methods: list[str] | None = None) -> pd.DataFrame:
    """Compute OpenSkill rating features for each game.

    All features use PRE-GAME ratings (no data leakage).
    """
    methods = methods or METHODS
    df = games.sort_values("game_date").copy()

    trackers = {m: TeamRatingTracker() for m in methods}

    n = len(df)
    features = {}
    for m in methods:
        for side in ("home", "away"):
            features[f"{m}_mu_{side}"] = np.zeros(n)
            features[f"{m}_sigma_{side}"] = np.zeros(n)
            features[f"{m}_ordinal_{side}"] = np.zeros(n)
        features[f"{m}_mu_diff"] = np.zeros(n)
        features[f"{m}_ordinal_diff"] = np.zeros(n)
        features[f"{m}_win_prob"] = np.zeros(n)

    prev_season = None
    df["_date_str"] = pd.to_datetime(df["game_date"]).dt.strftime("%Y-%m-%d")
    dates = df["_date_str"].unique()

    for date in dates:
        day_mask = df["_date_str"] == date
        day_idx = df.index[day_mask]
        day_games = df.loc[day_idx]

        current_season = day_games.iloc[0]["season"]
        if prev_season is not None and current_season != prev_season:
            for tracker in trackers.values():
                tracker.season_reset()
        prev_season = current_season

        # Snapshot pre-game ratings
        for idx, row in day_games.iterrows():
            pos = df.index.get_loc(idx)
            home_id = int(row["home_team_id"])
            away_id = int(row["away_team_id"])

            for m in methods:
                t = trackers[m]
                mu_h, sig_h, ord_h = t.snapshot(home_id)
                mu_a, sig_a, ord_a = t.snapshot(away_id)

                features[f"{m}_mu_home"][pos] = mu_h
                features[f"{m}_sigma_home"][pos] = sig_h
                features[f"{m}_ordinal_home"][pos] = ord_h
                features[f"{m}_mu_away"][pos] = mu_a
                features[f"{m}_sigma_away"][pos] = sig_a
                features[f"{m}_ordinal_away"][pos] = ord_a
                features[f"{m}_mu_diff"][pos] = mu_h - mu_a
                features[f"{m}_ordinal_diff"][pos] = ord_h - ord_a

                r_h = t._get_rating(home_id)
                r_a = t._get_rating(away_id)
                try:
                    probs = t.model.predict_win([[r_h], [r_a]])
                    features[f"{m}_win_prob"][pos] = probs[0]
                except Exception:
                    features[f"{m}_win_prob"][pos] = 0.5

        # Update with results
        for m in methods:
            t = trackers[m]
            if m == "ffa":
                _update_daily_ffa(t, day_games, score_type="margin")
            else:
                for _, row in day_games.iterrows():
                    h_id = int(row["home_team_id"])
                    a_id = int(row["away_team_id"])
                    if m == "outcome":
                        _update_outcome(t, h_id, a_id, int(row["home_win"]))
                    elif m == "mov":
                        _update_mov(t, h_id, a_id, row["home_runs"], row["away_runs"])

    for col, vals in features.items():
        df[col] = vals
    df.drop(columns=["_date_str"], inplace=True)

    print(f"  Added {len(features)} skill features ({len(methods)} methods)")
    return df


def get_skill_feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if any(c.startswith(f"{m}_") for m in METHODS)]
