"""T20 Cricket provider — historical predictions + live ESPN fixtures.

Live predictions use the same state and model the backtest produces:
- cricket_state.pkl: team Elo, player ball-Elo, rolling stats (from features.py)
- cricket_model.pkl: fitted LR pipeline + league calibration alphas (from model.py)

No reimplementation of any computation — if it's not in the pickle, we don't have it.
"""
from __future__ import annotations

import logging
import pickle
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from trading.config import CRICKET_ROOT
from trading.providers.base import AnalysisData, CalibrationBin, Component, GamePrediction, TeamInfo

logger = logging.getLogger(__name__)

PARSED_DIR = CRICKET_ROOT / "data" / "parsed"

# ── Constants (must match cricket pipeline) ──────────────────────────
ELO_K = 20
ELO_DEFAULT = 1500

FEATURE_COLS = [
    "elo_prob", "league_bat_first_rate", "toss_league_advantage",
    "team1_home", "bat_elo_diff", "bowl_elo_diff",
    "win_pct_diff_10", "nrr_diff_10",
]

# ── Abbreviation maps ────────────────────────────────────────────────
_ABBR_MAP = {
    "Chennai Super Kings": "CSK", "Mumbai Indians": "MI",
    "Royal Challengers Bangalore": "RCB", "Royal Challengers Bengaluru": "RCB",
    "Kolkata Knight Riders": "KKR", "Sunrisers Hyderabad": "SRH",
    "Delhi Capitals": "DC", "Delhi Daredevils": "DD",
    "Rajasthan Royals": "RR", "Punjab Kings": "PBKS",
    "Kings XI Punjab": "KXIP", "Gujarat Titans": "GT",
    "Lucknow Super Giants": "LSG",
    "Melbourne Stars": "Stars", "Melbourne Renegades": "Renegades",
    "Sydney Sixers": "Sixers", "Sydney Thunder": "Thunder",
    "Brisbane Heat": "Heat", "Hobart Hurricanes": "Hurricanes",
    "Adelaide Strikers": "Strikers", "Perth Scorchers": "Scorchers",
    "Trinbago Knight Riders": "TKR", "Jamaica Tallawahs": "Jamaica",
    "St Kitts and Nevis Patriots": "Patriots",
    "Barbados Royals": "Barbados", "Guyana Amazon Warriors": "Guyana",
    "St Lucia Kings": "StLucia",
    "Lahore Qalandars": "LQ", "Islamabad United": "IU",
    "Karachi Kings": "KK", "Quetta Gladiators": "QG",
    "Peshawar Zalmi": "PZ", "Multan Sultans": "MS",
    "Paarl Royals": "PR", "MI Cape Town": "MICT",
    "Joburg Super Kings": "JSK", "Durban Super Giants": "DSG",
    "Sunrisers Eastern Cape": "SEC", "Pretoria Capitals": "PrC",
}

_POLY_SLUG_ABBR = {
    "Chennai Super Kings": "che", "Mumbai Indians": "mum",
    "Royal Challengers Bengaluru": "roy", "Royal Challengers Bangalore": "roy",
    "Kolkata Knight Riders": "kol", "Rajasthan Royals": "raj",
    "Sunrisers Hyderabad": "sun", "Delhi Capitals": "del",
    "Gujarat Titans": "guj", "Lucknow Super Giants": "luc",
    "Punjab Kings": "pun",
}

_LEAGUE_MAP = {
    "indian premier": "IPL", "big bash": "BBL", "blast": "T20 Blast",
    "vitality": "T20 Blast", "caribbean": "CPL", "pakistan super": "PSL",
    "sa20": "SA20", "hundred": "The Hundred", "super smash": "Super Smash",
    "bangladesh premier": "BPL", "bpl": "BPL", "lanka premier": "LPL",
    "mushtaq ali": "SMAT", "major league cricket": "MLC", "ilt20": "ILT20",
}


def _get_abbr(team_name: str) -> str:
    if team_name in _ABBR_MAP:
        return _ABBR_MAP[team_name]
    words = team_name.split()
    if len(words) == 1:
        return team_name[:3].upper()
    return "".join(w[0] for w in words[:3]).upper()


def _get_league(event):
    if not event or (isinstance(event, float) and np.isnan(event)):
        return "Other"
    e = str(event).lower()
    for key, league in _LEAGUE_MAP.items():
        if key in e:
            return league
    return "Other"


def _poly_event_id(team1: str, team2: str, match_date: date) -> str:
    a1 = _POLY_SLUG_ABBR.get(team1, team1[:3].lower())
    a2 = _POLY_SLUG_ABBR.get(team2, team2[:3].lower())
    return f"cricipl-{a1}-{a2}-{match_date.isoformat()}"


# ── CricketState: loaded from pipeline pickles, never reimplemented ──

class CricketState:
    """Live prediction state loaded from cricket pipeline pickles.

    cricket_state.pkl: Elo ratings, player ball-Elo, rolling stats, etc.
    cricket_model.pkl: fitted LR pipeline + league calibration alphas.
    """

    def __init__(self):
        self.state: dict = {}
        self.model: dict = {}
        self._loaded = False

    def load(self, state_path: Path, model_path: Path) -> None:
        with open(state_path, "rb") as f:
            self.state = pickle.load(f)
        with open(model_path, "rb") as f:
            self.model = pickle.load(f)
        self._loaded = True

        n_teams = len(self.state.get("elo_ratings", {}))
        n_bat = len(self.state.get("bat_elo", {}))
        n_bowl = len(self.state.get("bowl_elo", {}))
        n_train = self.model.get("n_train", 0)
        logger.info("CricketState loaded: %d teams, %d bat_elo, %d bowl_elo, model trained on %d",
                     n_teams, n_bat, n_bowl, n_train)

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def _team_elo(self, team: str) -> float:
        return self.state.get("elo_ratings", {}).get(team, ELO_DEFAULT)

    def _team_bat_elo(self, team: str, players: list[str] | None = None) -> tuple[float, list[str]]:
        """Mean bat-Elo for a team. Returns (rating, unknown_players)."""
        bat_elo = self.state.get("bat_elo", {})
        default = self.state.get("ball_elo_params", {}).get("default", 1500)
        if players:
            ratings = [bat_elo.get(p, default) for p in players]
            unknown = [p for p in players if p not in bat_elo]
            if unknown:
                logger.warning("Unknown bat_elo players: %s", unknown[:5])
            return float(np.mean(ratings)), unknown
        return np.nan, []

    def _team_bowl_elo(self, team: str, players: list[str] | None = None) -> tuple[float, list[str]]:
        """Mean bowl-Elo for a team. Returns (rating, unknown_players)."""
        bowl_elo = self.state.get("bowl_elo", {})
        default = self.state.get("ball_elo_params", {}).get("default", 1500)
        if players:
            ratings = [bowl_elo.get(p, default) for p in players]
            unknown = [p for p in players if p not in bowl_elo]
            if unknown:
                logger.warning("Unknown bowl_elo players: %s", unknown[:5])
            return float(np.mean(ratings)), unknown
        return np.nan, []

    def _rolling_form(self, team: str, window: int = 10):
        records = self.state.get("team_rolling_records", {}).get(team, [])
        recent = records[-window:] if records else []
        if len(recent) < 3:
            return np.nan, np.nan
        win_pct = np.mean([r["won"] for r in recent])
        nrr = np.mean([r["nrr"] for r in recent])
        return win_pct, nrr

    def _league_bat_first_rate(self, league: str, window: int = 30) -> float:
        history = self.state.get("league_bf_history", {}).get(league, [])
        recent = history[-window:]
        if len(recent) >= 5:
            return float(np.mean(recent))
        return np.nan

    def _is_home(self, team: str, city: str) -> bool:
        if not city:
            return False
        counts = self.state.get("home_city_counts", {}).get(team, {})
        if not counts or sum(counts.values()) < 3:
            return False
        top_city = max(counts, key=counts.get)
        return top_city == city

    def predict(self, team1: str, team2: str, venue_city: str = "",
                league: str = "IPL",
                team1_players: list[str] | None = None,
                team2_players: list[str] | None = None,
                toss_winner: str | None = None,
                toss_decision: str | None = None) -> dict:
        """Predict P(team1 wins) using the pipeline's saved model.

        team1 = batting first (post-toss) or home team (pre-toss).
        """
        pipeline = self.model.get("pipeline")
        if pipeline is None:
            return {"prob": 0.5, "components": {}}

        # Elo
        elo1 = self._team_elo(team1)
        elo2 = self._team_elo(team2)
        elo_prob = 1.0 / (1.0 + 10 ** ((elo2 - elo1) / 400))

        # Ball Elo (from actual XI if available)
        bat1, bat1_unknown = self._team_bat_elo(team1, team1_players)
        bat2, bat2_unknown = self._team_bat_elo(team2, team2_players)
        bowl1, bowl1_unknown = self._team_bowl_elo(team1, team1_players)
        bowl2, bowl2_unknown = self._team_bowl_elo(team2, team2_players)
        all_unknown = sorted(set(bat1_unknown + bat2_unknown + bowl1_unknown + bowl2_unknown))
        bat_elo_diff = bat1 - bat2 if not (np.isnan(bat1) or np.isnan(bat2)) else np.nan
        bowl_elo_diff = bowl1 - bowl2 if not (np.isnan(bowl1) or np.isnan(bowl2)) else np.nan

        # Rolling form
        wp1, nrr1 = self._rolling_form(team1)
        wp2, nrr2 = self._rolling_form(team2)
        win_pct_diff = wp1 - wp2 if not (np.isnan(wp1) or np.isnan(wp2)) else np.nan
        nrr_diff = nrr1 - nrr2 if not (np.isnan(nrr1) or np.isnan(nrr2)) else np.nan

        # Home
        team1_home = 1.0 if self._is_home(team1, venue_city) else 0.0

        # League bat-first rate
        lbfr = self._league_bat_first_rate(league)

        # Toss
        if toss_winner and toss_decision:
            twbf = 1.0 if toss_decision == "bat" else 0.0
            toss_league_adv = twbf * lbfr + (1 - twbf) * (1 - lbfr) if not np.isnan(lbfr) else np.nan
        else:
            toss_league_adv = np.nan

        features = pd.DataFrame([{
            "elo_prob": elo_prob,
            "league_bat_first_rate": lbfr,
            "toss_league_advantage": toss_league_adv,
            "team1_home": team1_home,
            "bat_elo_diff": bat_elo_diff,
            "bowl_elo_diff": bowl_elo_diff,
            "win_pct_diff_10": win_pct_diff,
            "nrr_diff_10": nrr_diff,
        }])

        raw_prob = float(pipeline.predict_proba(features[FEATURE_COLS])[:, 1][0])

        # Per-league calibration (from the backtest's own alphas)
        alphas = self.model.get("league_alphas", {})
        alpha = alphas.get(league, 1.0)
        cal_prob = alpha * raw_prob + (1 - alpha) * 0.5

        return {
            "prob": round(cal_prob, 4),
            "prob_raw": round(raw_prob, 4),
            "elo_prob": round(elo_prob, 4),
            "unknown_players": all_unknown,
            "components": {
                "elo_prob": round(elo_prob, 3),
                "bat_elo_diff": round(bat_elo_diff, 1) if not np.isnan(bat_elo_diff) else None,
                "bowl_elo_diff": round(bowl_elo_diff, 1) if not np.isnan(bowl_elo_diff) else None,
                "win_pct_diff": round(win_pct_diff, 3) if not np.isnan(win_pct_diff) else None,
                "nrr_diff": round(nrr_diff, 2) if not np.isnan(nrr_diff) else None,
                "league_bat_1st": round(lbfr, 3) if not np.isnan(lbfr) else None,
                "team1_home": team1_home,
                "toss_adv": round(toss_league_adv, 3) if not np.isnan(toss_league_adv) else None,
                "cal_alpha": alpha,
            },
        }


# ── Provider ─────────────────────────────────────────────────────────

class CricketProvider:
    sport_name = "T20 Cricket"
    sport_slug = "cricket"
    team1_label = "Bat First"
    team2_label = "Chase"

    def __init__(self):
        self._features: pd.DataFrame | None = None
        self._predictions: pd.DataFrame | None = None
        self._merged: pd.DataFrame | None = None
        self._dates: list[date] = []
        self._state: CricketState | None = None

    def load(self) -> None:
        try:
            feat_path = PARSED_DIR / "features.parquet"
            pred_path = PARSED_DIR / "predictions.parquet"
            state_path = PARSED_DIR / "cricket_state.pkl"
            model_path = PARSED_DIR / "cricket_model.pkl"

            if not feat_path.exists():
                logger.warning("Cricket: features.parquet not found at %s", feat_path)
                return

            self._features = pd.read_parquet(feat_path)

            # Load live prediction state from pipeline pickles
            if state_path.exists() and model_path.exists():
                self._state = CricketState()
                self._state.load(state_path, model_path)
            else:
                logger.warning("Cricket: state/model pickles not found — live predictions unavailable")

            # Load historical walk-forward predictions
            if pred_path.exists():
                self._predictions = pd.read_parquet(pred_path)
                self._merged = self._features.merge(
                    self._predictions[["match_id", "model_prob", "model_prob_calibrated", "elo_prob"]],
                    on="match_id", how="inner", suffixes=("_feat", ""),
                )
                self._merged["date_parsed"] = pd.to_datetime(self._merged["date"]).dt.date
                self._dates = sorted(self._merged["date_parsed"].unique())

            logger.info("Cricket: %d historical, state %s",
                        len(self._merged) if self._merged is not None else 0,
                        "ready" if self._state and self._state.is_loaded else "not loaded")
        except Exception as e:
            logger.error("Cricket provider failed to load: %s", e)

    def is_loaded(self) -> bool:
        has_historical = self._merged is not None and len(self._merged) > 0
        has_state = self._state is not None and self._state.is_loaded
        return has_historical or has_state

    def state_info(self) -> dict:
        if not self.is_loaded():
            return {"loaded": False}
        info = {"loaded": True, "auc": "0.625"}
        if self._merged is not None:
            info["n_predictions"] = len(self._merged)
            info["date_range"] = f"{self._dates[0]} to {self._dates[-1]}"
        if self._state and self._state.is_loaded:
            info["n_teams"] = len(self._state.state.get("elo_ratings", {}))
            info["n_players"] = len(self._state.state.get("bat_elo", {}))
            info["live"] = True
            info["last_date"] = self._state.state.get("last_date", "")
        return info

    def get_predictions(self, target_date: date) -> list[GamePrediction]:
        if not self.is_loaded():
            return []
        historical = self._get_historical(target_date)
        if historical:
            return historical
        if self._state and self._state.is_loaded:
            return self._get_live(target_date)
        return []

    def _get_historical(self, target_date: date) -> list[GamePrediction]:
        if self._merged is None:
            return []
        day_games = self._merged[self._merged["date_parsed"] == target_date]
        if day_games.empty:
            return []

        predictions = []
        for _, row in day_games.iterrows():
            league = _get_league(row.get("event"))
            team1_won = row.get("team1_won")
            result = ""
            if pd.notna(team1_won):
                result = "team1" if team1_won else "team2"

            components = [
                Component("Elo prob", round(row.get("elo_prob", 0.5), 3)),
                Component("Bat Elo diff", round(row.get("bat_elo_diff", 0), 1)),
                Component("Bowl Elo diff", round(row.get("bowl_elo_diff", 0), 1)),
            ]
            wp10_1 = row.get("team1_win_pct_10")
            wp10_2 = row.get("team2_win_pct_10")
            if pd.notna(wp10_1) and pd.notna(wp10_2):
                components.append(Component("Win% diff (10)", round(wp10_1 - wp10_2, 3)))
            nrr10_1 = row.get("team1_nrr_10")
            nrr10_2 = row.get("team2_nrr_10")
            if pd.notna(nrr10_1) and pd.notna(nrr10_2):
                components.append(Component("NRR diff (10)", round(nrr10_1 - nrr10_2, 2)))
            lbfr = row.get("league_bat_first_rate")
            if pd.notna(lbfr):
                components.append(Component("League bat-1st", round(lbfr, 3)))
            home = row.get("team1_home")
            if pd.notna(home) and home:
                components.append(Component("Home", 1))
            tla = row.get("toss_league_advantage")
            if pd.notna(tla):
                components.append(Component("Toss adv", round(tla, 3)))

            model_prob = row.get("model_prob_calibrated", row.get("model_prob", 0.5))

            predictions.append(GamePrediction(
                game_id=str(row["match_id"]),
                date=str(row["date"]),
                status="completed",
                venue=row.get("venue", ""),
                team1=TeamInfo(name=row["team1"], abbr=_get_abbr(row["team1"]),
                               rating=round(row.get("team1_elo", 1500), 1)),
                team2=TeamInfo(name=row["team2"], abbr=_get_abbr(row["team2"]),
                               rating=round(row.get("team2_elo", 1500), 1)),
                team1_win_prob=round(float(model_prob), 4),
                team2_win_prob=round(1 - float(model_prob), 4),
                components=components, confidence="full", result=result,
                extra={"league": league, "event": row.get("event", ""),
                       "model_prob_raw": round(row.get("model_prob", 0.5), 4),
                       "elo_prob": round(row.get("elo_prob", 0.5), 4)},
            ))
        predictions.sort(key=lambda p: p.date)
        return predictions

    def _get_live(self, target_date: date) -> list[GamePrediction]:
        from trading.providers.fetch_espn import fetch_fixtures, fetch_match_detail

        fixtures = fetch_fixtures(target_date, league="IPL")
        if not fixtures:
            return []

        predictions = []
        for fix in fixtures:
            detail = fetch_match_detail(fix.match_id, league=fix.league)
            toss_winner = detail.toss_winner if detail else None
            toss_decision = detail.toss_decision if detail else None
            has_toss = toss_winner is not None and toss_decision is not None

            # Determine batting order
            if has_toss:
                if toss_decision == "bat":
                    team1_name = toss_winner
                    team2_name = fix.team2_name if toss_winner == fix.team1_name else fix.team1_name
                else:
                    team2_name = toss_winner
                    team1_name = fix.team2_name if toss_winner == fix.team1_name else fix.team1_name
            else:
                team1_name = fix.team1_name
                team2_name = fix.team2_name

            # Player names from ESPN XI (for ball-Elo lookup)
            team1_players = [p.name for p in detail.team1_xi] if detail and detail.team1_xi else None
            team2_players = [p.name for p in detail.team2_xi] if detail and detail.team2_xi else None

            pred = self._state.predict(
                team1=team1_name, team2=team2_name,
                venue_city=fix.city, league=fix.league,
                team1_players=team1_players, team2_players=team2_players,
                toss_winner=toss_winner, toss_decision=toss_decision,
            )

            components = []
            c = pred["components"]
            components.append(Component("Elo prob", c["elo_prob"]))
            if c["bat_elo_diff"] is not None:
                components.append(Component("Bat Elo diff", c["bat_elo_diff"]))
            if c["bowl_elo_diff"] is not None:
                components.append(Component("Bowl Elo diff", c["bowl_elo_diff"]))
            if c["win_pct_diff"] is not None:
                components.append(Component("Win% diff (10)", c["win_pct_diff"]))
            if c["nrr_diff"] is not None:
                components.append(Component("NRR diff (10)", c["nrr_diff"]))
            if c["league_bat_1st"] is not None:
                components.append(Component("League bat-1st", c["league_bat_1st"]))
            if c["team1_home"]:
                components.append(Component("Home", 1))
            if c["toss_adv"] is not None:
                components.append(Component("Toss adv", c["toss_adv"]))

            confidence = "full" if has_toss else "pre_toss"
            elo1 = self._state._team_elo(team1_name)
            elo2 = self._state._team_elo(team2_name)

            # Polymarket slug as event_id
            match_date_str = fix.date[:10] if len(fix.date) >= 10 else str(target_date)
            try:
                poly_date = date.fromisoformat(match_date_str)
            except ValueError:
                poly_date = target_date
            event_id = _poly_event_id(fix.team1_name, fix.team2_name, poly_date)

            extra = {
                "league": fix.league,
                "elo_prob": pred["elo_prob"],
                "model_prob_raw": pred["prob_raw"],
                "cal_alpha": c["cal_alpha"],
                "has_toss": has_toss,
                "toss_winner": toss_winner,
                "toss_decision": toss_decision,
                "xi_count": (len(detail.team1_xi) + len(detail.team2_xi)) if detail else 0,
            }
            if fix.result:
                extra["result_text"] = fix.result

            result = ""
            if fix.status == "completed" and fix.result:
                r = fix.result.lower()
                if team1_name.lower() in r and "won" in r:
                    result = "team1"
                elif team2_name.lower() in r and "won" in r:
                    result = "team2"

            predictions.append(GamePrediction(
                game_id=event_id,
                date=fix.date,
                status=fix.status,
                venue=fix.venue,
                team1=TeamInfo(name=team1_name, abbr=_get_abbr(team1_name), rating=round(elo1, 1)),
                team2=TeamInfo(name=team2_name, abbr=_get_abbr(team2_name), rating=round(elo2, 1)),
                team1_win_prob=pred["prob"],
                team2_win_prob=round(1 - pred["prob"], 4),
                components=components, confidence=confidence,
                result=result, extra=extra,
            ))

        return predictions

    def get_available_dates(self):
        if not self._dates:
            return (None, None)
        return (self._dates[0], self._dates[-1])

    def get_nearest_date(self, target: date):
        if not self._dates:
            return None
        if target in self._dates:
            return target
        idx = np.searchsorted(self._dates, target)
        if idx == 0:
            return self._dates[0]
        if idx >= len(self._dates):
            return self._dates[-1]
        before = self._dates[idx - 1]
        after = self._dates[idx]
        return before if (target - before).days <= (after - target).days else after

    def get_analysis(self) -> AnalysisData | None:
        if self._predictions is None or len(self._predictions) < 50:
            return None
        try:
            from sklearn.metrics import log_loss, roc_auc_score

            df = self._predictions.dropna(subset=["model_prob_calibrated", "team1_won"]).copy()
            probs = df["model_prob_calibrated"].values
            actuals = df["team1_won"].astype(float).values

            auc = float(roc_auc_score(actuals, probs))
            ll = float(log_loss(actuals, probs))

            # Calibration bins
            bins = []
            edges = np.linspace(0.3, 0.7, 11)
            for i in range(len(edges) - 1):
                mask = (probs >= edges[i]) & (probs < edges[i + 1])
                if mask.sum() >= 5:
                    bins.append(CalibrationBin(
                        predicted=round(float((edges[i] + edges[i + 1]) / 2), 3),
                        actual=round(float(actuals[mask].mean()), 3),
                        count=int(mask.sum()),
                    ))

            # Recent accuracy by season
            recent = []
            if "date" in df.columns:
                df["_date"] = pd.to_datetime(df["date"], errors="coerce")
                df["_month"] = df["_date"].dt.to_period("M")
                for period, group in df.groupby("_month"):
                    if len(group) >= 10:
                        correct = ((group["model_prob_calibrated"] > 0.5) == group["team1_won"]).mean()
                        recent.append({
                            "period": str(period),
                            "accuracy": round(float(correct), 3),
                            "n_games": len(group),
                        })

            dates = sorted(df["date"].dropna().astype(str).unique())
            date_range = (dates[0][:10], dates[-1][:10]) if dates else ("", "")

            return AnalysisData(
                auc=round(auc, 4),
                log_loss=round(ll, 4),
                n_predictions=len(df),
                date_range=date_range,
                calibration_bins=bins,
                recent_accuracy=recent[-24:],
            )
        except Exception as e:
            logger.error("Cricket get_analysis failed: %s", e)
            return None

    def refresh(self) -> None:
        self.load()
