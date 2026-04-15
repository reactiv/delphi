"""MLB sport provider — wraps the existing mlb.server.state and fetch_upcoming."""
from __future__ import annotations

import logging
import sys
from datetime import date
from pathlib import Path

from trading.config import MLB_ROOT
from trading.providers.base import AnalysisData, CalibrationBin, Component, GamePrediction, TeamInfo

logger = logging.getLogger(__name__)

# Add MLB repo to path so we can import it
_mlb_src = str(MLB_ROOT / "src")
if _mlb_src not in sys.path:
    sys.path.insert(0, _mlb_src)
_mlb_scripts = str(MLB_ROOT / "scripts")
if _mlb_scripts not in sys.path:
    sys.path.insert(0, _mlb_scripts)


class MlbProvider:
    sport_name = "MLB"
    sport_slug = "mlb"
    team1_label = "Home"
    team2_label = "Away"

    def __init__(self):
        self._state = None
        self._teams: dict[int, dict] = {}
        self._players: dict[int, dict] = {}

    def load(self) -> None:
        try:
            import pandas as pd
            from mlb import config as mlb_config
            from mlb.server.state import DEFAULT_STATE_PATH, EloState

            # Load team lookups
            teams_path = mlb_config.PARSED_DIR / "teams.parquet"
            if teams_path.exists():
                teams_df = pd.read_parquet(teams_path)
                self._teams = {
                    int(r["team_id"]): {
                        "abbr": r["abbreviation"],
                        "name": r["display_name"],
                        "short_name": r.get("short_name", r["abbreviation"]),
                    }
                    for _, r in teams_df.iterrows()
                }

            # Load player lookups
            players_path = mlb_config.PARSED_DIR / "players.parquet"
            if players_path.exists():
                players_df = pd.read_parquet(players_path)
                self._players = {
                    int(r["player_id"]): {
                        "name": r["full_name"],
                        "position": r.get("position", ""),
                        "throws": r.get("throws", "R"),
                    }
                    for _, r in players_df.iterrows()
                }

            # Load Elo state
            if DEFAULT_STATE_PATH.exists():
                self._state = EloState.load(DEFAULT_STATE_PATH)
                logger.info("MLB: loaded Elo state (built %s)", self._state.built_at)
            else:
                logger.warning("MLB: no Elo state at %s", DEFAULT_STATE_PATH)
        except ImportError as e:
            logger.warning("MLB provider unavailable: %s", e)
        except Exception as e:
            logger.error("MLB provider failed to load: %s", e)

    def is_loaded(self) -> bool:
        return self._state is not None

    def state_info(self) -> dict:
        if not self._state:
            return {"loaded": False}
        return {
            "loaded": True,
            "built_at": self._state.built_at,
            "current_season": self._state.current_season,
            "num_teams": len(self._state.elo),
            "num_pitchers": len(self._state.pitcher_rgs),
            "num_batters": len(self._state.batter_woba),
            "auc": "0.602",
        }

    def get_predictions(self, target_date: date) -> list[GamePrediction]:
        if not self._state:
            return []

        try:
            from mlb.server.fetch_upcoming import fetch_games_for_date
        except ImportError:
            return []

        games = fetch_games_for_date(target_date)
        predictions = []

        for g in games:
            if g.status != "STATUS_SCHEDULED":
                continue

            home_sp_id = g.home_sp.id if g.home_sp else None
            away_sp_id = g.away_sp.id if g.away_sp else None
            home_lineup_ids = [p.id for p in g.home_lineup] if g.home_lineup else None
            away_lineup_ids = [p.id for p in g.away_lineup] if g.away_lineup else None

            pred = self._state.predict_game(
                home_team_id=g.home_team_id,
                away_team_id=g.away_team_id,
                venue=g.venue,
                home_sp=home_sp_id,
                away_sp=away_sp_id,
                home_lineup=home_lineup_ids,
                away_lineup=away_lineup_ids,
                season=target_date.year,
            )

            home_elo = self._state.elo.get(g.home_team_id, 1500.0)
            away_elo = self._state.elo.get(g.away_team_id, 1500.0)

            # Build sport-specific extra info
            extra = {"game_id_int": g.game_id}
            if g.home_sp:
                extra["home_sp"] = {
                    "name": g.home_sp.name,
                    "throws": g.home_sp.throws,
                    "rgs": round(self._state.pitcher_rgs.get(g.home_sp.id, 45.0), 1),
                }
            if g.away_sp:
                extra["away_sp"] = {
                    "name": g.away_sp.name,
                    "throws": g.away_sp.throws,
                    "rgs": round(self._state.pitcher_rgs.get(g.away_sp.id, 45.0), 1),
                }
            extra["home_lineup_count"] = len(g.home_lineup)
            extra["away_lineup_count"] = len(g.away_lineup)

            c = pred.components
            components = [
                Component("Elo margin", c["team_elo_margin"]),
                Component("Home adv", c["home_advantage"]),
                Component("Venue adj", c["venue_adj"]),
                Component("SP adj", c["sp_adj"]),
                Component("BP adj", c["bp_adj"]),
                Component("Lineup adj", c["lineup_adj"]),
                Component("Missing reg", c["missing_adj"]),
                Component("Total margin", c["total_margin"]),
            ]

            predictions.append(GamePrediction(
                game_id=str(g.game_id),
                date=g.date,
                status="scheduled",
                venue=g.venue,
                team1=TeamInfo(name=g.home_team_name, abbr=g.home_team_abbr, rating=round(home_elo, 1)),
                team2=TeamInfo(name=g.away_team_name, abbr=g.away_team_abbr, rating=round(away_elo, 1)),
                team1_win_prob=pred.home_win_prob,
                team2_win_prob=pred.away_win_prob,
                components=components,
                confidence=pred.confidence,
                extra=extra,
            ))

        predictions.sort(key=lambda p: p.date)
        return predictions

    def get_available_dates(self) -> tuple[date | None, date | None]:
        # MLB is live — always "today"
        today = date.today()
        return (today, today)

    def get_analysis(self) -> AnalysisData | None:
        if not self._state:
            return None
        try:
            import numpy as np
            from sklearn.metrics import log_loss, roc_auc_score

            hist = getattr(self._state, "prediction_history", None)
            if not hist or len(hist) < 50:
                return None

            probs = np.array([h["home_win_prob"] for h in hist])
            actuals = np.array([h["home_won"] for h in hist])

            auc = float(roc_auc_score(actuals, probs))
            ll = float(log_loss(actuals, probs))

            # Calibration bins (10 bins from 0.3 to 0.7)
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

            # Recent accuracy by month
            recent = []
            dates = [h.get("date", "") for h in hist]
            if dates and dates[0]:
                import pandas as pd
                df = pd.DataFrame({"date": dates, "prob": probs, "actual": actuals})
                df["date"] = pd.to_datetime(df["date"], errors="coerce")
                df = df.dropna(subset=["date"])
                df["month"] = df["date"].dt.to_period("M")
                for period, group in df.groupby("month"):
                    if len(group) >= 10:
                        correct = ((group["prob"] > 0.5) == group["actual"]).mean()
                        recent.append({
                            "period": str(period),
                            "accuracy": round(float(correct), 3),
                            "n_games": len(group),
                        })

            date_strs = [h.get("date", "") for h in hist if h.get("date")]
            date_range = (min(date_strs)[:10], max(date_strs)[:10]) if date_strs else ("", "")

            return AnalysisData(
                auc=round(auc, 4),
                log_loss=round(ll, 4),
                n_predictions=len(hist),
                date_range=date_range,
                calibration_bins=bins,
                recent_accuracy=recent[-12:],
            )
        except Exception as e:
            logger.error("MLB get_analysis failed: %s", e)
            return None

    def refresh(self) -> None:
        if not self.is_loaded():
            return
        try:
            from mlb.server.sync import sync_season
            new_state = sync_season()
            self._state = new_state
        except Exception as e:
            logger.error("MLB refresh failed: %s", e)
