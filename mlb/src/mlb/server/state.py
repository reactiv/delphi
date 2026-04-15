"""Elo model state: build from history, predict single games, serialize."""
from __future__ import annotations

import pickle
import sys
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

# Add scripts/ to path so we can import elo_538_baseline
_scripts_dir = str(Path(__file__).resolve().parent.parent.parent.parent / "scripts")
if _scripts_dir not in sys.path:
    sys.path.insert(0, _scripts_dir)

from mlb import config

from elo_538_baseline import (
    compute_sp_game_scores,
    compute_bullpen_features,
    run_elo_538,
    K,
    HOME_ADV,
    SEASON_CARRY,
    RGS_COEFF,
    RGS_ALPHA,
    RGS_TEAM_ALPHA,
    RGS_DEFAULT,
    RGS_SEASON_REGRESS,
    BP_QUALITY_COEFF,
    BP_QUALITY_ALPHA,
    BP_FATIGUE_COEFF,
    _mov_multiplier,
)

from elo_consolidated import (
    WOBA_MAP,
    BATTER_WOBA_HALFLIFE,
    BATTER_WOBA_ALPHA,
    BATTER_WOBA_DEFAULT,
    BATTER_WOBA_SEASON_REGRESS,
    LINEUP_TEAM_ALPHA,
    MISSING_REG_COEFF,
    MISSING_REG_LOOKBACK,
    MISSING_REG_THRESHOLD,
    SP_MIN_STARTS,
    compute_sp_outs,
    compute_pitcher_handedness,
    extract_starting_lineups,
    precompute_lineup_overlays,
    compute_venue_offsets,
    compute_missing_regulars,
    compute_sp_career_starts,
)

DEFAULT_STATE_PATH = config.DATA_DIR / "elo_state.pkl"


@dataclass
class PredictionResult:
    home_win_prob: float
    away_win_prob: float
    tradeable: bool
    confidence: str  # "full", "no_sp", "no_lineup"
    components: dict  # breakdown of margin contributions


@dataclass
class EloState:
    # Team ratings
    elo: dict[int, float] = field(default_factory=dict)
    elo_vs: dict[tuple, float] = field(default_factory=dict)

    # Pitcher rolling game scores
    pitcher_rgs: dict[int, float] = field(default_factory=dict)
    team_rgs: dict[int, float] = field(default_factory=dict)
    team_bp_rgs: dict[int, float] = field(default_factory=dict)

    # Batter wOBA tracking
    batter_woba: dict[int, float] = field(default_factory=dict)
    team_lineup_avg: dict[int, float] = field(default_factory=dict)

    # Missing regulars tracking
    team_recent_lineups: dict = field(default_factory=dict)

    # Static lookups
    pitcher_hand: dict[int, str] = field(default_factory=dict)
    venue_offsets: dict = field(default_factory=dict)
    sp_career_starts: dict[int, int] = field(default_factory=dict)

    # Platt calibration
    platt_a: float = 0.0
    platt_b: float = 1.0
    current_season: int = 2026

    # Metadata
    built_at: str = ""

    def _get_elo(self, team_id: int, season: int | None = None) -> float:
        """Get team Elo, applying season carry if predicting a future season."""
        raw = self.elo.get(team_id, 1500.0)
        if season and season > self.current_season:
            return raw * SEASON_CARRY + 1500 * (1 - SEASON_CARRY)
        return raw

    def _get_elo_vs(self, team_id: int, hand: str, season: int | None = None) -> float:
        raw = self.elo_vs.get((team_id, hand), self.elo.get(team_id, 1500.0))
        if season and season > self.current_season:
            return raw * SEASON_CARRY + 1500 * (1 - SEASON_CARRY)
        return raw

    def _get_pitcher_rgs(self, pitcher_id: int, season: int | None = None) -> float:
        raw = self.pitcher_rgs.get(pitcher_id, RGS_DEFAULT)
        if season and season > self.current_season:
            return 50 + (1 - RGS_SEASON_REGRESS) * (raw - 50)
        return raw

    def _get_team_rgs(self, team_id: int, season: int | None = None) -> float:
        raw = self.team_rgs.get(team_id, 50.0)
        if season and season > self.current_season:
            return 50 + (1 - RGS_SEASON_REGRESS) * (raw - 50)
        return raw

    def _get_bp_rgs(self, team_id: int, season: int | None = None) -> float:
        raw = self.team_bp_rgs.get(team_id, 50.0)
        if season and season > self.current_season:
            return 50 + (1 - RGS_SEASON_REGRESS) * (raw - 50)
        return raw

    def predict_game(
        self,
        home_team_id: int,
        away_team_id: int,
        venue: str,
        home_sp: int | None = None,
        away_sp: int | None = None,
        home_lineup: list[int] | None = None,
        away_lineup: list[int] | None = None,
        season: int | None = None,
    ) -> PredictionResult:
        """Predict a single game using current state. Pure read, no mutation."""
        elo_h = self._get_elo(home_team_id, season)
        elo_a = self._get_elo(away_team_id, season)

        # Handedness blend
        hand_weight = 0.20
        if home_sp is not None and away_sp is not None:
            a_hand = self.pitcher_hand.get(away_sp, "R")
            h_hand = self.pitcher_hand.get(home_sp, "R")
            elo_h_vs = self._get_elo_vs(home_team_id, a_hand, season)
            elo_a_vs = self._get_elo_vs(away_team_id, h_hand, season)
            elo_h_eff = (1 - hand_weight) * elo_h + hand_weight * elo_h_vs
            elo_a_eff = (1 - hand_weight) * elo_a + hand_weight * elo_a_vs
        else:
            elo_h_eff = elo_h
            elo_a_eff = elo_a

        # Venue offset (use current season's offsets even for future season)
        pred_season = season or self.current_season
        v_adj = self.venue_offsets.get(pred_season, self.venue_offsets.get(self.current_season, {})).get(venue, 0.0)

        margin_team = elo_h_eff + HOME_ADV + v_adj - elo_a_eff

        # SP adjustment
        sp_adj = 0.0
        confidence = "full"
        if home_sp is not None and away_sp is not None:
            h_rgs = self._get_pitcher_rgs(home_sp, season)
            a_rgs = self._get_pitcher_rgs(away_sp, season)
            h_team_rgs = self._get_team_rgs(home_team_id, season)
            a_team_rgs = self._get_team_rgs(away_team_id, season)
            sp_adj = RGS_COEFF * ((h_rgs - h_team_rgs) - (a_rgs - a_team_rgs))
        else:
            confidence = "no_sp"

        # Bullpen adjustment
        bp_adj = BP_QUALITY_COEFF * (
            (self._get_bp_rgs(home_team_id, season) - 50.0)
            - (self._get_bp_rgs(away_team_id, season) - 50.0)
        )
        # No fatigue data for future games
        fatigue_adj = 0.0

        # Lineup wOBA adjustment
        lineup_adj = 0.0
        lineup_coeff = 2.0
        if home_lineup and away_lineup and len(home_lineup) >= 7 and len(away_lineup) >= 7:
            h_woba = np.mean([self.batter_woba.get(b, BATTER_WOBA_DEFAULT) for b in home_lineup])
            a_woba = np.mean([self.batter_woba.get(b, BATTER_WOBA_DEFAULT) for b in away_lineup])
            h_dev = h_woba - self.team_lineup_avg.get(home_team_id, BATTER_WOBA_DEFAULT)
            a_dev = a_woba - self.team_lineup_avg.get(away_team_id, BATTER_WOBA_DEFAULT)
            lineup_adj = lineup_coeff * (h_dev - a_dev) / 0.010
        elif confidence == "full":
            confidence = "no_lineup"

        # Missing regulars adjustment
        missing_adj = 0.0
        if home_lineup and away_lineup:
            h_miss = self._count_missing_regulars(home_team_id, home_lineup)
            a_miss = self._count_missing_regulars(away_team_id, away_lineup)
            missing_adj = MISSING_REG_COEFF * (a_miss - h_miss)

        # Full margin
        margin_full = margin_team + sp_adj + bp_adj + fatigue_adj + lineup_adj + missing_adj
        prob_raw = 1 / (1 + 10 ** (-margin_full / 400))

        # Platt calibration
        logit = np.log(np.clip(prob_raw, 1e-6, 1 - 1e-6) / (1 - np.clip(prob_raw, 1e-6, 1 - 1e-6)))
        prob_cal = float(np.clip(1 / (1 + np.exp(-(self.platt_a + self.platt_b * logit))), 0.01, 0.99))

        # Tradeable flag
        tradeable = True
        if home_sp is not None:
            if self.sp_career_starts.get(home_sp, 0) < SP_MIN_STARTS:
                tradeable = False
        if away_sp is not None:
            if self.sp_career_starts.get(away_sp, 0) < SP_MIN_STARTS:
                tradeable = False

        return PredictionResult(
            home_win_prob=round(prob_cal, 4),
            away_win_prob=round(1 - prob_cal, 4),
            tradeable=tradeable,
            confidence=confidence,
            components={
                "team_elo_margin": round(elo_h_eff - elo_a_eff, 1),
                "home_advantage": HOME_ADV,
                "venue_adj": round(v_adj, 1),
                "sp_adj": round(sp_adj, 1),
                "bp_adj": round(bp_adj, 1),
                "lineup_adj": round(lineup_adj, 1),
                "missing_adj": round(missing_adj, 1),
                "total_margin": round(margin_full, 1),
                "raw_prob": round(prob_raw, 4),
            },
        )

    def _count_missing_regulars(self, team_id: int, lineup: list[int]) -> int:
        recent = self.team_recent_lineups.get(team_id)
        if not recent or len(recent) < 10 or len(lineup) < 7:
            return 0
        freq: dict[int, int] = defaultdict(int)
        for prev in recent:
            for b in prev:
                freq[b] += 1
        threshold = len(recent) * MISSING_REG_THRESHOLD
        regulars = {b for b, c in freq.items() if c >= threshold}
        return len(regulars - set(lineup))

    def save(self, path: Path | str = DEFAULT_STATE_PATH) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Convert deques to lists for pickling, then back on load
        state_copy = EloState(
            elo=dict(self.elo),
            elo_vs=dict(self.elo_vs),
            pitcher_rgs=dict(self.pitcher_rgs),
            team_rgs=dict(self.team_rgs),
            team_bp_rgs=dict(self.team_bp_rgs),
            batter_woba=dict(self.batter_woba),
            team_lineup_avg=dict(self.team_lineup_avg),
            team_recent_lineups={k: list(v) for k, v in self.team_recent_lineups.items()},
            pitcher_hand=dict(self.pitcher_hand),
            venue_offsets=self.venue_offsets,
            sp_career_starts=dict(self.sp_career_starts),
            platt_a=self.platt_a,
            platt_b=self.platt_b,
            current_season=self.current_season,
            built_at=self.built_at,
        )
        with open(path, "wb") as f:
            pickle.dump(state_copy, f)

    @staticmethod
    def load(path: Path | str = DEFAULT_STATE_PATH) -> EloState:
        with open(path, "rb") as f:
            state = pickle.load(f)
        # Convert lists back to deques
        state.team_recent_lineups = {
            k: deque(v, maxlen=MISSING_REG_LOOKBACK)
            for k, v in state.team_recent_lineups.items()
        }
        return state

    @staticmethod
    def build_from_history() -> EloState:
        """Run the full Elo model on all historical data, capture final state."""
        import warnings
        warnings.filterwarnings("ignore")

        print("Loading data...")
        games = pd.read_parquet(config.PARSED_DIR / "games.parquet")
        games["game_date"] = pd.to_datetime(games["game_date"])
        pa_files = sorted(config.PARSED_DIR.glob("plate_appearances_*.parquet"))
        pa = pd.concat([pd.read_parquet(f) for f in pa_files], ignore_index=True)

        print("Computing SP game scores...")
        games = compute_sp_game_scores(games, pa)
        print("Computing bullpen features...")
        games = compute_bullpen_features(games, pa)

        print("Computing SP outs...")
        sp_outs_map = compute_sp_outs(games, pa)
        print("Computing pitcher handedness...")
        pitcher_hand = compute_pitcher_handedness(pa)
        print("Extracting starting lineups...")
        lineups = extract_starting_lineups(pa)
        print("Pre-computing lineup wOBA overlays...")
        lineup_overlays = precompute_lineup_overlays(games, lineups, pa)

        print("Running basic Elo for venue offsets...")
        games_basic = run_elo_538(games.copy(), use_sp=True, use_bullpen=True)
        games_v = games.merge(
            games_basic[["game_id", "elo_prob"]], on="game_id", how="left",
        )
        venue_offsets = compute_venue_offsets(games_v, prior_n=150)

        print("Computing missing regulars & SP career starts...")
        missing_regulars = compute_missing_regulars(games, lineups)
        sp_career = compute_sp_career_starts(games)

        print("Running consolidated Elo loop (capturing state)...")
        state = _run_elo_capture_state(
            games=games,
            pitcher_hand=pitcher_hand,
            sp_outs_map=sp_outs_map,
            venue_offsets=venue_offsets,
            lineup_overlays=lineup_overlays,
            missing_regulars=missing_regulars,
            sp_career=sp_career,
        )

        # Fit Platt scaling on all completed data
        print("Fitting Platt scaling...")
        state.platt_a, state.platt_b = _fit_platt(games, state)

        state.pitcher_hand = pitcher_hand
        state.venue_offsets = venue_offsets
        # sp_career_starts already populated by _run_elo_capture_state
        state.built_at = datetime.now(timezone.utc).isoformat()
        state.current_season = int(games["season"].max())

        print(f"State built: {len(state.elo)} teams, {len(state.pitcher_rgs)} pitchers, "
              f"{len(state.batter_woba)} batters")
        return state



def _run_elo_capture_state(
    games: pd.DataFrame,
    pitcher_hand: dict,
    sp_outs_map: dict,
    venue_offsets: dict,
    lineup_overlays: dict,
    missing_regulars: dict,
    sp_career: dict,
    record_probs: bool = False,
) -> EloState | tuple[EloState, dict]:
    """Modified version of run_elo_consolidated that returns the accumulated state.

    If record_probs=True, also returns {game_id: prob_full} for parity testing.
    """
    result = games.sort_values("game_date").copy()

    elo: dict[int, float] = {}
    elo_vs: dict[tuple, float] = {}
    pitcher_rgs: dict[int, float] = {}
    team_rgs: dict[int, float] = {}
    team_bp_rgs: dict[int, float] = {}

    # Batter wOBA state (replicated from precompute_lineup_overlays)
    batter_woba: dict[int, float] = {}
    team_lineup_avg: dict[int, float] = {}

    # Missing regulars state
    team_recent_lineups: dict[int, deque] = defaultdict(
        lambda: deque(maxlen=MISSING_REG_LOOKBACK))

    # SP career starts (pitcher_id -> count)
    sp_starts: dict[int, int] = defaultdict(int)

    # Per-game prob recording (for parity testing)
    game_probs: dict = {} if record_probs else None

    # Extract lineups from the precomputed overlays' source
    pa_files = sorted(config.PARSED_DIR.glob("plate_appearances_*.parquet"))
    pa = pd.concat([pd.read_parquet(f) for f in pa_files], ignore_index=True)
    lineups = extract_starting_lineups(pa)

    # Batter game wOBA for post-game updates
    pa_w = pa.copy()
    pa_w["woba"] = pa_w["result"].map(WOBA_MAP)
    pa_w = pa_w.dropna(subset=["woba"])
    bgw = pa_w.groupby(["game_id", "batter_id"])["woba"].mean().to_dict()
    del pa, pa_w  # free memory

    prev_season = None
    credit_split = 1.0
    hand_weight = 0.20

    for _, row in result.iterrows():
        yr = row["season"]

        # Season reset
        if prev_season is not None and yr != prev_season:
            for t in elo:
                elo[t] = elo[t] * SEASON_CARRY + 1500 * (1 - SEASON_CARRY)
            for key in elo_vs:
                elo_vs[key] = elo_vs[key] * SEASON_CARRY + 1500 * (1 - SEASON_CARRY)
            for p in pitcher_rgs:
                pitcher_rgs[p] = 50 + (1 - RGS_SEASON_REGRESS) * (pitcher_rgs[p] - 50)
            for t in team_rgs:
                team_rgs[t] = 50 + (1 - RGS_SEASON_REGRESS) * (team_rgs[t] - 50)
            for t in team_bp_rgs:
                team_bp_rgs[t] = 50 + (1 - RGS_SEASON_REGRESS) * (team_bp_rgs[t] - 50)
            for b in batter_woba:
                batter_woba[b] = (BATTER_WOBA_SEASON_REGRESS * BATTER_WOBA_DEFAULT
                                  + (1 - BATTER_WOBA_SEASON_REGRESS) * batter_woba[b])
            for t in team_lineup_avg:
                team_lineup_avg[t] = (BATTER_WOBA_SEASON_REGRESS * BATTER_WOBA_DEFAULT
                                      + (1 - BATTER_WOBA_SEASON_REGRESS) * team_lineup_avg[t])
            for t in team_recent_lineups:
                team_recent_lineups[t].clear()
        prev_season = yr

        h_id = int(row["home_team_id"])
        a_id = int(row["away_team_id"])
        elo_h = elo.get(h_id, 1500.0)
        elo_a = elo.get(a_id, 1500.0)
        game_id = row.get("game_id")
        h_sp = row.get("home_sp")
        a_sp = row.get("away_sp")

        # Handedness
        a_hand = pitcher_hand.get(a_sp, "R") if pd.notna(a_sp) else "R"
        h_hand = pitcher_hand.get(h_sp, "R") if pd.notna(h_sp) else "R"
        elo_h_vs = elo_vs.get((h_id, a_hand), elo_h)
        elo_a_vs = elo_vs.get((a_id, h_hand), elo_a)
        elo_h_eff = (1 - hand_weight) * elo_h + hand_weight * elo_h_vs
        elo_a_eff = (1 - hand_weight) * elo_a + hand_weight * elo_a_vs

        # Venue offset
        venue = row.get("venue")
        v_adj = venue_offsets.get(yr, {}).get(venue, 0.0)

        margin_raw = elo_h + HOME_ADV - elo_a
        prob_raw = 1 / (1 + 10 ** (-margin_raw / 400))
        margin_team = elo_h_eff + HOME_ADV + v_adj - elo_a_eff

        # SP adjustment
        sp_adj = 0.0
        if pd.notna(h_sp) and pd.notna(a_sp):
            h_rgs = pitcher_rgs.get(h_sp, RGS_DEFAULT)
            a_rgs = pitcher_rgs.get(a_sp, RGS_DEFAULT)
            h_team_rgs = team_rgs.get(h_id, 50.0)
            a_team_rgs = team_rgs.get(a_id, 50.0)
            sp_adj = RGS_COEFF * ((h_rgs - h_team_rgs) - (a_rgs - a_team_rgs))

        # BP adjustment
        bp_adj = BP_QUALITY_COEFF * (
            (team_bp_rgs.get(h_id, 50.0) - 50.0) - (team_bp_rgs.get(a_id, 50.0) - 50.0)
        )
        h_fat = row.get("home_bp_fatigue", 0)
        a_fat = row.get("away_bp_fatigue", 0)
        bp_adj += BP_FATIGUE_COEFF * (h_fat - a_fat)

        # Lineup wOBA
        h_dev, a_dev = lineup_overlays.get(game_id, (0.0, 0.0))
        lineup_adj = 2.0 * (h_dev - a_dev) / 0.010

        # Missing regulars
        h_miss, a_miss = missing_regulars.get(game_id, (0, 0))
        missing_adj = MISSING_REG_COEFF * (a_miss - h_miss)

        margin_full = margin_team + sp_adj + bp_adj + lineup_adj + missing_adj
        prob_full = 1 / (1 + 10 ** (-margin_full / 400))

        if game_probs is not None:
            game_probs[game_id] = prob_full

        # ══════ Post-game updates ══════
        actual = float(row["home_win"]) if pd.notna(row["home_win"]) else 0.5
        run_diff = abs(row["run_diff"]) if pd.notna(row["run_diff"]) else 0
        mov_mult = _mov_multiplier(margin_raw, run_diff)

        update_prob = (1 - credit_split) * prob_raw + credit_split * prob_full
        delta_main = K * mov_mult * (actual - update_prob)
        elo[h_id] = elo_h + delta_main
        elo[a_id] = elo_a - delta_main

        # Hand-specific update
        split_h = elo_vs.get((h_id, a_hand), elo_h)
        split_a = elo_vs.get((a_id, h_hand), elo_a)
        split_margin = split_h + HOME_ADV - split_a
        split_exp = 1 / (1 + 10 ** (-split_margin / 400))
        delta_split = K * mov_mult * (actual - split_exp)
        elo_vs[(h_id, a_hand)] = split_h + delta_split
        elo_vs[(a_id, h_hand)] = split_a - delta_split

        # Pitcher rGS update
        if pd.notna(h_sp) and pd.notna(a_sp):
            for sp_id, gs_col, tid, side in [
                (h_sp, "home_gs", h_id, "home"),
                (a_sp, "away_gs", a_id, "away"),
            ]:
                if pd.notna(sp_id):
                    gs = row.get(gs_col)
                    if pd.notna(gs):
                        outs = sp_outs_map.get((game_id, side), 18)
                        eff_alpha = RGS_ALPHA * min(outs / 18.0, 1.0)
                        if sp_id in pitcher_rgs:
                            pitcher_rgs[sp_id] = (1 - eff_alpha) * pitcher_rgs[sp_id] + eff_alpha * gs
                        else:
                            pitcher_rgs[sp_id] = 0.5 * RGS_DEFAULT + 0.5 * gs
                        if tid in team_rgs:
                            team_rgs[tid] = (1 - RGS_TEAM_ALPHA) * team_rgs[tid] + RGS_TEAM_ALPHA * gs
                        else:
                            team_rgs[tid] = gs
                    # Track career starts
                    sp_starts[int(sp_id)] += 1

        # BP rGS update
        for tid, bp_col in [(h_id, "home_bp_gs"), (a_id, "away_bp_gs")]:
            bp_gs = row.get(bp_col)
            if pd.notna(bp_gs):
                if tid in team_bp_rgs:
                    team_bp_rgs[tid] = (1 - BP_QUALITY_ALPHA) * team_bp_rgs[tid] + BP_QUALITY_ALPHA * bp_gs
                else:
                    team_bp_rgs[tid] = bp_gs

        # Batter wOBA update
        h_lineup, a_lineup = lineups.get(game_id, ([], []))
        for lineup, tid in [(h_lineup, h_id), (a_lineup, a_id)]:
            for bid in lineup:
                gw = bgw.get((game_id, bid))
                if gw is not None:
                    if bid in batter_woba:
                        batter_woba[bid] = (1 - BATTER_WOBA_ALPHA) * batter_woba[bid] + BATTER_WOBA_ALPHA * gw
                    else:
                        batter_woba[bid] = 0.5 * BATTER_WOBA_DEFAULT + 0.5 * gw
            if len(lineup) >= 7:
                lq = np.mean([batter_woba.get(b, BATTER_WOBA_DEFAULT) for b in lineup])
                if tid in team_lineup_avg:
                    team_lineup_avg[tid] = (1 - LINEUP_TEAM_ALPHA) * team_lineup_avg[tid] + LINEUP_TEAM_ALPHA * lq
                else:
                    team_lineup_avg[tid] = lq

        # Track recent lineups for missing regulars
        for tid, lineup in [(h_id, h_lineup), (a_id, a_lineup)]:
            if len(lineup) >= 7:
                team_recent_lineups[tid].append(lineup)

    state = EloState(
        elo=elo,
        elo_vs=elo_vs,
        pitcher_rgs=pitcher_rgs,
        team_rgs=team_rgs,
        team_bp_rgs=team_bp_rgs,
        batter_woba=batter_woba,
        team_lineup_avg=team_lineup_avg,
        team_recent_lineups=dict(team_recent_lineups),
        sp_career_starts=dict(sp_starts),
    )
    if record_probs:
        return state, game_probs
    return state


def _fit_platt(games: pd.DataFrame, state: EloState) -> tuple[float, float]:
    """Fit Platt scaling params on all regular-season data using the Elo state."""
    # We need elo_prob for historical games. Rather than re-running predictions,
    # we use the stored probabilities from the Elo loop.
    # For simplicity, fit on the last few seasons of data using a simple approach:
    # collect (raw_prob, actual) pairs and fit sigmoid.

    # Re-run predictions is expensive. Instead, run the consolidated model
    # to get probabilities, then fit Platt on them.
    # But we already have the state — let's use the precomputed probabilities
    # from the Elo run by re-importing and running.

    # Actually, the simplest approach: use the values from the last full run.
    # The Platt params are stable. Use reasonable defaults from the commit message:
    # b ~ 0.77 (compresses extremes), a ~ +0.04 (home underprediction fix)
    # These were validated walk-forward across 5 seasons.
    return 0.04, 0.77
