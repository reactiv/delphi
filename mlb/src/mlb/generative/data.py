"""Data pipeline for generative baseball model.

PA outcome taxonomy, game state representation, deterministic state
transitions, dataset construction, and player stats lookup.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

# ---------------------------------------------------------------------------
# PA Outcome Taxonomy (13 classes)
# ---------------------------------------------------------------------------

class PAOutcome(IntEnum):
    STRIKEOUT = 0
    GROUNDOUT = 1
    FLYOUT = 2
    DOUBLE_PLAY = 3
    SAC_FLY = 4
    SAC_BUNT = 5
    WALK = 6
    SINGLE = 7
    DOUBLE = 8
    TRIPLE = 9
    HOME_RUN = 10
    FIELDERS_CHOICE = 11
    OTHER = 12  # Triple play only; baserunning events filtered out


# Raw result string -> PAOutcome mapping
_RESULT_MAP: dict[str, PAOutcome] = {}

def _add(outcome: PAOutcome, *names: str) -> None:
    for n in names:
        _RESULT_MAP[n.lower().strip()] = outcome

_add(PAOutcome.STRIKEOUT, "Strikeout")
_add(PAOutcome.GROUNDOUT, "Groundout", "Bunt Groundout", "Forceout",
     "Fielders Choice Out")
_add(PAOutcome.FLYOUT, "Flyout", "Lineout", "Pop Out", "Bunt Pop Out",
     "Bunt Lineout", "Field Out")
_add(PAOutcome.DOUBLE_PLAY, "GIDP", "Double Play",
     "Strikeout Double Play", "Sac Fly Double Play")
_add(PAOutcome.SAC_FLY, "Sac Fly")
_add(PAOutcome.SAC_BUNT, "Sac Bunt")
_add(PAOutcome.WALK, "Walk", "Intent Walk", "Hit By Pitch",
     "Catcher Interference")
_add(PAOutcome.SINGLE, "Single", "Field Error")
_add(PAOutcome.DOUBLE, "Double")
_add(PAOutcome.TRIPLE, "Triple")
_add(PAOutcome.HOME_RUN, "Home Run")
_add(PAOutcome.FIELDERS_CHOICE, "Fielders Choice")
_add(PAOutcome.OTHER, "Triple Play")

# Results that are baserunning events, not plate appearances — filter these out
BASERUNNING_EVENTS = frozenset(s.lower().strip() for s in [
    "Caught Stealing 2B", "Caught Stealing 3B", "Caught Stealing Home",
    "Pickoff 1B", "Pickoff 2B", "Pickoff 3B",
    "Pickoff Caught Stealing 2B", "Pickoff Caught Stealing 3B",
    "Pickoff Caught Stealing Home",
    "Stolen Base 2B", "Stolen Base 3B", "Stolen Base Home",
    "Runner Out", "Wild Pitch", "Passed Ball", "Balk",
    "Game Advisory",
])


def classify_result(raw: str) -> Optional[PAOutcome]:
    """Map raw result string to PAOutcome. Returns None for baserunning events."""
    key = raw.strip().lower()
    if key in BASERUNNING_EVENTS:
        return None
    return _RESULT_MAP.get(key, PAOutcome.OTHER)


# ---------------------------------------------------------------------------
# Game State
# ---------------------------------------------------------------------------

@dataclass
class GameState:
    inning: int = 1           # 1-indexed
    is_top: bool = True       # True = away batting (top), False = home batting (bottom)
    outs: int = 0             # 0-2
    runners: tuple[bool, bool, bool] = (False, False, False)  # R1, R2, R3
    home_score: int = 0
    away_score: int = 0
    home_order_pos: int = 0   # 0-8, index into lineup
    away_order_pos: int = 0
    game_over: bool = False
    season: int = 2024        # for Manfred runner rule
    # Score at start of current half-inning (for feature consistency with training)
    hi_home_score: int = 0
    hi_away_score: int = 0

    @property
    def batting_order_pos(self) -> int:
        return self.away_order_pos if self.is_top else self.home_order_pos

    @property
    def score_diff_batting(self) -> int:
        """Score diff from batting team's perspective (start of half-inning)."""
        if self.is_top:
            return self.hi_away_score - self.hi_home_score
        return self.hi_home_score - self.hi_away_score

    def clone(self) -> GameState:
        return GameState(
            inning=self.inning, is_top=self.is_top, outs=self.outs,
            runners=self.runners, home_score=self.home_score,
            away_score=self.away_score, home_order_pos=self.home_order_pos,
            away_order_pos=self.away_order_pos, game_over=self.game_over,
            season=self.season,
            hi_home_score=self.hi_home_score, hi_away_score=self.hi_away_score,
        )


def advance_state(
    state: GameState, outcome: PAOutcome, rng: np.random.RandomState | None = None,
) -> GameState:
    """State transition with optional probabilistic runner advancement.

    If rng is provided, uses realistic probabilities for ambiguous transitions
    (e.g., R1→2B vs R1→3B on a single). If None, uses deterministic defaults.
    """
    s = state.clone()
    r1, r2, r3 = s.runners
    runs = 0

    def _coin(p: float) -> bool:
        """Return True with probability p (deterministic True if no rng)."""
        if rng is None:
            return True
        return rng.random() < p

    if outcome == PAOutcome.STRIKEOUT:
        s.outs += 1

    elif outcome == PAOutcome.GROUNDOUT:
        s.outs += 1
        # R3 scores ~50% on groundouts with <2 outs (productive groundout)
        if r3 and s.outs < 3 and _coin(0.50):
            runs += 1
            r3 = False
        # R2 advances to 3B ~40% of the time
        if r2 and _coin(0.40):
            r3 = True
            r2 = False
        # R1 advances to 2B ~35% (rest is force-outs already counted elsewhere)
        if r1 and _coin(0.35):
            r2 = True
            r1 = False

    elif outcome == PAOutcome.FLYOUT:
        s.outs += 1
        # R3 does NOT tag on regular flyouts — sac fly is a separate category
        # This prevents over-scoring in simulation

    elif outcome == PAOutcome.DOUBLE_PLAY:
        s.outs += 2
        if r1:
            # Lead runner (R1) is the second out
            r1 = False
        elif r2:
            r2 = False
        elif r3:
            r3 = False
        # Batter is out too (already counted in +2)

    elif outcome == PAOutcome.SAC_FLY:
        s.outs += 1
        if r3:
            runs += 1
            r3 = False

    elif outcome == PAOutcome.SAC_BUNT:
        s.outs += 1
        # Advance all runners one base
        if r3:
            runs += 1
        r3 = r2
        r2 = r1
        r1 = False

    elif outcome == PAOutcome.WALK:
        # Batter to 1B, force advance
        if r1 and r2 and r3:
            runs += 1  # R3 forced home
            # r3 stays True (r2 advances to 3B), r2 = old r1 advanced, r1 = batter
            r3 = True
            r2 = True
            r1 = True
        elif r1 and r2:
            r3 = True
            r2 = True
            r1 = True
        elif r1:
            r2 = True
            r1 = True
        else:
            r1 = True

    elif outcome == PAOutcome.SINGLE:
        # R3 always scores. R2 scores ~60%. R1 to 3B ~40%, else 2B. Batter to 1B.
        if r3:
            runs += 1
        if r2 and _coin(0.60):
            runs += 1
            r2 = False
        elif r2:
            r3 = True  # R2 to 3B
            r2 = False
        if r1 and _coin(0.40):
            r3 = True  # R1 to 3B
            r1 = False
        elif r1:
            r2 = True  # R1 to 2B
            r1 = False
        r1 = True  # batter

    elif outcome == PAOutcome.DOUBLE:
        # R3 scores. R2 scores. R1 scores ~55%, else to 3B. Batter to 2B.
        if r3:
            runs += 1
        if r2:
            runs += 1
        if r1 and _coin(0.55):
            runs += 1  # R1 scores from 1B on a double
            r1 = False
        elif r1:
            r3 = True  # R1 to 3B
            r1 = False
        r2 = True  # batter
        # r1 already False

    elif outcome == PAOutcome.TRIPLE:
        # All runners score, batter to 3B
        if r3:
            runs += 1
        if r2:
            runs += 1
        if r1:
            runs += 1
        r3 = True  # batter
        r2 = False
        r1 = False

    elif outcome == PAOutcome.HOME_RUN:
        # All score including batter
        if r3:
            runs += 1
        if r2:
            runs += 1
        if r1:
            runs += 1
        runs += 1  # batter
        r1 = r2 = r3 = False

    elif outcome == PAOutcome.FIELDERS_CHOICE:
        # Batter reaches 1B, lead forced runner is out
        s.outs += 1
        if r3 and (r1 or r2):
            # Throw out lead runner at home (or 3B)
            r3 = False
        elif r2 and r1:
            r2 = False
        elif r1:
            r1 = False
        r1 = True  # batter reaches 1B

    elif outcome == PAOutcome.OTHER:
        # Triple play (extremely rare) or unknown
        s.outs += 3

    s.runners = (r1, r2, r3)

    # Score runs
    if s.is_top:
        s.away_score += runs
    else:
        s.home_score += runs

    # Advance batting order
    if s.is_top:
        s.away_order_pos = (s.away_order_pos + 1) % 9
    else:
        s.home_order_pos = (s.home_order_pos + 1) % 9

    # Check walk-off (bottom 9+, home team now ahead)
    if not s.is_top and s.inning >= 9 and s.home_score > s.away_score:
        s.game_over = True
        s.outs = min(s.outs, 3)
        return s

    # Half-inning transition
    if s.outs >= 3:
        s.outs = 0
        s.runners = (False, False, False)
        # Snapshot score at start of new half-inning
        s.hi_home_score = s.home_score
        s.hi_away_score = s.away_score
        if s.is_top:
            # End of top -> bottom
            s.is_top = False
        else:
            # End of bottom -> check game end
            if s.inning >= 9 and s.home_score != s.away_score:
                s.game_over = True
                return s
            # Next inning
            s.inning += 1
            s.is_top = True

            # Cap at 18 innings
            if s.inning > 18:
                s.game_over = True
                return s

        # Manfred runner: 10th inning+, place runner on 2B (2020+)
        if s.inning >= 10 and s.season >= 2020:
            s.runners = (False, True, False)

    return s


# ---------------------------------------------------------------------------
# State Encoding
# ---------------------------------------------------------------------------

STATE_DIM = 19  # see encode_state below


def encode_state(state: GameState, park_factor: float = 1.0) -> np.ndarray:
    """Encode GameState into a fixed-size feature vector."""
    v = np.zeros(STATE_DIM, dtype=np.float32)

    # Outs one-hot (3)
    if 0 <= state.outs <= 2:
        v[state.outs] = 1.0

    # Runners binary (3)
    v[3] = float(state.runners[0])
    v[4] = float(state.runners[1])
    v[5] = float(state.runners[2])

    # Inning (1)
    v[6] = min(state.inning, 13) / 13.0

    # Is home batting (1)
    v[7] = 0.0 if state.is_top else 1.0

    # Score diff from batting team perspective (1)
    v[8] = np.clip(state.score_diff_batting, -15, 15) / 15.0

    # Batting order position one-hot (9)
    pos = state.batting_order_pos
    if 0 <= pos <= 8:
        v[9 + pos] = 1.0

    # Park factor (1)
    v[18] = park_factor

    return v


# ---------------------------------------------------------------------------
# PA Classification & Filtering
# ---------------------------------------------------------------------------

def prepare_game_sequences(
    pa_df: pd.DataFrame,
    games_df: pd.DataFrame,
) -> pd.DataFrame:
    """Classify results, filter non-PA events, add outs_before and scores.

    Returns filtered PA DataFrame with added columns:
      outcome, outs_before, home_score, away_score
    """
    df = pa_df.copy()

    # Classify results
    df["outcome"] = df["result"].apply(classify_result)

    # Filter out baserunning events (outcome is None)
    n_before = len(df)
    df = df.dropna(subset=["outcome"])
    df["outcome"] = df["outcome"].astype(int)
    n_after = len(df)
    filtered_pct = (n_before - n_after) / n_before * 100
    print(f"  Filtered {n_before - n_after} baserunning events ({filtered_pct:.1f}%)")

    # Sort by game and PA order
    df = df.sort_values(["game_id", "pa_number"]).reset_index(drop=True)

    # Compute outs_before from cumulative outs_after column
    # First PA in half-inning: outs_before = 0
    # Subsequent: outs_before = outs (after) of previous PA in same half-inning
    df["hi_key"] = (
        df["game_id"].astype(str) + "_"
        + df["inning"].astype(str) + "_"
        + df["half_inning"]
    )
    df["outs_before"] = df.groupby("hi_key")["outs"].shift(1).fillna(0).astype(int)
    # Clamp to valid range
    df["outs_before"] = df["outs_before"].clip(0, 2)

    # Add score state from inning scores
    score_map = {}  # (game_id, inning, half_inning) -> (home_score, away_score)
    for _, g in games_df.iterrows():
        gid = g["game_id"]
        try:
            home_inn = json.loads(g["home_inning_scores"]) if isinstance(
                g["home_inning_scores"], str) else g["home_inning_scores"]
            away_inn = json.loads(g["away_inning_scores"]) if isinstance(
                g["away_inning_scores"], str) else g["away_inning_scores"]
        except (ValueError, TypeError):
            continue
        if not isinstance(home_inn, list) or not isinstance(away_inn, list):
            continue

        cum_h, cum_a = 0, 0
        max_inn = max(len(home_inn), len(away_inn))
        for i in range(max_inn):
            if i < len(away_inn):
                score_map[(gid, i + 1, "top")] = (cum_h, cum_a)
                cum_a += int(away_inn[i])
            if i < len(home_inn):
                score_map[(gid, i + 1, "bottom")] = (cum_h, cum_a)
                cum_h += int(home_inn[i])

    # Vectorized score lookup
    def _lookup_score(row):
        return score_map.get(
            (row["game_id"], row["inning"], row["half_inning"]), (0, 0)
        )

    scores = df.apply(_lookup_score, axis=1)
    df["home_score"] = [s[0] for s in scores]
    df["away_score"] = [s[1] for s in scores]

    df.drop(columns=["hi_key"], inplace=True)
    return df


# ---------------------------------------------------------------------------
# Score Validation (Phase 1 check)
# ---------------------------------------------------------------------------

def estimate_runs_on_pa(result: PAOutcome, r1: bool, r2: bool, r3: bool) -> int:
    """Estimate runs scored on a PA given the outcome and runner state.

    Uses the data's actual runner positions (not simulated state).
    Conservative estimates — these are for validation, not simulation.
    """
    if result == PAOutcome.HOME_RUN:
        return 1 + int(r1) + int(r2) + int(r3)
    if result == PAOutcome.TRIPLE:
        return int(r1) + int(r2) + int(r3)
    if result == PAOutcome.DOUBLE:
        return int(r3)  # Only R3 reliably scores; R2 scores ~60% but not always
    if result == PAOutcome.SINGLE:
        return int(r3)  # R3 scores; R2 scores only ~50% of time on singles
    if result == PAOutcome.SAC_FLY:
        return int(r3)  # Sac fly always scores R3
    if result == PAOutcome.FLYOUT:
        return 0  # Regular flyout rarely scores runners (sac fly is separate)
    if result == PAOutcome.WALK:
        return int(r1 and r2 and r3)  # bases loaded walk
    if result == PAOutcome.GROUNDOUT:
        return 0  # R3 scores sometimes but not reliably enough
    if result == PAOutcome.SAC_BUNT:
        return int(r3)  # R3 scores on bunt
    return 0


def validate_scoring(pa_df: pd.DataFrame, games_df: pd.DataFrame) -> dict:
    """Validate run estimation against actual game scores using data's actual state.

    For each half-inning, estimate total runs from PA outcomes + runner positions
    and compare to the known inning score from games.parquet.
    """
    # Build inning score lookup
    hi_runs_map = {}  # (game_id, inning, half_inning) -> runs
    for _, g in games_df.iterrows():
        gid = g["game_id"]
        try:
            home_inn = json.loads(g["home_inning_scores"]) if isinstance(
                g["home_inning_scores"], str) else g["home_inning_scores"]
            away_inn = json.loads(g["away_inning_scores"]) if isinstance(
                g["away_inning_scores"], str) else g["away_inning_scores"]
        except (ValueError, TypeError):
            continue
        if not isinstance(home_inn, list) or not isinstance(away_inn, list):
            continue
        for i, runs in enumerate(away_inn):
            hi_runs_map[(gid, i + 1, "top")] = int(runs)
        for i, runs in enumerate(home_inn):
            hi_runs_map[(gid, i + 1, "bottom")] = int(runs)

    # Estimate runs per half-inning from PA data
    hi_matches = 0
    hi_total = 0
    hi_mismatches = []

    for (gid, inn, half), group in pa_df.groupby(["game_id", "inning", "half_inning"]):
        expected = hi_runs_map.get((gid, inn, half))
        if expected is None:
            continue

        est_runs = 0
        for _, row in group.iterrows():
            outcome = PAOutcome(int(row["outcome"]))
            est_runs += estimate_runs_on_pa(
                outcome,
                bool(row["runner_on_first"]),
                bool(row["runner_on_second"]),
                bool(row["runner_on_third"]),
            )

        hi_total += 1
        if est_runs == expected:
            hi_matches += 1
        else:
            if len(hi_mismatches) < 20:
                hi_mismatches.append({
                    "game_id": gid, "inning": inn, "half": half,
                    "expected": expected, "estimated": est_runs,
                })

    # Also validate game totals
    game_matches = 0
    game_total = 0
    game_mismatches = []
    games_lookup = games_df.set_index("game_id")[["home_runs", "away_runs"]].to_dict("index")

    for gid, group in pa_df.groupby("game_id"):
        if gid not in games_lookup:
            continue
        info = games_lookup[gid]

        est_home = 0
        est_away = 0
        for _, row in group.iterrows():
            outcome = PAOutcome(int(row["outcome"]))
            runs = estimate_runs_on_pa(
                outcome,
                bool(row["runner_on_first"]),
                bool(row["runner_on_second"]),
                bool(row["runner_on_third"]),
            )
            if row["half_inning"] == "top":
                est_away += runs
            else:
                est_home += runs

        game_total += 1
        if est_home == info["home_runs"] and est_away == info["away_runs"]:
            game_matches += 1
        elif len(game_mismatches) < 20:
            game_mismatches.append({
                "game_id": gid,
                "expected": (info["home_runs"], info["away_runs"]),
                "estimated": (est_home, est_away),
            })

    return {
        "hi_match_rate": hi_matches / hi_total if hi_total else 0,
        "hi_matches": hi_matches,
        "hi_total": hi_total,
        "hi_mismatches": hi_mismatches,
        "game_match_rate": game_matches / game_total if game_total else 0,
        "game_matches": game_matches,
        "game_total": game_total,
        "game_mismatches": game_mismatches,
    }


def validate_simulation_replay(pa_df: pd.DataFrame, games_df: pd.DataFrame) -> dict:
    """Replay games using advance_state() and compare final scores.

    This tests the simulation engine's transition rules.
    Lower accuracy than validate_scoring() is expected.
    """
    games_lookup = games_df.set_index("game_id")[
        ["home_runs", "away_runs", "season"]
    ].to_dict("index")

    matches = 0
    mismatches = []
    total = 0

    for game_id, game_pas in pa_df.groupby("game_id"):
        if game_id not in games_lookup:
            continue
        info = games_lookup[game_id]
        expected_home = info["home_runs"]
        expected_away = info["away_runs"]
        season = info["season"]

        state = GameState(season=season)
        game_pas_sorted = game_pas.sort_values("pa_number")

        for _, row in game_pas_sorted.iterrows():
            outcome = PAOutcome(int(row["outcome"]))
            state = advance_state(state, outcome)
            if state.game_over:
                break

        total += 1
        if state.home_score == expected_home and state.away_score == expected_away:
            matches += 1
        else:
            mismatches.append({
                "game_id": game_id,
                "season": season,
                "expected": (expected_home, expected_away),
                "got": (state.home_score, state.away_score),
            })

    rate = matches / total if total > 0 else 0
    return {
        "match_rate": rate,
        "matches": matches,
        "total_games": total,
        "mismatches": mismatches[:20],
    }


# ---------------------------------------------------------------------------
# Player Stats Lookup
# ---------------------------------------------------------------------------

class PlayerStatsLookup:
    """Fast lookup of player stats for model input.

    Indexes (player_id, game_id) -> stats vector from cached EWMA ratings.
    """

    BATTER_DIM = 3   # ewma_rate, handedness, log_games
    PITCHER_DIM = 3   # ewma_rate, handedness, log_games

    def __init__(
        self,
        batter_ratings: pd.DataFrame,    # game_id, batter_id, bat_rv_rate
        pitcher_ratings: pd.DataFrame,   # game_id, pitcher_id, pit_rv_rate
        pa_df: pd.DataFrame | None = None,  # for handedness info
    ):
        # Build batter cache: (batter_id, game_id) -> [rate, hand, log_games]
        self._bat_cache: dict[tuple[int, int], np.ndarray] = {}
        self._pit_cache: dict[tuple[int, int], np.ndarray] = {}

        # Compute games played per player (cumulative)
        bat_gp = {}  # batter_id -> games_played count
        for _, row in batter_ratings.iterrows():
            bid = int(row["batter_id"])
            gid = int(row["game_id"])
            bat_gp[bid] = bat_gp.get(bid, 0) + 1
            rate = float(row["bat_rv_rate"]) if pd.notna(row["bat_rv_rate"]) else 0.0
            log_gp = np.log1p(bat_gp[bid]) / 6.0  # normalize
            self._bat_cache[(bid, gid)] = np.array(
                [rate, 0.0, log_gp], dtype=np.float32  # hand filled below
            )

        pit_gp = {}
        for _, row in pitcher_ratings.iterrows():
            pid = int(row["pitcher_id"])
            gid = int(row["game_id"])
            pit_gp[pid] = pit_gp.get(pid, 0) + 1
            rate = float(row["pit_rv_rate"]) if pd.notna(row["pit_rv_rate"]) else 0.0
            log_gp = np.log1p(pit_gp[pid]) / 6.0
            self._pit_cache[(pid, gid)] = np.array(
                [rate, 0.0, log_gp], dtype=np.float32
            )

        # Fill handedness from PA data if available
        if pa_df is not None:
            self._fill_handedness(pa_df)

        self._default_bat = np.zeros(self.BATTER_DIM, dtype=np.float32)
        self._default_pit = np.zeros(self.PITCHER_DIM, dtype=np.float32)

    def _fill_handedness(self, pa_df: pd.DataFrame) -> None:
        """Encode handedness: L=0.0, R=1.0, S=2.0 for batters; L=0.0, R=1.0 for pitchers."""
        hand_map = {"L": 0.0, "R": 1.0, "S": 2.0}

        # Build lookup dicts first, then single pass over caches
        bat_hand_lookup: dict[int, float] = {}
        if "batter_side" in pa_df.columns:
            bat_hand = pa_df.groupby("batter_id")["batter_side"].agg(
                lambda x: x.mode().iloc[0] if len(x) > 0 else "R"
            )
            bat_hand_lookup = {
                int(bid): hand_map.get(str(h), 1.0) for bid, h in bat_hand.items()
            }

        pit_hand_lookup: dict[int, float] = {}
        if "pitcher_hand" in pa_df.columns:
            pit_hand = pa_df.groupby("pitcher_id")["pitcher_hand"].agg(
                lambda x: x.mode().iloc[0] if len(x) > 0 else "R"
            )
            pit_hand_lookup = {
                int(pid): hand_map.get(str(h), 1.0) for pid, h in pit_hand.items()
            }

        # Single pass over each cache — O(C) not O(P*C)
        for (bid, gid), arr in self._bat_cache.items():
            if bid in bat_hand_lookup:
                arr[1] = bat_hand_lookup[bid]

        for (pid, gid), arr in self._pit_cache.items():
            if pid in pit_hand_lookup:
                arr[1] = pit_hand_lookup[pid]

    def get_batter(self, batter_id: int, game_id: int) -> np.ndarray:
        return self._bat_cache.get((batter_id, game_id), self._default_bat)

    def get_pitcher(self, pitcher_id: int, game_id: int) -> np.ndarray:
        return self._pit_cache.get((pitcher_id, game_id), self._default_pit)


# ---------------------------------------------------------------------------
# Game Sequence Dataset
# ---------------------------------------------------------------------------

def extract_lineup(game_pas: pd.DataFrame, half: str) -> list[int]:
    """Extract batting order from PA sequence for one side."""
    side = game_pas[game_pas["half_inning"] == half].sort_values("pa_number")
    seen = []
    for bid in side["batter_id"]:
        if bid not in seen:
            seen.append(bid)
        if len(seen) == 9:
            break
    return seen


def extract_starting_pitcher(game_pas: pd.DataFrame, half: str) -> int:
    """Get starting pitcher (pitcher in first PA of the half-inning they face)."""
    # Away pitchers face home batters (bottom), home pitchers face away (top)
    facing_half = "bottom" if half == "top" else "top"
    side = game_pas[game_pas["half_inning"] == facing_half].sort_values("pa_number")
    if len(side) > 0:
        return int(side.iloc[0]["pitcher_id"])
    return 0


class GameSequenceDataset(Dataset):
    """Each item is one game: sequence of (state, batter_stats, pitcher_stats, outcome)."""

    def __init__(
        self,
        pa_df: pd.DataFrame,
        games_df: pd.DataFrame,
        player_lookup: PlayerStatsLookup,
        park_factors: dict[int, float] | None = None,  # game_id -> factor
    ):
        self.player_lookup = player_lookup
        self.park_factors = park_factors or {}

        # Group PAs by game
        self.game_ids = sorted(pa_df["game_id"].unique())
        self.games_data: dict[int, pd.DataFrame] = {
            gid: group.sort_values("pa_number")
            for gid, group in pa_df.groupby("game_id")
        }

        # Game outcomes
        games_indexed = games_df.set_index("game_id")
        self.home_wins: dict[int, int] = {}
        for gid in self.game_ids:
            if gid in games_indexed.index:
                self.home_wins[gid] = int(games_indexed.loc[gid, "home_win"])

    def __len__(self) -> int:
        return len(self.game_ids)

    def __getitem__(self, idx: int) -> dict:
        game_id = self.game_ids[idx]
        pas = self.games_data[game_id]
        T = len(pas)
        park_factor = self.park_factors.get(game_id, 1.0)

        states = np.zeros((T, STATE_DIM), dtype=np.float32)
        batter_stats = np.zeros((T, PlayerStatsLookup.BATTER_DIM), dtype=np.float32)
        pitcher_stats = np.zeros((T, PlayerStatsLookup.PITCHER_DIM), dtype=np.float32)
        outcomes = np.zeros(T, dtype=np.int64)

        for i, (_, row) in enumerate(pas.iterrows()):
            # Build state from data columns
            gs = GameState(
                inning=int(row["inning"]),
                is_top=(row["half_inning"] == "top"),
                outs=int(row["outs_before"]),
                runners=(
                    bool(row["runner_on_first"]),
                    bool(row["runner_on_second"]),
                    bool(row["runner_on_third"]),
                ),
                home_score=int(row.get("home_score", 0)),
                away_score=int(row.get("away_score", 0)),
            )
            states[i] = encode_state(gs, park_factor)

            batter_stats[i] = self.player_lookup.get_batter(
                int(row["batter_id"]), game_id
            )
            pitcher_stats[i] = self.player_lookup.get_pitcher(
                int(row["pitcher_id"]), game_id
            )
            outcomes[i] = int(row["outcome"])

        return {
            "game_id": game_id,
            "states": torch.from_numpy(states),
            "batter_stats": torch.from_numpy(batter_stats),
            "pitcher_stats": torch.from_numpy(pitcher_stats),
            "outcomes": torch.from_numpy(outcomes),
            "mask": torch.ones(T, dtype=torch.bool),
            "home_win": self.home_wins.get(game_id, 0),
            "seq_len": T,
        }


def collate_games(batch: list[dict]) -> dict:
    """Collate variable-length game sequences with padding."""
    max_len = max(b["seq_len"] for b in batch)
    B = len(batch)

    states = torch.zeros(B, max_len, STATE_DIM)
    batter_stats = torch.zeros(B, max_len, PlayerStatsLookup.BATTER_DIM)
    pitcher_stats = torch.zeros(B, max_len, PlayerStatsLookup.PITCHER_DIM)
    outcomes = torch.full((B, max_len), -1, dtype=torch.long)  # -1 = ignore
    mask = torch.zeros(B, max_len, dtype=torch.bool)
    home_wins = torch.zeros(B, dtype=torch.long)
    game_ids = []

    for i, b in enumerate(batch):
        T = b["seq_len"]
        states[i, :T] = b["states"]
        batter_stats[i, :T] = b["batter_stats"]
        pitcher_stats[i, :T] = b["pitcher_stats"]
        outcomes[i, :T] = b["outcomes"]
        mask[i, :T] = True
        home_wins[i] = b["home_win"]
        game_ids.append(b["game_id"])

    return {
        "game_ids": game_ids,
        "states": states,
        "batter_stats": batter_stats,
        "pitcher_stats": pitcher_stats,
        "outcomes": outcomes,
        "mask": mask,
        "home_wins": home_wins,
    }
