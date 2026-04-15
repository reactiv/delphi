"""Feature engineering for T20 cricket match prediction.

All features are expanding-window (no future leakage). Each feature for a game
is computed using only data available before that game's date.
"""
import numpy as np
import pandas as pd
from pathlib import Path

from src.cricket.venue_normalise import normalise_venue

PARSED_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "parsed"


# ---------------------------------------------------------------------------
# Elo ratings
# ---------------------------------------------------------------------------
class EloRatings:
    """Team Elo ratings with season carry-over regression."""

    def __init__(self, k=20, home_adv=0, mean_revert=0.7, default=1500):
        self.k = k
        self.home_adv = home_adv
        self.mean_revert = mean_revert
        self.default = default
        self.ratings = {}
        self._last_season = {}

    def _get(self, team):
        return self.ratings.get(team, self.default)

    def _season_regress(self, team1, team2, season):
        """Regress only the two playing teams toward 1500 at their season boundaries."""
        for team in (team1, team2):
            last = self._last_season.get(team)
            if last is not None and last != season:
                if team in self.ratings:
                    self.ratings[team] = (
                        self.default + self.mean_revert * (self.ratings[team] - self.default)
                    )
            self._last_season[team] = season

    def predict(self, team1, team2, home_team=None):
        """Expected win prob for team1 (batting first)."""
        r1 = self._get(team1)
        r2 = self._get(team2)
        adj = 0.0
        if home_team == team1:
            adj = self.home_adv
        elif home_team == team2:
            adj = -self.home_adv
        return 1.0 / (1.0 + 10 ** ((r2 - r1 - adj) / 400))

    def update(self, team1, team2, team1_won, season=None, home_team=None):
        """Update ratings after a match. Returns pre-game ratings."""
        if season is not None:
            self._season_regress(team1, team2, season)

        r1 = self._get(team1)
        r2 = self._get(team2)

        e1 = self.predict(team1, team2, home_team=home_team)
        s1 = 1.0 if team1_won else 0.0

        self.ratings[team1] = r1 + self.k * (s1 - e1)
        self.ratings[team2] = r2 + self.k * (e1 - s1)

        return r1, r2


class Glicko2Ratings:
    """Glicko-2 team ratings with uncertainty tracking.

    Each team has: rating (mu), rating deviation (rd), and volatility (sigma).
    RD increases over time without games (uncertainty grows).
    At season boundaries for franchise leagues, RD inflates (roster change uncertainty).
    """

    def __init__(self, default_mu=1500, default_rd=350, default_sigma=0.06,
                 tau=0.5, rd_inflate_season=200):
        self.default_mu = default_mu
        self.default_rd = default_rd
        self.default_sigma = default_sigma
        self.tau = tau
        self.rd_inflate_season = rd_inflate_season  # RD boost at season boundary
        self.mu = {}      # team -> rating
        self.rd = {}      # team -> rating deviation
        self.sigma = {}   # team -> volatility
        self._last_season = {}

    def _get(self, team):
        return (
            self.mu.get(team, self.default_mu),
            self.rd.get(team, self.default_rd),
            self.sigma.get(team, self.default_sigma),
        )

    def _season_inflate(self, team1, team2, season):
        """Inflate RD at season boundaries (roster uncertainty)."""
        for team in (team1, team2):
            last = self._last_season.get(team)
            if last is not None and last != season:
                # Inflate RD but cap at default_rd
                old_rd = self.rd.get(team, self.default_rd)
                self.rd[team] = min(self.default_rd,
                                    (old_rd ** 2 + self.rd_inflate_season ** 2) ** 0.5)
            self._last_season[team] = season

    def _g(self, rd):
        """Glicko g function."""
        import math
        return 1.0 / (1.0 + 3.0 * rd ** 2 / (math.pi ** 2 * 400 ** 2)) ** 0.5

    def _e(self, mu, mu_j, rd_j):
        """Expected score."""
        return 1.0 / (1.0 + 10 ** (-self._g(rd_j) * (mu - mu_j) / 400))

    def predict(self, team1, team2):
        """Expected win prob for team1."""
        mu1, rd1, _ = self._get(team1)
        mu2, rd2, _ = self._get(team2)
        # Combined uncertainty
        combined_rd = (rd1 ** 2 + rd2 ** 2) ** 0.5
        return 1.0 / (1.0 + 10 ** (-self._g(combined_rd) * (mu1 - mu2) / 400))

    def update(self, team1, team2, team1_won, season=None):
        """Update ratings. Returns pre-game (mu1, rd1, mu2, rd2)."""
        if season is not None:
            self._season_inflate(team1, team2, season)

        mu1, rd1, sig1 = self._get(team1)
        mu2, rd2, sig2 = self._get(team2)

        # Pre-game prob
        prob = self.predict(team1, team2)

        # Simplified Glicko-2 update (single opponent)
        g2 = self._g(rd2)
        g1 = self._g(rd1)
        e1 = self._e(mu1, mu2, rd2)
        e2 = self._e(mu2, mu1, rd1)
        s1 = 1.0 if team1_won else 0.0

        # Variance
        v1 = 1.0 / (g2 ** 2 * e1 * (1 - e1))
        v2 = 1.0 / (g1 ** 2 * e2 * (1 - e2))

        # Delta
        delta1 = v1 * g2 * (s1 - e1)
        delta2 = v2 * g1 * ((1 - s1) - e2)

        # New RD (simplified — skip iterative volatility update for speed)
        new_rd1 = 1.0 / (1.0 / rd1 ** 2 + 1.0 / v1) ** 0.5
        new_rd2 = 1.0 / (1.0 / rd2 ** 2 + 1.0 / v2) ** 0.5

        # New mu
        new_mu1 = mu1 + new_rd1 ** 2 * g2 * (s1 - e1)
        new_mu2 = mu2 + new_rd2 ** 2 * g1 * ((1 - s1) - e2)

        self.mu[team1] = new_mu1
        self.rd[team1] = new_rd1
        self.mu[team2] = new_mu2
        self.rd[team2] = new_rd2

        return mu1, rd1, mu2, rd2


# ---------------------------------------------------------------------------
# Home advantage detection
# ---------------------------------------------------------------------------
def compute_home_teams(games_df):
    """Detect home team per match using expanding-window city frequency.

    For each team, track the city where they've played most often (prior matches).
    If the current match city is that team's top city, they're 'home'.
    Returns DataFrame with match_id, team1_home, team2_home, home_team columns.
    """
    team_city_counts = {}  # team -> Counter of city -> count
    records = []

    for _, row in games_df.iterrows():
        city = row.get("city", "")
        t1, t2 = row["team1"], row["team2"]

        # Determine home status from prior data
        t1_home = False
        t2_home = False
        home_team = None

        if city:
            # Check if this city is team's most common city (from prior matches)
            t1_counts = team_city_counts.get(t1, {})
            t2_counts = team_city_counts.get(t2, {})

            t1_top_city = max(t1_counts, key=t1_counts.get) if t1_counts else None
            t2_top_city = max(t2_counts, key=t2_counts.get) if t2_counts else None

            # Team is home if current city is their most common city
            # and they've played at least 3 prior matches (to avoid noise)
            if t1_top_city == city and sum(t1_counts.values()) >= 3:
                t1_home = True
            if t2_top_city == city and sum(t2_counts.values()) >= 3:
                t2_home = True

            # If both are "home" (e.g. same city), or neither, set home_team=None
            if t1_home and not t2_home:
                home_team = t1
            elif t2_home and not t1_home:
                home_team = t2

        records.append({
            "match_id": row["match_id"],
            "team1_home": t1_home,
            "team2_home": t2_home,
            "home_team": home_team,
        })

        # Update city counts AFTER computing features (no leakage)
        if city:
            team_city_counts.setdefault(t1, {})
            team_city_counts[t1][city] = team_city_counts[t1].get(city, 0) + 1
            team_city_counts.setdefault(t2, {})
            team_city_counts[t2][city] = team_city_counts[t2].get(city, 0) + 1

    return pd.DataFrame(records), team_city_counts


# ---------------------------------------------------------------------------
# Rolling team stats from deliveries
# ---------------------------------------------------------------------------
def compute_team_bowling_stats(deliveries_df, games_df):
    """Pre-compute per-match bowling stats for each team."""
    # Group deliveries by match + bowling team
    bowl = deliveries_df.groupby(["match_id", "bowling_team"]).agg(
        balls_bowled=("is_legal", "sum"),
        runs_conceded=("total_runs", "sum"),
        wickets=("is_wicket", "sum"),
        dots=("is_dot", "sum"),
        wides=("is_wide", "sum"),
        noballs=("is_noball", "sum"),
    ).reset_index()
    bowl["economy"] = bowl["runs_conceded"] / (bowl["balls_bowled"] / 6).clip(lower=1)
    bowl["dot_pct"] = bowl["dots"] / bowl["balls_bowled"].clip(lower=1)
    return bowl


def compute_team_batting_stats(deliveries_df, games_df):
    """Pre-compute per-match batting stats for each team."""
    bat = deliveries_df.groupby(["match_id", "batting_team"]).agg(
        runs_scored=("total_runs", "sum"),
        balls_faced=("is_legal", "sum"),
        boundaries=("is_boundary", "sum"),
        sixes=("is_six", "sum"),
        wickets_lost=("is_wicket", "sum"),
        dots_faced=("is_dot", "sum"),
    ).reset_index()
    bat["strike_rate"] = bat["runs_scored"] / bat["balls_faced"].clip(lower=1) * 100
    bat["boundary_pct"] = (bat["boundaries"] + bat["sixes"]) / bat["balls_faced"].clip(lower=1)
    return bat


def compute_phase_stats(deliveries_df):
    """Per-match batting stats by phase: powerplay (0-5), middle (6-14), death (15-19)."""
    df = deliveries_df.copy()
    df["phase"] = pd.cut(
        df["over"],
        bins=[-1, 5, 14, 20],
        labels=["powerplay", "middle", "death"],
    )
    phase = df.groupby(["match_id", "batting_team", "phase"]).agg(
        runs=("total_runs", "sum"),
        balls=("is_legal", "sum"),
        wickets=("is_wicket", "sum"),
        boundaries=("is_boundary", "sum"),
        sixes=("is_six", "sum"),
    ).reset_index()
    phase["sr"] = phase["runs"] / phase["balls"].clip(lower=1) * 100
    return phase


# ---------------------------------------------------------------------------
# Venue stats
# ---------------------------------------------------------------------------
def compute_venue_stats(games_df):
    """Expanding-window venue averages (first innings score, bat-first win %).

    Also tracks toss-chase win rate per venue for toss×venue interaction.
    Uses normalised venue names to avoid fragmentation from name variants.
    """
    venue_records = {}  # venue -> list of (inn1_runs, team1_won)
    venue_chase_records = {}  # venue -> list of (chaser_won,) when toss winner chose to field
    venue_features = []

    for _, row in games_df.iterrows():
        v = normalise_venue(row["venue"])
        records = venue_records.get(v, [])
        chase_records = venue_chase_records.get(v, [])

        if len(records) >= 3:
            avg_score = np.mean([r[0] for r in records])
            bat_first_win = np.mean([r[1] for r in records])
        else:
            avg_score = np.nan
            bat_first_win = np.nan

        # Venue-specific chase win rate (when toss winner elected to field)
        if len(chase_records) >= 3:
            venue_chase_win_pct = np.mean(chase_records)
        else:
            venue_chase_win_pct = np.nan

        venue_features.append({
            "match_id": row["match_id"],
            "venue_avg_score": avg_score,
            "venue_bat_first_pct": bat_first_win,
            "venue_chase_win_pct": venue_chase_win_pct,
            "venue_matches": len(records),
        })

        # Update records AFTER feature snapshot
        venue_records.setdefault(v, []).append((row["inn1_runs"], row["team1_won"]))

        # Track chase outcomes when toss winner chose to field
        if row["toss_decision"] == "field":
            # Toss winner fielded first (so they bat second / chase)
            toss_winner = row["toss_winner"]
            chaser_won = row["winner"] == toss_winner
            venue_chase_records.setdefault(v, []).append(float(chaser_won))

    return pd.DataFrame(venue_features)


# ---------------------------------------------------------------------------
# League-level bat-first win rate (rolling window)
# ---------------------------------------------------------------------------
def _get_league(event):
    """Map event name to league identifier (mirrors model.py)."""
    if pd.isna(event):
        return "Other"
    e = event.lower()
    if "indian premier" in e:
        return "IPL"
    if "big bash" in e:
        return "BBL"
    if "blast" in e or "vitality" in e:
        return "T20 Blast"
    if "caribbean" in e:
        return "CPL"
    if "pakistan super" in e:
        return "PSL"
    if "sa20" in e:
        return "SA20"
    if "hundred" in e:
        return "The Hundred"
    if "super smash" in e:
        return "Super Smash"
    if "bangladesh premier" in e or "bpl" in e:
        return "BPL"
    if "lanka premier" in e:
        return "LPL"
    if "mushtaq ali" in e:
        return "Syed Mushtaq Ali"
    if "major league cricket" in e:
        return "MLC"
    if "ilt20" in e:
        return "ILT20"
    return "Other"


def compute_league_bat_first_rate(games_df, window=30, min_games=5):
    """Rolling per-league bat-first win rate.

    Uses the last `window` games in the same league (or all prior if < window).
    Adapts to structural meta shifts (e.g., BBL's move from bat-first to
    chase-dominant) within 1-2 seasons, unlike expanding-window venue stats
    that lag by a decade of history.

    No future leakage: only uses data from games before the current one.
    """
    league_history = {}  # league -> list of team1_won values
    records = []

    for _, row in games_df.iterrows():
        league = _get_league(row.get("event"))
        history = league_history.get(league, [])

        if len(history) >= min_games:
            recent = history[-window:]
            rate = np.mean(recent)
        else:
            rate = np.nan

        records.append({
            "match_id": row["match_id"],
            "league_bat_first_rate": rate,
        })

        league_history.setdefault(league, []).append(float(row["team1_won"]))

    return pd.DataFrame(records), league_history


# ---------------------------------------------------------------------------
# T20 DLS resource table (percentage of resources remaining)
# Rows: wickets lost (0-9), Columns: overs remaining (0-20)
# Source: standard T20 DLS table (public domain approximation)
# ---------------------------------------------------------------------------
_DLS_T20_TABLE = np.array([
    # 0ov  1ov   2ov   3ov   4ov   5ov   6ov   7ov   8ov   9ov  10ov  11ov  12ov  13ov  14ov  15ov  16ov  17ov  18ov  19ov  20ov
    [ 0.0,  7.6, 14.3, 20.6, 26.5, 32.1, 37.4, 42.4, 47.1, 51.6, 55.8, 59.8, 63.5, 67.0, 70.4, 73.5, 76.5, 79.3, 82.0, 84.5, 86.9],  # 0 wkts
    [ 0.0,  7.2, 13.6, 19.3, 24.8, 29.8, 34.6, 39.0, 43.2, 47.2, 50.9, 54.4, 57.7, 60.8, 63.8, 66.5, 69.2, 71.7, 74.0, 76.3, 78.4],  # 1 wkt
    [ 0.0,  6.6, 12.5, 17.8, 22.8, 27.5, 31.8, 35.9, 39.7, 43.3, 46.7, 49.9, 52.9, 55.7, 58.4, 60.9, 63.3, 65.6, 67.8, 69.8, 71.8],  # 2 wkts
    [ 0.0,  6.1, 11.4, 16.2, 20.7, 24.9, 28.8, 32.5, 35.9, 39.2, 42.2, 45.1, 47.8, 50.3, 52.7, 55.0, 57.1, 59.2, 61.1, 63.0, 64.8],  # 3 wkts
    [ 0.0,  5.4, 10.2, 14.4, 18.4, 22.1, 25.5, 28.8, 31.8, 34.6, 37.3, 39.9, 42.3, 44.5, 46.7, 48.7, 50.6, 52.5, 54.2, 55.9, 57.5],  # 4 wkts
    [ 0.0,  4.7,  8.8, 12.5, 15.9, 19.1, 22.1, 24.8, 27.4, 29.9, 32.2, 34.4, 36.5, 38.4, 40.3, 42.1, 43.7, 45.4, 46.9, 48.4, 49.8],  # 5 wkts
    [ 0.0,  3.9,  7.3, 10.3, 13.2, 15.8, 18.3, 20.6, 22.7, 24.8, 26.7, 28.6, 30.3, 31.9, 33.5, 35.0, 36.4, 37.8, 39.1, 40.3, 41.5],  # 6 wkts
    [ 0.0,  3.0,  5.6,  8.0, 10.2, 12.2, 14.1, 15.9, 17.6, 19.2, 20.7, 22.1, 23.5, 24.8, 26.0, 27.2, 28.3, 29.4, 30.4, 31.4, 32.3],  # 7 wkts
    [ 0.0,  2.1,  4.0,  5.6,  7.2,  8.6, 10.0, 11.3, 12.5, 13.6, 14.7, 15.7, 16.7, 17.7, 18.6, 19.4, 20.2, 21.0, 21.8, 22.5, 23.2],  # 8 wkts
    [ 0.0,  1.1,  2.1,  3.0,  3.8,  4.6,  5.3,  6.0,  6.7,  7.3,  7.9,  8.5,  9.0,  9.5, 10.0, 10.5, 11.0, 11.4, 11.9, 12.3, 12.7],  # 9 wkts
])


def _dls_resource(overs_remaining, wickets_lost):
    """Look up DLS resource % from the table."""
    overs_remaining = max(0, min(20, overs_remaining))
    wickets_lost = max(0, min(9, wickets_lost))
    # Interpolate for fractional overs
    ov_floor = int(overs_remaining)
    ov_ceil = min(20, ov_floor + 1)
    frac = overs_remaining - ov_floor
    r_floor = _DLS_T20_TABLE[wickets_lost, ov_floor]
    r_ceil = _DLS_T20_TABLE[wickets_lost, ov_ceil]
    return r_floor + frac * (r_ceil - r_floor)


# ---------------------------------------------------------------------------
# Fitted T20 resource table (Model B: power-modified DLS)
# Z(u,w) = Z0(w) * (1 - exp(-b(w) * u^c))
# Fitted on pre-2018 data in experiments/fit_smooth_resource.py
# Better death-over calibration (+60%) and wicket values (+44%) vs standard DLS.
# Power term c=0.85 captures T20's flatter scoring curve.
# ---------------------------------------------------------------------------
_FITTED_PARAMS_B = (5.893059, 0.262321, 0.005489, -3.097951, 0.288546, 0.852728)

# Pre-compute table for fast interpolation (same format as _DLS_T20_TABLE)
_FITTED_T20_TABLE = np.zeros((10, 21))
_z0_full = np.exp(_FITTED_PARAMS_B[0])
_b_full = np.exp(_FITTED_PARAMS_B[3])
_par_norm = _z0_full * (1 - np.exp(-_b_full * 20.0 ** _FITTED_PARAMS_B[5]))
for _w in range(10):
    for _ov in range(21):
        _p0, _p1, _p2, _q0, _q1, _c = _FITTED_PARAMS_B
        _z0 = np.exp(_p0 - _p1 * _w - _p2 * _w ** 2)
        _b = np.exp(_q0 + _q1 * _w)
        _val = _z0 * (1 - np.exp(-_b * float(_ov) ** _c))
        _FITTED_T20_TABLE[_w, _ov] = _val / _par_norm * 100


def _fitted_resource(overs_remaining, wickets_lost):
    """Look up fitted resource % from the Model B table."""
    overs_remaining = max(0, min(20, overs_remaining))
    wickets_lost = max(0, min(9, wickets_lost))
    ov_floor = int(overs_remaining)
    ov_ceil = min(20, ov_floor + 1)
    frac = overs_remaining - ov_floor
    r_floor = _FITTED_T20_TABLE[wickets_lost, ov_floor]
    r_ceil = _FITTED_T20_TABLE[wickets_lost, ov_ceil]
    return r_floor + frac * (r_ceil - r_floor)


# ---------------------------------------------------------------------------
# Venue par computation (expanding-window with Bayesian shrinkage)
# ---------------------------------------------------------------------------
def compute_venue_par(games_df, shrinkage_k=10):
    """Expanding-window venue average 1st innings score with shrinkage.

    Returns dict: match_id -> (venue_par, global_par).
    venue_par = global_expanding + (n/(n+k)) * (venue_mean - global_expanding)
    global_par = expanding global mean (for use as venue-independent wicket par).

    Uses normalised venue names to avoid fragmentation from name variants.
    """
    venue_scores = {}  # canonical venue -> list of inn1_runs
    global_scores = []
    par_map = {}

    for _, row in games_df.iterrows():
        venue = normalise_venue(row["venue"])
        prior = venue_scores.get(venue, [])
        n = len(prior)
        global_mean = np.mean(global_scores) if global_scores else 160.0

        if n >= 1:
            venue_mean = np.mean(prior)
            weight = n / (n + shrinkage_k)
            venue_par = global_mean + weight * (venue_mean - global_mean)
        else:
            venue_par = global_mean

        par_map[row["match_id"]] = (venue_par, global_mean)

        inn1 = row.get("inn1_runs")
        if pd.notna(inn1) and inn1 > 0:
            venue_scores.setdefault(venue, []).append(inn1)
            global_scores.append(inn1)

    return par_map


# ---------------------------------------------------------------------------
# Ball-by-ball player Elo (DLS-based expected values)
# ---------------------------------------------------------------------------
def compute_player_ball_elo(deliveries_df, games_df, k_bat=4, k_bowl=2.5,
                            default=1500,
                            par_score=160, shrinkage_balls=0,
                            wkt_k=3.0, wkt_normalizer=10.0,
                            venue_par_map=None):
    """Ball-by-ball player Elo ratings using fitted resource table.

    Uses the fitted Model B resource table (better death-over and wicket
    calibration than standard DLS) with venue-adjusted par scores.

    Asymmetric K-factors: k_bat=4, k_bowl=2.5. Per-ball run outcomes
    contain little information about bowler quality in franchise T20
    (split-half reliability ~0 within seasons). All useful bowling signal
    comes from the wicket channel (wkt_k). Reducing the bowling run-channel
    K from 4 to 2.5 cuts the noise floor, letting wicket signal dominate.
    At K_bowl=4, run-channel noise overwrites pre-season bowling ratings
    within ~10 games (BBL bowl_elo AUC degrades 0.558→0.459 within season;
    at K_bowl=2.5 it holds at 0.584→0.547). Effect confirmed as genuine
    reranking (r=0.83 between K=4 and K=2.5 ratings), not just shrinkage.

    Credit assignment uses two channels:
    - Runs: sigmoid((actual - expected_ball) * 0.5) through standard Elo.
      expected_ball uses resource consumed by the ball only (no wicket),
      scaled by venue-adjusted par for 1st innings.
    - Wickets: additive bonus proportional to wicket resource value,
      scaled by GLOBAL par (not venue par) to avoid venue bias in the
      wicket channel. The run channel correctly reduces batter credit at
      high-scoring venues; the wicket channel should be venue-independent.

    2nd innings uses actual 1st innings total for both channels (target-aware).

    Returns per-match aggregated team ratings (mean of players in XI).
    """
    match_id_order = games_df["match_id"].tolist()
    games_indexed = games_df.set_index("match_id")

    # Pre-group deliveries by match_id, sorted by innings/over/ball
    del_sorted = deliveries_df.sort_values(["match_id", "innings", "over", "ball"])
    deliveries_by_match = {mid: group for mid, group in del_sorted.groupby("match_id")}

    # Player Elo ratings (overall + phase-specific)
    bat_elo = {}   # player -> batting Elo (raw, unshrunk)
    bowl_elo = {}  # player -> bowling Elo (raw, unshrunk)
    bat_balls = {}  # player -> total balls faced
    bowl_balls = {}  # player -> total balls bowled
    # Phase-specific: death bowling (overs 15-19) and powerplay batting (overs 0-5)
    bowl_death_elo = {}  # player -> death bowling Elo
    bat_pp_elo = {}      # player -> powerplay batting Elo

    records = []

    for mid in match_id_order:
        row = games_indexed.loc[mid]
        t1_players = row["team1_players"]
        t2_players = row["team2_players"]

        # SNAPSHOT before this match (with optional Bayesian shrinkage)
        def get_bat_elo(p):
            raw = bat_elo.get(p, default)
            if shrinkage_balls <= 0:
                return raw
            n = bat_balls.get(p, 0)
            weight = n / (n + shrinkage_balls)
            return default + weight * (raw - default)

        def get_bowl_elo(p):
            raw = bowl_elo.get(p, default)
            if shrinkage_balls <= 0:
                return raw
            n = bowl_balls.get(p, 0)
            weight = n / (n + shrinkage_balls)
            return default + weight * (raw - default)

        t1_bat = [get_bat_elo(p) for p in t1_players]
        t2_bat = [get_bat_elo(p) for p in t2_players]
        t1_bowl = [get_bowl_elo(p) for p in t1_players]
        t2_bowl = [get_bowl_elo(p) for p in t2_players]

        # Balls-weighted aggregation: players who bat/bowl more get more weight
        def weighted_mean(ratings, players, balls_dict, min_balls=1):
            weights = [max(balls_dict.get(p, 0), min_balls) for p in players]
            total = sum(weights)
            if total == 0:
                return np.mean(ratings)
            return sum(r * w for r, w in zip(ratings, weights)) / total

        # Phase-specific snapshots
        t1_death_bowl = [bowl_death_elo.get(p, default) for p in t1_players]
        t2_death_bowl = [bowl_death_elo.get(p, default) for p in t2_players]
        t1_pp_bat = [bat_pp_elo.get(p, default) for p in t1_players]
        t2_pp_bat = [bat_pp_elo.get(p, default) for p in t2_players]

        records.append({
            "match_id": mid,
            "team1_bat_elo": np.mean(t1_bat),
            "team2_bat_elo": np.mean(t2_bat),
            "team1_bowl_elo": np.mean(t1_bowl),
            "team2_bowl_elo": np.mean(t2_bowl),
            # Balls-weighted: top-order batters & regular bowlers weigh more
            "team1_bat_elo_wt": weighted_mean(t1_bat, t1_players, bat_balls),
            "team2_bat_elo_wt": weighted_mean(t2_bat, t2_players, bat_balls),
            "team1_bowl_elo_wt": weighted_mean(t1_bowl, t1_players, bowl_balls),
            "team2_bowl_elo_wt": weighted_mean(t2_bowl, t2_players, bowl_balls),
            "team1_bat_elo_top3": np.mean(sorted(t1_bat, reverse=True)[:3]),
            "team2_bat_elo_top3": np.mean(sorted(t2_bat, reverse=True)[:3]),
            "team1_bowl_elo_top3": np.mean(sorted(t1_bowl, reverse=True)[:3]),
            "team2_bowl_elo_top3": np.mean(sorted(t2_bowl, reverse=True)[:3]),
            # Phase-specific
            "team1_death_bowl_elo": np.mean(sorted(t1_death_bowl, reverse=True)[:5]),
            "team2_death_bowl_elo": np.mean(sorted(t2_death_bowl, reverse=True)[:5]),
            "team1_pp_bat_elo": np.mean(sorted(t1_pp_bat, reverse=True)[:5]),
            "team2_pp_bat_elo": np.mean(sorted(t2_pp_bat, reverse=True)[:5]),
        })

        # NOW process deliveries and update Elo
        match_dels = deliveries_by_match.get(mid)
        if match_dels is None:
            continue

        # Skip ball Elo updates for DLS-affected matches: the resource curve
        # assumes 20 overs and par is distorted in rain-shortened games.
        # Pre-game snapshots above are still recorded.
        if row.get("dls", False):
            continue

        inn1_runs = row.get("inn1_runs", par_score)

        # Venue-adjusted par for 1st innings (run channel)
        if venue_par_map is not None:
            venue_par, global_par = venue_par_map.get(mid, (par_score, par_score))
        else:
            venue_par, global_par = par_score, par_score

        for innings_num in [1, 2]:
            inn_dels = match_dels[match_dels["innings"] == innings_num]
            wickets_lost = 0
            balls_bowled_legal = 0

            # Target-aware: 2nd innings uses actual target for both channels
            if innings_num == 2 and inn1_runs > 0:
                run_par = inn1_runs
                wkt_par = inn1_runs
            else:
                run_par = venue_par       # venue-adjusted for run channel
                wkt_par = global_par      # venue-independent for wicket channel

            for _, dl in inn_dels.iterrows():
                if not dl["is_legal"]:
                    continue

                # State BEFORE this ball
                overs_remaining = 20 - balls_bowled_legal / 6
                resource_before = _fitted_resource(overs_remaining, wickets_lost)
                wickets_before = wickets_lost

                # State AFTER this ball
                balls_bowled_legal += 1
                is_wicket = dl["is_wicket"]
                if is_wicket:
                    wickets_lost += 1
                overs_remaining_after = 20 - balls_bowled_legal / 6
                resource_after = _fitted_resource(overs_remaining_after, wickets_lost)

                # Expected runs for this ball (ball resource only, no wicket)
                resource_after_no_wkt = _fitted_resource(overs_remaining_after, wickets_before)
                ball_resource = resource_before - resource_after_no_wkt
                expected_runs = ball_resource * run_par / 100

                actual_runs = dl["batter_runs"]

                # Sigmoid outcome on runs only
                diff = (actual_runs - expected_runs) * 0.5
                outcome = 1.0 / (1.0 + np.exp(-diff))

                batter = dl["batter"]
                bowler = dl["bowler"]

                br = bat_elo.get(batter, default)
                bwr = bowl_elo.get(bowler, default)

                # Expected outcome from Elo difference
                expected = 1.0 / (1.0 + 10 ** ((bwr - br) / 400))

                # Update ratings from runs (asymmetric K: batting K=4, bowling K=2.5)
                bat_elo[batter] = br + k_bat * (outcome - expected)
                bowl_elo[bowler] = bwr + k_bowl * (expected - outcome)

                # Additive wicket credit (separate from run-based Elo)
                # Uses global par (not venue par) to avoid venue bias —
                # the run channel already debiases for venue scoring level,
                # so the wicket bonus should be venue-independent.
                if is_wicket and wkt_k > 0:
                    wkt_resource = resource_after_no_wkt - resource_after
                    wkt_value = wkt_resource * wkt_par / 100
                    wkt_bonus = wkt_k * wkt_value / wkt_normalizer
                    bowl_elo[bowler] += wkt_bonus
                    bat_elo[batter] -= wkt_bonus

                bat_balls[batter] = bat_balls.get(batter, 0) + 1
                bowl_balls[bowler] = bowl_balls.get(bowler, 0) + 1

                # Phase-specific updates (use respective K-factors)
                over_num = dl["over"]
                if over_num >= 15:  # death overs (15-19)
                    bwr_d = bowl_death_elo.get(bowler, default)
                    bowl_death_elo[bowler] = bwr_d + k_bowl * (expected - outcome)
                if over_num <= 5:   # powerplay (0-5)
                    br_pp = bat_pp_elo.get(batter, default)
                    bat_pp_elo[batter] = br_pp + k_bat * (outcome - expected)

    ball_elo_state = {
        "bat_elo": bat_elo, "bowl_elo": bowl_elo,
        "bat_balls": bat_balls, "bowl_balls": bowl_balls,
        "bowl_death_elo": bowl_death_elo, "bat_pp_elo": bat_pp_elo,
    }
    return pd.DataFrame(records), ball_elo_state


# ---------------------------------------------------------------------------
# Player run-value ratings (cricWAR-style continuous values)
# ---------------------------------------------------------------------------
def compute_player_run_values(deliveries_df, games_df, halflife=200, par_score=160):
    """Per-ball run value = actual_runs - DLS_expected_runs.

    EWMA smoothing of per-ball run values for each batter and bowler.
    Positive = batter outperformed expected, negative = bowler dominated.

    Returns per-match aggregated team run-value ratings.
    """
    match_id_order = games_df["match_id"].tolist()
    games_indexed = games_df.set_index("match_id")

    del_sorted = deliveries_df.sort_values(["match_id", "innings", "over", "ball"])
    deliveries_by_match = {mid: group for mid, group in del_sorted.groupby("match_id")}

    alpha = 1 - np.exp(-np.log(2) / halflife)  # EWMA decay per ball

    bat_rv = {}    # player -> EWMA of run values (batter perspective)
    bowl_rv = {}   # player -> EWMA of run values (bowler perspective, negated)

    records = []

    for mid in match_id_order:
        row = games_indexed.loc[mid]
        t1_players = row["team1_players"]
        t2_players = row["team2_players"]

        # Snapshot before match
        t1_bat_rv = [bat_rv.get(p, 0.0) for p in t1_players]
        t2_bat_rv = [bat_rv.get(p, 0.0) for p in t2_players]
        t1_bowl_rv = [bowl_rv.get(p, 0.0) for p in t1_players]
        t2_bowl_rv = [bowl_rv.get(p, 0.0) for p in t2_players]

        records.append({
            "match_id": mid,
            "team1_bat_rv": np.mean(t1_bat_rv),
            "team2_bat_rv": np.mean(t2_bat_rv),
            "team1_bowl_rv": np.mean(t1_bowl_rv),
            "team2_bowl_rv": np.mean(t2_bowl_rv),
        })

        # Process deliveries
        match_dels = deliveries_by_match.get(mid)
        if match_dels is None:
            continue

        # Skip DLS-affected matches (same rationale as ball Elo)
        if row.get("dls", False):
            continue

        for innings_num in [1, 2]:
            inn_dels = match_dels[match_dels["innings"] == innings_num]
            wickets_lost = 0
            balls_bowled_legal = 0

            for _, dl in inn_dels.iterrows():
                if not dl["is_legal"]:
                    continue

                overs_remaining = 20 - balls_bowled_legal / 6
                resource_before = _dls_resource(overs_remaining, wickets_lost)

                balls_bowled_legal += 1
                if dl["is_wicket"]:
                    wickets_lost += 1
                overs_remaining_after = 20 - balls_bowled_legal / 6
                resource_after = _dls_resource(overs_remaining_after, wickets_lost)

                expected_runs = (resource_before - resource_after) * par_score / 100
                actual_runs = dl["batter_runs"]
                run_value = actual_runs - expected_runs  # positive = batter outperformed

                batter = dl["batter"]
                bowler = dl["bowler"]

                # Update EWMA
                prev_bat = bat_rv.get(batter)
                if prev_bat is None:
                    bat_rv[batter] = run_value
                else:
                    bat_rv[batter] = alpha * run_value + (1 - alpha) * prev_bat

                prev_bowl = bowl_rv.get(bowler)
                if prev_bowl is None:
                    bowl_rv[bowler] = -run_value  # bowler benefits from negative run values
                else:
                    bowl_rv[bowler] = alpha * (-run_value) + (1 - alpha) * prev_bowl

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Player EWMA ratings
# ---------------------------------------------------------------------------
def compute_player_ratings(deliveries_df, games_df, halflife_bat=80, halflife_bowl=40):
    """EWMA player ratings: batting strike rate and bowling economy.

    Returns per-match aggregated team ratings (mean of players in the XI).
    Players who haven't been seen yet get league-average defaults.
    Players in the XI who didn't bat/bowl use their career EWMA (not match lookup).
    """
    date_map = games_df.set_index("match_id")["date"].to_dict()
    match_id_order = games_df["match_id"].tolist()  # deterministic date+match_id order

    # Per-match batter stats
    bat = deliveries_df.groupby(["match_id", "batter"]).agg(
        runs=("batter_runs", "sum"),
        balls=("is_legal", "sum"),
    ).reset_index()
    bat["sr"] = bat["runs"] / bat["balls"].clip(lower=1) * 100
    bat["date"] = bat["match_id"].map(date_map)
    bat = bat.sort_values(["date", "match_id"])

    # Per-match bowler stats
    bowl = deliveries_df.groupby(["match_id", "bowler"]).agg(
        runs_conceded=("total_runs", "sum"),
        balls=("is_legal", "sum"),
        wickets=("is_wicket", "sum"),
    ).reset_index()
    bowl["econ"] = bowl["runs_conceded"] / (bowl["balls"] / 6).clip(lower=1)
    bowl["date"] = bowl["match_id"].map(date_map)
    bowl = bowl.sort_values(["date", "match_id"])

    # League-average defaults for unknown players
    DEFAULT_BAT_SR = 125.0
    DEFAULT_BOWL_ECON = 8.0

    # EWMA for batters: track strike rate
    alpha_bat = 1 - np.exp(-np.log(2) / halflife_bat)
    batter_ewma = {}  # player -> current ewma_sr

    # Build a set of match_ids each player batted in, and their stats
    # so we can update EWMA in match order, then snapshot before each match
    bat_by_match = {}
    for _, row in bat.iterrows():
        bat_by_match.setdefault(row["match_id"], []).append(
            (row["batter"], row["sr"], row["balls"])
        )

    # EWMA for bowlers
    alpha_bowl = 1 - np.exp(-np.log(2) / halflife_bowl)
    bowler_ewma = {}

    bowl_by_match = {}
    for _, row in bowl.iterrows():
        bowl_by_match.setdefault(row["match_id"], []).append(
            (row["bowler"], row["econ"], row["balls"])
        )

    # Pre-index game rows by match_id for fast lookup
    games_indexed = games_df.set_index("match_id")

    # Process matches in deterministic order, snapshot before, update after
    records = []
    for mid in match_id_order:
        row = games_indexed.loc[mid]
        t1_players = row["team1_players"]
        t2_players = row["team2_players"]

        # Snapshot: for each player in XI, use their CURRENT ewma (before this match)
        def get_bat(p):
            return batter_ewma.get(p, DEFAULT_BAT_SR)
        def get_bowl(p):
            return bowler_ewma.get(p, DEFAULT_BOWL_ECON)

        t1_bat = [get_bat(p) for p in t1_players]
        t2_bat = [get_bat(p) for p in t2_players]
        t1_bowl = [get_bowl(p) for p in t1_players]
        t2_bowl = [get_bowl(p) for p in t2_players]

        t1_bat_mean = np.mean(t1_bat)
        t2_bat_mean = np.mean(t2_bat)
        t1_bowl_mean = np.mean(t1_bowl)
        t2_bowl_mean = np.mean(t2_bowl)
        t1_bat_best = max(t1_bat)
        t2_bat_best = max(t2_bat)
        t1_bowl_best = min(t1_bowl)
        t2_bowl_best = min(t2_bowl)

        records.append({
            "match_id": mid,
            "team1_bat_rating": t1_bat_mean,
            "team2_bat_rating": t2_bat_mean,
            "team1_bowl_rating": t1_bowl_mean,
            "team2_bowl_rating": t2_bowl_mean,
            "team1_bat_best": t1_bat_best,
            "team2_bat_best": t2_bat_best,
            "team1_bowl_best": t1_bowl_best,
            "team2_bowl_best": t2_bowl_best,
        })

        # NOW update EWMA with this match's results
        for player, sr, balls in bat_by_match.get(mid, []):
            if balls >= 5:
                prev = batter_ewma.get(player)
                if prev is None:
                    batter_ewma[player] = sr
                else:
                    batter_ewma[player] = alpha_bat * sr + (1 - alpha_bat) * prev

        for player, econ, balls in bowl_by_match.get(mid, []):
            if balls >= 6:
                prev = bowler_ewma.get(player)
                if prev is None:
                    bowler_ewma[player] = econ
                else:
                    bowler_ewma[player] = alpha_bowl * econ + (1 - alpha_bowl) * prev

    player_ewma_state = {"batter_ewma": batter_ewma, "bowler_ewma": bowler_ewma}
    return pd.DataFrame(records), player_ewma_state


# ---------------------------------------------------------------------------
# Rolling team form (expanding window, per team)
# ---------------------------------------------------------------------------
def compute_rolling_team_stats(games_df, bat_stats, bowl_stats, windows=(5, 10, 20)):
    """Rolling team averages: NRR, win%, batting SR, bowling economy."""
    # Build per-team-per-match records
    team_records = {}  # team -> list of dicts (chronological)
    match_features = {}  # match_id -> features dict

    for _, row in games_df.iterrows():
        mid = row["match_id"]
        features = {"match_id": mid}

        for side, team, opp in [("team1", row["team1"], row["team2"]),
                                 ("team2", row["team2"], row["team1"])]:
            history = team_records.get(team, [])

            for w in windows:
                recent = history[-w:] if len(history) >= w else history
                if len(recent) >= 3:
                    features[f"{side}_win_pct_{w}"] = np.mean([r["won"] for r in recent])
                    features[f"{side}_nrr_{w}"] = np.mean([r["nrr"] for r in recent])
                    features[f"{side}_bat_sr_{w}"] = np.mean([r["bat_sr"] for r in recent])
                    features[f"{side}_bowl_econ_{w}"] = np.mean([r["bowl_econ"] for r in recent])
                else:
                    features[f"{side}_win_pct_{w}"] = np.nan
                    features[f"{side}_nrr_{w}"] = np.nan
                    features[f"{side}_bat_sr_{w}"] = np.nan
                    features[f"{side}_bowl_econ_{w}"] = np.nan

            # Get this match's stats
            b = bat_stats[(bat_stats["match_id"] == mid) & (bat_stats["batting_team"] == team)]
            bw = bowl_stats[(bowl_stats["match_id"] == mid) & (bowl_stats["bowling_team"] == team)]

            bat_sr = b["strike_rate"].values[0] if len(b) > 0 else 130.0
            bowl_ec = bw["economy"].values[0] if len(bw) > 0 else 8.0
            runs_scored = b["runs_scored"].values[0] if len(b) > 0 else 0
            runs_conceded = bw["runs_conceded"].values[0] if len(bw) > 0 else 0
            balls_bat = b["balls_faced"].values[0] if len(b) > 0 else 120
            balls_bowl = bw["balls_bowled"].values[0] if len(bw) > 0 else 120

            overs_bat = max(balls_bat / 6, 1)
            overs_bowl = max(balls_bowl / 6, 1)
            nrr = runs_scored / overs_bat - runs_conceded / overs_bowl

            team_records.setdefault(team, []).append({
                "won": row["winner"] == team,
                "nrr": nrr,
                "bat_sr": bat_sr,
                "bowl_econ": bowl_ec,
            })

        match_features[mid] = features

    return pd.DataFrame(match_features.values()), team_records


# ---------------------------------------------------------------------------
# Main: build all features
# ---------------------------------------------------------------------------
def build_features():
    print("Loading parsed data...")
    games = pd.read_parquet(PARSED_DIR / "games.parquet")
    deliveries = pd.read_parquet(PARSED_DIR / "deliveries.parquet")

    print(f"Games: {len(games)}, Deliveries: {len(deliveries):,}")

    # 0. Home advantage detection
    print("Computing home teams...")
    home_df, home_city_counts = compute_home_teams(games)
    home_map = home_df.set_index("match_id")["home_team"].to_dict()

    # 1. Elo ratings (with home advantage)
    print("Computing Elo ratings...")
    elo = EloRatings(k=20, home_adv=0, mean_revert=0.7)
    elo_records = []
    for _, row in games.iterrows():
        home_team = home_map.get(row["match_id"])
        r1, r2 = elo.update(
            row["team1"], row["team2"], row["team1_won"],
            season=row["season"], home_team=home_team,
        )
        # Compute elo_prob from pre-game ratings (r1, r2 are pre-game)
        home_adj = 0.0
        if home_team == row["team1"]:
            home_adj = elo.home_adv
        elif home_team == row["team2"]:
            home_adj = -elo.home_adv
        elo_prob = 1.0 / (1.0 + 10 ** ((r2 - r1 - home_adj) / 400))
        elo_records.append({
            "match_id": row["match_id"],
            "team1_elo": r1,
            "team2_elo": r2,
            "elo_diff": r1 - r2,
            "elo_prob": elo_prob,
        })
    elo_df = pd.DataFrame(elo_records)

    # 1b. Glicko-2 ratings
    print("Computing Glicko-2 ratings...")
    glicko = Glicko2Ratings()
    glicko_records = []
    for _, row in games.iterrows():
        mu1, rd1, mu2, rd2 = glicko.update(
            row["team1"], row["team2"], row["team1_won"], season=row["season"],
        )
        glicko_prob = 1.0 / (1.0 + 10 ** (-(mu1 - mu2) * glicko._g((rd1**2 + rd2**2)**0.5) / 400))
        glicko_records.append({
            "match_id": row["match_id"],
            "glicko_prob": glicko_prob,
            "glicko_diff": mu1 - mu2,
            "glicko_rd1": rd1,
            "glicko_rd2": rd2,
        })
    glicko_df = pd.DataFrame(glicko_records)

    # 2. Venue stats
    print("Computing venue stats...")
    venue_df = compute_venue_stats(games)

    # 2b. League-level bat-first rate (rolling window)
    print("Computing league bat-first rates...")
    league_bf_df, league_bf_history = compute_league_bat_first_rate(games)

    # 3. Team batting/bowling stats per match
    print("Computing team match stats...")
    bat_stats = compute_team_batting_stats(deliveries, games)
    bowl_stats = compute_team_bowling_stats(deliveries, games)

    # 4. Rolling team form
    print("Computing rolling team form...")
    rolling_df, team_rolling_records = compute_rolling_team_stats(games, bat_stats, bowl_stats)

    # 5. Player ratings (EWMA)
    print("Computing player EWMA ratings...")
    player_df, player_ewma_state = compute_player_ratings(deliveries, games)

    # 5b. Ball-by-ball player Elo (fitted resource table + venue par)
    print("Computing venue par scores...")
    venue_par_map = compute_venue_par(games)
    print("Computing ball-by-ball player Elo...")
    ball_elo_df, ball_elo_state = compute_player_ball_elo(deliveries, games,
                                                          venue_par_map=venue_par_map)

    # 5c. Player run-value ratings (cricWAR-style)
    print("Computing player run-value ratings...")
    rv_df = compute_player_run_values(deliveries, games)

    # 6. Assemble feature matrix
    print("Assembling feature matrix...")
    feat = games[["match_id", "date", "season", "venue", "city", "event", "team_type",
                   "team1", "team2", "toss_winner", "toss_decision",
                   "toss_winner_bat_first", "team1_won",
                   "inn1_runs", "inn2_runs"]].copy()

    feat = feat.merge(elo_df, on="match_id", how="left")
    feat = feat.merge(glicko_df, on="match_id", how="left")
    feat = feat.merge(venue_df, on="match_id", how="left")
    feat = feat.merge(league_bf_df, on="match_id", how="left")
    feat = feat.merge(home_df, on="match_id", how="left")
    feat = feat.merge(rolling_df, on="match_id", how="left")
    feat = feat.merge(player_df, on="match_id", how="left")
    feat = feat.merge(ball_elo_df, on="match_id", how="left")
    feat = feat.merge(rv_df, on="match_id", how="left")

    # Derived features
    feat["toss_bat_first"] = feat["toss_decision"] == "bat"
    feat["bat_rating_diff"] = feat["team1_bat_rating"] - feat["team2_bat_rating"]
    feat["bowl_rating_diff"] = feat["team1_bowl_rating"] - feat["team2_bowl_rating"]
    feat["bat_best_diff"] = feat["team1_bat_best"] - feat["team2_bat_best"]
    feat["bowl_best_diff"] = feat["team1_bowl_best"] - feat["team2_bowl_best"]

    # Ball-Elo derived features
    feat["bat_elo_diff"] = feat["team1_bat_elo"] - feat["team2_bat_elo"]
    feat["bowl_elo_diff"] = feat["team1_bowl_elo"] - feat["team2_bowl_elo"]
    feat["bat_elo_wt_diff"] = feat["team1_bat_elo_wt"] - feat["team2_bat_elo_wt"]
    feat["bowl_elo_wt_diff"] = feat["team1_bowl_elo_wt"] - feat["team2_bowl_elo_wt"]
    feat["death_bowl_elo_diff"] = feat["team1_death_bowl_elo"] - feat["team2_death_bowl_elo"]
    feat["pp_bat_elo_diff"] = feat["team1_pp_bat_elo"] - feat["team2_pp_bat_elo"]
    feat["bat_rv_diff"] = feat["team1_bat_rv"] - feat["team2_bat_rv"]
    feat["bowl_rv_diff"] = feat["team1_bowl_rv"] - feat["team2_bowl_rv"]

    # Toss × venue interaction: did toss winner make the venue-optimal choice?
    # If toss winner batted first: their advantage = venue_bat_first_pct
    # If toss winner fielded first: their advantage = venue_chase_win_pct
    feat["toss_venue_advantage"] = np.where(
        feat["toss_winner_bat_first"],
        feat["venue_bat_first_pct"],
        feat["venue_chase_win_pct"],
    )

    # Toss × league interaction: did toss winner make the league-meta-optimal choice?
    # Uses rolling league-level bat-first rate instead of expanding-window venue stats.
    # Captures structural meta shifts (e.g., BBL's move to chase-dominant) within
    # 1-2 seasons — venue stats lag by a decade of history.
    feat["toss_league_advantage"] = np.where(
        feat["toss_winner_bat_first"],
        feat["league_bat_first_rate"],
        1 - feat["league_bat_first_rate"],
    )

    # Save features
    out_path = PARSED_DIR / "features.parquet"
    feat.to_parquet(out_path, index=False)
    print(f"Features saved: {out_path} ({len(feat)} rows, {len(feat.columns)} columns)")

    # Save live prediction state: everything needed to predict a new match
    # without re-running the pipeline. Loaded by trading server.
    import pickle

    state = {
        # Team Elo (post all games)
        "elo_ratings": dict(elo.ratings),
        "elo_last_season": dict(elo._last_season),
        "elo_params": {"k": elo.k, "home_adv": elo.home_adv,
                       "mean_revert": elo.mean_revert, "default": elo.default},
        # Home city detection
        "home_city_counts": dict(home_city_counts),
        # League bat-first rates (final rolling history)
        "league_bf_history": dict(league_bf_history),
        # Rolling team form (final per-team game history)
        "team_rolling_records": {k: list(v) for k, v in team_rolling_records.items()},
        # Player ball-Elo (per-player ratings + ball counts)
        "bat_elo": dict(ball_elo_state["bat_elo"]),
        "bowl_elo": dict(ball_elo_state["bowl_elo"]),
        "bat_balls": dict(ball_elo_state["bat_balls"]),
        "bowl_balls": dict(ball_elo_state["bowl_balls"]),
        "bowl_death_elo": dict(ball_elo_state["bowl_death_elo"]),
        "bat_pp_elo": dict(ball_elo_state["bat_pp_elo"]),
        "ball_elo_params": {"k_bat": 4, "k_bowl": 2.5, "default": 1500,
                            "wkt_k": 3.0, "wkt_normalizer": 10.0},
        # Player EWMA ratings
        "batter_ewma": dict(player_ewma_state["batter_ewma"]),
        "bowler_ewma": dict(player_ewma_state["bowler_ewma"]),
        # Venue par scores
        "venue_par_map": dict(venue_par_map),
        # Metadata
        "n_games": len(games),
        "last_date": str(games["date"].max()),
        "last_match_id": int(games["match_id"].iloc[-1]),
    }

    state_path = PARSED_DIR / "cricket_state.pkl"
    with open(state_path, "wb") as f:
        pickle.dump(state, f)
    print(f"State saved: {state_path} ({len(state['elo_ratings'])} teams, "
          f"{len(state['bat_elo'])} player bat_elo, {len(state['bowl_elo'])} player bowl_elo)")

    return feat


if __name__ == "__main__":
    build_features()
