#!/usr/bin/env python3
"""Parse raw BDL MLB JSON into clean parquet files. No network needed.

Usage:
    uv run mlb/parse_raw.py                    # parse all
    uv run mlb/parse_raw.py --season 2024      # parse one season
    uv run mlb/parse_raw.py --only games       # parse only games
"""
from __future__ import annotations

import sys, json, argparse, warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mlb import config

warnings.filterwarnings("ignore")


# ── Teams ──

def parse_teams() -> pd.DataFrame:
    path = config.RAW_DIR / "teams.json"
    if not path.exists():
        print("  No teams.json found")
        return pd.DataFrame()

    with open(path) as f:
        data = json.load(f)

    rows = []
    for t in data:
        rows.append({
            "team_id": t["id"],
            "slug": t.get("slug", ""),
            "abbreviation": t.get("abbreviation", ""),
            "display_name": t.get("display_name", ""),
            "short_name": t.get("short_display_name", ""),
            "name": t.get("name", ""),
            "location": t.get("location", ""),
            "league": t.get("league", ""),
            "division": t.get("division", ""),
        })

    df = pd.DataFrame(rows)
    out = config.PARSED_DIR / "teams.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"  Saved {len(df)} teams to {out.name}")
    return df


# ── Players ──

def parse_players() -> pd.DataFrame:
    path = config.RAW_DIR / "players_active.json"
    if not path.exists():
        print("  No players_active.json found")
        return pd.DataFrame()

    with open(path) as f:
        data = json.load(f)

    rows = []
    for p in data:
        team = p.get("team") or {}
        bats_throws = p.get("bats_throws", "")
        bats = ""
        throws = ""
        if "/" in str(bats_throws):
            parts = bats_throws.split("/")
            bats = parts[0].strip()
            throws = parts[1].strip() if len(parts) > 1 else ""

        rows.append({
            "player_id": p["id"],
            "first_name": p.get("first_name", ""),
            "last_name": p.get("last_name", ""),
            "full_name": p.get("full_name", ""),
            "position": p.get("position", ""),
            "bats": bats,
            "throws": throws,
            "bats_throws": bats_throws,
            "active": p.get("active", True),
            "team_id": team.get("id", 0),
            "team_abbr": team.get("abbreviation", ""),
            "debut_year": p.get("debut_year"),
            "age": p.get("age"),
            "height": p.get("height", ""),
            "weight": p.get("weight", ""),
        })

    df = pd.DataFrame(rows)
    out = config.PARSED_DIR / "players.parquet"
    df.to_parquet(out, index=False)
    print(f"  Saved {len(df)} players to {out.name}")
    return df


# ── Games ──

def parse_games(season: int) -> pd.DataFrame:
    games_dir = config.RAW_DIR / "games"
    all_games = []

    for season_type in ["regular", "postseason"]:
        path = games_dir / f"games_{season}_{season_type}.json"
        if not path.exists():
            continue
        with open(path) as f:
            data = json.load(f)

        for g in data:
            home_data = g.get("home_team_data") or {}
            away_data = g.get("away_team_data") or {}
            home_team = g.get("home_team") or {}
            away_team = g.get("away_team") or {}

            all_games.append({
                "game_id": g["id"],
                "season": g.get("season", season),
                "date": g.get("date", ""),
                "season_type": g.get("season_type", season_type),
                "postseason": g.get("postseason", season_type == "postseason"),
                "status": g.get("status", ""),
                "venue": g.get("venue", ""),
                "attendance": g.get("attendance", 0),
                "home_team_id": home_team.get("id", 0),
                "home_team_abbr": home_team.get("abbreviation", ""),
                "home_team_name": g.get("home_team_name", ""),
                "away_team_id": away_team.get("id", 0),
                "away_team_abbr": away_team.get("abbreviation", ""),
                "away_team_name": g.get("away_team_name", ""),
                "home_runs": home_data.get("runs", 0),
                "away_runs": away_data.get("runs", 0),
                "home_hits": home_data.get("hits", 0),
                "away_hits": away_data.get("hits", 0),
                "home_errors": home_data.get("errors", 0),
                "away_errors": away_data.get("errors", 0),
                "home_inning_scores": json.dumps(home_data.get("inning_scores", [])),
                "away_inning_scores": json.dumps(away_data.get("inning_scores", [])),
            })

    if not all_games:
        return pd.DataFrame()

    df = pd.DataFrame(all_games)
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df["game_date"] = df["date"].dt.date
    df["home_win"] = (df["home_runs"] > df["away_runs"]).astype(int)
    df["run_diff"] = df["home_runs"] - df["away_runs"]
    df["total_runs"] = df["home_runs"] + df["away_runs"]

    # Filter to completed games (API uses STATUS_FINAL)
    df = df[df["status"].str.contains("FINAL|Final", case=False, na=False)].copy()

    df = df.sort_values("date").reset_index(drop=True)
    return df


def parse_all_games() -> pd.DataFrame:
    all_dfs = []
    for season in config.SEASONS:
        df = parse_games(season)
        if len(df) > 0:
            all_dfs.append(df)
            print(f"  {season}: {len(df)} games")

    if not all_dfs:
        print("  No games found")
        return pd.DataFrame()

    combined = pd.concat(all_dfs, ignore_index=True)
    out = config.PARSED_DIR / "games.parquet"
    combined.to_parquet(out, index=False)
    print(f"  Saved {len(combined)} total games to {out.name}")
    return combined


# ── Per-game player stats ──

def parse_stats(season: int) -> pd.DataFrame:
    path = config.RAW_DIR / "stats" / f"stats_{season}.json"
    if not path.exists():
        return pd.DataFrame()

    with open(path) as f:
        data = json.load(f)

    rows = []
    for s in data:
        player = s.get("player") or {}
        row = {
            "player_id": player.get("id", 0),
            "player_name": player.get("full_name", ""),
            "game_id": s.get("game_id", 0),
            "team_name": s.get("team_name", ""),
            "season": season,
            # Batting
            "at_bats": s.get("at_bats"),
            "runs": s.get("runs"),
            "hits": s.get("hits"),
            "doubles": s.get("doubles"),
            "triples": s.get("triples"),
            "hr": s.get("hr"),
            "rbi": s.get("rbi"),
            "bb": s.get("bb"),
            "k": s.get("k"),
            "avg": s.get("avg"),
            "obp": s.get("obp"),
            "slg": s.get("slg"),
            "stolen_bases": s.get("stolen_bases"),
            "caught_stealing": s.get("caught_stealing"),
            "plate_appearances": s.get("plate_appearances"),
            "total_bases": s.get("total_bases"),
            "hit_by_pitch": s.get("hit_by_pitch"),
            "intentional_walks": s.get("intentional_walks"),
            "left_on_base": s.get("left_on_base"),
            "fly_outs": s.get("fly_outs"),
            "ground_outs": s.get("ground_outs"),
            "line_outs": s.get("line_outs"),
            "pop_outs": s.get("pop_outs"),
            "gidp": s.get("gidp"),
            "sac_bunts": s.get("sac_bunts"),
            "sac_flies": s.get("sac_flies"),
            # Pitching
            "ip": s.get("ip"),
            "p_hits": s.get("p_hits"),
            "p_runs": s.get("p_runs"),
            "er": s.get("er"),
            "p_bb": s.get("p_bb"),
            "p_k": s.get("p_k"),
            "p_hr": s.get("p_hr"),
            "pitch_count": s.get("pitch_count"),
            "strikes": s.get("strikes"),
            "era": s.get("era"),
            "batters_faced": s.get("batters_faced"),
            "pitching_outs": s.get("pitching_outs"),
            "wins": s.get("wins"),
            "losses": s.get("losses"),
            "saves": s.get("saves"),
            "holds": s.get("holds"),
            "blown_saves": s.get("blown_saves"),
            "games_started": s.get("games_started"),
            "wild_pitches": s.get("wild_pitches"),
            "inherited_runners": s.get("inherited_runners"),
            "inherited_runners_scored": s.get("inherited_runners_scored"),
            # Fielding
            "putouts": s.get("putouts"),
            "assists": s.get("assists"),
            "errors": s.get("errors"),
            "fielding_pct": s.get("fielding_pct"),
        }
        rows.append(row)

    return pd.DataFrame(rows)


def parse_all_stats() -> pd.DataFrame:
    all_dfs = []
    for season in config.SEASONS:
        df = parse_stats(season)
        if len(df) > 0:
            all_dfs.append(df)
            print(f"  Stats {season}: {len(df)} rows")

    if not all_dfs:
        return pd.DataFrame()

    combined = pd.concat(all_dfs, ignore_index=True)
    out = config.PARSED_DIR / "player_game_stats.parquet"
    combined.to_parquet(out, index=False)
    print(f"  Saved {len(combined)} stat rows to {out.name}")
    return combined


# ── Plate appearances (Statcast) ──

def parse_plate_appearances_game(game_id: int, season: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse a single game's plate appearances into PA-level and pitch-level DataFrames."""
    path = config.RAW_DIR / "plate_appearances" / str(season) / f"{game_id}.json"
    if not path.exists():
        return pd.DataFrame(), pd.DataFrame()

    with open(path) as f:
        data = json.load(f)

    pa_rows = []
    pitch_rows = []

    for pa in data:
        pa_num = pa.get("pa_number", 0)
        batter_id = pa.get("batter_id", 0)
        pitcher_id = pa.get("pitcher_id", 0)

        pa_row = {
            "game_id": game_id,
            "season": season,
            "batter_id": batter_id,
            "pitcher_id": pitcher_id,
            "inning": pa.get("inning", 0),
            "half_inning": pa.get("half_inning", ""),
            "pa_number": pa_num,
            "outs": pa.get("outs"),
            "batter_side": pa.get("batter_side", ""),
            "pitcher_hand": pa.get("pitcher_hand", ""),
            "result": pa.get("result", ""),
            "is_ball_in_play_out": pa.get("is_ball_in_play_out"),
            "runner_on_first": pa.get("runner_on_first", False),
            "runner_on_second": pa.get("runner_on_second", False),
            "runner_on_third": pa.get("runner_on_third", False),
            "num_pitches": len(pa.get("pitches", [])),
        }
        pa_rows.append(pa_row)

        for pitch in pa.get("pitches", []):
            pitch_row = {
                "game_id": game_id,
                "season": season,
                "pa_number": pa_num,
                "batter_id": batter_id,
                "pitcher_id": pitcher_id,
                "inning": pa.get("inning", 0),
                "half_inning": pa.get("half_inning", ""),
                "pitch_number": pitch.get("pitch_number", 0),
                "balls": pitch.get("balls"),
                "strikes": pitch.get("strikes"),
                "pitch_call": pitch.get("pitch_call", ""),
                "pitch_type_code": pitch.get("pitch_type_code", ""),
                "pitch_type": pitch.get("pitch_type", ""),
                "release_speed": pitch.get("release_speed"),
                "plate_speed": pitch.get("plate_speed"),
                "spin_rate": pitch.get("spin_rate"),
                "release_extension": pitch.get("release_extension"),
                "plate_x": pitch.get("plate_x"),
                "plate_z": pitch.get("plate_z"),
                "strike_zone": pitch.get("strike_zone"),
                "horizontal_movement": pitch.get("horizontal_movement"),
                "vertical_movement": pitch.get("vertical_movement"),
                "horizontal_break": pitch.get("horizontal_break"),
                "vertical_break": pitch.get("vertical_break"),
                "induced_vertical_break": pitch.get("induced_vertical_break"),
                "release_pos_x": pitch.get("release_pos_x"),
                "release_pos_y": pitch.get("release_pos_y"),
                "release_pos_z": pitch.get("release_pos_z"),
                "bat_speed": pitch.get("bat_speed"),
                "exit_velocity": pitch.get("exit_velocity"),
                "launch_angle": pitch.get("launch_angle"),
                "hit_distance": pitch.get("hit_distance"),
                "expected_batting_average": pitch.get("expected_batting_average"),
                "is_barrel": pitch.get("is_barrel"),
                "hit_coordinate_x": pitch.get("hit_coordinate_x"),
                "hit_coordinate_y": pitch.get("hit_coordinate_y"),
                "game_pitch_count": pitch.get("game_pitch_count"),
                "pitcher_pitch_count": pitch.get("pitcher_pitch_count"),
            }
            pitch_rows.append(pitch_row)

    return pd.DataFrame(pa_rows), pd.DataFrame(pitch_rows)


def parse_all_plate_appearances(season: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse all plate appearances for a season into PA and pitch DataFrames."""
    pa_dir = config.RAW_DIR / "plate_appearances" / str(season)
    if not pa_dir.exists():
        print(f"  No PA data for {season}")
        return pd.DataFrame(), pd.DataFrame()

    files = sorted(pa_dir.glob("*.json"))
    all_pa = []
    all_pitches = []
    failed = 0

    for i, path in enumerate(files):
        try:
            game_id = int(path.stem)
            pa_df, pitch_df = parse_plate_appearances_game(game_id, season)
            if len(pa_df) > 0:
                all_pa.append(pa_df)
            if len(pitch_df) > 0:
                all_pitches.append(pitch_df)
        except Exception as e:
            failed += 1
            if failed <= 3:
                print(f"    Failed {path.name}: {e}")

        if (i + 1) % 200 == 0:
            print(f"    {i + 1}/{len(files)} parsed")

    pa_combined = pd.concat(all_pa, ignore_index=True) if all_pa else pd.DataFrame()
    pitch_combined = pd.concat(all_pitches, ignore_index=True) if all_pitches else pd.DataFrame()

    print(f"  {season}: {len(pa_combined)} PAs, {len(pitch_combined)} pitches from {len(files)} games ({failed} failed)")
    return pa_combined, pitch_combined


def parse_and_save_plate_appearances():
    """Parse and save all plate appearances across all seasons."""
    all_pa = []
    all_pitches = []

    for season in config.SEASONS:
        pa_df, pitch_df = parse_all_plate_appearances(season)
        if len(pa_df) > 0:
            all_pa.append(pa_df)
        if len(pitch_df) > 0:
            all_pitches.append(pitch_df)

    if all_pa:
        combined_pa = pd.concat(all_pa, ignore_index=True)
        out = config.PARSED_DIR / "plate_appearances.parquet"
        combined_pa.to_parquet(out, index=False)
        print(f"  Saved {len(combined_pa)} PAs to {out.name}")

    if all_pitches:
        combined_pitches = pd.concat(all_pitches, ignore_index=True)
        out = config.PARSED_DIR / "pitches.parquet"
        combined_pitches.to_parquet(out, index=False)
        print(f"  Saved {len(combined_pitches)} pitches to {out.name}")


# ── Plays (play-by-play) ──

def parse_plays(season: int) -> pd.DataFrame:
    plays_dir = config.RAW_DIR / "plays" / str(season)
    if not plays_dir.exists():
        return pd.DataFrame()

    files = sorted(plays_dir.glob("*.json"))
    all_plays = []

    for path in files:
        try:
            game_id = int(path.stem)
            with open(path) as f:
                data = json.load(f)

            for p in data:
                all_plays.append({
                    "game_id": game_id,
                    "season": season,
                    "order": p.get("order", 0),
                    "type": p.get("type", ""),
                    "text": p.get("text", ""),
                    "home_score": p.get("home_score", 0),
                    "away_score": p.get("away_score", 0),
                    "inning": p.get("inning", 0),
                    "inning_type": p.get("inning_type", ""),
                    "scoring_play": p.get("scoring_play", False),
                    "score_value": p.get("score_value"),
                    "outs": p.get("outs"),
                    "balls": p.get("balls"),
                    "strikes": p.get("strikes"),
                    "batter_id": p.get("batter_id"),
                    "pitcher_id": p.get("pitcher_id"),
                    "pitch_type": p.get("pitch_type", ""),
                    "pitch_velocity": p.get("pitch_velocity"),
                    "hit_coordinate_x": p.get("hit_coordinate_x"),
                    "hit_coordinate_y": p.get("hit_coordinate_y"),
                    "trajectory": p.get("trajectory", ""),
                })
        except Exception:
            pass

    return pd.DataFrame(all_plays) if all_plays else pd.DataFrame()


def parse_all_plays():
    all_dfs = []
    for season in config.SEASONS:
        df = parse_plays(season)
        if len(df) > 0:
            all_dfs.append(df)
            print(f"  Plays {season}: {len(df)} rows")

    if all_dfs:
        combined = pd.concat(all_dfs, ignore_index=True)
        out = config.PARSED_DIR / "plays.parquet"
        combined.to_parquet(out, index=False)
        print(f"  Saved {len(combined)} plays to {out.name}")


# ── Odds ──

def parse_all_odds():
    odds_dir = config.RAW_DIR / "odds"
    if not odds_dir.exists():
        return

    all_rows = []
    for path in sorted(odds_dir.glob("odds_*.json")):
        with open(path) as f:
            data = json.load(f)

        for o in data:
            all_rows.append({
                "odds_id": o.get("id", 0),
                "game_id": o.get("game_id", 0),
                "vendor": o.get("vendor", ""),
                "moneyline_home_odds": o.get("moneyline_home_odds"),
                "moneyline_away_odds": o.get("moneyline_away_odds"),
                "spread_home_value": o.get("spread_home_value"),
                "spread_away_value": o.get("spread_away_value"),
                "spread_home_odds": o.get("spread_home_odds"),
                "spread_away_odds": o.get("spread_away_odds"),
                "total_value": o.get("total_value"),
                "total_over_odds": o.get("total_over_odds"),
                "total_under_odds": o.get("total_under_odds"),
                "updated_at": o.get("updated_at", ""),
            })

    if all_rows:
        df = pd.DataFrame(all_rows)
        out = config.PARSED_DIR / "odds.parquet"
        df.to_parquet(out, index=False)
        print(f"  Saved {len(df)} odds rows to {out.name}")


# ── Season stats ──

def parse_all_season_stats():
    stats_dir = config.RAW_DIR / "season_stats"
    if not stats_dir.exists():
        return

    all_rows = []
    for path in sorted(stats_dir.glob("season_stats_*.json")):
        with open(path) as f:
            data = json.load(f)

        for s in data:
            player = s.get("player") or {}
            row = {
                "player_id": player.get("id", 0),
                "player_name": player.get("full_name", ""),
                "team_name": s.get("team_name", ""),
                "season": s.get("season", 0),
                "postseason": s.get("postseason", False),
                # Batting
                "batting_gp": s.get("batting_gp"),
                "batting_ab": s.get("batting_ab"),
                "batting_avg": s.get("batting_avg"),
                "batting_obp": s.get("batting_obp"),
                "batting_slg": s.get("batting_slg"),
                "batting_ops": s.get("batting_ops"),
                "batting_hr": s.get("batting_hr"),
                "batting_rbi": s.get("batting_rbi"),
                "batting_r": s.get("batting_r"),
                "batting_h": s.get("batting_h"),
                "batting_2b": s.get("batting_2b"),
                "batting_3b": s.get("batting_3b"),
                "batting_bb": s.get("batting_bb"),
                "batting_so": s.get("batting_so"),
                "batting_sb": s.get("batting_sb"),
                "batting_tb": s.get("batting_tb"),
                "batting_war": s.get("batting_war"),
                # Pitching
                "pitching_gp": s.get("pitching_gp"),
                "pitching_gs": s.get("pitching_gs"),
                "pitching_w": s.get("pitching_w"),
                "pitching_l": s.get("pitching_l"),
                "pitching_era": s.get("pitching_era"),
                "pitching_whip": s.get("pitching_whip"),
                "pitching_ip": s.get("pitching_ip"),
                "pitching_k": s.get("pitching_k"),
                "pitching_bb": s.get("pitching_bb"),
                "pitching_hr": s.get("pitching_hr"),
                "pitching_sv": s.get("pitching_sv"),
                "pitching_hld": s.get("pitching_hld"),
                "pitching_k_per_9": s.get("pitching_k_per_9"),
                "pitching_war": s.get("pitching_war"),
                # Fielding
                "fielding_gp": s.get("fielding_gp"),
                "fielding_fp": s.get("fielding_fp"),
                "fielding_e": s.get("fielding_e"),
                "fielding_dwar": s.get("fielding_dwar"),
            }
            all_rows.append(row)

    if all_rows:
        df = pd.DataFrame(all_rows)
        out = config.PARSED_DIR / "season_stats.parquet"
        df.to_parquet(out, index=False)
        print(f"  Saved {len(df)} season stat rows to {out.name}")


# ── Main ──

PARSERS = {
    "teams": lambda: parse_teams(),
    "players": lambda: parse_players(),
    "games": lambda: parse_all_games(),
    "stats": lambda: parse_all_stats(),
    "plate_appearances": lambda: parse_and_save_plate_appearances(),
    "plays": lambda: parse_all_plays(),
    "odds": lambda: parse_all_odds(),
    "season_stats": lambda: parse_all_season_stats(),
}


def parse_all():
    for name, fn in PARSERS.items():
        print(f"\nParsing {name}...")
        fn()
    print("\nAll parsing complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Parse raw MLB data into parquets")
    parser.add_argument("--only", type=str, choices=list(PARSERS.keys()),
                        help="Parse only this data type")
    parser.add_argument("--season", type=int, default=None,
                        help="Limit to one season (where applicable)")
    args = parser.parse_args()

    if args.only:
        print(f"Parsing {args.only}...")
        PARSERS[args.only]()
    else:
        parse_all()
