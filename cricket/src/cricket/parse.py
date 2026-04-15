"""Parse Cricsheet JSON into games.parquet and deliveries.parquet."""
import json
import os
from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "raw"
PARSED_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "parsed"


def parse_all():
    PARSED_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(RAW_DIR.glob("*.json"))
    print(f"Parsing {len(files)} match files...")

    games = []
    deliveries = []

    for fp in files:
        with open(fp) as f:
            data = json.load(f)

        info = data["info"]
        match_id = fp.stem
        outcome = info.get("outcome", {})

        # Skip no-result
        if "result" in outcome and outcome["result"] == "no result":
            continue

        teams = info["teams"]
        toss = info.get("toss", {})
        winner = outcome.get("winner")
        if winner is None:
            # Ties with no super-over winner — skip for binary prediction
            continue

        # Determine team1 (batting first) from innings
        innings_list = data.get("innings", [])
        if len(innings_list) < 2:
            continue
        team_bat_first = innings_list[0]["team"]
        team_bat_second = innings_list[1]["team"]

        # Compute innings totals from deliveries
        inn1_runs = 0
        inn1_wickets = 0
        inn1_balls = 0
        for over_data in innings_list[0].get("overs", []):
            for dl in over_data["deliveries"]:
                inn1_runs += dl["runs"]["total"]
                inn1_balls += 1
                if "wickets" in dl:
                    inn1_wickets += len(dl["wickets"])

        inn2_runs = 0
        inn2_wickets = 0
        inn2_balls = 0
        for over_data in innings_list[1].get("overs", []):
            for dl in over_data["deliveries"]:
                inn2_runs += dl["runs"]["total"]
                inn2_balls += 1
                if "wickets" in dl:
                    inn2_wickets += len(dl["wickets"])

        # Parse date
        dates = info.get("dates", [])
        match_date = dates[0] if dates else None

        # Season normalization: Cricsheet uses "2015" or "2015/16"
        season = info.get("season", "")
        if isinstance(season, int):
            season = str(season)
        # Normalize "2015/16" -> 2015 (year the season started)
        season_year = int(str(season).split("/")[0]) if season else None

        # Venue, city, event, team_type
        venue = info.get("venue", "")
        city = info.get("city", "")
        event = info.get("event", {})
        event_name = event.get("name", "") if isinstance(event, dict) else str(event)
        team_type = info.get("team_type", "")

        # Toss
        toss_winner = toss.get("winner", "")
        toss_decision = toss.get("decision", "")
        toss_winner_bat_first = toss_winner == team_bat_first

        # Player lists
        players = info.get("players", {})
        team1_players = players.get(team_bat_first, [])
        team2_players = players.get(team_bat_second, [])

        # Registry (player name -> cricsheet ID)
        registry = info.get("registry", {}).get("people", {})

        # DLS method
        win_by = outcome.get("by", {})
        method = win_by.get("method", "")

        game = {
            "match_id": match_id,
            "date": match_date,
            "season": season_year,
            "venue": venue,
            "city": city,
            "event": event_name,
            "team_type": team_type,
            "team1": team_bat_first,
            "team2": team_bat_second,
            "toss_winner": toss_winner,
            "toss_decision": toss_decision,
            "toss_winner_bat_first": toss_winner_bat_first,
            "winner": winner,
            "team1_won": winner == team_bat_first,
            "inn1_runs": inn1_runs,
            "inn1_wickets": inn1_wickets,
            "inn1_balls": inn1_balls,
            "inn2_runs": inn2_runs,
            "inn2_wickets": inn2_wickets,
            "inn2_balls": inn2_balls,
            "dls": method == "D/L",
            "team1_players": team1_players,
            "team2_players": team2_players,
        }
        games.append(game)

        # Parse deliveries
        for inn_idx, innings in enumerate(innings_list[:2]):
            batting_team = innings["team"]
            bowling_team = team_bat_second if inn_idx == 0 else team_bat_first
            for over_data in innings.get("overs", []):
                over_num = over_data["over"]
                for ball_idx, dl in enumerate(over_data["deliveries"]):
                    extras = dl.get("extras", {})
                    is_wide = "wides" in extras
                    is_noball = "noballs" in extras
                    is_legal = not is_wide and not is_noball

                    wicket_kind = ""
                    player_out = ""
                    if "wickets" in dl:
                        w = dl["wickets"][0]
                        wicket_kind = w.get("kind", "")
                        player_out = w.get("player_out", "")

                    delivery = {
                        "match_id": match_id,
                        "innings": inn_idx + 1,
                        "over": over_num,
                        "ball": ball_idx,
                        "batting_team": batting_team,
                        "bowling_team": bowling_team,
                        "batter": dl["batter"],
                        "bowler": dl["bowler"],
                        "batter_runs": dl["runs"]["batter"],
                        "extras": dl["runs"]["extras"],
                        "total_runs": dl["runs"]["total"],
                        "is_wide": is_wide,
                        "is_noball": is_noball,
                        "is_legal": is_legal,
                        "is_wicket": "wickets" in dl,
                        "wicket_kind": wicket_kind,
                        "player_out": player_out,
                        "is_dot": dl["runs"]["total"] == 0 and is_legal,
                        "is_boundary": dl["runs"]["batter"] == 4,
                        "is_six": dl["runs"]["batter"] == 6,
                    }
                    deliveries.append(delivery)

    games_df = pd.DataFrame(games)
    games_df["date"] = pd.to_datetime(games_df["date"])
    games_df = games_df.sort_values(["date", "match_id"]).reset_index(drop=True)

    deliveries_df = pd.DataFrame(deliveries)

    # Save
    games_df.to_parquet(PARSED_DIR / "games.parquet", index=False)
    deliveries_df.to_parquet(PARSED_DIR / "deliveries.parquet", index=False)

    print(f"Games: {len(games_df)} ({games_df['date'].min().date()} to {games_df['date'].max().date()})")
    print(f"Deliveries: {len(deliveries_df):,}")
    print(f"Competitions: {games_df['event'].nunique()}")
    print(f"Venues: {games_df['venue'].nunique()}")
    print(f"Seasons: {games_df['season'].min()}-{games_df['season'].max()}")

    return games_df, deliveries_df


if __name__ == "__main__":
    parse_all()
