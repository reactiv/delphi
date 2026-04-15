"""Sync latest data from BDL API, parse into parquets, rebuild model state."""
from __future__ import annotations

import json
import time
from datetime import date
from pathlib import Path

import pandas as pd

from mlb import config
from mlb.fetch_raw import (
    fetch_games,
    fetch_plate_appearances,
    fetch_stats,
)
from mlb.parse_raw import (
    parse_all_games,
    parse_all_plate_appearances,
)
from mlb.server.state import EloState


def sync_season(season: int | None = None) -> EloState:
    """Fetch new data for a season, parse, and rebuild model state.

    Steps:
      1. Fetch games (incremental — skips existing files)
      2. Fetch plate appearances (incremental — skips existing game files)
      3. Re-parse games.parquet (all seasons)
      4. Parse plate_appearances_YYYY.parquet for the target season
      5. Rebuild Elo state from all historical data
      6. Save state to disk
    """
    if season is None:
        season = date.today().year

    print(f"=== Syncing {season} season ===")

    # Step 1: Fetch games
    print(f"\n[1/5] Fetching {season} games...")
    fetch_games(season)

    # Step 2: Fetch plate appearances
    print(f"\n[2/5] Fetching {season} plate appearances...")
    fetch_plate_appearances(season)

    # Step 3: Re-parse all games into games.parquet
    print(f"\n[3/5] Parsing games...")
    parse_all_games()

    # Step 4: Parse PAs for this season into per-season parquet
    print(f"\n[4/5] Parsing plate appearances for {season}...")
    pa_df, pitch_df = parse_all_plate_appearances(season)

    if len(pa_df) > 0:
        out = config.PARSED_DIR / f"plate_appearances_{season}.parquet"
        pa_df.to_parquet(out, index=False)
        print(f"  Saved {len(pa_df)} PAs to {out.name}")

    if len(pitch_df) > 0:
        out = config.PARSED_DIR / f"pitches_{season}.parquet"
        pitch_df.to_parquet(out, index=False)
        print(f"  Saved {len(pitch_df)} pitches to {out.name}")

    # Step 5: Rebuild model state
    print(f"\n[5/5] Rebuilding model state...")
    state = EloState.build_from_history()
    state.save()
    print(f"\nSync complete. State built at {state.built_at}")
    print(f"  {len(state.elo)} teams, {len(state.pitcher_rgs)} pitchers, "
          f"{len(state.batter_woba)} batters, season={state.current_season}")

    return state


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Sync MLB data and rebuild model")
    parser.add_argument("--season", type=int, default=None,
                        help="Season to sync (default: current year)")
    args = parser.parse_args()
    sync_season(args.season)
