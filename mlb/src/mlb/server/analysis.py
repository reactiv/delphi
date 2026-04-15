"""Error analysis: compute and cache model vs market performance metrics."""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from mlb import config
from mlb.polymarket import db as poly_db

logger = logging.getLogger(__name__)

# Reuse abbreviation mapping from error_analysis.py
ABBR_MAP = {"WAS": "WSH", "AZ": "ARI", "ATH": "OAK"}

PREDICTION_CSVS = {
    yr: config.PROJECT_ROOT / f"predictions_{yr}.csv"
    for yr in range(2021, 2026)
}

CACHE_DIR = config.DATA_DIR / "analysis_cache"
ODDS_PATH = config.PROJECT_ROOT / "sportsbook_odds_all.csv"


def _scrape_missing_odds(games: pd.DataFrame) -> None:
    """Scrape SBR odds for any dates with completed games but no odds data."""
    # Find dates with completed games
    completed = games[
        (games["season_type"] == "regular")
        & games["home_win"].notna()
        & (games["season"] >= 2026)
    ]
    if completed.empty:
        return

    game_dates = set(
        pd.to_datetime(completed["game_date"]).dt.strftime("%Y-%m-%d")
    )

    # Find dates already in odds file
    if ODDS_PATH.exists():
        odds = pd.read_csv(ODDS_PATH)
        existing_dates = set(odds["date"].astype(str))
    else:
        existing_dates = set()

    # Don't scrape today — games may not be final yet
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    missing = sorted(game_dates - existing_dates - {today})

    if not missing:
        return

    logger.info("Scraping SBR odds for %d missing dates: %s", len(missing), missing)

    # Import scraper
    scripts_dir = str(config.PROJECT_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from scrape_sbr_odds import scrape_range

    df = scrape_range(missing[0], missing[-1])
    if df.empty:
        return

    # Append to master file
    if ODDS_PATH.exists():
        existing = pd.read_csv(ODDS_PATH)
        new_dates = set(df["date"])
        existing = existing[~existing["date"].isin(new_dates)]
        combined = pd.concat([existing, df], ignore_index=True)
        combined.to_csv(ODDS_PATH, index=False)
        logger.info("Appended %d games to %s", len(df), ODDS_PATH)
    else:
        df.to_csv(ODDS_PATH, index=False)
        logger.info("Created %s with %d games", ODDS_PATH, len(df))


def _cache_path(season: int) -> Path:
    return CACHE_DIR / f"analysis_{season}.parquet"


def _meta_path(season: int) -> Path:
    return CACHE_DIR / f"analysis_{season}.json"


def _load_games() -> pd.DataFrame:
    games = pd.read_parquet(config.PARSED_DIR / "games.parquet")
    games["game_date"] = pd.to_datetime(games["game_date"])
    return games


def _load_odds() -> pd.DataFrame:
    if not ODDS_PATH.exists():
        return pd.DataFrame()
    odds = pd.read_csv(ODDS_PATH)
    odds["date"] = pd.to_datetime(odds["date"])
    odds["home_abbr"] = odds["home_abbr"].replace(ABBR_MAP)
    odds["away_abbr"] = odds["away_abbr"].replace(ABBR_MAP)
    return odds


def _load_predictions_csv(season: int, games: pd.DataFrame) -> pd.DataFrame | None:
    """Load pre-computed prediction CSV and join with game metadata."""
    path = PREDICTION_CSVS.get(season)
    if not path or not path.exists():
        return None
    pred = pd.read_csv(path)
    # Use model_prob (Platt-calibrated) as the primary prediction
    if "model_prob" in pred.columns and pred["model_prob"].notna().any():
        pred["elo_prob"] = pred["model_prob"]

    # Join with games for team abbrs, date, etc.
    # Drop home_win from games since pred CSV already has it
    cols = ["game_id", "game_date", "season", "season_type",
            "home_team_abbr", "away_team_abbr", "venue"]
    merged = pred.merge(games[cols], on="game_id", how="inner")
    return merged


def _run_elo_for_season(season: int, games: pd.DataFrame) -> pd.DataFrame:
    """Run the full consolidated Elo model and extract predictions for a season."""
    # Add scripts/ to path for imports
    scripts_dir = str(config.PROJECT_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)

    from elo_538_baseline import compute_sp_game_scores, compute_bullpen_features, run_elo_538
    from elo_consolidated import (
        run_elo_consolidated, compute_sp_outs, compute_pitcher_handedness,
        extract_starting_lineups, precompute_lineup_overlays, compute_venue_offsets,
        compute_missing_regulars, compute_sp_career_starts,
        apply_platt_walkforward, MISSING_REG_COEFF, SP_MIN_STARTS,
    )

    pa_files = sorted(config.PARSED_DIR.glob("plate_appearances_*.parquet"))
    pa = pd.concat([pd.read_parquet(f) for f in pa_files], ignore_index=True)

    g = games.copy()
    g = compute_sp_game_scores(g, pa)
    g = compute_bullpen_features(g, pa)
    sp_outs_map = compute_sp_outs(g, pa)
    pitcher_hand = compute_pitcher_handedness(pa)
    lineups = extract_starting_lineups(pa)
    lineup_overlays = precompute_lineup_overlays(g, lineups, pa)

    games_basic = run_elo_538(g.copy(), use_sp=True, use_bullpen=True)
    games_v = g.merge(games_basic[["game_id", "elo_prob"]], on="game_id", how="left")
    venue_offsets = compute_venue_offsets(games_v, prior_n=150)
    missing_reg = compute_missing_regulars(g, lineups)
    sp_career = compute_sp_career_starts(g)

    result = run_elo_consolidated(
        g,
        pitcher_hand=pitcher_hand,
        sp_outs_map=sp_outs_map,
        venue_offsets=venue_offsets,
        lineup_overlays=lineup_overlays,
        missing_regulars=missing_reg,
        sp_career=sp_career,
        credit_split=1.0, hand_weight=0.20,
        ip_weight_rgs=True, use_venue=True,
        lineup_coeff=2.0,
        missing_reg_coeff=MISSING_REG_COEFF,
        sp_min_starts=SP_MIN_STARTS,
    )
    result = apply_platt_walkforward(result, "elo_prob", "elo_prob_cal")

    # Filter to requested season
    mask = (
        (result["season"] == season)
        & (result["season_type"] == "regular")
        & result["home_win"].notna()
    )
    out = result.loc[mask].copy()
    # Use calibrated prob as elo_prob
    if "elo_prob_cal" in out.columns:
        out["elo_prob"] = out["elo_prob_cal"]
    return out


def _join_odds(df: pd.DataFrame, odds: pd.DataFrame) -> pd.DataFrame:
    """Join predictions with sportsbook closing odds."""
    if odds.empty:
        df["market_prob"] = np.nan
        return df

    # If market_prob already exists from prediction CSV, keep it
    has_market = "market_prob" in df.columns and df["market_prob"].notna().any()

    merged = df.merge(
        odds[["date", "home_abbr", "away_abbr", "market_prob"]].rename(
            columns={"market_prob": "odds_market_prob"}
        ),
        left_on=["game_date", "home_team_abbr", "away_team_abbr"],
        right_on=["date", "home_abbr", "away_abbr"],
        how="left",
    )

    # Prefer odds-joined market_prob; fall back to CSV's market_prob
    if has_market:
        merged["market_prob"] = merged["odds_market_prob"].fillna(merged["market_prob"])
    else:
        merged["market_prob"] = merged["odds_market_prob"]

    # Drop join columns
    merged.drop(columns=["date", "home_abbr", "away_abbr", "odds_market_prob"],
                errors="ignore", inplace=True)
    return merged


def _compute_team_table(df: pd.DataFrame) -> list[dict]:
    """Per-team error metrics for model and market."""
    rows = []
    all_teams = sorted(set(df["home_team_abbr"]) | set(df["away_team_abbr"]))
    has_market = df["market_prob"].notna().any()

    for team in all_teams:
        home = df[df["home_team_abbr"] == team]
        away = df[df["away_team_abbr"] == team]

        model_probs = np.concatenate([home["elo_prob"].values, 1 - away["elo_prob"].values])
        wins = np.concatenate([home["home_win"].values, 1 - away["home_win"].values])

        n = len(model_probs)
        if n < 5:
            continue

        actual_wr = float(wins.mean())
        model_pred = float(model_probs.mean())
        model_err = model_pred - actual_wr

        row = {
            "team": team,
            "n": n,
            "actual_wr": round(actual_wr, 3),
            "model_pred": round(model_pred, 3),
            "model_err": round(model_err, 3),
        }

        if has_market:
            mkt_home = home["market_prob"].dropna()
            mkt_away = away["market_prob"].dropna()
            if len(mkt_home) + len(mkt_away) > 0:
                market_probs = np.concatenate([mkt_home.values, 1 - mkt_away.values])
                market_wins = np.concatenate([
                    home.loc[mkt_home.index, "home_win"].values,
                    1 - away.loc[mkt_away.index, "home_win"].values,
                ])
                mkt_pred = float(market_probs.mean())
                mkt_err = mkt_pred - float(market_wins.mean())
                row["market_pred"] = round(mkt_pred, 3)
                row["market_err"] = round(mkt_err, 3)
                row["model_vs_market"] = round(model_err - mkt_err, 3)

        rows.append(row)

    rows.sort(key=lambda r: r.get("model_vs_market", r["model_err"]))
    return rows


def _compute_calibration(df: pd.DataFrame, n_bins: int = 10) -> list[dict]:
    """Calibration by probability bucket."""
    has_market = df["market_prob"].notna().any()
    df = df.copy()
    df["bin"] = pd.cut(df["elo_prob"], bins=n_bins, labels=False)
    rows = []
    for b, grp in df.groupby("bin"):
        row = {
            "bin": int(b),
            "model_pred": round(float(grp["elo_prob"].mean()), 3),
            "actual": round(float(grp["home_win"].mean()), 3),
            "model_gap": round(float(grp["elo_prob"].mean() - grp["home_win"].mean()), 3),
            "n": len(grp),
        }
        if has_market:
            mkt = grp["market_prob"].dropna()
            if len(mkt) > 0:
                row["market_pred"] = round(float(mkt.mean()), 3)
                row["market_gap"] = round(float(mkt.mean() - grp.loc[mkt.index, "home_win"].mean()), 3)
        rows.append(row)
    return rows


def _compute_summary(df: pd.DataFrame) -> dict:
    """Overall AUC, LL, Brier for model and market."""
    y = df["home_win"].values
    p_model = df["elo_prob"].clip(0.01, 0.99).values

    summary = {
        "n_games": len(df),
        "model_auc": round(float(roc_auc_score(y, p_model)), 4),
        "model_ll": round(float(log_loss(y, p_model)), 4),
        "model_brier": round(float(((p_model - y) ** 2).mean()), 4),
    }

    mkt = df[df["market_prob"].notna()]
    if len(mkt) > 50:
        y_mkt = mkt["home_win"].values
        p_mkt = mkt["market_prob"].clip(0.01, 0.99).values
        summary["market_auc"] = round(float(roc_auc_score(y_mkt, p_mkt)), 4)
        summary["market_ll"] = round(float(log_loss(y_mkt, p_mkt)), 4)
        summary["market_brier"] = round(float(((p_mkt - y_mkt) ** 2).mean()), 4)
        summary["n_with_odds"] = len(mkt)

    return summary


def _recent_games(df: pd.DataFrame, n: int = 30) -> list[dict]:
    """Most recent completed games with predictions."""
    recent = df.nlargest(n, "game_date")
    rows = []
    for _, r in recent.iterrows():
        row = {
            "date": str(r["game_date"])[:10],
            "home": r["home_team_abbr"],
            "away": r["away_team_abbr"],
            "model_prob": round(float(r["elo_prob"]), 3),
            "home_win": int(r["home_win"]),
            "model_err": round(float(r["elo_prob"] - r["home_win"]), 3),
        }
        if pd.notna(r.get("market_prob")):
            row["market_prob"] = round(float(r["market_prob"]), 3)
            row["market_err"] = round(float(r["market_prob"] - r["home_win"]), 3)
        rows.append(row)
    return rows


def _compute_clv(games: pd.DataFrame, odds: pd.DataFrame, season: int) -> dict:
    """Compute CLV for actual trades placed, comparing fill price to closing odds."""
    try:
        trades = poly_db.get_trades(limit=10000)
    except Exception:
        return {"trades": [], "summary": {}}

    # Only filled/settled trades with a fill price
    trades = [
        t for t in trades
        if t.get("status") in ("filled", "settled")
        and t.get("poly_fill_price") is not None
        and t.get("game_id") is not None
    ]
    if not trades:
        return {"trades": [], "summary": {}}

    # Build game_id → closing sportsbook prob (home) lookup
    # Join games with odds to get closing lines
    if odds.empty:
        return {"trades": [], "summary": {}}

    g = games[["game_id", "game_date", "season", "home_team_abbr", "away_team_abbr"]].copy()
    g["game_date"] = pd.to_datetime(g["game_date"])
    merged = g.merge(
        odds[["date", "home_abbr", "away_abbr", "market_prob"]],
        left_on=["game_date", "home_team_abbr", "away_team_abbr"],
        right_on=["date", "home_abbr", "away_abbr"],
        how="inner",
    )
    closing_probs = dict(zip(merged["game_id"], merged["market_prob"]))

    # Filter trades to selected season
    game_seasons = dict(zip(g["game_id"], g["season"]))

    rows = []
    for t in trades:
        gid = t["game_id"]
        if game_seasons.get(gid) != season:
            continue
        if gid not in closing_probs:
            continue

        closing_home = closing_probs[gid]
        team_side = t.get("team_side", "")
        fill_price = t["poly_fill_price"]

        # fill_price = prob of backed team winning (token price)
        if team_side == "home":
            closing_team_prob = closing_home
        elif team_side == "away":
            closing_team_prob = 1.0 - closing_home
        else:
            continue

        clv = closing_team_prob - fill_price

        # Game metadata
        game_row = g[g["game_id"] == gid]
        if game_row.empty:
            continue
        game_row = game_row.iloc[0]

        rows.append({
            "date": str(game_row["game_date"])[:10],
            "home": game_row["home_team_abbr"],
            "away": game_row["away_team_abbr"],
            "team_side": team_side,
            "fill_price": round(fill_price, 3),
            "closing_prob": round(closing_team_prob, 3),
            "clv": round(clv, 4),
            "clv_pp": round(clv * 100, 1),
            "model_prob": round(t.get("model_prob", 0), 3),
            "book_prob": round(t.get("book_prob", 0), 3),
            "edge_pp": round(t.get("edge_pp", 0), 1),
            "size_usd": round(t.get("poly_cost_usd", 0) or t.get("size_usd", 0), 2),
            "status": t.get("status", ""),
            "settle_price": t.get("settle_price"),
            "realized_pnl": t.get("realized_pnl"),
        })

    if not rows:
        return {"trades": [], "summary": {}}

    clvs = [r["clv"] for r in rows]
    sizes = [r["size_usd"] for r in rows]
    total_size = sum(sizes)
    weighted_clv = sum(c * s for c, s in zip(clvs, sizes)) / total_size if total_size > 0 else 0

    n_positive = sum(1 for c in clvs if c > 0)
    summary = {
        "n_trades": len(rows),
        "avg_clv_pp": round(float(np.mean(clvs)) * 100, 1),
        "weighted_clv_pp": round(weighted_clv * 100, 1),
        "median_clv_pp": round(float(np.median(clvs)) * 100, 1),
        "pct_positive": round(n_positive / len(rows) * 100, 0),
        "total_size": round(total_size, 2),
    }

    # Sort by date descending
    rows.sort(key=lambda r: r["date"], reverse=True)

    return {"trades": rows, "summary": summary}


def get_available_seasons() -> list[int]:
    """Return seasons that have prediction data or completed games."""
    games = _load_games()
    completed = games[
        (games["season_type"] == "regular") & games["home_win"].notna()
    ]
    all_seasons = set(int(s) for s in completed["season"].unique() if s >= 2021)
    return sorted(all_seasons)


def build_analysis(season: int | None = None, force: bool = False) -> dict:
    """Build error analysis for a season. Uses cache if available."""
    games = _load_games()

    if season is None:
        season = int(games["season"].max())

    # On rebuild, scrape any missing odds dates first
    if force:
        try:
            _scrape_missing_odds(games)
        except Exception as exc:
            logger.warning("Failed to scrape missing odds: %s", exc)

    # Check cache
    cache = _cache_path(season)
    meta = _meta_path(season)
    # CLV is always computed live from trade DB (not cached)
    odds = _load_odds()
    clv = _compute_clv(games, odds, season)

    if not force and cache.exists() and meta.exists():
        try:
            meta_data = json.loads(meta.read_text())
            df = pd.read_parquet(cache)
            df["game_date"] = pd.to_datetime(df["game_date"])
            has_market = df["market_prob"].notna().any() if "market_prob" in df.columns else False
            return {
                "season": season,
                "cached": True,
                "built_at": meta_data.get("built_at", ""),
                "has_market": has_market,
                "summary": _compute_summary(df),
                "per_team": _compute_team_table(df),
                "calibration": _compute_calibration(df),
                "games": _recent_games(df),
                "clv": clv,
                "available_seasons": get_available_seasons(),
            }
        except Exception:
            pass  # Cache corrupt, rebuild

    # Build fresh — odds already loaded above for CLV

    # Try prediction CSV first (fast path)
    pred_df = _load_predictions_csv(season, games)
    if pred_df is not None:
        df = _join_odds(pred_df, odds)
    else:
        # Run full Elo model (slow path, ~30s)
        df = _run_elo_for_season(season, games)
        df = _join_odds(df, odds)

    # Filter to regular season completed games
    df = df[
        (df["season_type"] == "regular")
        & df["home_win"].notna()
        & df["elo_prob"].notna()
    ].copy()

    if len(df) < 10:
        return {
            "season": season,
            "cached": False,
            "has_market": False,
            "error": f"Not enough completed games for {season} ({len(df)} found)",
            "summary": {},
            "per_team": [],
            "calibration": [],
            "games": [],
            "clv": clv,
            "available_seasons": get_available_seasons(),
        }

    # Save cache
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    from datetime import datetime, timezone
    built_at = datetime.now(timezone.utc).isoformat()
    meta.write_text(json.dumps({"season": season, "built_at": built_at}))

    per_team = _compute_team_table(df)
    calibration = _compute_calibration(df)
    has_market = df["market_prob"].notna().any()

    return {
        "season": season,
        "cached": False,
        "built_at": built_at,
        "has_market": has_market,
        "summary": _compute_summary(df),
        "per_team": per_team,
        "calibration": calibration,
        "games": _recent_games(df),
        "clv": clv,
        "available_seasons": get_available_seasons(),
    }
