"""
Systematic MLB Market Mispricing Analysis
==========================================
Analyzes whether sportsbook closing odds systematically misprice certain teams,
whether that mispricing is persistent, and whether our model corrects for it.
"""

import pandas as pd
import numpy as np
from scipy import stats
from mlb import config

# ── Load data ──────────────────────────────────────────────────────────────────

games = pd.read_parquet(config.PARSED_DIR / "games.parquet")
games = games[games["season_type"] == "regular"].copy()

# Normalize team names
TEAM_RENAMES = {
    "Cleveland Indians": "Cleveland Guardians",
    "Athletics": "Oakland Athletics",
}
games["home_team_name"] = games["home_team_name"].replace(TEAM_RENAMES)
games["away_team_name"] = games["away_team_name"].replace(TEAM_RENAMES)

# Load predictions (all years)
preds_list = []
for yr in range(2021, 2026):
    try:
        df = pd.read_csv(f"/Users/james/mlb/predictions_{yr}.csv")
        preds_list.append(df)
    except FileNotFoundError:
        pass
preds = pd.concat(preds_list, ignore_index=True)

# Load odds
odds = pd.read_csv("/Users/james/mlb/sportsbook_odds_all.csv")
odds["date"] = pd.to_datetime(odds["date"])

# Merge games with predictions on game_id
gp = games.merge(preds[["game_id", "model_prob"]], on="game_id", how="inner")

# Merge with odds on date + home team
gp["game_date"] = pd.to_datetime(gp["game_date"])
odds_slim = odds[["date", "home_team_full", "away_team_full", "market_prob"]].rename(
    columns={"date": "game_date", "home_team_full": "home_team_name", "away_team_full": "away_team_name"}
)
# Merge on date + home + away to be precise
gp = gp.merge(odds_slim, on=["game_date", "home_team_name", "away_team_name"], how="inner")

print(f"Merged dataset: {len(gp)} games with model + market probs, seasons {gp['season'].min()}-{gp['season'].max()}")
print(f"Teams: {gp['home_team_name'].nunique()}")
print()

# Compute errors (positive = team wins more than predicted)
gp["market_error"] = gp["home_win"] - gp["market_prob"]
gp["model_error"] = gp["home_win"] - gp["model_prob"]

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 1. OVERALL HOME-TEAM MISPRICING BY MARKET
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

print("=" * 90)
print("1. OVERALL MARKET MISPRICING BY HOME TEAM (all seasons pooled)")
print("=" * 90)

home_stats = (
    gp.groupby("home_team_name")
    .agg(
        n=("market_error", "size"),
        mean_market_prob=("market_prob", "mean"),
        actual_win_rate=("home_win", "mean"),
        market_error=("market_error", "mean"),
        model_error=("model_error", "mean"),
        abs_market_error=("market_error", lambda x: np.abs(x).mean()),
        abs_model_error=("model_error", lambda x: np.abs(x).mean()),
    )
    .sort_values("market_error")
)
home_stats["market_error_pct"] = (home_stats["market_error"] * 100).round(1)
home_stats["model_error_pct"] = (home_stats["model_error"] * 100).round(1)

print(f"{'Team':<25} {'N':>4} {'MktP':>5} {'ActW%':>5} {'MktErr':>7} {'ModErr':>7}")
print("-" * 60)
for team, r in home_stats.iterrows():
    print(
        f"{team:<25} {r['n']:>4.0f} {r['mean_market_prob']:>5.1%} {r['actual_win_rate']:>5.1%} "
        f"{r['market_error_pct']:>+6.1f}% {r['model_error_pct']:>+6.1f}%"
    )
print()

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 2. SEASON-BY-SEASON BREAKDOWN FOR TOP MISPRICED TEAMS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

print("=" * 90)
print("2. SEASON-BY-SEASON MARKET ERROR FOR KEY TEAMS (home games)")
print("=" * 90)

key_teams = [
    "Washington Nationals", "Los Angeles Angels", "Chicago White Sox",
    "Oakland Athletics", "Minnesota Twins",
    "Colorado Rockies", "Seattle Mariners", "Philadelphia Phillies",
    "Cleveland Guardians", "Tampa Bay Rays",
]

for team in key_teams:
    subset = gp[gp["home_team_name"] == team]
    print(f"\n  {team}")
    print(f"  {'Season':<8} {'N':>4} {'MktProb':>7} {'ActW%':>6} {'MktErr':>7} {'ModErr':>7} {'Direction':<12}")
    print(f"  {'-'*60}")
    for season in sorted(subset["season"].unique()):
        ss = subset[subset["season"] == season]
        me = ss["market_error"].mean()
        moe = ss["model_error"].mean()
        direction = "OVER" if me < -0.01 else ("UNDER" if me > 0.01 else "~fair")
        print(
            f"  {season:<8} {len(ss):>4} {ss['market_prob'].mean():>7.1%} {ss['home_win'].mean():>6.1%} "
            f"{me*100:>+6.1f}% {moe*100:>+6.1f}% {direction}"
        )
    # Overall
    me = subset["market_error"].mean()
    moe = subset["model_error"].mean()
    print(f"  {'ALL':<8} {len(subset):>4} {subset['market_prob'].mean():>7.1%} {subset['home_win'].mean():>6.1%} "
          f"{me*100:>+6.1f}% {moe*100:>+6.1f}%")

    # Persistence: count seasons with same sign
    season_errors = subset.groupby("season")["market_error"].mean()
    same_sign = (season_errors > 0).sum() if me > 0 else (season_errors < 0).sum()
    total_seasons = len(season_errors)
    print(f"  Persistence: {same_sign}/{total_seasons} seasons with same-sign error")

print()

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 3. HOME vs AWAY MISPRICING
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

print("=" * 90)
print("3. HOME vs AWAY MISPRICING — is the bias venue-specific?")
print("=" * 90)
print("   (Away error computed from away team perspective: away_win - away_implied_prob)")
print()

# For away analysis, we look at games where the team is the away team
# market_prob is home team's probability, so away_implied = 1 - market_prob
# away_win = 1 - home_win

print(f"{'Team':<25} {'Home N':>6} {'HomeErr':>8} {'Away N':>6} {'AwayErr':>8} {'Diff':>6}")
print("-" * 65)

for team in key_teams:
    # Home games
    home_sub = gp[gp["home_team_name"] == team]
    home_err = home_sub["market_error"].mean() if len(home_sub) > 0 else np.nan

    # Away games
    away_sub = gp[gp["away_team_name"] == team]
    # From away team perspective: actual away win rate vs implied away win prob
    away_actual = 1 - away_sub["home_win"]
    away_implied = 1 - away_sub["market_prob"]
    away_err = (away_actual - away_implied).mean() if len(away_sub) > 0 else np.nan

    diff = home_err - away_err if not (np.isnan(home_err) or np.isnan(away_err)) else np.nan
    print(
        f"{team:<25} {len(home_sub):>6} {home_err*100:>+7.1f}% {len(away_sub):>6} {away_err*100:>+7.1f}% "
        f"{diff*100:>+5.1f}%"
    )

print()
print("  Positive 'Diff' = bias is stronger at home than away (venue-specific component)")
print()

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 4. DOES OUR MODEL CORRECT THE MISPRICING?
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

print("=" * 90)
print("4. MODEL vs MARKET ERROR COMPARISON (home games of mispriced teams)")
print("=" * 90)
print("   MAE = mean absolute error; lower is better")
print("   Bias = mean signed error; closer to 0 is better")
print()

print(f"{'Team':<25} {'N':>4} {'MktBias':>8} {'ModBias':>8} {'MktMAE':>7} {'ModMAE':>7} {'MAE Δ':>7} {'Corrects?':<10}")
print("-" * 80)

for team in key_teams:
    sub = gp[gp["home_team_name"] == team]
    mkt_bias = sub["market_error"].mean()
    mod_bias = sub["model_error"].mean()
    mkt_mae = sub["market_error"].abs().mean()
    mod_mae = sub["model_error"].abs().mean()
    mae_delta = mod_mae - mkt_mae
    # Does model reduce the bias?
    corrects = abs(mod_bias) < abs(mkt_bias)
    print(
        f"{team:<25} {len(sub):>4} {mkt_bias*100:>+7.1f}% {mod_bias*100:>+7.1f}% "
        f"{mkt_mae*100:>6.1f}% {mod_mae*100:>6.1f}% {mae_delta*100:>+6.1f}% "
        f"{'YES' if corrects else 'no':>9}"
    )

print()

# Detailed: how much does our model move toward reality on these teams?
print("  Correction ratio = 1 - |model_bias| / |market_bias|  (1.0 = fully corrected, 0 = no correction)")
print()
for team in key_teams:
    sub = gp[gp["home_team_name"] == team]
    mkt_bias = sub["market_error"].mean()
    mod_bias = sub["model_error"].mean()
    if abs(mkt_bias) > 0.001:
        correction = 1 - abs(mod_bias) / abs(mkt_bias)
        print(f"  {team:<25} correction ratio: {correction:>+.2f}  (market bias {mkt_bias*100:+.1f}% -> model bias {mod_bias*100:+.1f}%)")
    else:
        print(f"  {team:<25} no significant market bias")

print()

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 5. CONDITIONAL ANALYSIS: WHEN MODEL DISAGREES WITH MARKET
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

print("=" * 90)
print("5. CONDITIONAL: WHEN MODEL DISAGREES WITH MARKET ON KEY TEAMS")
print("=" * 90)
print("   'Disagree' = model and market differ by >2 percentage points")
print("   For overestimated teams: model says home team is WEAKER than market thinks")
print("   For underestimated teams: model says home team is STRONGER than market thinks")
print()

THRESHOLD = 0.02  # 2 percentage points

overestimated = ["Washington Nationals", "Los Angeles Angels", "Chicago White Sox", "Oakland Athletics", "Minnesota Twins"]
underestimated = ["Colorado Rockies", "Seattle Mariners", "Philadelphia Phillies", "Cleveland Guardians", "Tampa Bay Rays"]

print(f"{'Team':<25} {'Type':<6} {'N_disagree':>10} {'ModelRight':>10} {'MktRight':>9} {'Mod W%':>7}")
print("-" * 75)

for team in key_teams:
    sub = gp[gp["home_team_name"] == team].copy()
    sub["model_side"] = (sub["model_prob"] > 0.5).astype(int)
    sub["market_side"] = (sub["market_prob"] > 0.5).astype(int)

    if team in overestimated:
        # Model correctly says lower -> model_prob < market_prob by threshold
        disagree = sub[sub["market_prob"] - sub["model_prob"] > THRESHOLD]
        ttype = "OVER"
    else:
        # Model correctly says higher -> model_prob > market_prob by threshold
        disagree = sub[sub["model_prob"] - sub["market_prob"] > THRESHOLD]
        ttype = "UNDER"

    if len(disagree) > 0:
        # For overestimated: model says home loses more, so "model right" = home actually loses
        if team in overestimated:
            model_right = (disagree["home_win"] == 0).sum()
            market_right = (disagree["home_win"] == 1).sum()
        else:
            model_right = (disagree["home_win"] == 1).sum()
            market_right = (disagree["home_win"] == 0).sum()

        mod_pct = model_right / len(disagree)
        print(
            f"{team:<25} {ttype:<6} {len(disagree):>10} {model_right:>10} {market_right:>9} {mod_pct:>7.1%}"
        )
    else:
        print(f"{team:<25} {ttype:<6} {'(no disagreements)':>35}")

print()

# More nuanced: compare calibration when model disagrees
print("  Calibration when model disagrees (mean probability vs actual win rate):")
print(f"  {'Team':<25} {'N':>4} {'MktProb':>7} {'ModProb':>7} {'ActW%':>6} {'MktErr':>7} {'ModErr':>7} {'Winner':<7}")
print(f"  {'-'*70}")

for team in key_teams:
    sub = gp[gp["home_team_name"] == team].copy()
    diff = sub["model_prob"] - sub["market_prob"]

    if team in overestimated:
        disagree = sub[sub["market_prob"] - sub["model_prob"] > THRESHOLD]
    else:
        disagree = sub[sub["model_prob"] - sub["market_prob"] > THRESHOLD]

    if len(disagree) > 5:
        mp = disagree["market_prob"].mean()
        modp = disagree["model_prob"].mean()
        aw = disagree["home_win"].mean()
        me = abs(aw - mp)
        moe = abs(aw - modp)
        winner = "MODEL" if moe < me else "MARKET"
        print(
            f"  {team:<25} {len(disagree):>4} {mp:>7.1%} {modp:>7.1%} {aw:>6.1%} "
            f"{me*100:>6.1f}% {moe*100:>6.1f}% {winner:<7}"
        )

print()

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 6. STATISTICAL SIGNIFICANCE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

print("=" * 90)
print("6. STATISTICAL SIGNIFICANCE OF MARKET MISPRICING")
print("=" * 90)
print("   H0: market_error = 0 (market is calibrated for this team at home)")
print("   One-sample t-test on (home_win - market_prob) per game")
print()

print(f"{'Team':<25} {'N':>4} {'MeanErr':>8} {'StdErr':>7} {'95% CI':>18} {'t-stat':>7} {'p-val':>8} {'Sig?':>5}")
print("-" * 85)

for team in sorted(gp["home_team_name"].unique()):
    sub = gp[gp["home_team_name"] == team]
    errors = sub["market_error"].dropna()
    n = len(errors)
    mean_err = errors.mean()
    se = errors.std() / np.sqrt(n)
    ci_lo = mean_err - 1.96 * se
    ci_hi = mean_err + 1.96 * se
    t_stat, p_val = stats.ttest_1samp(errors.values.astype(float), 0)
    sig = "**" if p_val < 0.05 else ("*" if p_val < 0.10 else "")
    ci_str = f"[{ci_lo*100:+.1f}%, {ci_hi*100:+.1f}%]"
    print(
        f"{team:<25} {n:>4} {mean_err*100:>+7.1f}% {se*100:>6.2f}% {ci_str:>18} {t_stat:>7.2f} {p_val:>8.4f} {sig:>5}"
    )

print()
print("  ** = p < 0.05, * = p < 0.10")
print()

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 7. FEATURE ANALYSIS — WHAT EXPLAINS THE MISPRICING?
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

print("=" * 90)
print("7. POTENTIAL EXPLANATIONS FOR MISPRICING")
print("=" * 90)

# 7a. Park factor proxy: home-field advantage by venue
print()
print("7a. ACTUAL HOME-FIELD ADVANTAGE BY TEAM (all games in dataset)")
print("    HFA = home_win% - 0.500; market's implied HFA = market_prob - away_market_prob")
print()

# Compute actual HFA for each team
all_home = gp.groupby("home_team_name").agg(
    home_games=("home_win", "size"),
    home_wins=("home_win", "sum"),
    mean_market_home=("market_prob", "mean"),
).reset_index()
all_home["actual_home_wp"] = all_home["home_wins"] / all_home["home_games"]
all_home["actual_hfa"] = all_home["actual_home_wp"] - 0.5

# Get away record too
away_records = gp.groupby("away_team_name").agg(
    away_games=("home_win", "size"),
    away_losses=("home_win", "sum"),  # home_win=1 means away team lost
).reset_index()
away_records["away_wins"] = away_records["away_games"] - away_records["away_losses"]
away_records["away_wp"] = away_records["away_wins"] / away_records["away_games"]
away_records.rename(columns={"away_team_name": "home_team_name"}, inplace=True)

hfa = all_home.merge(away_records[["home_team_name", "away_wp", "away_games"]], on="home_team_name")
hfa["home_away_split"] = hfa["actual_home_wp"] - hfa["away_wp"]
hfa = hfa.sort_values("home_away_split", ascending=False)

print(f"{'Team':<25} {'HomeW%':>6} {'AwayW%':>6} {'Split':>6} {'MktHomeP':>8} {'ActHFA':>7}")
print("-" * 60)
for _, r in hfa.iterrows():
    marker = " <--" if r["home_team_name"] in key_teams else ""
    print(
        f"{r['home_team_name']:<25} {r['actual_home_wp']:>6.1%} {r['away_wp']:>6.1%} "
        f"{r['home_away_split']:>+5.1%} {r['mean_market_home']:>8.1%} {r['actual_hfa']:>+6.1%}{marker}"
    )

print()

# 7b. Venue analysis for specific teams
print("7b. VENUE-SPECIFIC PATTERNS")
print()

# Colorado at Coors
coors = gp[(gp["home_team_name"] == "Colorado Rockies")]
print(f"  Colorado Rockies at home (Coors Field):")
print(f"    Games: {len(coors)}, Win%: {coors['home_win'].mean():.1%}, "
      f"Market implied: {coors['market_prob'].mean():.1%}, "
      f"Model implied: {coors['model_prob'].mean():.1%}")
print(f"    Market error: {coors['market_error'].mean()*100:+.1f}%, "
      f"Model error: {coors['model_error'].mean()*100:+.1f}%")
print()

# Check if market assigns atypically low home prob to Colorado
print("  Average market home probability by team (ordered):")
avg_mkt = gp.groupby("home_team_name")["market_prob"].mean().sort_values()
for team, val in avg_mkt.items():
    marker = " <--" if team in key_teams else ""
    print(f"    {team:<25} {val:.1%}{marker}")

print()

# 7c. Strength of schedule / team quality interaction
print("7c. TEAM QUALITY vs MISPRICING")
print("    Do bad teams get overestimated at home? Do good teams get underestimated?")
print()

# Overall win percentage
total_wp = gp.groupby("home_team_name").apply(
    lambda x: pd.Series({
        "total_games": len(x) + len(gp[gp["away_team_name"] == x.name]),
        "home_wp": x["home_win"].mean(),
    })
).reset_index()

# Also compute overall W% using both home and away
team_records = []
for team in gp["home_team_name"].unique():
    home_g = gp[gp["home_team_name"] == team]
    away_g = gp[gp["away_team_name"] == team]
    total_w = home_g["home_win"].sum() + (1 - away_g["home_win"]).sum()
    total_g = len(home_g) + len(away_g)
    team_records.append({"team": team, "overall_wp": total_w / total_g, "total_games": total_g})

team_wp = pd.DataFrame(team_records).sort_values("overall_wp")

# Merge with market error
team_wp = team_wp.merge(
    home_stats[["market_error"]].rename(columns={"market_error": "home_market_error"}),
    left_on="team", right_index=True
)

print(f"{'Team':<25} {'W%':>5} {'HomeMktErr':>10}")
print("-" * 45)
for _, r in team_wp.sort_values("overall_wp").iterrows():
    marker = " <--" if r["team"] in key_teams else ""
    print(f"{r['team']:<25} {r['overall_wp']:>5.1%} {r['home_market_error']*100:>+9.1f}%{marker}")

# Correlation
corr, pval = stats.pearsonr(team_wp["overall_wp"], team_wp["home_market_error"])
print(f"\n  Correlation(overall_wp, home_market_error): r={corr:.3f}, p={pval:.4f}")
print()

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 8. SUMMARY
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

print("=" * 90)
print("8. SUMMARY")
print("=" * 90)
print()

# Count how many teams have significant mispricing
sig_count = 0
for team in gp["home_team_name"].unique():
    errors = gp[gp["home_team_name"] == team]["market_error"].dropna()
    _, p = stats.ttest_1samp(errors.values.astype(float), 0)
    if p < 0.05:
        sig_count += 1

print(f"  Teams with statistically significant (p<0.05) home mispricing: {sig_count}/30")
print()

# Model correction summary
corrected = 0
for team in key_teams:
    sub = gp[gp["home_team_name"] == team]
    if abs(sub["model_error"].mean()) < abs(sub["market_error"].mean()):
        corrected += 1
print(f"  Of 10 most mispriced teams, our model reduces bias on: {corrected}/10")
print()

# Average correction
corrections = []
for team in key_teams:
    sub = gp[gp["home_team_name"] == team]
    mkt = abs(sub["market_error"].mean())
    mod = abs(sub["model_error"].mean())
    if mkt > 0.001:
        corrections.append(1 - mod / mkt)
print(f"  Average correction ratio on these 10 teams: {np.mean(corrections):.2f}")
print(f"  (1.0 = fully corrected, 0.0 = no correction, negative = made it worse)")
print()

# Overall model vs market Brier score
mkt_brier = ((gp["home_win"] - gp["market_prob"]) ** 2).mean()
mod_brier = ((gp["home_win"] - gp["model_prob"]) ** 2).mean()
print(f"  Overall Brier score: Market={mkt_brier:.5f}, Model={mod_brier:.5f}, Delta={mod_brier-mkt_brier:+.5f}")
print(f"  (negative delta = model is better calibrated)")
print()
