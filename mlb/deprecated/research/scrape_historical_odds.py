"""Scrape historical MLB odds from OddsPortal via mlb-odds-scraper."""
import pandas as pd
from mlb_odds_scraper import scrape_oddsportal_mlb_years
from fractions import Fraction

def fractional_to_american(frac_str):
    """Convert fractional odds (e.g. '19/20') to American odds."""
    if not frac_str or frac_str == '-' or pd.isna(frac_str):
        return None
    try:
        f = Fraction(frac_str)
        decimal = float(f) + 1.0
        if decimal >= 2.0:
            return round((decimal - 1) * 100)
        else:
            return round(-100 / (decimal - 1))
    except (ValueError, ZeroDivisionError):
        return None

def fractional_to_implied_prob(frac_str):
    """Convert fractional odds to implied probability."""
    if not frac_str or frac_str == '-' or pd.isna(frac_str):
        return None
    try:
        f = Fraction(frac_str)
        decimal = float(f) + 1.0
        return 1.0 / decimal
    except (ValueError, ZeroDivisionError):
        return None

# Scrape 2010-2025
print("Starting scrape for 2010-2025...")
df = scrape_oddsportal_mlb_years(start_year=2010, end_year=2026, include_future=False)

print(f"\nRaw data: {len(df)} games")
print(f"Columns: {list(df.columns)}")
print(df.head())

# Convert odds
df['home_odds_american'] = df['home_odds'].apply(fractional_to_american)
df['away_odds_american'] = df['away_odds'].apply(fractional_to_american)
df['home_implied_prob'] = df['home_odds'].apply(fractional_to_implied_prob)
df['away_implied_prob'] = df['away_odds'].apply(fractional_to_implied_prob)

# Save
df.to_csv('/Users/james/mlb/data/historical_odds_scraped.csv', index=False)
print(f"\nSaved {len(df)} games to data/historical_odds_scraped.csv")
print(f"Years covered: {df['date'].str[-4:].unique()}")
print(f"\nSample with converted odds:")
print(df[['date', 'home_team', 'away_team', 'home_odds_american', 'away_odds_american', 'home_implied_prob']].head(10))
