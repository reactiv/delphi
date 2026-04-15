"""Scrape historical MLB odds from OddsPortal for 2006-2024, one year at a time."""
import sys
import os
import pandas as pd
from fractions import Fraction
from mlb_odds_scraper import scrape_oddsportal_mlb

OUT_PATH = "/Users/james/mlb/data/historical_odds_scraped.csv"

def frac_to_decimal(frac_str):
    try:
        f = Fraction(frac_str)
        return float(f) + 1.0
    except Exception:
        return None

# Check if we have partial results to resume from
existing_years = set()
if os.path.exists(OUT_PATH):
    existing = pd.read_csv(OUT_PATH)
    # Extract years from date column
    existing_years = set(existing['date'].str[-4:].unique())
    print(f"Found existing data with years: {sorted(existing_years)}", flush=True)
    all_dfs = [existing]
else:
    all_dfs = []

for year in range(2006, 2025):
    if str(year) in existing_years:
        print(f"Skipping {year} — already scraped", flush=True)
        continue

    print(f"\n=== Scraping {year} ===", flush=True)
    try:
        data = scrape_oddsportal_mlb(year, include_future=False)
        print(f"  Got {len(data)} games for {year}", flush=True)
        if data:
            df = pd.DataFrame(data)
            df['away_odds_decimal'] = df['away_odds'].apply(frac_to_decimal)
            df['home_odds_decimal'] = df['home_odds'].apply(frac_to_decimal)
            df['away_implied_prob'] = 1.0 / df['away_odds_decimal']
            df['home_implied_prob'] = 1.0 / df['home_odds_decimal']
            all_dfs.append(df)

            # Save incrementally
            combined = pd.concat(all_dfs, ignore_index=True)
            combined.to_csv(OUT_PATH, index=False)
            print(f"  Saved cumulative {len(combined)} rows to {OUT_PATH}", flush=True)
    except Exception as e:
        print(f"  ERROR for {year}: {e}", flush=True)

# Final summary
if all_dfs:
    final = pd.read_csv(OUT_PATH)
    print(f"\n=== DONE ===", flush=True)
    print(f"Total rows: {len(final)}", flush=True)
    print(f"Columns: {list(final.columns)}", flush=True)
    print(f"Years: {sorted(final['date'].str[-4:].unique())}", flush=True)
    print(final.head(), flush=True)
    print(f"\nNull counts:\n{final.isnull().sum()}", flush=True)
