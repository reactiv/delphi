#!/usr/bin/env bash
# Download all men's T20 data from Cricsheet.org (JSON format)
set -euo pipefail

RAW_DIR="$(cd "$(dirname "$0")/.." && pwd)/data/raw"
mkdir -p "$RAW_DIR"

BASE="https://cricsheet.org/downloads"

ZIPS=(
    t20s_male_json.zip      # T20 internationals
    ipl_male_json.zip       # Indian Premier League
    bbl_male_json.zip       # Big Bash League
    cpl_male_json.zip       # Caribbean Premier League
    hnd_male_json.zip       # The Hundred
    ntb_male_json.zip       # T20 Blast
    psl_male_json.zip       # Pakistan Super League
    sat_male_json.zip       # SA20
    mlc_male_json.zip       # Major League Cricket
    bpl_male_json.zip       # Bangladesh Premier League
    lpl_male_json.zip       # Lanka Premier League
    ssm_male_json.zip       # Super Smash
    ilt_male_json.zip       # ILT20
    it20s_male_json.zip     # IT20s
    sma_male_json.zip       # SMA
)

for zip in "${ZIPS[@]}"; do
    echo "Downloading $zip..."
    curl -sL "$BASE/$zip" -o "$RAW_DIR/$zip"
    echo "Extracting $zip..."
    unzip -qo "$RAW_DIR/$zip" -d "$RAW_DIR/"
    rm "$RAW_DIR/$zip"
done

echo "Done. JSON files in $RAW_DIR/"
echo "Total matches: $(find "$RAW_DIR" -name '*.json' | wc -l)"
