#!/bin/bash
set -euo pipefail

cd /Users/james/mlb

# Quick syntax check
uv run python -c "import mlb.walkforward" 2>&1

# Fixed train <2021, test 2021-2024, re_model only, actual lineups
OUTPUT=$(uv run python -c "
from mlb.walkforward import run_walkforward
run_walkforward([2021, 2022, 2023, 2024], actual_lineups=True,
                only_models={'re_model'}, fixed_train_cutoff=2021)
" 2>&1)

echo "$OUTPUT"

# Extract weighted mean metrics from results CSV
python3 -c "
import csv
rows = list(csv.DictReader(open('results_walkforward.csv')))
total_n = sum(int(r['n_test']) for r in rows)
auc = sum(float(r['auc']) * int(r['n_test']) for r in rows) / total_n
ll = sum(float(r['log_loss']) * int(r['n_test']) for r in rows) / total_n
print(f'METRIC auc={auc:.6f}')
print(f'METRIC log_loss={ll:.6f}')
# Per-season for diagnostics
for r in rows:
    print(f'  {r[\"test_season\"]}: AUC={float(r[\"auc\"]):.4f} LL={float(r[\"log_loss\"]):.4f} n={r[\"n_test\"]}')
"
