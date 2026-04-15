# Deprecated MLB Surface

This directory contains archived research material that is not part of the
supported consolidated Elo serving path.

Default rule:

- Do not use files under `deprecated/` for routine MLB work
- Do not treat them as the source of truth for predictions, trading, or server
  behavior
- Only consult them when explicitly asked to recover or revisit an old
  experiment

Active MLB surface:

- `scripts/elo_consolidated.py`
- `scripts/elo_538_baseline.py`
- `src/mlb/server/`
- `src/mlb/polymarket/`
- `src/mlb/fetch_raw.py`
- `src/mlb/parse_raw.py`
- `tests/test_prediction_parity.py`
