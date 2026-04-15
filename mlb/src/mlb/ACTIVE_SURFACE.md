# Active Surface

Default to the consolidated Elo stack.

Active modules:

- `config.py`
- `fetch_raw.py`
- `parse_raw.py`
- `server/`
- `polymarket/`

Reference scripts:

- `../../scripts/elo_consolidated.py`
- `../../scripts/elo_538_baseline.py`

Not the default path:

- `game_predict.py`
- `walkforward.py`
- `generative/`
- `npmr.py`
- `skill.py`
- `player_skill.py`
- `player_skill_denoised.py`
- feature-engineering modules such as `pitch_*`, `platoon.py`,
  `statcast_features.py`, `stuff_model.py`, `xwoba_model.py`

Those modules are retained for historical research but should not be the first
place an agent starts unless the task explicitly targets them.
