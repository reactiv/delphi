"""Server settings persisted to JSON file."""
from __future__ import annotations

import json
from pathlib import Path

from trading.config import DATA_DIR

SETTINGS_PATH = DATA_DIR / "server_settings.json"

DEFAULTS = {
    "bet_size_usd": 5.0,
    "edge_threshold_pp": 5.0,
}


def _load() -> dict:
    if SETTINGS_PATH.exists():
        with open(SETTINGS_PATH) as f:
            return {**DEFAULTS, **json.load(f)}
    return dict(DEFAULTS)


def _save(settings: dict) -> None:
    SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(SETTINGS_PATH, "w") as f:
        json.dump(settings, f, indent=2)


def get() -> dict:
    return _load()


def update(changes: dict) -> dict:
    settings = _load()
    for k, v in changes.items():
        if k in DEFAULTS:
            settings[k] = type(DEFAULTS[k])(v)
    _save(settings)
    return settings
