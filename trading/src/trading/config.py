"""Shared configuration for the multi-sport trading platform."""
from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"

# Sport repo paths (overridable via env)
MLB_ROOT = Path(os.environ.get("MLB_ROOT", Path.home() / "delphi" / "mlb"))
CRICKET_ROOT = Path(os.environ.get("CRICKET_ROOT", Path.home() / "delphi" / "cricket"))

# Active sports (order determines nav order)
ACTIVE_SPORTS = ["mlb", "cricket"]

# Frontend CORS origin (dev server)
FRONTEND_ORIGIN = os.environ.get("FRONTEND_ORIGIN", "http://localhost:5173")
