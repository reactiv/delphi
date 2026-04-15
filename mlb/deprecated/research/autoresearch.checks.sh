#!/bin/bash
set -euo pipefail
cd /Users/james/mlb
uv run pytest tests/ -x -q 2>&1 | tail -20
