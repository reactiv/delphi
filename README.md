# Delphi Monorepo

This repository now hosts the `trading`, `mlb`, and `cricket` codebases in a
single git repo.

## Layout

- `trading/`: multi-sport trading and execution app
- `mlb/`: MLB modelling, prediction, and server code
- `cricket/`: cricket data, features, and experiments

Each project keeps its own local structure and project-specific config. The
monorepo change is intentionally limited to repository layout; dependency and
workspace unification can happen later if you want a shared toolchain.

## Development

- Use the per-project manifests where they already exist:
  `trading/pyproject.toml`, `mlb/pyproject.toml`, `trading/frontend/package.json`
- Project-level `.gitignore` files still apply inside each directory
- Nested git metadata from the pre-monorepo layout is archived locally under
  `.nested-git-backups/` and ignored by the root repo
