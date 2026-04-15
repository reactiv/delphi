# Monorepo Migration Notes

Converted from nested repositories into a single root repository on 2026-04-15.

## Original Nested Repo State

- `trading`: branch `main`, HEAD `07efad1384ed64ce0a3303abbc26f0a47f869996`
- `mlb`: branch `generative-model`, HEAD `b2164a4bdfc8f40bd963d0c4dd0c9d972c4a0ccd`
- `cricket`: branch `main`, HEAD `a3ce6bb0091f96904ca21eda835c3be94f883b16`

## What Changed

- The root repository now owns `trading/`, `mlb/`, and `cricket/` directly
- Nested `.git` directories are archived locally under `.nested-git-backups/`
- Root `.gitignore` now ignores shared local artifacts instead of ignoring the
  project directories themselves

## What Did Not Change

- Project code and uncommitted working tree changes were left in place
- Project-specific manifests and ignore files were not merged together
- Historical commits from the old nested repositories were not replayed into the
  root repo history

If you want the old histories imported into the root git history later, the
next step would be a `git subtree` or `git filter-repo` migration rather than
this flattening step alone.
