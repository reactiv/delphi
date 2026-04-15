"""Test adaptive K-factor configurations for Elo."""
import re
import subprocess
import sys

configs = [
    # (label, adaptive_k, decay, halflife)
    ("baseline (fixed K)", "None", "1.0", "40.0"),
    ("exp d=1.0 hl=40", "'exp'", "1.0", "40.0"),
    ("exp d=1.5 hl=20", "'exp'", "1.5", "20.0"),
    ("exp d=2.0 hl=60", "'exp'", "2.0", "60.0"),
    ("exp d=0.5 hl=30", "'exp'", "0.5", "30.0"),
    ("linear (538-style)", "'linear'", "1.0", "40.0"),
]

results = []

for label, ak, decay, hl in configs:
    print(f"\n{'='*60}")
    print(f"Testing: {label}")
    print(f"{'='*60}", flush=True)

    # Pin ALL config values to avoid any drift
    script = f"""
import sys
sys.argv = ['walkforward', '--only-models', 'elo']

import mlb.config as config
config.ELO_K = 2.85
config.ELO_HOME_ADV = 19.5
config.ELO_MEAN_REVERT = 0.6
config.ELO_ADAPTIVE_K = {ak}
config.ELO_ADAPTIVE_DECAY = {decay}
config.ELO_ADAPTIVE_HALFLIFE = {hl}

from mlb.walkforward import run_walkforward
run_walkforward(only_models={{'elo'}})
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True, text=True, cwd="/Users/james/mlb",
        timeout=600
    )
    output = proc.stdout + proc.stderr

    # Parse results
    year_aucs = {}
    wmean = None
    current_year = None
    for line in output.split("\n"):
        m = re.search(r"Test Season: (\d+)", line)
        if m:
            current_year = m.group(1)
        if "elo:" in line and "AUC=" in line and current_year:
            m = re.search(r"AUC=([0-9.]+)", line)
            if m:
                year_aucs[current_year] = float(m.group(1))
        if "Weighted Mean:" in line:
            m = re.search(r"AUC=([0-9.]+)", line)
            if m:
                wmean = float(m.group(1))

    results.append((label, year_aucs, wmean))
    print(f"  => Weighted Mean AUC: {wmean}")

    if proc.returncode != 0 and wmean is None:
        print(f"  ERROR: returncode={proc.returncode}")
        print(f"  stderr: {proc.stderr[-500:]}")

print(f"\n\n{'='*70}")
print("SUMMARY OF ALL CONFIGURATIONS")
print(f"{'='*70}")
print(f"{'Config':<25} {'2021':>7} {'2022':>7} {'2023':>7} {'2024':>7} {'2025':>7} {'WMean':>7}")
print("-" * 70)
for label, year_aucs, wmean in results:
    row = f"{label:<25}"
    for y in ["2021", "2022", "2023", "2024", "2025"]:
        v = year_aucs.get(y, None)
        row += f" {v:7.4f}" if v else "     N/A"
    row += f" {wmean:7.4f}" if wmean else "     N/A"
    print(row)
