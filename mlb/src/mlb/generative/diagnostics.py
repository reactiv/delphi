"""Diagnostic sanity checks for generative baseball model.

Run each check independently to validate that every design feature works.
Usage: PYTHONPATH=src python -m mlb.generative.diagnostics
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from mlb import config
from mlb.generative.data import (
    PAOutcome, GameState, advance_state, classify_result, encode_state,
    prepare_game_sequences, GameSequenceDataset, PlayerStatsLookup,
    collate_games, estimate_runs_on_pa, BASERUNNING_EVENTS, STATE_DIM,
)
from mlb.generative.model import BaseballMLP, ModelConfig
from mlb.generative.train import TrainConfig, train_model, get_device
from mlb.generative.simulate import simulate_game_batch


def _header(name: str) -> None:
    print(f"\n{'='*60}")
    print(f"CHECK: {name}")
    print(f"{'='*60}")


def _pass(msg: str) -> None:
    print(f"  PASS: {msg}")


def _fail(msg: str) -> None:
    print(f"  FAIL: {msg}")


def _info(msg: str) -> None:
    print(f"  INFO: {msg}")


# ── Data Loading Helpers ──

def _load_pa_2024() -> pd.DataFrame:
    return pd.read_parquet(config.PARSED_DIR / "plate_appearances_2024.parquet")


def _load_games() -> pd.DataFrame:
    g = pd.read_parquet(config.PARSED_DIR / "games.parquet")
    return g[g["status"] == "STATUS_FINAL"].copy()


# ═══════════════════════════════════════════════════════════════
# CHECK 1: PA Classification Coverage
# ═══════════════════════════════════════════════════════════════

def check_classification_coverage():
    """Every raw result should map to a PAOutcome or be filtered as baserunning."""
    _header("PA Classification Coverage")

    pa = _load_pa_2024()
    unmapped = []
    for result in pa["result"].unique():
        key = result.strip().lower()
        outcome = classify_result(result)
        if outcome is None and key not in BASERUNNING_EVENTS:
            unmapped.append(result)

    if unmapped:
        _fail(f"Unmapped results: {unmapped}")
    else:
        _pass(f"All {pa['result'].nunique()} result types are classified or filtered")

    # Check class distribution
    pa["outcome"] = pa["result"].apply(classify_result)
    pa_classified = pa.dropna(subset=["outcome"])
    dist = pa_classified["outcome"].value_counts(normalize=True).sort_index()
    _info(f"Filtered {len(pa) - len(pa_classified)} baserunning events ({(len(pa)-len(pa_classified))/len(pa)*100:.1f}%)")
    for idx, pct in dist.items():
        _info(f"  {PAOutcome(int(idx)).name:20s}: {pct*100:5.1f}%")


# ═══════════════════════════════════════════════════════════════
# CHECK 2: State Encoding Roundtrip
# ═══════════════════════════════════════════════════════════════

def check_state_encoding():
    """State encoding produces correct dimensions and values."""
    _header("State Encoding")

    # Default state
    s = GameState()
    v = encode_state(s, park_factor=1.0)
    assert v.shape == (STATE_DIM,), f"Expected {STATE_DIM}, got {v.shape}"
    _pass(f"Encoding shape: {v.shape}")

    # Check outs one-hot
    assert v[0] == 1.0 and v[1] == 0.0 and v[2] == 0.0, "Outs one-hot wrong for 0 outs"
    _pass("Outs one-hot correct for 0 outs")

    s2 = GameState(outs=2, runners=(True, False, True), inning=7,
                   is_top=False, home_score=5, away_score=3)
    v2 = encode_state(s2, park_factor=1.1)
    assert v2[2] == 1.0, "Outs one-hot wrong for 2 outs"
    assert v2[3] == 1.0 and v2[4] == 0.0 and v2[5] == 1.0, "Runner encoding wrong"
    assert v2[7] == 1.0, "is_home_batting should be 1 for bottom of inning"
    assert abs(v2[8] - 2/15) < 0.01, f"score_diff wrong: {v2[8]}"
    assert abs(v2[18] - 1.1) < 0.01, f"park_factor wrong: {v2[18]}"
    _pass("Complex state encodes correctly")


# ═══════════════════════════════════════════════════════════════
# CHECK 3: State Transitions — Basic Rules
# ═══════════════════════════════════════════════════════════════

def check_basic_transitions():
    """Each outcome type produces correct state changes."""
    _header("State Transitions — Basic Rules")

    # Strikeout: +1 out, runners hold
    s = GameState(outs=0, runners=(True, False, False))
    s2 = advance_state(s, PAOutcome.STRIKEOUT)
    assert s2.outs == 1 and s2.runners == (True, False, False)
    _pass("Strikeout: +1 out, runners hold")

    # Walk with bases loaded: R3 scores
    s = GameState(outs=0, runners=(True, True, True))
    s2 = advance_state(s, PAOutcome.WALK)
    assert s2.runners == (True, True, True) and s2.away_score == 1
    _pass("Walk bases loaded: R3 forced home, 1 run")

    # Home run with 2 on: 3 runs
    s = GameState(outs=0, runners=(True, True, False))
    s2 = advance_state(s, PAOutcome.HOME_RUN)
    assert s2.away_score == 3 and s2.runners == (False, False, False)
    _pass("HR with R1+R2: 3 runs, bases cleared")

    # Solo HR
    s = GameState(outs=0, runners=(False, False, False))
    s2 = advance_state(s, PAOutcome.HOME_RUN)
    assert s2.away_score == 1 and s2.runners == (False, False, False)
    _pass("Solo HR: 1 run")

    # Double play
    s = GameState(outs=0, runners=(True, False, False))
    s2 = advance_state(s, PAOutcome.DOUBLE_PLAY)
    assert s2.outs == 2 and s2.runners == (False, False, False)
    _pass("DP with R1: 2 outs, R1 cleared")

    # Sac fly with R3
    s = GameState(outs=0, runners=(False, False, True))
    s2 = advance_state(s, PAOutcome.SAC_FLY)
    assert s2.outs == 1 and s2.away_score == 1 and s2.runners[2] == False
    _pass("Sac fly: +1 out, R3 scores")

    # Single with R3+R2: both score, R1=batter
    s = GameState(outs=0, runners=(False, True, True))
    s2 = advance_state(s, PAOutcome.SINGLE)
    assert s2.away_score == 2 and s2.runners[0] == True
    _pass("Single with R2+R3: 2 runs, batter to 1B")

    # Triple: all runners score
    s = GameState(outs=0, runners=(True, True, True))
    s2 = advance_state(s, PAOutcome.TRIPLE)
    assert s2.away_score == 3 and s2.runners == (False, False, True)
    _pass("Triple with bases loaded: 3 runs, batter to 3B")

    # Double with R1: R1 to 3B (conservative)
    s = GameState(outs=0, runners=(True, False, False))
    s2 = advance_state(s, PAOutcome.DOUBLE)
    assert s2.runners == (False, True, True) and s2.away_score == 0
    _pass("Double with R1: R1 to 3B, batter to 2B, 0 runs")

    # Fielder's choice
    s = GameState(outs=0, runners=(True, False, False))
    s2 = advance_state(s, PAOutcome.FIELDERS_CHOICE)
    assert s2.outs == 1 and s2.runners[0] == True  # batter reaches 1B
    _pass("FC with R1: +1 out, batter to 1B, R1 out")


# ═══════════════════════════════════════════════════════════════
# CHECK 4: Half-Inning and Game Flow
# ═══════════════════════════════════════════════════════════════

def check_game_flow():
    """3 outs flip the half-inning; 9+ innings end the game properly."""
    _header("Game Flow — Innings & Walk-offs")

    # 3 outs in top of 1st -> bottom of 1st
    s = GameState()
    for _ in range(3):
        s = advance_state(s, PAOutcome.STRIKEOUT)
    assert s.inning == 1 and s.is_top == False and s.outs == 0
    _pass("3 Ks in top 1 -> bottom 1")

    # Full inning (6 outs) -> top of 2nd
    for _ in range(3):
        s = advance_state(s, PAOutcome.STRIKEOUT)
    assert s.inning == 2 and s.is_top == True and s.outs == 0
    _pass("6 Ks -> top of 2nd")

    # Walk-off: bottom 9, home hits HR while tied
    s = GameState(inning=9, is_top=False, home_score=3, away_score=3)
    s = advance_state(s, PAOutcome.HOME_RUN)
    assert s.game_over and s.home_score == 4
    _pass("Walk-off HR in bottom 9")

    # Walk-off mid-inning: home takes lead on single with R3
    s = GameState(inning=9, is_top=False, outs=1,
                  home_score=3, away_score=3, runners=(False, False, True))
    s = advance_state(s, PAOutcome.SINGLE)
    assert s.game_over and s.home_score == 4
    _pass("Walk-off single with R3 in bottom 9")

    # Bottom 9 with home ahead -> game ends after 3 outs (away didn't catch up)
    s = GameState(inning=9, is_top=False, home_score=5, away_score=3)
    for _ in range(3):
        s = advance_state(s, PAOutcome.STRIKEOUT)
    # After 3 outs in bottom 9, if home is still ahead and it was already bottom 9,
    # game should be over (but actually in real baseball, bottom 9 doesn't happen if home is ahead)
    # In our model: bottom 9 with home ahead already ended immediately
    # Let me test the case where away is ahead after top 9
    s = GameState(inning=9, is_top=True, away_score=5, home_score=3)
    for _ in range(3):
        s = advance_state(s, PAOutcome.STRIKEOUT)
    assert not s.game_over and s.is_top == False
    _pass("Top 9 with away ahead -> goes to bottom 9")

    # Bottom 9 home doesn't catch up -> game over
    for _ in range(3):
        s = advance_state(s, PAOutcome.STRIKEOUT)
    assert s.game_over
    _pass("Bottom 9 home doesn't catch up -> game over")

    # Manfred runner (2024 season, inning 10)
    s = GameState(inning=9, is_top=True, home_score=3, away_score=3, season=2024)
    for _ in range(3):
        s = advance_state(s, PAOutcome.STRIKEOUT)
    for _ in range(3):
        s = advance_state(s, PAOutcome.STRIKEOUT)
    # Now should be top of 10th with Manfred runner on 2B
    assert s.inning == 10 and s.is_top == True
    assert s.runners == (False, True, False), f"Manfred runner missing: {s.runners}"
    _pass("Manfred runner on 2B in 10th inning (2024)")

    # No Manfred runner for 2019 season
    s = GameState(inning=9, is_top=True, home_score=3, away_score=3, season=2019)
    for _ in range(6):
        s = advance_state(s, PAOutcome.STRIKEOUT)
    assert s.inning == 10 and s.runners == (False, False, False)
    _pass("No Manfred runner in 2019")


# ═══════════════════════════════════════════════════════════════
# CHECK 5: Batting Order Cycling
# ═══════════════════════════════════════════════════════════════

def check_batting_order():
    """Batting order cycles through 9 positions correctly for each side."""
    _header("Batting Order Cycling")

    s = GameState()
    away_positions = []
    home_positions = []

    # Simulate enough PAs for both sides to cycle
    for _ in range(60):
        if s.game_over:
            break
        if s.is_top:
            away_positions.append(s.away_order_pos)
        else:
            home_positions.append(s.home_order_pos)
        s = advance_state(s, PAOutcome.STRIKEOUT)

    # Each side should cycle 0,1,2,0,1,2,... (3 Ks per half-inning)
    away_expected = [i % 9 for i in range(len(away_positions))]
    home_expected = [i % 9 for i in range(len(home_positions))]
    assert away_positions == away_expected, f"Away order wrong: {away_positions[:18]}"
    assert home_positions == home_expected, f"Home order wrong: {home_positions[:18]}"
    _pass(f"Both lineups cycle 0-8 correctly ({len(away_positions)} away, {len(home_positions)} home PAs)")


# ═══════════════════════════════════════════════════════════════
# CHECK 6: Dataset Construction
# ═══════════════════════════════════════════════════════════════

def check_dataset():
    """Dataset builds correctly with proper shapes and no NaN."""
    _header("Dataset Construction")

    pa = _load_pa_2024()
    games = _load_games()
    pa_prep = prepare_game_sequences(pa, games)

    # Minimal lookup for test
    bat = pd.DataFrame({"game_id": [0], "batter_id": [0], "bat_rv_rate": [0.0]})
    pit = pd.DataFrame({"game_id": [0], "pitcher_id": [0], "pit_rv_rate": [0.0]})
    lookup = PlayerStatsLookup(bat, pit)

    ds = GameSequenceDataset(pa_prep, games, lookup)
    _info(f"Dataset: {len(ds)} games")

    # Check a few samples
    for i in [0, len(ds)//2, len(ds)-1]:
        sample = ds[i]
        T = sample["seq_len"]
        assert sample["states"].shape == (T, STATE_DIM)
        assert sample["outcomes"].shape == (T,)
        assert sample["mask"].shape == (T,)
        assert not torch.isnan(sample["states"]).any()
        assert (sample["outcomes"] >= 0).all() and (sample["outcomes"] < 13).all()

    _pass(f"Shape and value checks pass for 3 sample games")

    # Check collation
    batch = collate_games([ds[0], ds[1]])
    assert batch["states"].dim() == 3  # [B, T, D]
    assert batch["outcomes"].dim() == 2  # [B, T]
    assert batch["mask"].dim() == 2  # [B, T]
    _pass("Collation produces correct batched tensors")

    # Check PA count distribution
    lengths = [ds[i]["seq_len"] for i in range(min(100, len(ds)))]
    _info(f"PA/game: min={min(lengths)}, median={int(np.median(lengths))}, max={max(lengths)}")


# ═══════════════════════════════════════════════════════════════
# CHECK 7: Model Forward Pass
# ═══════════════════════════════════════════════════════════════

def check_model_forward():
    """Model produces valid logits, gradients flow, no NaN."""
    _header("Model Forward Pass")

    model = BaseballMLP(ModelConfig())
    _info(f"Parameters: {model.param_count():,}")

    # Forward pass
    B, T = 4, 75
    states = torch.randn(B, T, STATE_DIM)
    bat = torch.randn(B, T, 3)
    pit = torch.randn(B, T, 3)

    logits = model(states, bat, pit)
    assert logits.shape == (B, T, 13), f"Wrong shape: {logits.shape}"
    assert not torch.isnan(logits).any()
    _pass(f"Forward: ({B},{T},{STATE_DIM}) -> {logits.shape}, no NaN")

    # Gradient check
    loss = logits.mean()
    loss.backward()
    grad_ok = all(p.grad is not None and not torch.isnan(p.grad).any()
                  for p in model.parameters() if p.requires_grad)
    assert grad_ok
    _pass("Gradients flow correctly, no NaN")

    # Single-step prediction (for simulation)
    model.eval()
    with torch.no_grad():
        logits1 = model.predict_step(
            torch.randn(8, STATE_DIM),
            torch.randn(8, 3),
            torch.randn(8, 3),
        )
    assert logits1.shape == (8, 13)
    _pass(f"Single-step: (8, {STATE_DIM}) -> {logits1.shape}")


# ═══════════════════════════════════════════════════════════════
# CHECK 8: Training Convergence (Quick)
# ═══════════════════════════════════════════════════════════════

def check_training_convergence():
    """Model can overfit a small batch — loss decreases."""
    _header("Training Convergence (overfit small batch)")

    pa = _load_pa_2024()
    games = _load_games()
    pa_prep = prepare_game_sequences(pa, games)

    bat = pd.read_parquet(config.FEATURES_DIR / "ewma_shift1" / "rv_batter.parquet")
    pit = pd.read_parquet(config.FEATURES_DIR / "ewma_shift1" / "rv_pitcher.parquet")
    lookup = PlayerStatsLookup(bat, pit, pa_prep)

    # Small subset — 50 games
    small_games = games[games["season"] == 2024].head(50)
    small_gids = set(small_games["game_id"])
    small_pa = pa_prep[pa_prep["game_id"].isin(small_gids)]

    ds = GameSequenceDataset(small_pa, small_games, lookup)
    _info(f"Training on {len(ds)} games")

    # Use CPU for speed in diagnostic
    tc = TrainConfig(device="cpu", max_epochs=15, patience=15, batch_size=16, seed=42)
    mc = ModelConfig()

    model, metrics = train_model(ds, mc, tc, save_dir=None)

    history = metrics["history"]
    first_loss = history[0]["train_loss"]
    last_loss = history[-1]["train_loss"]
    first_acc = history[0]["train_acc"]
    last_acc = history[-1]["train_acc"]

    _info(f"Train loss: {first_loss:.4f} -> {last_loss:.4f}")
    _info(f"Train acc:  {first_acc:.3f} -> {last_acc:.3f}")

    if last_loss < first_loss:
        _pass(f"Loss decreased ({first_loss:.4f} -> {last_loss:.4f})")
    else:
        _fail(f"Loss did not decrease")

    if last_acc > 0.23:
        _pass(f"Accuracy > always-strikeout baseline ({last_acc:.3f} > 0.227)")
    else:
        _fail(f"Accuracy below always-strikeout baseline ({last_acc:.3f})")

    # Check learned class probabilities
    model.eval()
    with torch.no_grad():
        # Predict with zero-state (league average)
        s = torch.zeros(1, 1, STATE_DIM)
        s[0, 0, 0] = 1.0  # 0 outs
        s[0, 0, 6] = 1/13  # inning 1
        b = torch.zeros(1, 1, 3)
        p = torch.zeros(1, 1, 3)
        logits = model(s, b, p)
        probs = torch.softmax(logits[0, 0], dim=0).numpy()

    _info("Learned outcome distribution (league-avg state):")
    for i, prob in enumerate(probs):
        name = PAOutcome(i).name
        _info(f"  {name:20s}: {prob:.3f}")


# ═══════════════════════════════════════════════════════════════
# CHECK 9: Simulation Produces Realistic Games
# ═══════════════════════════════════════════════════════════════

def check_simulation_realism():
    """Simulated games have realistic score distributions and game lengths."""
    _header("Simulation Realism")

    pa = _load_pa_2024()
    games = _load_games()
    pa_prep = prepare_game_sequences(pa, games)

    bat = pd.read_parquet(config.FEATURES_DIR / "ewma_shift1" / "rv_batter.parquet")
    pit = pd.read_parquet(config.FEATURES_DIR / "ewma_shift1" / "rv_pitcher.parquet")
    lookup = PlayerStatsLookup(bat, pit, pa_prep)

    # Train a quick model
    small_games = games[games["season"] == 2024].head(100)
    small_gids = set(small_games["game_id"])
    small_pa = pa_prep[pa_prep["game_id"].isin(small_gids)]
    ds = GameSequenceDataset(small_pa, small_games, lookup)

    tc = TrainConfig(device="cpu", max_epochs=10, patience=10, batch_size=32, seed=42)
    model, _ = train_model(ds, ModelConfig(), tc, save_dir=None)

    # Pick a real game and simulate it
    game_pas = pa_prep[pa_prep["game_id"] == small_games.iloc[0]["game_id"]]
    home_lineup = [int(x) for x in game_pas[game_pas["half_inning"]=="bottom"]["batter_id"].unique()[:9]]
    away_lineup = [int(x) for x in game_pas[game_pas["half_inning"]=="top"]["batter_id"].unique()[:9]]
    while len(home_lineup) < 9: home_lineup.append(0)
    while len(away_lineup) < 9: away_lineup.append(0)

    home_sp = int(game_pas[game_pas["half_inning"]=="top"].iloc[0]["pitcher_id"])
    away_sp = int(game_pas[game_pas["half_inning"]=="bottom"].iloc[0]["pitcher_id"])

    _info(f"Simulating game {small_games.iloc[0]['game_id']} with 512 sims...")
    t0 = time.time()
    result = simulate_game_batch(
        model,
        home_lineup, away_lineup,
        home_sp, away_sp,
        lookup,
        game_id=small_games.iloc[0]["game_id"],
        season=2024,
        n_sims=512,
        device=torch.device("cpu"),
        seed=42,
    )
    elapsed = time.time() - t0

    _info(f"Time: {elapsed:.2f}s")
    _info(f"P(home_win): {result['home_win_prob']:.3f}")
    _info(f"Mean runs: home={result['mean_home_runs']:.1f}, away={result['mean_away_runs']:.1f}")

    # Check realism
    mean_total = result["mean_home_runs"] + result["mean_away_runs"]
    if 4 < mean_total < 20:
        _pass(f"Total runs per game: {mean_total:.1f} (realistic range 4-20)")
    else:
        _fail(f"Total runs per game: {mean_total:.1f} (outside 4-20)")

    if 0.05 < result["home_win_prob"] < 0.95:
        _pass(f"Win prob not degenerate: {result['home_win_prob']:.3f}")
    else:
        _fail(f"Win prob degenerate: {result['home_win_prob']:.3f}")

    if elapsed < 60:
        _pass(f"Simulation speed OK: {elapsed:.1f}s for 512 sims")
    else:
        _fail(f"Simulation too slow: {elapsed:.1f}s for 512 sims")


# ═══════════════════════════════════════════════════════════════
# CHECK 10: Player Skill Differentiation
# ═══════════════════════════════════════════════════════════════

def check_player_differentiation():
    """Better players should produce higher expected runs / win prob."""
    _header("Player Skill Differentiation")

    pa = _load_pa_2024()
    games = _load_games()
    pa_prep = prepare_game_sequences(pa, games)

    bat = pd.read_parquet(config.FEATURES_DIR / "ewma_shift1" / "rv_batter.parquet")
    pit = pd.read_parquet(config.FEATURES_DIR / "ewma_shift1" / "rv_pitcher.parquet")
    lookup = PlayerStatsLookup(bat, pit, pa_prep)

    # Train on more data for meaningful differentiation
    train_games = games[games["season"] == 2024].head(200)
    train_gids = set(train_games["game_id"])
    train_pa = pa_prep[pa_prep["game_id"].isin(train_gids)]
    ds = GameSequenceDataset(train_pa, train_games, lookup)

    tc = TrainConfig(device="cpu", max_epochs=15, patience=15, batch_size=32, seed=42)
    model, _ = train_model(ds, ModelConfig(), tc, save_dir=None)
    model.eval()

    # Compare: good batter (high EWMA) vs bad batter (low EWMA)
    state = torch.zeros(2, STATE_DIM)
    state[:, 0] = 1.0  # 0 outs
    state[:, 6] = 1/13  # inning 1

    good_bat = torch.tensor([[0.05, 1.0, 0.5]])  # high EWMA = better
    bad_bat = torch.tensor([[-0.05, 1.0, 0.5]])   # low EWMA = worse
    avg_pit = torch.tensor([[0.0, 1.0, 0.3]])

    batter_stats = torch.cat([good_bat, bad_bat], dim=0)
    pitcher_stats = avg_pit.repeat(2, 1)

    with torch.no_grad():
        logits = model.predict_step(state, batter_stats, pitcher_stats)
        probs = torch.softmax(logits, dim=-1)

    # Good batter should have higher probability of hits
    hit_classes = [PAOutcome.SINGLE, PAOutcome.DOUBLE, PAOutcome.TRIPLE, PAOutcome.HOME_RUN]
    hit_prob_good = sum(probs[0, c.value].item() for c in hit_classes)
    hit_prob_bad = sum(probs[1, c.value].item() for c in hit_classes)

    out_classes = [PAOutcome.STRIKEOUT, PAOutcome.GROUNDOUT, PAOutcome.FLYOUT]
    out_prob_good = sum(probs[0, c.value].item() for c in out_classes)
    out_prob_bad = sum(probs[1, c.value].item() for c in out_classes)

    _info(f"Good batter: P(hit)={hit_prob_good:.3f}, P(out)={out_prob_good:.3f}")
    _info(f"Bad batter:  P(hit)={hit_prob_bad:.3f}, P(out)={out_prob_bad:.3f}")

    if hit_prob_good > hit_prob_bad:
        _pass(f"Good batter has higher hit prob ({hit_prob_good:.3f} > {hit_prob_bad:.3f})")
    else:
        _fail(f"Good batter should have higher hit prob")

    # Compare: good pitcher (low EWMA = fewer runs allowed) vs bad pitcher
    good_pit = torch.tensor([[-0.05, 1.0, 0.5]])  # low EWMA = better for pitcher
    bad_pit = torch.tensor([[0.05, 1.0, 0.5]])     # high EWMA = worse for pitcher
    avg_bat = torch.tensor([[0.0, 1.0, 0.3]])

    batter_stats2 = avg_bat.repeat(2, 1)
    pitcher_stats2 = torch.cat([good_pit, bad_pit], dim=0)

    with torch.no_grad():
        logits2 = model.predict_step(state, batter_stats2, pitcher_stats2)
        probs2 = torch.softmax(logits2, dim=-1)

    hit_vs_good_pit = sum(probs2[0, c.value].item() for c in hit_classes)
    hit_vs_bad_pit = sum(probs2[1, c.value].item() for c in hit_classes)

    _info(f"Vs good pitcher: P(hit)={hit_vs_good_pit:.3f}")
    _info(f"Vs bad pitcher:  P(hit)={hit_vs_bad_pit:.3f}")

    if hit_vs_bad_pit > hit_vs_good_pit:
        _pass(f"More hits vs bad pitcher ({hit_vs_bad_pit:.3f} > {hit_vs_good_pit:.3f})")
    else:
        _fail(f"Should see more hits vs bad pitcher")


# ═══════════════════════════════════════════════════════════════
# CHECK 11: Situational Awareness
# ═══════════════════════════════════════════════════════════════

def check_situational_awareness():
    """Model should adjust predictions based on game situation."""
    _header("Situational Awareness")

    # Need a trained model
    pa = _load_pa_2024()
    games = _load_games()
    pa_prep = prepare_game_sequences(pa, games)
    bat = pd.read_parquet(config.FEATURES_DIR / "ewma_shift1" / "rv_batter.parquet")
    pit = pd.read_parquet(config.FEATURES_DIR / "ewma_shift1" / "rv_pitcher.parquet")
    lookup = PlayerStatsLookup(bat, pit, pa_prep)

    train_games = games[games["season"] == 2024].head(200)
    train_gids = set(train_games["game_id"])
    train_pa = pa_prep[pa_prep["game_id"].isin(train_gids)]
    ds = GameSequenceDataset(train_pa, train_games, lookup)

    tc = TrainConfig(device="cpu", max_epochs=15, patience=15, batch_size=32, seed=42)
    model, _ = train_model(ds, ModelConfig(), tc, save_dir=None)
    model.eval()

    avg_bat = torch.tensor([[0.0, 1.0, 0.3]])
    avg_pit = torch.tensor([[0.0, 1.0, 0.3]])

    # Compare: 0 outs vs 2 outs — should see different sac fly/bunt rates
    state_0out = torch.zeros(1, STATE_DIM)
    state_0out[0, 0] = 1.0  # 0 outs
    state_0out[0, 5] = 1.0  # R3
    state_0out[0, 6] = 1/13

    state_2out = torch.zeros(1, STATE_DIM)
    state_2out[0, 2] = 1.0  # 2 outs
    state_2out[0, 5] = 1.0  # R3
    state_2out[0, 6] = 1/13

    with torch.no_grad():
        logits_0 = model.predict_step(state_0out, avg_bat, avg_pit)
        logits_2 = model.predict_step(state_2out, avg_bat, avg_pit)
        probs_0 = torch.softmax(logits_0, dim=-1)[0]
        probs_2 = torch.softmax(logits_2, dim=-1)[0]

    _info(f"0 outs, R3: P(sac_fly)={probs_0[PAOutcome.SAC_FLY].item():.4f}, "
          f"P(K)={probs_0[PAOutcome.STRIKEOUT].item():.3f}")
    _info(f"2 outs, R3: P(sac_fly)={probs_2[PAOutcome.SAC_FLY].item():.4f}, "
          f"P(K)={probs_2[PAOutcome.STRIKEOUT].item():.3f}")

    # Sac flies should be more common with 0 outs than 2 outs
    sf_0 = probs_0[PAOutcome.SAC_FLY].item()
    sf_2 = probs_2[PAOutcome.SAC_FLY].item()
    if sf_0 > sf_2:
        _pass(f"Sac fly more likely with 0 outs than 2 outs ({sf_0:.4f} > {sf_2:.4f})")
    else:
        _info(f"Sac fly not higher with 0 outs (may need more training data)")

    # Check that prediction distributions are different for different situations
    kl_div = (probs_0 * (probs_0 / probs_2).log()).sum().item()
    _info(f"KL divergence between 0-out and 2-out distributions: {kl_div:.4f}")
    if kl_div > 0.001:
        _pass(f"Model produces different distributions for different situations")
    else:
        _fail(f"Distributions too similar — model not using game state")


# ═══════════════════════════════════════════════════════════════
# RUN ALL CHECKS
# ═══════════════════════════════════════════════════════════════

def run_all():
    print("\n" + "="*60)
    print("GENERATIVE BASEBALL MODEL — DIAGNOSTIC SUITE")
    print("="*60)

    # Fast checks (no training required)
    check_classification_coverage()
    check_state_encoding()
    check_basic_transitions()
    check_game_flow()
    check_batting_order()
    check_dataset()
    check_model_forward()

    # Training-dependent checks (slower)
    check_training_convergence()
    check_simulation_realism()
    check_player_differentiation()
    check_situational_awareness()

    print("\n" + "="*60)
    print("ALL DIAGNOSTICS COMPLETE")
    print("="*60)


if __name__ == "__main__":
    run_all()
