"""Multitask embedding v2: Fixed loss weighting + more epochs.

Audit findings:
1. PA-outcome labels were ~10x downweighted vs pitch-quality (bug)
2. 10 epochs insufficient for rare-player embedding convergence
3. Same weight_decay on embeddings and head is suboptimal

Fixes:
- Normalize loss per label group so PA outcomes get equal total gradient
- 50 epochs with cosine LR schedule
- Separate weight decay for embeddings vs head
"""
from __future__ import annotations

import time
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

from src.mlb import config
from src.mlb.game_predict import compute_elo, compute_park_factors
from src.mlb.generative.data import extract_lineup, extract_starting_pitcher
from ridge_pitch_multilabel import LABEL_NAMES, load_and_label

PA_OUTCOME_INDICES = [LABEL_NAMES.index(l) for l in
                      ["is_strikeout", "is_walk", "is_hit", "is_xbh", "is_hr"]]
PITCH_INDICES = [i for i in range(len(LABEL_NAMES)) if i not in PA_OUTCOME_INDICES]
N_LABELS = len(LABEL_NAMES)


class MultitaskEmbedModel(nn.Module):
    def __init__(self, n_batters, n_pitchers, n_teams, n_venues, embed_dim=32):
        super().__init__()
        self.batter_embed = nn.Embedding(n_batters, embed_dim)
        self.pitcher_embed = nn.Embedding(n_pitchers, embed_dim)
        self.team_embed = nn.Embedding(n_teams, embed_dim // 4)
        self.venue_embed = nn.Embedding(n_venues, embed_dim // 4)
        self.bat_hand_embed = nn.Embedding(3, 4)
        self.pit_hand_embed = nn.Embedding(3, 4)

        input_dim = embed_dim * 2 + (embed_dim // 4) * 2 + 4 * 2 + 10
        self.head = nn.Linear(input_dim, N_LABELS)

        for emb in [self.batter_embed, self.pitcher_embed,
                    self.team_embed, self.venue_embed,
                    self.bat_hand_embed, self.pit_hand_embed]:
            nn.init.normal_(emb.weight, 0, 0.01)
        nn.init.zeros_(self.head.bias)
        nn.init.normal_(self.head.weight, 0, 0.01)

    def forward(self, batter_idx, pitcher_idx, team_idx, venue_idx,
                bat_hand_idx, pit_hand_idx, numerics):
        b = self.batter_embed(batter_idx)
        p = self.pitcher_embed(pitcher_idx)
        t = self.team_embed(team_idx)
        v = self.venue_embed(venue_idx)
        bh = self.bat_hand_embed(bat_hand_idx)
        ph = self.pit_hand_embed(pit_hand_idx)
        x = torch.cat([b, p, t, v, bh, ph, numerics], dim=1)
        return self.head(x)


def build_index_map(series):
    vals = series.unique()
    return {v: i + 1 for i, v in enumerate(vals)}, len(vals) + 1


def prepare_data(df, batter_map, pitcher_map, team_map, venue_map, hand_map):
    batter_idx = torch.tensor([batter_map.get(v, 0) for v in df["batter_id"]], dtype=torch.long)
    pitcher_idx = torch.tensor([pitcher_map.get(v, 0) for v in df["pitcher_id"]], dtype=torch.long)
    team_idx = torch.tensor([team_map.get(v, 0) for v in df["pitcher_team_id"]], dtype=torch.long)
    venue_idx = torch.tensor([venue_map.get(v, 0) for v in df.get("venue", pd.Series("", index=df.index)).fillna("")], dtype=torch.long)
    bat_hand_idx = torch.tensor([hand_map.get(v, 1) for v in df["batter_side"].fillna("R")], dtype=torch.long)
    pit_hand_idx = torch.tensor([hand_map.get(v, 1) for v in df["pitcher_hand"].fillna("R")], dtype=torch.long)

    numerics = torch.tensor(np.column_stack([
        df["bat_ewma"].values,
        df["pit_ewma"].values,
        df["balls"].values / 3.0,
        df["strikes"].values / 2.0,
        df["pitch_number"].values / 10.0,
        df["pitcher_pitch_count"].values / 100.0,
        df["outs"].fillna(1).values / 2.0,
        df["inning"].values / 9.0,
        df["is_home"].values,
        df["park_factor"].values,
    ]), dtype=torch.float32)

    labels = torch.tensor(df[LABEL_NAMES].values, dtype=torch.float32)
    is_last = torch.tensor(df["is_last_pitch"].values, dtype=torch.float32)
    return batter_idx, pitcher_idx, team_idx, venue_idx, bat_hand_idx, pit_hand_idx, numerics, labels, is_last


def train_model(train_df, embed_dim=32, lr=3e-4, wd_embed=0.01, wd_head=0.001,
                epochs=50, batch_size=8192):
    batter_map, n_batters = build_index_map(train_df["batter_id"])
    pitcher_map, n_pitchers = build_index_map(train_df["pitcher_id"])
    team_map, n_teams = build_index_map(train_df["pitcher_team_id"])
    venue_map, n_venues = build_index_map(train_df.get("venue", pd.Series("", index=train_df.index)).fillna(""))
    hand_map = {"L": 0, "R": 1, "S": 2}

    data = prepare_data(train_df, batter_map, pitcher_map, team_map, venue_map, hand_map)
    batter_idx, pitcher_idx, team_idx, venue_idx, bat_hand, pit_hand, numerics, labels, is_last = data

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    model = MultitaskEmbedModel(n_batters, n_pitchers, n_teams, n_venues,
                                 embed_dim=embed_dim).to(device)

    # Separate param groups: heavier weight decay on embeddings
    embed_params = []
    head_params = []
    for name, param in model.named_parameters():
        if "embed" in name:
            embed_params.append(param)
        else:
            head_params.append(param)

    optimizer = torch.optim.AdamW([
        {"params": embed_params, "weight_decay": wd_embed},
        {"params": head_params, "weight_decay": wd_head},
    ], lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    dataset = TensorDataset(batter_idx, pitcher_idx, team_idx, venue_idx,
                            bat_hand, pit_hand, numerics, labels, is_last)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    pa_idx = torch.tensor(PA_OUTCOME_INDICES, device=device)
    pitch_idx = torch.tensor(PITCH_INDICES, device=device)

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        n_batches = 0
        for batch in loader:
            batch = [t.to(device) for t in batch]
            b_bat, b_pit, b_team, b_ven, b_bh, b_ph, b_num, b_labels, b_last = batch

            logits = model(b_bat, b_pit, b_team, b_ven, b_bh, b_ph, b_num)
            loss_all = F.binary_cross_entropy_with_logits(logits, b_labels, reduction='none')

            # FIX: Separate losses per group, normalize independently
            # Pitch-level: mean over all rows and pitch labels
            pitch_loss = loss_all[:, pitch_idx].mean()

            # PA-level: mean over ONLY last-pitch rows and PA labels
            last_mask = b_last.bool()
            if last_mask.any():
                pa_loss = loss_all[last_mask][:, pa_idx].mean()
            else:
                pa_loss = torch.tensor(0.0, device=device)

            # Equal weight to both groups
            loss = 0.5 * pitch_loss + 0.5 * pa_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        scheduler.step()

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1}/{epochs}: loss={total_loss/n_batches:.4f}, "
                  f"lr={scheduler.get_last_lr()[0]:.2e}")

    model.eval()
    maps = {
        "batter": batter_map, "pitcher": pitcher_map,
        "team": team_map, "venue": venue_map, "hand": hand_map,
    }
    return model, maps, device


def predict_game_features(model, maps, device, test_games, val_pa, games,
                          all_df, bat_ratings, pit_ratings, park_map):
    batter_sides = all_df.groupby("batter_id")["batter_side"].agg(
        lambda x: x.mode().iloc[0] if len(x) > 0 else "R").to_dict()
    pitcher_hands = all_df.groupby("pitcher_id")["pitcher_hand"].agg(
        lambda x: x.mode().iloc[0] if len(x) > 0 else "R").to_dict()
    bat_ewma_lookup = dict(zip(
        zip(bat_ratings["batter_id"], bat_ratings["game_id"]),
        bat_ratings["bat_rv_rate"].fillna(0.0)))
    pit_ewma_lookup = dict(zip(
        zip(pit_ratings["pitcher_id"], pit_ratings["game_id"]),
        pit_ratings["pit_rv_rate"].fillna(0.0)))
    game_info = games.set_index("game_id")[["home_team_id", "away_team_id", "venue"]].to_dict("index")
    hand_map = maps["hand"]

    rows = []
    for _, row in test_games.iterrows():
        gid = row["game_id"]
        game_pas = val_pa[val_pa["game_id"] == gid]
        if len(game_pas) < 10:
            continue

        home_lineup = extract_lineup(game_pas, "bottom")[:9]
        away_lineup = extract_lineup(game_pas, "top")[:9]
        while len(home_lineup) < 9: home_lineup.append(0)
        while len(away_lineup) < 9: away_lineup.append(0)
        home_sp = extract_starting_pitcher(game_pas, "bottom")
        away_sp = extract_starting_pitcher(game_pas, "top")

        gi = game_info.get(gid, {})
        pf = park_map.get(gid, 1.0)
        venue = gi.get("venue", "")

        elo_prob = 1.0 / (1.0 + 10 ** (
            -(row.get("elo_home", 1500) - row.get("elo_away", 1500)
              + config.ELO_HOME_ADV) / 400
        )) if "elo_home" in row.index else 0.5

        r = {"game_id": gid, "home_win": int(row["home_win"]), "elo_prob": elo_prob}

        def get_team_quality(lineup, sp_id, is_home):
            pit_team = gi.get("away_team_id", 0) if is_home else gi.get("home_team_id", 0)
            sp_hand = pitcher_hands.get(sp_id, "R")
            sp_ewma = pit_ewma_lookup.get((sp_id, gid), 0.0)
            n = len(lineup)
            b_idx = torch.tensor([maps["batter"].get(b, 0) for b in lineup], dtype=torch.long)
            p_idx = torch.tensor([maps["pitcher"].get(sp_id, 0)] * n, dtype=torch.long)
            t_idx = torch.tensor([maps["team"].get(pit_team, 0)] * n, dtype=torch.long)
            v_idx = torch.tensor([maps["venue"].get(venue, 0)] * n, dtype=torch.long)
            bh = torch.tensor([hand_map.get(batter_sides.get(b, "R"), 1) for b in lineup], dtype=torch.long)
            ph = torch.tensor([hand_map.get(sp_hand, 1)] * n, dtype=torch.long)
            nums = torch.tensor([[
                bat_ewma_lookup.get((b, gid), 0.0), sp_ewma,
                1/3, 1/2, 3/10, 50/100, 1/2, 3/9, 1.0 if is_home else 0.0, pf,
            ] for b in lineup], dtype=torch.float32)

            with torch.no_grad():
                logits = model(b_idx.to(device), p_idx.to(device), t_idx.to(device),
                              v_idx.to(device), bh.to(device), ph.to(device), nums.to(device))
                probs = torch.sigmoid(logits).cpu().numpy()
            return probs.mean(axis=0)

        home_q = get_team_quality(home_lineup, away_sp, True)
        away_q = get_team_quality(away_lineup, home_sp, False)

        for i, lbl in enumerate(LABEL_NAMES):
            r[f"{lbl}_diff"] = home_q[i] - away_q[i]
        rows.append(r)

    print(f"  {len(rows)} games")
    return pd.DataFrame(rows)


def run():
    t_total = time.time()

    print("Loading data...", flush=True)
    games = pd.read_parquet(config.PARSED_DIR / "games.parquet")
    games = games[games["status"] == "STATUS_FINAL"].copy()
    games = games.sort_values("game_date").reset_index(drop=True)
    games["game_date"] = pd.to_datetime(games["game_date"])
    games = compute_park_factors(games)
    games = compute_elo(games)

    bat_ratings = pd.read_parquet(config.FEATURES_DIR / "ewma_shift1" / "rv_batter.parquet")
    pit_ratings = pd.read_parquet(config.FEATURES_DIR / "ewma_shift1" / "rv_pitcher.parquet")
    park_map = dict(zip(games["game_id"], games.get("park_factor", 1.0)))

    print("Loading pitch data...", flush=True)
    train_df = load_and_label(2023, games, bat_ratings, pit_ratings, park_map)
    val_df = load_and_label(2024, games, bat_ratings, pit_ratings, park_map)
    all_df = pd.concat([train_df, val_df])
    print(f"  Train: {len(train_df):,}, Val: {len(val_df):,}")

    test_games = games[games["season"] == 2024].dropna(subset=["home_win"]).copy()
    val_pa = pd.read_parquet(config.PARSED_DIR / "plate_appearances_2024.parquet")

    for embed_dim in [32]:
        print(f"\n{'='*60}")
        print(f"MULTITASK v2 (dim={embed_dim}, 50 epochs, fixed weighting)")
        print(f"{'='*60}")

        t0 = time.time()
        model, maps, device = train_model(train_df, embed_dim=embed_dim,
                                           lr=3e-4, wd_embed=0.01, wd_head=0.001,
                                           epochs=50, batch_size=8192)
        train_time = time.time() - t0
        print(f"  Train: {train_time:.1f}s")

        t0 = time.time()
        df = predict_game_features(model, maps, device, test_games, val_pa, games,
                                   all_df, bat_ratings, pit_ratings, park_map)
        diag_time = time.time() - t0
        print(f"  Diag: {diag_time:.1f}s")

        y = df["home_win"].values
        elo_auc = roc_auc_score(y, df["elo_prob"].values)

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        pa_cols = [f"{l}_diff" for l in ["is_strikeout", "is_walk", "is_hit", "is_xbh", "is_hr"]]
        qual_cols = [f"{lbl}_diff" for lbl in LABEL_NAMES]

        combos = [
            ("Elo only", ["elo_prob"]),
            ("All quality (no Elo)", qual_cols),
            ("Elo + PA outcomes", ["elo_prob"] + pa_cols),
            ("Elo + all quality", ["elo_prob"] + qual_cols),
        ]

        print(f"\n{'Combo':<30} {'CV AUC':>8} {'ΔAUC':>8}")
        print("-" * 49)
        for label, cols in combos:
            scaler = StandardScaler()
            X_lr = scaler.fit_transform(df[cols].values)
            lr_model = LogisticRegression(random_state=42, max_iter=1000)
            cv_probs = cross_val_predict(lr_model, X_lr, y, cv=cv, method="predict_proba")[:, 1]
            cv_auc = roc_auc_score(y, cv_probs)
            delta = cv_auc - elo_auc
            print(f"{label:<30} {cv_auc:>8.4f} {delta:>+8.4f}")

        print(f"  (Ridge ref: Elo+PA = 0.5969 / +0.0093)")

    print(f"\nTotal: {time.time()-t_total:.0f}s")


if __name__ == "__main__":
    run()
