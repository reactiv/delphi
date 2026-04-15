"""Test nonlinear aggregation of Ridge coefficients.

Approaches:
1. Batter × SP interaction products (matchup-specific)
2. Batter - SP advantage features
3. Composites (power/discipline/contact)
4. Run production proxy via linear weights
All evaluated via walk-forward LightGBM.
"""
from __future__ import annotations

import time
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, log_loss

from src.mlb import config
from src.mlb.game_predict import compute_elo, compute_park_factors
from src.mlb.roster_projection import build_actual_team_assignments

# Only non-zero coefficients
ACTIVE = ["coef_K", "coef_BB", "coef_H", "coef_XBH", "coef_HR", "coef_barrel"]


def run():
    t_total = time.time()

    games = pd.read_parquet(config.PARSED_DIR / "games.parquet")
    games = games[games["status"] == "STATUS_FINAL"].copy()
    games = games.sort_values("game_date").reset_index(drop=True)
    games["game_date"] = pd.to_datetime(games["game_date"])
    games = compute_park_factors(games)
    games = compute_elo(games)

    pa = pd.concat([
        pd.read_parquet(config.PARSED_DIR / f"plate_appearances_{s}.parquet")
        for s in config.SEASONS
        if (config.PARSED_DIR / f"plate_appearances_{s}.parquet").exists()
    ])

    bat_coefs = pd.read_parquet(config.FEATURES_DIR / "ridge_batter_coefs.parquet")
    pit_coefs = pd.read_parquet(config.FEATURES_DIR / "ridge_pitcher_coefs.parquet")
    game_period = pd.read_parquet(config.FEATURES_DIR / "ridge_game_period.parquet")

    rosters = build_actual_team_assignments(pa, games)
    rosters = rosters.merge(game_period, on="game_id", how="inner")

    # Split batters and SP
    bat_roster = rosters[rosters["is_sp"] == 0].merge(
        bat_coefs[["player_id", "period"] + ACTIVE], on=["player_id", "period"], how="left"
    )
    sp_roster = rosters[rosters["is_sp"] == 1].merge(
        pit_coefs[["player_id", "period"] + ACTIVE], on=["player_id", "period"], how="left"
    )
    for col in ACTIVE:
        bat_roster[col] = bat_roster[col].fillna(0)
        sp_roster[col] = sp_roster[col].fillna(0)

    # ── Build game-level features ──
    print("Building features...", flush=True)

    # Get SP coefs per game per side for matchup computation
    sp_by_game = {}
    for _, row in sp_roster.iterrows():
        gid = row["game_id"]
        side = "home" if row["is_home"] == 1 else "away"
        if gid not in sp_by_game:
            sp_by_game[gid] = {}
        sp_by_game[gid][side] = {c: row[c] for c in ACTIVE}

    rows = []
    for gid, group in bat_roster.groupby("game_id"):
        sp_info = sp_by_game.get(gid)
        if sp_info is None or "home" not in sp_info or "away" not in sp_info:
            continue

        r = {"game_id": gid}

        for side, opp_sp_side in [("home", "away"), ("away", "home")]:
            bats = group[group["is_home"] == (1 if side == "home" else 0)]
            opp_sp = sp_info[opp_sp_side]
            my_sp = sp_info[side]

            if len(bats) == 0:
                for col in ACTIVE:
                    r[f"{side}_bat_{col}"] = 0
                    r[f"{side}_sp_{col}"] = my_sp[col]
                    r[f"{side}_prod_{col}"] = 0
                    r[f"{side}_adv_{col}"] = 0
                continue

            bat_vals = bats[ACTIVE].values  # (n_batters, 6)
            sp_vals = np.array([opp_sp[c] for c in ACTIVE])  # (6,)

            # 1. Simple means
            bat_mean = bat_vals.mean(axis=0)
            for i, col in enumerate(ACTIVE):
                r[f"{side}_bat_{col}"] = bat_mean[i]
                r[f"{side}_sp_{col}"] = my_sp[col]

            # 2. Interaction products: bat_coef * opposing_SP_coef, per batter, then mean
            products = bat_vals * sp_vals[None, :]  # (n_batters, 6)
            prod_mean = products.mean(axis=0)
            for i, col in enumerate(ACTIVE):
                r[f"{side}_prod_{col}"] = prod_mean[i]

            # 3. Advantage: bat_coef - opposing_SP_coef (for bat-favourable labels)
            advantages = bat_vals - sp_vals[None, :]
            adv_mean = advantages.mean(axis=0)
            for i, col in enumerate(ACTIVE):
                r[f"{side}_adv_{col}"] = adv_mean[i]

            # 4. Composites
            power = 0.5 * bat_vals[:, ACTIVE.index("coef_HR")] + \
                    0.3 * bat_vals[:, ACTIVE.index("coef_XBH")] + \
                    0.2 * bat_vals[:, ACTIVE.index("coef_barrel")]
            discipline = -bat_vals[:, ACTIVE.index("coef_K")] + bat_vals[:, ACTIVE.index("coef_BB")]
            contact = bat_vals[:, ACTIVE.index("coef_H")]

            r[f"{side}_power"] = power.mean()
            r[f"{side}_discipline"] = discipline.mean()
            r[f"{side}_contact"] = contact.mean()

            # SP composites
            sp_power = 0.5 * my_sp["coef_HR"] + 0.3 * my_sp["coef_XBH"] + 0.2 * my_sp["coef_barrel"]
            sp_discipline = -my_sp["coef_K"] + my_sp["coef_BB"]
            sp_contact = my_sp["coef_H"]
            r[f"{side}_sp_power"] = sp_power
            r[f"{side}_sp_discipline"] = sp_discipline
            r[f"{side}_sp_contact"] = sp_contact

            # 5. Run proxy per batter (linear weights on log-odds, approximate)
            run_proxy = (
                -0.017 * bat_vals[:, ACTIVE.index("coef_K")]
                + 0.005 * bat_vals[:, ACTIVE.index("coef_BB")]
                + 0.025 * bat_vals[:, ACTIVE.index("coef_H")]
                + 0.020 * bat_vals[:, ACTIVE.index("coef_XBH")]
                + 0.014 * bat_vals[:, ACTIVE.index("coef_HR")]
                + 0.011 * bat_vals[:, ACTIVE.index("coef_barrel")]
            )
            r[f"{side}_run_proxy"] = run_proxy.mean()

        rows.append(r)

    feat_df = pd.DataFrame(rows)

    # Compute diffs
    for col in ACTIVE:
        feat_df[f"bat_{col}_diff"] = feat_df[f"home_bat_{col}"] - feat_df[f"away_bat_{col}"]
        feat_df[f"sp_{col}_diff"] = feat_df[f"away_sp_{col}"] - feat_df[f"home_sp_{col}"]
        feat_df[f"prod_{col}_diff"] = feat_df[f"home_prod_{col}"] - feat_df[f"away_prod_{col}"]
        feat_df[f"adv_{col}_diff"] = feat_df[f"home_adv_{col}"] - feat_df[f"away_adv_{col}"]

    for comp in ["power", "discipline", "contact"]:
        feat_df[f"{comp}_diff"] = feat_df[f"home_{comp}"] - feat_df[f"away_{comp}"]
        feat_df[f"sp_{comp}_diff"] = feat_df[f"away_sp_{comp}"] - feat_df[f"home_sp_{comp}"]

    feat_df["run_proxy_diff"] = feat_df["home_run_proxy"] - feat_df["away_run_proxy"]

    # Merge with games
    eval_games = games[games["season"].isin(config.TEST_SEASONS)].dropna(subset=["home_win"])
    eval_games = eval_games.merge(feat_df, on="game_id", how="inner")
    eval_games["elo_prob"] = 1.0 / (1.0 + 10 ** (
        -(eval_games["elo_home"] - eval_games["elo_away"] + config.ELO_HOME_ADV) / 400))

    print(f"  {len(eval_games)} games")

    # ── Feature configs ──
    bat_diff = [f"bat_{c}_diff" for c in ACTIVE]
    sp_diff = [f"sp_{c}_diff" for c in ACTIVE]
    prod_diff = [f"prod_{c}_diff" for c in ACTIVE]
    adv_diff = [f"adv_{c}_diff" for c in ACTIVE]
    comp_diff = [f"{c}_diff" for c in ["power", "discipline", "contact"]]
    sp_comp_diff = [f"sp_{c}_diff" for c in ["power", "discipline", "contact"]]

    configs = {
        "elo+diffs(6active)":        ["elo_prob"] + bat_diff + sp_diff,
        "elo+products":              ["elo_prob"] + prod_diff,
        "elo+advantages":            ["elo_prob"] + adv_diff,
        "elo+diffs+products":        ["elo_prob"] + bat_diff + sp_diff + prod_diff,
        "elo+diffs+advantages":      ["elo_prob"] + bat_diff + sp_diff + adv_diff,
        "elo+composites":            ["elo_prob"] + comp_diff + sp_comp_diff,
        "elo+run_proxy":             ["elo_prob", "run_proxy_diff"],
        "elo+diffs+prods+advs":      ["elo_prob"] + bat_diff + sp_diff + prod_diff + adv_diff,
        "elo+comps+prods":           ["elo_prob"] + comp_diff + sp_comp_diff + prod_diff,
    }

    # ── Walk-forward eval ──
    print(f"\n{'='*90}")
    print("WALK-FORWARD LightGBM")
    print(f"{'='*90}")

    for name, feat_cols in configs.items():
        print(f"\n  {name} ({len(feat_cols)} feat)")
        print(f"  {'Season':>6} {'n_tr':>6} {'n_te':>5} {'AUC':>8} {'LL':>8} {'Elo':>8} {'ΔAUC':>8}")
        print(f"  {'-'*55}")

        all_p, all_y, all_e = [], [], []
        for ts in config.TEST_SEASONS:
            tr = eval_games[eval_games["season"] < ts]
            te = eval_games[eval_games["season"] == ts]
            if len(tr) < 100 or len(te) < 50:
                continue

            cols = [c for c in feat_cols if c in tr.columns]
            X_tr = tr[cols].fillna(0).values
            X_te = te[cols].fillna(0).values
            y_tr = tr["home_win"].values
            y_te = te["home_win"].values

            td = pd.to_datetime(tr["game_date"])
            sw = np.exp(-np.log(2) * (td.max() - td).dt.days.values / 365)

            vs = max(int(len(X_tr) * 0.05), 50)
            model = lgb.LGBMClassifier(
                objective="binary", metric="binary_logloss",
                n_estimators=800, max_depth=3, learning_rate=0.03,
                subsample=0.7, colsample_bytree=0.6,
                reg_alpha=1.0, reg_lambda=3.0, min_child_samples=50,
                verbose=-1, random_state=42)
            model.fit(X_tr[:-vs], y_tr[:-vs], sample_weight=sw[:-vs],
                      eval_set=[(X_tr[-vs:], y_tr[-vs:])],
                      callbacks=[lgb.early_stopping(30, verbose=False)])

            pred = model.predict_proba(X_te)[:, 1]
            auc = roc_auc_score(y_te, pred)
            ll = log_loss(y_te, pred)
            ea = roc_auc_score(y_te, te["elo_prob"].values)
            print(f"  {ts:>6} {len(tr):>6} {len(te):>5} {auc:>8.4f} {ll:>8.4f} {ea:>8.4f} {auc-ea:>+8.4f}")

            all_p.extend(pred); all_y.extend(y_te); all_e.extend(te["elo_prob"].values)

        oa = roc_auc_score(all_y, all_p)
        ol = log_loss(all_y, all_p)
        oe = roc_auc_score(all_y, all_e)
        print(f"  {'TOTAL':>6} {'':>6} {len(all_y):>5} {oa:>8.4f} {ol:>8.4f} {oe:>8.4f} {oa-oe:>+8.4f}")

    print(f"\nTotal: {time.time()-t_total:.0f}s")


if __name__ == "__main__":
    run()
