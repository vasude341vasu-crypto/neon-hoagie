"""
Neon Hoagie Regression ML — Production & Strict-OOS Training Pipeline (`train.py`).

Locked Champion Architecture (Selected strictly on < 2026-01-01 4-Fold Purged Walk-Forward):
  * Strategy     : H1 Hoagie Breakout (Mother + 2..12 strict inside bars) resolved intrabar on M5.
  * Session      : Institutional Liquidity Window 07:00 - 19:59 MT5 Server Time | EOD Close 23:00.
  * Features     : `HOAGIE_60` — 60 strictly causal, fixed-window features (< 1e-13 Python <-> MQL5 parity).
  * 4-Head Orthogonal Multi-Family Regression Ensemble (`Quad_XGB_LGB_CB_MFE`, 20 boosters total):
      1. Head 1 (`xgb_ev`, 5 seeds)  : XGBoost Monotone L2 Blended-EV Regressor (weight 0.35)
      2. Head 2 (`lgb_ev`, 5 seeds)  : LightGBM Monotone L2 Blended-EV Regressor (weight 0.25)
      3. Head 3 (`cb_ev`,  5 seeds)  : CatBoost Oblivious-Tree RMSE Blended-EV Regressor (weight 0.25)
      4. Head 4 (`lgb_mfe`, 5 seeds) : LightGBM Huber MFE Excursion Regressor (weight 0.15)
  * Blended Target: `0.50 * clip(R_tp2_eod, -1.15, 2.15) + 0.50 * clip(R_be1_lk2_eod, -1.15, 3.50)`
  * Composite Score:
      `Score = 0.35*z(XGB) + 0.25*z(LGB) + 0.25*z(CB) + 0.15*z(MFE)`
      with `fx_cross_buffer = 0.45` on wide-spread non-JPY FX crosses (all 37 symbols active).
  * Exit Profile : 2-Stage Asymmetric Profit Lock (`BE@+1.0R (+0.02R)` -> `Lock +1.0R @ +2.0R` -> `EOD 23:00`).
  * Dual Outputs :
      1. `models/oos_*`  : Trained STRICTLY `< 2026-01-01` (for 100% leak-free 2026 Strategy Tester OOS!)
      2. `models/prod_*` : Trained on ALL available history up to `--end-date` (for Live/Demo trading!)
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from datetime import datetime
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor
from scipy.stats import spearmanr

import config as C
from strategy import (
    DOMAIN_MONOTONE,
    FEATURES,
    build_dataset,
    compute_stats,
    simulate_pension_portfolio,
)

warnings.filterwarnings("ignore")

SEEDS_5 = [42, 137, 2026, 777, 9999]
HALF_LIFE_DAYS = 548.0
SESSION_START_HOUR = 7
SESSION_END_HOUR = 19
FX_CROSS_BUFFER = 0.45

ENSEMBLE_WEIGHTS = {
    "xgb": 0.25,
    "lgb": 0.25,
    "cb": 0.25,
    "mfe": 0.25,
}

# Switchable Scoring & Calibration Profiles (all validated strictly on < 2026-01-01 WF folds)
SCORE_PROFILES = {
    "hyb50_eq": {
        "label": "W5_Hyb50+EqQuad (25/25/25/25)",
        "weights": {"xgb": 0.25, "lgb": 0.25, "cb": 0.25, "mfe": 0.25},
        "alpha_ac": 0.50,
    },
    "perac_himfe": {
        "label": "W7_PerACZ+HiMFE (25/20/20/35)",
        "weights": {"xgb": 0.25, "lgb": 0.20, "cb": 0.20, "mfe": 0.35},
        "alpha_ac": 1.00,
    },
    "global_legacy": {
        "label": "A0_Global_Legacy (35/25/25/15)",
        "weights": {"xgb": 0.35, "lgb": 0.25, "cb": 0.25, "mfe": 0.15},
        "alpha_ac": 0.00,
    },
}
DEFAULT_PROFILE = "hyb50_eq"
AC_SHRINK_MIN_N = 80


def compute_ac_stats(vals: np.ndarray, acs: np.ndarray, min_n: int = AC_SHRINK_MIN_N) -> Dict[int, Tuple[float, float]]:
    """Compute per-asset-class (mu, sd) shrunk toward global stats when validation count < min_n."""
    g_mu = float(np.mean(vals))
    g_sd = max(float(np.std(vals)), 1e-9)
    out: Dict[int, Tuple[float, float]] = {}
    for ac in range(len(C.ASSET_CODES)):
        m = (acs == ac)
        n = int(m.sum())
        if n == 0:
            out[ac] = (g_mu, g_sd)
            continue
        w = min(1.0, n / float(min_n))
        mu = w * float(np.mean(vals[m])) + (1.0 - w) * g_mu
        sd = w * max(float(np.std(vals[m])), 1e-9) + (1.0 - w) * g_sd
        out[ac] = (mu, max(sd, 1e-9))
    return out


def compute_profile_score(
    px: np.ndarray,
    pl: np.ndarray,
    pc: np.ndarray,
    pm: np.ndarray,
    acs: np.ndarray,
    cal: dict,
    profile: str = DEFAULT_PROFILE,
) -> np.ndarray:
    """Compute exact composite score for any switchable profile (`hyb50_eq`, `perac_himfe`, `global_legacy`)."""
    cfg = SCORE_PROFILES[profile]
    w = cfg["weights"]
    alpha = float(cfg["alpha_ac"])

    z_g = (
        w["xgb"] * zscore(px, cal["xgb_mu"], cal["xgb_sd"])
        + w["lgb"] * zscore(pl, cal["lgb_mu"], cal["lgb_sd"])
        + w["cb"]  * zscore(pc, cal["cb_mu"],  cal["cb_sd"])
        + w["mfe"] * zscore(pm, cal["mfe_mu"], cal["mfe_sd"])
    )
    if alpha <= 0.0:
        return z_g

    ac_map = {int(row["ac"]): row for row in cal["ac_cal"]}
    z_ac = np.zeros_like(z_g, dtype=np.float64)
    for ac_i, row in ac_map.items():
        m = (acs == ac_i)
        if np.any(m):
            z_ac[m] = (
                w["xgb"] * zscore(px[m], row["xgb_mu"], row["xgb_sd"])
                + w["lgb"] * zscore(pl[m], row["lgb_mu"], row["lgb_sd"])
                + w["cb"]  * zscore(pc[m], row["cb_mu"],  row["cb_sd"])
                + w["mfe"] * zscore(pm[m], row["mfe_mu"], row["mfe_sd"])
            )
    return (1.0 - alpha) * z_g + alpha * z_ac


def parse_end_date(raw: str) -> pd.Timestamp | None:
    s = (raw or "").strip()
    if not s or s.lower() == "latest":
        return None
    for fmt in ("%Y-%m-%d", "%d.%m.%Y", "%Y.%m.%d"):
        try:
            return pd.Timestamp(datetime.strptime(s, fmt))
        except ValueError:
            continue
    raise SystemExit(f"Invalid --end-date format '{raw}'. Use YYYY-MM-DD or DD.MM.YYYY.")


def recency_weights(dates: pd.Series, ref_date: pd.Timestamp) -> np.ndarray:
    age = (pd.Timestamp(ref_date) - pd.to_datetime(dates)).dt.days.to_numpy(dtype=np.float64)
    w = np.power(0.5, np.clip(age, 0.0, None) / HALF_LIFE_DAYS)
    return w / np.mean(w)


def zscore(x: np.ndarray, mu: float, sd: float) -> np.ndarray:
    return (np.asarray(x, dtype=np.float64) - float(mu)) / max(float(sd), 1e-9)


def make_blended_ev_target(df: pd.DataFrame) -> np.ndarray:
    r1 = np.clip(df["R_tp2_eod"].to_numpy(dtype=np.float64), -1.15, 2.15)
    r2 = np.clip(df["R_be1_lk2_eod"].to_numpy(dtype=np.float64), -1.15, 3.50)
    return 0.50 * r1 + 0.50 * r2


def make_mfe_target(df: pd.DataFrame) -> np.ndarray:
    return np.clip(df["mfe_eod"].to_numpy(dtype=np.float64), 0.0, 4.50)


def filter_institutional_universe(df: pd.DataFrame) -> pd.DataFrame:
    """Apply locked institutional session & execution quality guards (exact MQL5 match)."""
    m = (
        (df["hour_server"] >= SESSION_START_HOUR)
        & (df["hour_server"] <= SESSION_END_HOUR)
        & (df["opp_touched"] == 0)
        & (df["spread_risk"] <= C.MAX_SPREAD_TO_RISK)
        & (df["gap_chase_ratio"] <= C.MAX_GAP_CHASE_RATIO)
    )
    return df.loc[m].copy().reset_index(drop=True)


def fit_quad_bundle(tr: pd.DataFrame, va: pd.DataFrame, seeds: List[int] = SEEDS_5) -> dict:
    """
    Fit the locked 4-head 5-seed Orthogonal Multi-Family Regression Ensemble
    (20 boosters total: 5 XGB + 5 LGBM EV + 5 CatBoost EV + 5 LGBM MFE).
    """
    Xtr = tr[FEATURES].to_numpy(dtype=np.float32)
    Xva = va[FEATURES].to_numpy(dtype=np.float32)
    w_tr = recency_weights(tr["date"], tr["date"].max())

    y_ev_tr = make_blended_ev_target(tr)
    y_ev_va = make_blended_ev_target(va)
    y_mf_tr = make_mfe_target(tr)
    y_mf_va = make_mfe_target(va)

    mono_vec = [DOMAIN_MONOTONE.get(c, 0) for c in FEATURES]
    cat_idx = [0, 1]  # symbol_code, asset_code

    xgb_models, lgb_models, cb_models, mfe_models = [], [], [], []
    lgb_iters, mfe_iters = [], []
    va_xgb, va_lgb, va_cb, va_mfe = [], [], [], []

    lgb_ev_params = dict(
        objective="regression", metric="rmse",
        learning_rate=0.02, num_leaves=15, max_depth=5,
        min_data_in_leaf=150, feature_fraction=0.65,
        bagging_fraction=0.80, bagging_freq=1,
        lambda_l1=3.0, lambda_l2=25.0, cat_l2=50.0, cat_smooth=50.0,
        monotone_constraints=mono_vec, verbose=-1, n_jobs=-1,
    )
    lgb_mfe_params = dict(
        objective="huber", metric="mae", alpha=1.35,
        learning_rate=0.02, num_leaves=15, max_depth=5,
        min_data_in_leaf=150, feature_fraction=0.65,
        bagging_fraction=0.80, bagging_freq=1,
        lambda_l1=3.0, lambda_l2=25.0, cat_l2=50.0, cat_smooth=50.0,
        verbose=-1, n_jobs=-1,
    )

    for s in seeds:
        # 1. XGBoost Monotone L2 Direct-EV (with 40-tree floor matching LightGBM so noisy val never collapses to 1 tree)
        mx = xgb.XGBRegressor(
            objective="reg:squarederror", eval_metric="rmse",
            n_estimators=1200, learning_rate=0.02, max_depth=4,
            min_child_weight=160, subsample=0.80, colsample_bytree=0.65,
            reg_alpha=3.0, reg_lambda=30.0, monotone_constraints=tuple(mono_vec),
            early_stopping_rounds=80, tree_method="hist", n_jobs=-1, random_state=s,
        )
        mx.fit(Xtr, y_ev_tr, sample_weight=w_tr, eval_set=[(Xva, y_ev_va)], verbose=False)
        best_n = int(getattr(mx, "best_iteration", 0)) + 1
        if best_n < 40:
            mx = xgb.XGBRegressor(
                objective="reg:squarederror", eval_metric="rmse",
                n_estimators=40, learning_rate=0.02, max_depth=4,
                min_child_weight=160, subsample=0.80, colsample_bytree=0.65,
                reg_alpha=3.0, reg_lambda=30.0, monotone_constraints=tuple(mono_vec),
                tree_method="hist", n_jobs=-1, random_state=s,
            )
            mx.fit(Xtr, y_ev_tr, sample_weight=w_tr, verbose=False)
        xgb_models.append(mx)
        va_xgb.append(mx.predict(Xva))

        # 2. LightGBM Monotone L2 Direct-EV
        dtr1 = lgb.Dataset(Xtr, y_ev_tr, weight=w_tr, categorical_feature=cat_idx, free_raw_data=False)
        dva1 = lgb.Dataset(Xva, y_ev_va, categorical_feature=cat_idx, reference=dtr1)
        ml = lgb.train(dict(lgb_ev_params, seed=s), dtr1, 1500, valid_sets=[dva1], callbacks=[lgb.early_stopping(100, verbose=False)])
        it1 = max(int(ml.best_iteration), 40)
        lgb_models.append(ml)
        lgb_iters.append(it1)
        va_lgb.append(ml.predict(Xva, num_iteration=it1))

        # 3. CatBoost Oblivious-Tree RMSE Direct-EV (with 40-tree floor matching XGBoost/LightGBM)
        mc = CatBoostRegressor(
            loss_function="RMSE", iterations=1400, learning_rate=0.025,
            depth=5, l2_leaf_reg=30.0, random_strength=2.0, subsample=0.80,
            early_stopping_rounds=100, random_seed=s, thread_count=-1, verbose=False,
        )
        mc.fit(Xtr, y_ev_tr, sample_weight=w_tr, eval_set=(Xva, y_ev_va), verbose=False)
        if int(mc.tree_count_) < 40:
            mc = CatBoostRegressor(
                loss_function="RMSE", iterations=40, learning_rate=0.025,
                depth=5, l2_leaf_reg=30.0, random_strength=2.0, subsample=0.80,
                random_seed=s, thread_count=-1, verbose=False,
            )
            mc.fit(Xtr, y_ev_tr, sample_weight=w_tr, verbose=False)
        cb_models.append(mc)
        va_cb.append(mc.predict(Xva))

        # 4. LightGBM Huber MFE Excursion
        dtr2 = lgb.Dataset(Xtr, y_mf_tr, weight=w_tr, categorical_feature=cat_idx, free_raw_data=False)
        dva2 = lgb.Dataset(Xva, y_mf_va, categorical_feature=cat_idx, reference=dtr2)
        mm = lgb.train(dict(lgb_mfe_params, seed=s), dtr2, 1200, valid_sets=[dva2], callbacks=[lgb.early_stopping(100, verbose=False)])
        it2 = max(int(mm.best_iteration), 40)
        mfe_models.append(mm)
        mfe_iters.append(it2)
        va_mfe.append(mm.predict(Xva, num_iteration=it2))

    px_va = np.mean(va_xgb, axis=0)
    pl_va = np.mean(va_lgb, axis=0)
    pc_va = np.mean(va_cb, axis=0)
    pm_va = np.mean(va_mfe, axis=0)

    ac_va = va["asset_code"].to_numpy(dtype=np.int32)
    st_x = compute_ac_stats(px_va, ac_va)
    st_l = compute_ac_stats(pl_va, ac_va)
    st_c = compute_ac_stats(pc_va, ac_va)
    st_m = compute_ac_stats(pm_va, ac_va)
    ac_cal = [
        {
            "ac": int(ac_i),
            "name": C.ASSET_CODES[ac_i],
            "xgb_mu": st_x[ac_i][0], "xgb_sd": st_x[ac_i][1],
            "lgb_mu": st_l[ac_i][0], "lgb_sd": st_l[ac_i][1],
            "cb_mu":  st_c[ac_i][0], "cb_sd":  st_c[ac_i][1],
            "mfe_mu": st_m[ac_i][0], "mfe_sd": st_m[ac_i][1],
        }
        for ac_i in range(len(C.ASSET_CODES))
    ]

    cal = {
        "xgb_mu": float(np.mean(px_va)), "xgb_sd": float(np.std(px_va)),
        "lgb_mu": float(np.mean(pl_va)), "lgb_sd": float(np.std(pl_va)),
        "cb_mu":  float(np.mean(pc_va)), "cb_sd":  float(np.std(pc_va)),
        "mfe_mu": float(np.mean(pm_va)), "mfe_sd": float(np.std(pm_va)),
        "weights": ENSEMBLE_WEIGHTS,
        "fx_cross_buffer": FX_CROSS_BUFFER,
        "default_profile": DEFAULT_PROFILE,
        "ac_cal": ac_cal,
        "profiles": {},
    }
    for pname in SCORE_PROFILES:
        sc_p = compute_profile_score(px_va, pl_va, pc_va, pm_va, ac_va, cal, profile=pname)
        cal["profiles"][pname] = {
            "threshold_top5":  float(np.quantile(sc_p, 0.95)),
            "threshold_top8":  float(np.quantile(sc_p, 0.92)),
            "threshold_top10": float(np.quantile(sc_p, 0.90)),
        }
    cal["threshold_top5"]  = cal["profiles"][DEFAULT_PROFILE]["threshold_top5"]
    cal["threshold_top8"]  = cal["profiles"][DEFAULT_PROFILE]["threshold_top8"]
    cal["threshold_top10"] = cal["profiles"][DEFAULT_PROFILE]["threshold_top10"]
    cal["train_start"] = str(tr["date"].min().date())
    cal["train_end"] = str(tr["date"].max().date())
    cal["val_start"] = str(va["date"].min().date())
    cal["val_end"] = str(va["date"].max().date())
    cal["n_train"] = int(len(tr))
    cal["n_val"] = int(len(va))

    return {
        "xgb_models": xgb_models,
        "lgb_models": lgb_models, "lgb_iters": lgb_iters,
        "cb_models": cb_models,
        "mfe_models": mfe_models, "mfe_iters": mfe_iters,
        "cal": cal,
    }


def predict_quad_bundle(bundle: dict, df: pd.DataFrame) -> dict:
    X = df[FEATURES].to_numpy(dtype=np.float32)
    acs = df["asset_code"].to_numpy(dtype=np.int32)
    cal = bundle["cal"]
    w = cal["weights"]
    px = np.mean([m.predict(X) for m in bundle["xgb_models"]], axis=0)
    pl = np.mean([m.predict(X, num_iteration=it) for m, it in zip(bundle["lgb_models"], bundle["lgb_iters"])], axis=0)
    pc = np.mean([m.predict(X) for m in bundle["cb_models"]], axis=0)
    pm = np.mean([m.predict(X, num_iteration=it) for m, it in zip(bundle["mfe_models"], bundle["mfe_iters"])], axis=0)
    sc_hyb = compute_profile_score(px, pl, pc, pm, acs, cal, profile="hyb50_eq")
    sc_pac = compute_profile_score(px, pl, pc, pm, acs, cal, profile="perac_himfe")
    sc_glb = compute_profile_score(px, pl, pc, pm, acs, cal, profile="global_legacy")
    pred_ev_raw = (w["xgb"] * px + w["lgb"] * pl + w["cb"] * pc) / (w["xgb"] + w["lgb"] + w["cb"])
    return {
        "score": sc_hyb,
        "score_hyb50": sc_hyb,
        "score_perac": sc_pac,
        "score_global": sc_glb,
        "pred_ev_xgb": px,
        "pred_ev_lgb": pl,
        "pred_ev_cb": pc,
        "pred_ev_raw": pred_ev_raw,
        "pred_mfe": pm,
    }


def save_quad_bundle(bundle: dict, prefix: str) -> None:
    """Save all 20 boosters of a 4-head 5-seed ensemble to `models/`."""
    for i, m in enumerate(bundle["xgb_models"]):
        m.save_model(os.path.join(C.MODEL_DIR, f"{prefix}_xgb_s{i}.json"))
    for i, (m, it) in enumerate(zip(bundle["lgb_models"], bundle["lgb_iters"])):
        m.save_model(os.path.join(C.MODEL_DIR, f"{prefix}_lgb_s{i}.txt"), num_iteration=it)
    for i, m in enumerate(bundle["cb_models"]):
        m.save_model(os.path.join(C.MODEL_DIR, f"{prefix}_cb_s{i}.cbm"))
    for i, (m, it) in enumerate(zip(bundle["mfe_models"], bundle["mfe_iters"])):
        m.save_model(os.path.join(C.MODEL_DIR, f"{prefix}_mfe_s{i}.txt"), num_iteration=it)


def print_tier_table(df_eval: pd.DataFrame, preds: dict, cal: dict, title: str, log) -> dict:
    score = preds["score"]
    fxb = np.where(df_eval["asset_class"] == "fx_cross", cal["fx_cross_buffer"], 0.0)
    ic_lk2 = float(spearmanr(score, df_eval["R_be1_lk2_eod"].to_numpy()).statistic)
    ic_tp25 = float(spearmanr(score, df_eval["R_be1_tp25_eod"].to_numpy()).statistic)
    ic_mfe = float(spearmanr(preds["pred_mfe"], df_eval["mfe_eod"].to_numpy()).statistic)

    log(f"\n  [{title}] Setups={len(df_eval):,d} | RankIC(LK2)={ic_lk2:+.4f} | RankIC(TP25)={ic_tp25:+.4f} | RankIC(MFE)={ic_mfe:+.4f}")
    log(f"  {'Tier / Exit Strategy':40s} | {'N':>5s} | {'WR%':>5s} | {'AvgR':>7s} | {'SumR':>7s} | {'PF':>5s} | {'DD(R)':>5s} | {'Cal':>5s} | {'Shrp':>5s} | {'t':>5s} | {'Ret%':>6s} | {'DD%':>5s}")
    log("  " + "-" * 116)

    # Unfiltered baseline on same window
    _, s_raw = simulate_pension_portfolio(df_eval, np.ones(len(df_eval), bool), "R_be1_lk2_eod", "exit_eod_time")
    log(f"  {'Unfiltered Baseline (BE1+Lock2+EOD)':40s} | {s_raw['trades']:5d} | {s_raw['win_pct']:5.1f} | {s_raw['avg_r']:+7.4f} | {s_raw['total_r']:+7.1f} | {s_raw['pf']:5.2f} | {s_raw['max_dd']:5.1f} | {s_raw['calmar']:5.2f} | {s_raw['sharpe']:+5.2f} | {s_raw['tstat']:+5.2f} | {s_raw['ret_pct']:+5.1f}% | {s_raw['max_dd_pct']:4.1f}%")

    out = {"ic_lk2": round(ic_lk2, 4), "ic_tp25": round(ic_tp25, 4), "ic_mfe": round(ic_mfe, 4), "unfiltered": s_raw}
    tiers = [
        ("Top-5% Strict + FXBuf (BE1+Lock2+EOD)",   score >= (cal["threshold_top5"] + fxb),  "R_be1_lk2_eod"),
        ("Top-8% Champion + FXBuf (BE1+Lock2+EOD)", score >= (cal["threshold_top8"] + fxb),  "R_be1_lk2_eod"),
        ("Top-10% Active + FXBuf (BE1+Lock2+EOD)",  score >= (cal["threshold_top10"] + fxb), "R_be1_lk2_eod"),
        ("Top-8% Champion + FXBuf (BE1+2.5R+EOD)",  score >= (cal["threshold_top8"] + fxb),  "R_be1_tp25_eod"),
        ("Top-5% Strict + FXBuf (BE1+2.5R+EOD)",    score >= (cal["threshold_top5"] + fxb),  "R_be1_tp25_eod"),
        ("Top-8% Champion + FXBuf (BE1+Lk2+3R)",    score >= (cal["threshold_top8"] + fxb),  "R_be1_lk2_tp3_eod"),
        ("Top-8% Champion + FXBuf (Fixed 3R+EOD)",  score >= (cal["threshold_top8"] + fxb),  "R_tp3_eod"),
    ]
    champ_trades = None
    for tname, m, rcol in tiers:
        tdf, st = simulate_pension_portfolio(df_eval, m, rcol, "exit_eod_time")
        log(f"  {tname:40s} | {st['trades']:5d} | {st['win_pct']:5.1f} | {st['avg_r']:+7.4f} | {st['total_r']:+7.1f} | {st['pf']:5.2f} | {st['max_dd']:5.1f} | {st['calmar']:5.2f} | {st['sharpe']:+5.2f} | {st['tstat']:+5.2f} | {st['ret_pct']:+5.1f}% | {st['max_dd_pct']:4.1f}%")
        out[tname] = st
        if tname == "Top-8% Champion + FXBuf (BE1+Lock2+EOD)":
            champ_trades = tdf

    if champ_trades is not None and len(champ_trades) > 0:
        log("\n  Per-Asset-Class Breakdown (Top-8% Champion + FXBuf | BE1+Lock2+EOD):")
        ac_summary = {}
        for ac, g in champ_trades.groupby("asset_class"):
            st = compute_stats(g["R_be1_lk2_eod"].to_numpy(), g["date"].to_numpy())
            ac_summary[ac] = st
            log(f"    {ac:10s}: N={st['trades']:4d} | WR={st['win_pct']:5.1f}% | AvgR={st['avg_r']:+.4f} | SumR={st['total_r']:+6.1f}R | PF={st['pf']:.2f} | DD={st['max_dd']:4.1f}R")
        out["by_asset_class"] = ac_summary

        # Monthly breakdown
        champ_trades = champ_trades.copy()
        champ_trades["ym"] = champ_trades["date"].dt.strftime("%Y-%m")
        m_r = champ_trades.groupby("ym")["R_be1_lk2_eod"].agg(["count", "sum"])
        pos_m = int((m_r["sum"] > 0).sum())
        log(f"\n  Monthly Consistency: {pos_m}/{len(m_r)} positive months ({100.0*pos_m/max(len(m_r),1):.1f}%)")
        if len(m_r) <= 15:
            m_str = " | ".join(f"{ym}:{row['sum']:+.1f}R({int(row['count'])})" for ym, row in m_r.iterrows())
            log(f"    {m_str}")

        # Top & bottom symbols
        sym_r = champ_trades.groupby("symbol")["R_be1_lk2_eod"].agg(["count", "mean", "sum"]).sort_values("sum", ascending=False)
        top5_s = ", ".join(f"{s}({r['sum']:+.1f}R,n={int(r['count'])})" for s, r in sym_r.head(8).iterrows())
        bot5_s = ", ".join(f"{s}({r['sum']:+.1f}R,n={int(r['count'])})" for s, r in sym_r.tail(5).iterrows())
        log(f"  Top Symbols   : {top5_s}")
        log(f"  Bottom Symbols: {bot5_s}")
    return out


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="Re-download MT5 data and rebuild dataset cache")
    ap.add_argument("--skip-wf", action="store_true", help="Skip Stage 1 walk-forward replay (faster retrain)")
    ap.add_argument("--end-date", default=C.TRAIN_END_DATE_ENV, help="Optional cutoff date for prod model (YYYY-MM-DD)")
    args = ap.parse_args()

    end_cutoff = parse_end_date(args.end_date)
    df_all, specs = build_dataset(cached=not args.refresh, refresh_mt5=args.refresh)
    data = filter_institutional_universe(df_all)

    lines: List[str] = []

    def log(msg: str = ""):
        print(msg, flush=True)
        lines.append(str(msg))

    log("=" * 116)
    log(f"NEON HOAGIE REGRESSION ML — CHIEF PENSION FUND PRODUCTION TRAINING ({datetime.now():%Y-%m-%d %H:%M:%S})")
    log("=" * 116)
    log(f"Universe : {len(C.SYMBOLS_TO_TRAIN)} Symbols | Guarded Setups (07:00-19:59): {len(data):,d} [{data['date'].min().date()} .. {data['date'].max().date()}]")
    log(f"Model    : Quad_XGB_LGB_CB_MFE (20 Boosters: 5x XGB-Mono + 5x LGBM-Mono + 5x CatBoost + 5x LGBM-MFE)")
    log(f"Exits    : 2-Stage Asymmetric Profit Lock (BE@+1.0R +0.02R -> Lock+1.0R@+2.0R -> EOD 23:00)")
    log(f"Holdout  : Strict Untouched Final Holdout >= {C.HOLDOUT_START_DATE}")

    # =========================================================================
    # STAGE 1: 4-FOLD PURGED EXPANDING WALK-FORWARD OOS (2023-01 .. 2025-12)
    # =========================================================================
    wf_summary = None
    if not args.skip_wf:
        log("\n" + "=" * 116)
        log("STAGE 1: 3-YEAR PURGED EXPANDING WALK-FORWARD OOS (2023-01-01 .. 2025-12-31)")
        log("=" * 116)
        wf_parts = []
        for fname, tr_e, va_s, va_e, oo_s, oo_e in C.WF_FOLDS:
            tr = data[(data["date"] <= tr_e) & (data["purge_exit_time"] < va_s)].copy()
            va = data[(data["date"] >= va_s) & (data["date"] <= va_e) & (data["purge_exit_time"] < oo_s)].copy()
            oo = data[(data["date"] >= oo_s) & (data["date"] <= oo_e)].copy()

            bun = fit_quad_bundle(tr, va, SEEDS_5)
            pr = predict_quad_bundle(bun, oo)
            part = oo.copy()
            part["fold"] = fname
            part["score"] = pr["score_hyb50"]
            part["score_perac"] = pr["score_perac"]
            part["score_global"] = pr["score_global"]
            part["pred_mfe"] = pr["pred_mfe"]
            part["th5"] = bun["cal"]["profiles"]["hyb50_eq"]["threshold_top5"]
            part["th8"] = bun["cal"]["profiles"]["hyb50_eq"]["threshold_top8"]
            part["th10"] = bun["cal"]["profiles"]["hyb50_eq"]["threshold_top10"]
            part["th8_perac"] = bun["cal"]["profiles"]["perac_himfe"]["threshold_top8"]
            part["th8_global"] = bun["cal"]["profiles"]["global_legacy"]["threshold_top8"]
            wf_parts.append(part)

            # Print fold quick summary
            fxb = np.where(part["asset_class"] == "fx_cross", FX_CROSS_BUFFER, 0.0)
            _, sf = simulate_pension_portfolio(part, pr["score"] >= (bun["cal"]["threshold_top8"] + fxb), "R_be1_lk2_eod", "exit_eod_time")
            log(f"  {fname:14s} ({oo_s}..{oo_e}): Top8+FXBuf N={sf['trades']:3d} | WR={sf['win_pct']:5.1f}% | AvgR={sf['avg_r']:+.4f} | SumR={sf['total_r']:+6.1f}R | PF={sf['pf']:.2f} | DD={sf['max_dd']:4.1f}R | Shrp={sf['sharpe']:+.2f}")

        wf_df = pd.concat(wf_parts, ignore_index=True)
        # Normalize fold thresholds via relative score margin (`score - th8`) for pooled display
        fxb_wf = np.where(wf_df["asset_class"] == "fx_cross", FX_CROSS_BUFFER, 0.0)
        log("\n  Pooled 3-Year Walk-Forward OOS Summary (2023-01 .. 2025-12, per-fold calibrated thresholds):")
        for lbl, m, rcol in [
            ("Unfiltered Baseline (BE1+Lock2+EOD)", np.ones(len(wf_df), bool), "R_be1_lk2_eod"),
            ("W5 Hyb50+EqQuad Top-5% (BE1+Lock2+EOD)", wf_df["score"] >= (wf_df["th5"] + fxb_wf), "R_be1_lk2_eod"),
            ("W5 Hyb50+EqQuad Top-8% (BE1+Lock2+EOD)", wf_df["score"] >= (wf_df["th8"] + fxb_wf), "R_be1_lk2_eod"),
            ("W5 Hyb50+EqQuad Top-10% (BE1+Lock2+EOD)", wf_df["score"] >= (wf_df["th10"] + fxb_wf), "R_be1_lk2_eod"),
            ("W7 PerACZ+HiMFE Top-8% (BE1+Lock2+EOD)", wf_df["score_perac"] >= (wf_df["th8_perac"] + fxb_wf), "R_be1_lk2_eod"),
            ("A0 Global Legacy Top-8% (BE1+Lock2+EOD)", wf_df["score_global"] >= (wf_df["th8_global"] + fxb_wf), "R_be1_lk2_eod"),
        ]:
            _, st = simulate_pension_portfolio(wf_df, m, rcol, "exit_eod_time")
            log(f"    {lbl:42s}: N={st['trades']:4d} | WR={st['win_pct']:5.1f}% | AvgR={st['avg_r']:+.4f} | SumR={st['total_r']:+7.1f}R | PF={st['pf']:.2f} | DD={st['max_dd']:4.1f}R | Cal={st['calmar']:4.2f} | Shrp={st['sharpe']:+.2f} | t={st['tstat']:+.2f} | Ret={st['ret_pct']:+5.1f}% | DD%={st['max_dd_pct']:4.1f}%")
            if lbl == "W5 Hyb50+EqQuad Top-8% (BE1+Lock2+EOD)":
                wf_summary = st

    # =========================================================================
    # STAGE 2: STRICTLY UNTOUCHED FINAL 2026 OOS HOLDOUT (UNLOCKED ONCE!)
    # =========================================================================
    log("\n" + "=" * 116)
    log(f"STAGE 2: STRICTLY UNTOUCHED FINAL 2026 OOS HOLDOUT ({C.HOLDOUT_START_DATE} .. {data['date'].max().date()})")
    log("=" * 116)

    ho_ts = pd.Timestamp(C.HOLDOUT_START_DATE)
    # Train strictly < 2025-06-01, Purge 2 days, Val 2025-06-03 .. 2025-12-29 (purged < 2026-01-01)
    oos_tr_end = pd.Timestamp("2025-05-31")
    oos_va_start = pd.Timestamp("2025-06-03")
    oos_va_end = pd.Timestamp("2025-12-29")

    tr_oos = data[(data["date"] <= oos_tr_end) & (data["purge_exit_time"] < oos_va_start)].copy()
    va_oos = data[(data["date"] >= oos_va_start) & (data["date"] <= oos_va_end) & (data["purge_exit_time"] < ho_ts)].copy()
    te_2026 = data[data["date"] >= ho_ts].copy()

    ho_span = f"{te_2026['date'].min().date()}..{te_2026['date'].max().date()}" if len(te_2026) else "EMPTY"
    log(f"  OOS Build Split: Train={len(tr_oos):,d} [{tr_oos['date'].min().date()}..{tr_oos['date'].max().date()}] | "
        f"Val={len(va_oos):,d} [{va_oos['date'].min().date()}..{va_oos['date'].max().date()}] | "
        f"UNSEEN 2026={len(te_2026):,d} [{ho_span}]")

    oos_bundle = fit_quad_bundle(tr_oos, va_oos, SEEDS_5)
    save_quad_bundle(oos_bundle, "oos")

    if len(te_2026) > 0:
        pr_2026 = predict_quad_bundle(oos_bundle, te_2026)
        oos_2026_report = print_tier_table(te_2026, pr_2026, oos_bundle["cal"], "STRICT UNSEEN 2026 HOLDOUT [W5_Hyb50+EqQuad]", log)

        # Print side-by-side 2026 OOS comparison across all 3 switchable profiles
        fxb_26 = np.where(te_2026["asset_class"] == "fx_cross", FX_CROSS_BUFFER, 0.0)
        log("\n  Switchable Profile Comparison on Strictly Unseen 2026 Holdout (Top-8% + FXBuf | BE1+Lock2+EOD):")
        oos_profiles_summary = {}
        for pname, sc_key in [("hyb50_eq", "score_hyb50"), ("perac_himfe", "score_perac"), ("global_legacy", "score_global")]:
            th8_p = oos_bundle["cal"]["profiles"][pname]["threshold_top8"]
            t_p, st_p = simulate_pension_portfolio(te_2026, pr_2026[sc_key] >= (th8_p + fxb_26), "R_be1_lk2_eod", "exit_eod_time")
            exc_p = t_p[t_p["asset_code"] != 4]
            exc_r = float(exc_p["R_be1_lk2_eod"].sum()) if len(exc_p) else 0.0
            oos_profiles_summary[pname] = dict(st_p, ex_crypto_r=round(exc_r, 2))
            log(f"    {SCORE_PROFILES[pname]['label']:34s}: N={st_p['trades']:3d} | WR={st_p['win_pct']:5.1f}% | SumR={st_p['total_r']:+6.1f}R | PF={st_p['pf']:.2f} | Cal={st_p['calmar']:4.2f} | Shrp={st_p['sharpe']:+.2f} | Ret={st_p['ret_pct']:+5.1f}% | DD={st_p['max_dd_pct']:4.1f}% | ExCrypto={exc_r:+5.1f}R")
        oos_2026_report["switchable_profiles"] = oos_profiles_summary
        t26_df, _ = simulate_pension_portfolio(
            te_2026.assign(score=pr_2026["score"], pred_ev=pr_2026["pred_ev_raw"], pred_mfe=pr_2026["pred_mfe"]),
            pr_2026["score"] >= (oos_bundle["cal"]["threshold_top8"] + fxb_26),
            "R_be1_lk2_eod",
            "exit_eod_time",
        )
        t26_df[["time", "exit_eod_time", "symbol", "asset_class", "direction", "mother_high", "mother_low",
                "entry_price", "sl_price", "score", "pred_ev", "pred_mfe", "R_be1_lk2_eod", "R_be1_tp25_eod", "mfe_eod"]].to_csv(
            os.path.join(C.REPORT_DIR, "oos_2026_trades.csv"), index=False
        )
    else:
        oos_2026_report = None
        log("  (No >= holdout_start_date rows found; skipping Stage 2 holdout table.)")

    # =========================================================================
    # STAGE 3: LIVE PRODUCTION FULL-DATA REFIT (UP TO END_DATE / LATEST)
    # =========================================================================
    log("\n" + "=" * 116)
    log("STAGE 3: LIVE PRODUCTION 5-SEED REFIT (20 BOOSTERS)")
    log("=" * 116)
    prod_data = data[data["date"] <= end_cutoff].copy() if end_cutoff is not None else data.copy()
    if len(prod_data) < 2000:
        raise SystemExit(f"Insufficient training rows ({len(prod_data)}) for --end-date {args.end_date}.")
    max_dt = prod_data["date"].max()
    # Trailing ~7 months strictly for calibration + early stopping, 3-day purge gap
    prod_va_start = max_dt - pd.Timedelta(days=210)
    prod_tr_end = prod_va_start - pd.Timedelta(days=3)

    tr_prod = prod_data[(prod_data["date"] <= prod_tr_end) & (prod_data["purge_exit_time"] < prod_va_start)].copy()
    va_prod = prod_data[prod_data["date"] >= prod_va_start].copy()
    if tr_prod.empty or va_prod.empty:
        raise SystemExit(f"Empty prod split (train={len(tr_prod)}, val={len(va_prod)}) for --end-date {args.end_date}.")

    log(f"  Prod Build Split: Train={len(tr_prod):,d} [{tr_prod['date'].min().date()}..{tr_prod['date'].max().date()}] | "
        f"Val={len(va_prod):,d} [{va_prod['date'].min().date()}..{va_prod['date'].max().date()}]")

    prod_bundle = fit_quad_bundle(tr_prod, va_prod, SEEDS_5)
    save_quad_bundle(prod_bundle, "prod")

    # Preserve previous WF summary if `--skip-wf` was used
    if wf_summary is None and os.path.exists(C.META_FILE):
        try:
            with open(C.META_FILE, "r", encoding="utf-8") as fh:
                prev_meta = json.load(fh)
            wf_summary = prev_meta.get("wf_2023_2025_summary")
        except Exception:
            pass

    # Save complete metadata JSON for `to_onnx.py`
    meta = {
        "trained_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "architecture": "Quad_XGB_LGB_CB_MFE_Regression_5Seed",
        "features": FEATURES,
        "n_features": len(FEATURES),
        "n_seeds": len(SEEDS_5),
        "seeds": SEEDS_5,
        "symbols": list(C.SYMBOLS_TO_TRAIN),
        "symbol_specs": specs,
        "asset_codes": list(C.ASSET_CODES),
        "session_start_hour": SESSION_START_HOUR,
        "session_end_hour": SESSION_END_HOUR,
        "eod_close_hour": C.CLOSE_HOUR_EOD,
        "min_inside_bars": C.MIN_INSIDE_BARS,
        "max_lookback_bars": C.MAX_LOOKBACK_BARS,
        "max_spread_to_risk": C.MAX_SPREAD_TO_RISK,
        "max_gap_chase_ratio": C.MAX_GAP_CHASE_RATIO,
        "holdout_start_date": C.HOLDOUT_START_DATE,
        "default_be_r": 1.0,
        "default_be_buf_r": C.BE_BUFFER_R,
        "default_lock2_trigger_r": 2.0,
        "default_lock2_profit_r": 1.0,
        "default_tp_r": 0.0,
        "oos_cal": oos_bundle["cal"],
        "prod_cal": prod_bundle["cal"],
        "wf_2023_2025_summary": wf_summary,
        "oos_2026_summary": oos_2026_report,
    }
    with open(C.META_FILE, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    log(f"\nSaved OOS & Production models + metadata -> {C.META_FILE} in {time.time() - t0:.1f}s.")
    rep_path = os.path.join(C.REPORT_DIR, "training_oos_report.txt")
    with open(rep_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"Saved report -> {rep_path}")


if __name__ == "__main__":
    main()
