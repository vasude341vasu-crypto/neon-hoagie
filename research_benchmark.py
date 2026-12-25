"""
Neon Hoagie Regression ML — Chief Pension Fund Walk-Forward Research Lab (`research_benchmark.py`).

STRICT ANTI-LEAKAGE PROTOCOL:
  - Uses ONLY Development data strictly BEFORE `HOLDOUT_START_DATE` (`2026-01-01`).
  - All of 2026 (`2026-01-01 .. 2026-12-11`) is 100% LOCKED and NEVER loaded or evaluated here.
  - Every fold applies strict `purge_exit_time < boundary` purging (zero overlapping trade labels).
  - Medians, scalers, normalization stats, and thresholds are fitted strictly inside each fold's
    Train / Validation window — NEVER on the WF-OOS test fold.

Benchmarks 14 Regression ML architectures across 3 full years of Purged Expanding Walk-Forward OOS
(4 folds: 2023-01-01 .. 2025-12-31).
"""
from __future__ import annotations

import json
import os
import time
import warnings
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

import config as C
from strategy import (
    DOMAIN_MONOTONE,
    FEATURES,
    UNIVERSAL_FEATURES,
    build_dataset,
    compute_stats,
    simulate_pension_portfolio,
)

warnings.filterwarnings("ignore")

HALF_LIFE_DAYS = 548.0


def recency_weights(dates: pd.Series, ref_date: pd.Timestamp, half_life: float = HALF_LIFE_DAYS) -> np.ndarray:
    age = (pd.Timestamp(ref_date) - pd.to_datetime(dates)).dt.days.to_numpy(dtype=np.float64)
    w = np.power(0.5, np.clip(age, 0.0, None) / float(half_life))
    return w / np.mean(w)


def make_blended_target(df: pd.DataFrame) -> np.ndarray:
    """Blended risk-adjusted target: 50% fixed 2R EOD + 50% 2-stage Profit-Lock EOD runner."""
    r1 = np.clip(df["R_tp2_eod"].to_numpy(dtype=np.float64), -1.15, 2.20)
    r2 = np.clip(df["R_be1_lk2_eod"].to_numpy(dtype=np.float64), -1.15, 3.50)
    return 0.50 * r1 + 0.50 * r2


def make_excursion_target(df: pd.DataFrame) -> np.ndarray:
    """Continuous net excursion edge: MFE - MAE (clipped)."""
    mfe = np.clip(df["mfe_eod"].to_numpy(dtype=np.float64), 0.0, 4.0)
    mae = np.clip(df["mae_eod"].to_numpy(dtype=np.float64), 0.0, 1.5)
    return mfe - 1.25 * mae


def prep_xy(
    tr: pd.DataFrame, va: pd.DataFrame, oo: pd.DataFrame, fcols: List[str]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Leak-free median imputation & extreme-outlier clipping fitted strictly on train."""
    xtr_df = tr[fcols].copy()
    med = xtr_df.median().fillna(0.0)
    lo = xtr_df.quantile(0.002).fillna(-1e6)
    hi = xtr_df.quantile(0.998).fillna(1e6)

    def _xf(d: pd.DataFrame) -> np.ndarray:
        z = d[fcols].fillna(med).clip(lower=lo, upper=hi, axis=1)
        return z.to_numpy(dtype=np.float32)

    return _xf(tr), _xf(va), _xf(oo), med.to_numpy(dtype=np.float64)


def zscore(x: np.ndarray, mu: float, sd: float) -> np.ndarray:
    return (np.asarray(x, dtype=np.float64) - float(mu)) / max(float(sd), 1e-9)


def run_structural_audit(dev: pd.DataFrame, log):
    log("\n" + "=" * 102)
    log("PART A: DEVELOPMENT STRUCTURAL AUDIT (< 2026-01-01 ONLY — 2026 LOCKED)")
    log("=" * 102)

    # 1. Server Hour Breakdown (R_be1_lk2_eod & R_tp2_eod)
    log("\n[A1] Realized Net R by MT5 Server Hour (R_be1_lk2_eod vs R_tp3_eod):")
    log(f"  {'Hr':>2s} | {'N':>6s} | {'AvgR_LK2':>9s} | {'PF_LK2':>6s} | {'AvgR_TP3':>9s} | {'PF_TP3':>6s} | {'AvgR_BE1':>9s} | {'SprRisk':>7s}")
    for hr, g in dev.groupby("hour_server"):
        s_lk = compute_stats(g["R_be1_lk2_eod"].to_numpy(), g["date"].to_numpy())
        s_t3 = compute_stats(g["R_tp3_eod"].to_numpy(), g["date"].to_numpy())
        s_b1 = compute_stats(g["R_be1_eod"].to_numpy(), g["date"].to_numpy())
        log(f"  {int(hr):2d} | {len(g):6d} | {s_lk['avg_r']:+9.4f} | {s_lk['pf']:6.3f} | "
            f"{s_t3['avg_r']:+9.4f} | {s_t3['pf']:6.3f} | {s_b1['avg_r']:+9.4f} | {g['spread_risk'].mean():7.4f}")

    # 2. Asset Class Breakdown
    log("\n[A2] Realized Net R by Asset Class (Unfiltered, R_be1_lk2_eod):")
    for ac, g in dev.groupby("asset_class"):
        s = compute_stats(g["R_be1_lk2_eod"].to_numpy(), g["date"].to_numpy())
        log(f"  {ac:10s} | N={s['trades']:6d} | WR={s['win_pct']:5.1f}% | AvgR={s['avg_r']:+.4f} | PF={s['pf']:.3f} | SprRisk={g['spread_risk'].mean():.4f}")

    # 3. Structural Filters Preview (Weekly Open, First Touch, Spread Guard, Session)
    log("\n[A3] Classical Hoagie Rule Baselines on Development (< 2026-01-01, R_be1_lk2_eod):")
    rules = {
        "All Touches (Unfiltered)": np.ones(len(dev), dtype=bool),
        "Clean First Touch (opp==0 & spr<=0.20 & gap<=0.25)": (
            (dev["opp_touched"] == 0) & (dev["spread_risk"] <= 0.20) & (dev["gap_chase_ratio"] <= 0.25)
        ),
        "Hour 08..19 (London+NY) + Clean": (
            (dev["hour_server"] >= 8) & (dev["hour_server"] <= 19) & (dev["opp_touched"] == 0) & (dev["spread_risk"] <= 0.20)
        ),
        "Hour 08..17 + WeeklyOpen + Clean (HoagieEA rule)": (
            (dev["hour_server"] >= 8) & (dev["hour_server"] <= 17) & (dev["with_weekly_open"] == 1) & (dev["opp_touched"] == 0) & (dev["spread_risk"] <= 0.20)
        ),
        "Hour 10..21 (Hoagie_Pattern.mq5 window) + Clean": (
            (dev["hour_server"] >= 10) & (dev["hour_server"] <= 21) & (dev["opp_touched"] == 0) & (dev["spread_risk"] <= 0.20)
        ),
    }
    for rname, m in rules.items():
        g = dev[m]
        s = compute_stats(g["R_be1_lk2_eod"].to_numpy(), g["date"].to_numpy())
        log(f"  {rname:52s} | N={s['trades']:6d} | WR={s['win_pct']:5.1f}% | AvgR={s['avg_r']:+.4f} | SumR={s['total_r']:+8.1f} | PF={s['pf']:.3f}")

    # 4. Feature Sign-Stability Screen across 2020..2025
    log("\n[A4] Top 25 Sign-Stable Features by Mean Yearly Spearman IC vs Blended-R (2020..2025):")
    dev_y = make_blended_target(dev)
    years = sorted(dev["date"].dt.year.unique())
    f_rows = []
    for f in FEATURES:
        if f in ("symbol_code", "asset_code"):
            continue
        ics = []
        for yr in years:
            ym = (dev["date"].dt.year == yr).to_numpy()
            vals = dev.loc[ym, f].to_numpy(dtype=np.float64)
            ok = np.isfinite(vals)
            if ok.sum() > 200 and np.std(vals[ok]) > 1e-12:
                ic = spearmanr(vals[ok], dev_y[ym][ok]).statistic
                if np.isfinite(ic):
                    ics.append(float(ic))
        if ics:
            mean_ic = float(np.mean(ics))
            sign_cons = float(np.mean([np.sign(x) == np.sign(mean_ic) for x in ics]))
            f_rows.append((f, mean_ic, float(np.std(ics)), sign_cons, ics))
    f_rows.sort(key=lambda x: -abs(x[1]))
    log(f"  {'Feature':24s} | {'MeanIC':>8s} | {'StdIC':>7s} | {'Sign%':>5s} | Yearly ICs (2020..2025)")
    for f, mic, sic, sc, ics in f_rows[:25]:
        yr_s = " ".join(f"{x:+.3f}" for x in ics)
        log(f"  {f:24s} | {mic:+8.4f} | {sic:7.4f} | {sc*100:4.0f}% | {yr_s}")
    return f_rows


def fit_predict_all_regressors(
    tr: pd.DataFrame, va: pd.DataFrame, oo: pd.DataFrame, fcols: List[str], seed: int = 42
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """
    Fit 14 Regression ML architectures on `tr` (early-stopping on `va` where applicable),
    returning `{model_name: (pred_va, pred_oo)}` strictly leak-free.
    """
    Xtr, Xva, Xoo, _ = prep_xy(tr, va, oo, fcols)
    w_tr = recency_weights(tr["date"], tr["date"].max())

    y_lk2_tr = np.clip(tr["R_be1_lk2_eod"].to_numpy(dtype=np.float64), -1.15, 3.50)
    y_lk2_va = np.clip(va["R_be1_lk2_eod"].to_numpy(dtype=np.float64), -1.15, 3.50)
    y_bld_tr = make_blended_target(tr)
    y_bld_va = make_blended_target(va)
    y_exc_tr = make_excursion_target(tr)
    y_exc_va = make_excursion_target(va)

    mono_vec = [DOMAIN_MONOTONE.get(c, 0) for c in fcols]
    cat_idx = [i for i, c in enumerate(fcols) if c in ("symbol_code", "asset_code")]

    preds: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    # 1. Ridge Regression (L2 Linear Anchor)
    m_ridge = Pipeline([("sc", RobustScaler()), ("reg", Ridge(alpha=500.0))])
    m_ridge.fit(Xtr, y_bld_tr, reg__sample_weight=w_tr)
    preds["01_Ridge_Reg"] = (m_ridge.predict(Xva), m_ridge.predict(Xoo))

    # 2. Huber Linear Regression (Outlier-Robust Linear)
    m_huber = Pipeline([("sc", RobustScaler()), ("reg", HuberRegressor(alpha=100.0, epsilon=1.35, max_iter=300))])
    m_huber.fit(Xtr, y_bld_tr, reg__sample_weight=w_tr)
    preds["02_Huber_Linear"] = (m_huber.predict(Xva), m_huber.predict(Xoo))

    # Shared LightGBM regularization params (low variance, anti-overfit)
    lgb_base = dict(
        learning_rate=0.02,
        num_leaves=15,
        max_depth=5,
        min_data_in_leaf=160,
        feature_fraction=0.70,
        bagging_fraction=0.80,
        bagging_freq=1,
        lambda_l1=3.0,
        lambda_l2=20.0,
        cat_l2=40.0,
        cat_smooth=40.0,
        verbose=-1,
        n_jobs=-1,
        seed=seed,
    )

    def _fit_lgb(ytr, yva, extra_params):
        params = dict(lgb_base, **extra_params)
        dtr = lgb.Dataset(Xtr, ytr, weight=w_tr, categorical_feature=cat_idx, free_raw_data=False)
        dva = lgb.Dataset(Xva, yva, categorical_feature=cat_idx, reference=dtr)
        m = lgb.train(params, dtr, 1500, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
        it = max(int(m.best_iteration), 40)
        return m.predict(Xva, num_iteration=it), m.predict(Xoo, num_iteration=it)

    # 3. LightGBM L2 Direct-R Regressor (R_be1_lk2_eod)
    preds["03_LGBM_L2_LK2"] = _fit_lgb(y_lk2_tr, y_lk2_va, {"objective": "regression", "metric": "rmse"})

    # 4. LightGBM L2 + Monotone Constraints (R_be1_lk2_eod)
    preds["04_LGBM_L2_Mono"] = _fit_lgb(
        y_lk2_tr, y_lk2_va, {"objective": "regression", "metric": "rmse", "monotone_constraints": mono_vec}
    )

    # 5. LightGBM Huber Direct-R Regressor (robust to outliers)
    preds["05_LGBM_Huber"] = _fit_lgb(
        y_bld_tr, y_bld_va, {"objective": "huber", "alpha": 1.0, "metric": "mae", "monotone_constraints": mono_vec}
    )

    # 6. LightGBM Blended-EV Monotone Regressor (50% R_tp2 + 50% R_be1_lk2)
    preds["06_LGBM_BlendEV_Mono"] = _fit_lgb(
        y_bld_tr, y_bld_va, {"objective": "regression", "metric": "rmse", "monotone_constraints": mono_vec}
    )

    # 7. LightGBM Excursion Regressor (MFE - 1.25*MAE)
    preds["07_LGBM_Excursion"] = _fit_lgb(
        y_exc_tr, y_exc_va, {"objective": "huber", "alpha": 1.2, "metric": "mae", "monotone_constraints": mono_vec}
    )

    # 8. XGBoost L2 Direct-EV Regressor (depth-wise + monotone)
    m_xgb_l2 = xgb.XGBRegressor(
        objective="reg:squarederror",
        eval_metric="rmse",
        n_estimators=1200,
        learning_rate=0.02,
        max_depth=4,
        min_child_weight=150,
        subsample=0.80,
        colsample_bytree=0.70,
        reg_alpha=3.0,
        reg_lambda=25.0,
        monotone_constraints=tuple(mono_vec),
        early_stopping_rounds=80,
        tree_method="hist",
        n_jobs=-1,
        random_state=seed,
    )
    m_xgb_l2.fit(Xtr, y_bld_tr, sample_weight=w_tr, eval_set=[(Xva, y_bld_va)], verbose=False)
    preds["08_XGB_BlendEV_Mono"] = (m_xgb_l2.predict(Xva), m_xgb_l2.predict(Xoo))

    # 9. XGBoost Pseudo-Huber Regressor
    m_xgb_hub = xgb.XGBRegressor(
        objective="reg:pseudohubererror",
        huber_slope=1.0,
        eval_metric="mae",
        n_estimators=1200,
        learning_rate=0.02,
        max_depth=4,
        min_child_weight=150,
        subsample=0.80,
        colsample_bytree=0.70,
        reg_alpha=3.0,
        reg_lambda=25.0,
        monotone_constraints=tuple(mono_vec),
        early_stopping_rounds=80,
        tree_method="hist",
        n_jobs=-1,
        random_state=seed,
    )
    m_xgb_hub.fit(Xtr, y_bld_tr, sample_weight=w_tr, eval_set=[(Xva, y_bld_va)], verbose=False)
    preds["09_XGB_Huber_Mono"] = (m_xgb_hub.predict(Xva), m_xgb_hub.predict(Xoo))

    # 10. CatBoost Oblivious-Tree RMSE Regressor
    m_cat = CatBoostRegressor(
        loss_function="RMSE",
        iterations=1400,
        learning_rate=0.025,
        depth=5,
        l2_leaf_reg=25.0,
        random_strength=2.0,
        subsample=0.80,
        early_stopping_rounds=100,
        random_seed=seed,
        thread_count=-1,
        verbose=False,
    )
    m_cat.fit(Xtr, y_bld_tr, sample_weight=w_tr, eval_set=(Xva, y_bld_va), verbose=False)
    preds["10_CatBoost_RMSE"] = (m_cat.predict(Xva), m_cat.predict(Xoo))

    # 11. ExtraTrees Bagged Regressor
    m_et = ExtraTreesRegressor(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=120,
        max_features=0.5,
        n_jobs=-1,
        random_state=seed,
    )
    m_et.fit(Xtr, y_bld_tr, sample_weight=w_tr)
    preds["11_ExtraTrees_Reg"] = (m_et.predict(Xva), m_et.predict(Xoo))

    # 12. MLP Neural Network Regressor
    m_mlp = Pipeline([
        ("sc", RobustScaler()),
        ("reg", MLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            alpha=5.0,
            batch_size=512,
            learning_rate_init=1e-3,
            max_iter=60,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=6,
            random_state=seed,
        )),
    ])
    m_mlp.fit(Xtr, y_bld_tr)
    preds["12_MLP_Neural_Reg"] = (m_mlp.predict(Xva), m_mlp.predict(Xoo))

    # Helper to z-normalize each head strictly using `va` stats (ZERO OOS leakage!)
    def _zn(key):
        pv, po = preds[key]
        mu, sd = float(np.mean(pv)), float(np.std(pv))
        return zscore(pv, mu, sd), zscore(po, mu, sd)

    # 13. Dual-Head LightGBM Regression Composite (Blended-EV + Excursion)
    v_ev, o_ev = _zn("06_LGBM_BlendEV_Mono")
    v_ex, o_ex = _zn("07_LGBM_Excursion")
    preds["13_LGBM_DualReg"] = (0.60 * v_ev + 0.40 * v_ex, 0.60 * o_ev + 0.40 * o_ex)

    # 14. Chief Multi-Family Orthogonal Regression Ensemble (LGBM + CatBoost + XGB + Excursion + Ridge)
    v_cb, o_cb = _zn("10_CatBoost_RMSE")
    v_xg, o_xg = _zn("08_XGB_BlendEV_Mono")
    v_ri, o_ri = _zn("01_Ridge_Reg")
    preds["14_Chief_MultiReg_Ens"] = (
        0.30 * v_ev + 0.25 * v_cb + 0.20 * v_xg + 0.15 * v_ex + 0.10 * v_ri,
        0.30 * o_ev + 0.25 * o_cb + 0.20 * o_xg + 0.15 * o_ex + 0.10 * o_ri,
    )

    return preds


def main():
    t0 = time.time()
    df, _ = build_dataset(cached=True)

    # STRICT ISOLATION: Drop ALL 2026 data immediately so it can NEVER touch research!
    dev = df[df["date"] < C.HOLDOUT_START_DATE].copy().reset_index(drop=True)
    # Apply clean institutional execution quality floor (matching live EA guards)
    dev_clean = dev[
        (dev["opp_touched"] == 0)
        & (dev["spread_risk"] <= C.MAX_SPREAD_TO_RISK)
        & (dev["gap_chase_ratio"] <= C.MAX_GAP_CHASE_RATIO)
        & (dev["hour_server"] < C.CLOSE_HOUR_EOD)
    ].copy().reset_index(drop=True)

    lines: List[str] = []

    def log(msg: str = ""):
        print(msg, flush=True)
        lines.append(str(msg))

    log(f"=== NEON HOAGIE REGRESSION ML — CHIEF PENSION FUND RESEARCH BENCHMARK ===")
    log(f"Total Development Touches (< {C.HOLDOUT_START_DATE}): {len(dev):,d} | Clean Guarded Setups: {len(dev_clean):,d}")
    log(f"Unseen Final Holdout (>= {C.HOLDOUT_START_DATE}) is 100% LOCKED and excluded from this benchmark.")

    run_structural_audit(dev, log)

    # =========================================================================
    # PART B: 14-ARCHITECTURE REGRESSION HORSE RACE (4-FOLD PURGED WF: 2023-2025)
    # =========================================================================
    log("\n" + "=" * 106)
    log("PART B: 14-MODEL REGRESSION HORSE RACE — 4-FOLD PURGED EXPANDING WALK-FORWARD OOS (2023-01 .. 2025-12)")
    log("=" * 106)

    for universe_label, fcols in [("FULL_60 (with symbol_code)", FEATURES), ("UNIVERSAL_59 (no symbol_code)", UNIVERSAL_FEATURES)]:
        log(f"\n>>> Feature Universe: {universe_label} ({len(fcols)} features) <<<")
        fold_oof: Dict[str, List[pd.DataFrame]] = {}

        for fname, tr_e, va_s, va_e, oo_s, oo_e in C.WF_FOLDS:
            tr_end_ts = pd.Timestamp(tr_e)
            va_start_ts = pd.Timestamp(va_s)
            va_end_ts = pd.Timestamp(va_e)
            oo_start_ts = pd.Timestamp(oo_s)
            oo_end_ts = pd.Timestamp(oo_e)

            # Strict purge: drop any trade whose purge_exit_time crosses into the next split!
            tr = dev_clean[(dev_clean["date"] <= tr_end_ts) & (dev_clean["purge_exit_time"] < va_start_ts)].copy()
            va = dev_clean[(dev_clean["date"] >= va_start_ts) & (dev_clean["date"] <= va_end_ts) & (dev_clean["purge_exit_time"] < oo_start_ts)].copy()
            oo = dev_clean[(dev_clean["date"] >= oo_start_ts) & (dev_clean["date"] <= oo_end_ts)].copy()

            preds = fit_predict_all_regressors(tr, va, oo, fcols, seed=42)
            for mname, (p_va, p_oo) in preds.items():
                th_top5 = float(np.quantile(p_va, 0.95))
                th_top8 = float(np.quantile(p_va, 0.92))
                th_top10 = float(np.quantile(p_va, 0.90))
                th_bot5 = float(np.quantile(p_va, 0.05))
                part = oo[[
                    "time", "date", "exit_eod_time", "exit_24h_time", "symbol", "asset_class",
                    "R_tp15_eod", "R_tp2_eod", "R_tp3_eod", "R_be1_eod", "R_be15_eod",
                    "R_be1_lk2_eod", "R_be1_lk2_tp3_eod", "R_be1_tp25_eod", "R_h24_lk2", "R_eod_fade"
                ]].copy()
                part["fold"] = fname
                part["pred"] = p_oo
                part["sel_top5"] = p_oo >= th_top5
                part["sel_top8"] = p_oo >= th_top8
                part["sel_top10"] = p_oo >= th_top10
                part["sel_bot5"] = p_oo <= th_bot5
                fold_oof.setdefault(mname, []).append(part)

        log(f"\n  {'Model':24s} | {'RankIC':>7s} | {'Top5% N':>7s} {'AvgR':>8s} {'SumR':>7s} {'PF':>5s} {'DD':>5s} {'Shrp':>5s} {'+F':>3s} | {'Top10% AvgR':>11s} {'PF':>5s} {'Shrp':>5s}")
        log("  " + "-" * 112)
        summary_rows = []
        for mname in sorted(fold_oof.keys()):
            oof = pd.concat(fold_oof[mname], ignore_index=True)
            ic = float(spearmanr(oof["pred"].to_numpy(), oof["R_be1_lk2_eod"].to_numpy()).statistic)
            # Evaluate Top-5% and Top-10% through Pension-Fund Portfolio Simulator (R_be1_lk2_eod)
            t5_df, st5 = simulate_pension_portfolio(oof, oof["sel_top5"].to_numpy(), "R_be1_lk2_eod", "exit_eod_time")
            _, st10 = simulate_pension_portfolio(oof, oof["sel_top10"].to_numpy(), "R_be1_lk2_eod", "exit_eod_time")
            pos_folds = 0
            for fn in [f[0] for f in C.WF_FOLDS]:
                sub_f = t5_df[t5_df["fold"] == fn]
                if len(sub_f) > 0 and sub_f["R_be1_lk2_eod"].sum() > 0:
                    pos_folds += 1
            log(f"  {mname:24s} | {ic:+7.4f} | {st5['trades']:7d} {st5['avg_r']:+8.4f} {st5['total_r']:+7.1f} "
                f"{st5['pf']:5.2f} {st5['max_dd']:5.1f} {st5['sharpe']:+5.2f} {pos_folds}/4 | "
                f"{st10['avg_r']:+11.4f} {st10['pf']:5.2f} {st10['sharpe']:+5.2f}")
            summary_rows.append((mname, ic, st5, st10, pos_folds, oof))

        # Detailed Exit & Asset-Class & Fade audit for top 2 models in FULL_60
        if universe_label.startswith("FULL_60"):
            summary_rows.sort(key=lambda x: -(x[2]["sharpe"] + 0.5 * x[3]["sharpe"]))
            for rank_i, (mname, ic, st5, st10, pf_cnt, oof) in enumerate(summary_rows[:3], 1):
                log(f"\n  --- Top-{rank_i} Champion Detail: {mname} (RankIC={ic:+.4f}) ---")
                log("    Exit Profile Comparison (Top-5% & Top-8% Pension Portfolio, 2023-2025 WF-OOS):")
                for rcol, ecol in [
                    ("R_tp15_eod", "exit_eod_time"),
                    ("R_tp2_eod", "exit_eod_time"),
                    ("R_tp3_eod", "exit_eod_time"),
                    ("R_be1_eod", "exit_eod_time"),
                    ("R_be15_eod", "exit_eod_time"),
                    ("R_be1_lk2_eod", "exit_eod_time"),
                    ("R_be1_lk2_tp3_eod", "exit_eod_time"),
                    ("R_be1_tp25_eod", "exit_eod_time"),
                    ("R_h24_lk2", "exit_24h_time"),
                ]:
                    _, s5 = simulate_pension_portfolio(oof, oof["sel_top5"].to_numpy(), rcol, ecol)
                    _, s8 = simulate_pension_portfolio(oof, oof["sel_top8"].to_numpy(), rcol, ecol)
                    log(f"      {rcol:18s} | Top5: N={s5['trades']:4d} WR={s5['win_pct']:4.1f}% AvgR={s5['avg_r']:+.4f} SumR={s5['total_r']:+6.1f} PF={s5['pf']:.2f} DD={s5['max_dd']:4.1f}R Shrp={s5['sharpe']:+.2f} Cal={s5['calmar']:4.2f}"
                        f" | Top8: N={s8['trades']:4d} AvgR={s8['avg_r']:+.4f} SumR={s8['total_r']:+6.1f} PF={s8['pf']:.2f} Shrp={s8['sharpe']:+.2f}")

                # Check bottom-5% Fade test
                _, s_fade = simulate_pension_portfolio(oof, oof["sel_bot5"].to_numpy(), "R_eod_fade", "exit_eod_time")
                log(f"      {'Bottom-5% FADE':18s} | Bot5: N={s_fade['trades']:4d} WR={s_fade['win_pct']:4.1f}% AvgR={s_fade['avg_r']:+.4f} SumR={s_fade['total_r']:+6.1f} PF={s_fade['pf']:.2f} Shrp={s_fade['sharpe']:+.2f}")

                # Fold-by-fold breakdown for Top-5% R_be1_lk2_eod
                t5_df, _ = simulate_pension_portfolio(oof, oof["sel_top5"].to_numpy(), "R_be1_lk2_eod", "exit_eod_time")
                log("    Fold-by-Fold Consistency (Top-5%, R_be1_lk2_eod):")
                for fn, *_ in C.WF_FOLDS:
                    sf = t5_df[t5_df["fold"] == fn]
                    stf = compute_stats(sf["R_be1_lk2_eod"].to_numpy(), sf["date"].to_numpy())
                    log(f"      {fn:14s}: N={stf['trades']:4d} | WR={stf['win_pct']:4.1f}% | AvgR={stf['avg_r']:+.4f} | SumR={stf['total_r']:+6.1f} | PF={stf['pf']:.2f} | DD={stf['max_dd']:4.1f}R")

                # Asset-class breakdown for Top-5%
                log("    Asset-Class Breakdown (Top-5%, R_be1_lk2_eod):")
                for ac, g in t5_df.groupby("asset_class"):
                    sta = compute_stats(g["R_be1_lk2_eod"].to_numpy(), g["date"].to_numpy())
                    log(f"      {ac:10s}: N={sta['trades']:4d} | WR={sta['win_pct']:4.1f}% | AvgR={sta['avg_r']:+.4f} | SumR={sta['total_r']:+6.1f} | PF={sta['pf']:.2f}")

    log(f"\nResearch benchmark completed in {time.time() - t0:.1f}s.")
    out_path = os.path.join(C.REPORT_DIR, "research_benchmark_report.txt")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"Saved report -> {out_path}")


if __name__ == "__main__":
    main()
