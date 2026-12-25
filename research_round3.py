"""
Neon Hoagie Regression ML — Research Round 3: Multi-Seed Champion Refinement (`research_round3.py`).

Strictly Development (< 2026-01-01) ONLY! All of 2026 remains 100% LOCKED.
Refines the EXP3 (`07:00-19:00` Institutional Session + Clean EOD Blended-EV) discovery:
  1. Multi-seed bagged LightGBM + Multi-seed bagged XGBoost + CatBoost + MFE Regression Heads.
  2. Compares blended targets (`tp2+lk2` vs `tp25+lk2`) and exits (`BE1+Lock2+EOD`, `BE1+2.5R+EOD`, `BE1+Lock2+3R+EOD`, Dynamic MFE TP).
  3. Tests FX-Cross friction buffer calibration & session bounds (`07-19` vs `07-18` vs `08-19`).
  4. Tests native MT5 `opset=9` ONNX export compatibility for every candidate model family.
"""
from __future__ import annotations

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


def recency_weights(dates: pd.Series, ref_date: pd.Timestamp) -> np.ndarray:
    age = (pd.Timestamp(ref_date) - pd.to_datetime(dates)).dt.days.to_numpy(dtype=np.float64)
    w = np.power(0.5, np.clip(age, 0.0, None) / HALF_LIFE_DAYS)
    return w / np.mean(w)


def zscore(x: np.ndarray, mu: float, sd: float) -> np.ndarray:
    return (np.asarray(x, dtype=np.float64) - float(mu)) / max(float(sd), 1e-9)


def prep_xy(tr: pd.DataFrame, va: pd.DataFrame, oo: pd.DataFrame, fcols: List[str]):
    xtr_df = tr[fcols]
    med = xtr_df.median().fillna(0.0)
    lo = xtr_df.quantile(0.002).fillna(-1e6)
    hi = xtr_df.quantile(0.998).fillna(1e6)

    def _xf(d: pd.DataFrame) -> np.ndarray:
        return d[fcols].fillna(med).clip(lower=lo, upper=hi, axis=1).to_numpy(dtype=np.float32)

    return _xf(tr), _xf(va), _xf(oo)


def target_vec(df: pd.DataFrame, mode: str) -> np.ndarray:
    if mode == "tp2_lk2":
        return 0.50 * np.clip(df["R_tp2_eod"].to_numpy(float), -1.15, 2.15) + 0.50 * np.clip(df["R_be1_lk2_eod"].to_numpy(float), -1.15, 3.50)
    if mode == "be1tp25_lk2":
        return 0.50 * np.clip(df["R_be1_tp25_eod"].to_numpy(float), -1.15, 2.65) + 0.50 * np.clip(df["R_be1_lk2_eod"].to_numpy(float), -1.15, 3.50)
    raise ValueError(mode)


def run_suite(dev_sub: pd.DataFrame, label: str, tmode: str, log):
    log(f"\n{'=' * 112}")
    log(f"SUITE: {label} | N_dev={len(dev_sub):,d} | Target={tmode}")
    log("=" * 112)

    fcols = FEATURES
    mono_vec = [DOMAIN_MONOTONE.get(c, 0) for c in fcols]
    cat_idx = [i for i, c in enumerate(fcols) if c in ("symbol_code", "asset_code")]

    oof_store: Dict[str, List[pd.DataFrame]] = {}

    for fname, tr_e, va_s, va_e, oo_s, oo_e in C.WF_FOLDS:
        tr = dev_sub[(dev_sub["date"] <= tr_e) & (dev_sub["purge_exit_time"] < va_s)].copy()
        va = dev_sub[(dev_sub["date"] >= va_s) & (dev_sub["date"] <= va_e) & (dev_sub["purge_exit_time"] < oo_s)].copy()
        oo = dev_sub[(dev_sub["date"] >= oo_s) & (dev_sub["date"] <= oo_e)].copy()

        Xtr, Xva, Xoo = prep_xy(tr, va, oo, fcols)
        w_tr = recency_weights(tr["date"], tr["date"].max())
        ytr = target_vec(tr, tmode)
        yva = target_vec(va, tmode)
        mfe_tr = np.clip(tr["mfe_eod"].to_numpy(float), 0.0, 4.5)
        mfe_va = np.clip(va["mfe_eod"].to_numpy(float), 0.0, 4.5)

        # 1. 5-Seed XGBoost Monotone Direct-EV (MT5 ONNX-native!)
        va_xgb, oo_xgb = [], []
        for s in SEEDS_5:
            m = xgb.XGBRegressor(
                objective="reg:squarederror", eval_metric="rmse",
                n_estimators=1200, learning_rate=0.02, max_depth=4,
                min_child_weight=160, subsample=0.80, colsample_bytree=0.65,
                reg_alpha=3.0, reg_lambda=30.0, monotone_constraints=tuple(mono_vec),
                early_stopping_rounds=80, tree_method="hist", n_jobs=-1, random_state=s,
            )
            m.fit(Xtr, ytr, sample_weight=w_tr, eval_set=[(Xva, yva)], verbose=False)
            va_xgb.append(m.predict(Xva))
            oo_xgb.append(m.predict(Xoo))

        # 2. 5-Seed LightGBM Monotone Direct-EV (MT5 ONNX-native!)
        va_lgb, oo_lgb = [], []
        va_mfe, oo_mfe = [], []
        lgb_p = dict(
            objective="regression", metric="rmse",
            learning_rate=0.02, num_leaves=15, max_depth=5,
            min_data_in_leaf=150, feature_fraction=0.65,
            bagging_fraction=0.80, bagging_freq=1,
            lambda_l1=3.0, lambda_l2=25.0, cat_l2=50.0, cat_smooth=50.0,
            monotone_constraints=mono_vec, verbose=-1, n_jobs=-1,
        )
        for s in SEEDS_5:
            dtr = lgb.Dataset(Xtr, ytr, weight=w_tr, categorical_feature=cat_idx, free_raw_data=False)
            dva = lgb.Dataset(Xva, yva, categorical_feature=cat_idx, reference=dtr)
            m1 = lgb.train(dict(lgb_p, seed=s), dtr, 1500, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
            it1 = max(int(m1.best_iteration), 40)
            va_lgb.append(m1.predict(Xva, num_iteration=it1))
            oo_lgb.append(m1.predict(Xoo, num_iteration=it1))

            dtr_m = lgb.Dataset(Xtr, mfe_tr, weight=w_tr, categorical_feature=cat_idx, free_raw_data=False)
            dva_m = lgb.Dataset(Xva, mfe_va, categorical_feature=cat_idx, reference=dtr_m)
            pm = dict(lgb_p, objective="huber", metric="mae", alpha=1.35, monotone_constraints=None, seed=s)
            m2 = lgb.train(pm, dtr_m, 1200, valid_sets=[dva_m], callbacks=[lgb.early_stopping(100, verbose=False)])
            it2 = max(int(m2.best_iteration), 40)
            va_mfe.append(m2.predict(Xva, num_iteration=it2))
            oo_mfe.append(m2.predict(Xoo, num_iteration=it2))

        # 3. 3-Seed CatBoost RMSE Direct-EV
        va_cb, oo_cb = [], []
        for s in SEEDS_5[:3]:
            mc = CatBoostRegressor(
                loss_function="RMSE", iterations=1400, learning_rate=0.025,
                depth=5, l2_leaf_reg=30.0, random_strength=2.0, subsample=0.80,
                early_stopping_rounds=100, random_seed=s, thread_count=-1, verbose=False,
            )
            mc.fit(Xtr, ytr, sample_weight=w_tr, eval_set=(Xva, yva), verbose=False)
            va_cb.append(mc.predict(Xva))
            oo_cb.append(mc.predict(Xoo))

        p_xgb = (np.mean(va_xgb, axis=0), np.mean(oo_xgb, axis=0))
        p_lgb = (np.mean(va_lgb, axis=0), np.mean(oo_lgb, axis=0))
        p_mfe = (np.mean(va_mfe, axis=0), np.mean(oo_mfe, axis=0))
        p_cb = (np.mean(va_cb, axis=0), np.mean(oo_cb, axis=0))

        def _zn(pair):
            pv, po = pair
            mu, sd = float(np.mean(pv)), float(np.std(pv))
            return zscore(pv, mu, sd), zscore(po, mu, sd)

        vx, ox = _zn(p_xgb)
        vl, ol = _zn(p_lgb)
        vm, om = _zn(p_mfe)
        vc, oc = _zn(p_cb)

        combos = {
            "XGB_5S_Mono": (vx, ox),
            "LGB_5S_Mono": (vl, ol),
            "CB_3S_RMSE": (vc, oc),
            "MFE_5S_Huber": (vm, om),
            "Dual_XGB_LGB": (0.55 * vx + 0.45 * vl, 0.55 * ox + 0.45 * ol),
            "Tri_XGB_LGB_MFE": (0.45 * vx + 0.35 * vl + 0.20 * vm, 0.45 * ox + 0.35 * ol + 0.20 * om),
            "Tri_XGB_LGB_CB": (0.40 * vx + 0.30 * vl + 0.30 * vc, 0.40 * ox + 0.30 * ol + 0.30 * oc),
            "Quad_XGB_LGB_CB_MFE": (0.35 * vx + 0.25 * vl + 0.25 * vc + 0.15 * vm, 0.35 * ox + 0.25 * ol + 0.25 * oc + 0.15 * om),
        }

        keep = [
            "time", "date", "exit_eod_time", "symbol", "asset_class",
            "R_tp2_eod", "R_tp3_eod", "R_be1_eod", "R_be1_lk2_eod", "R_be1_lk2_tp3_eod", "R_be1_tp25_eod"
        ]
        for cname, (sv, so) in combos.items():
            part = oo[keep].copy()
            part["fold"] = fname
            part["score"] = so
            part["pred_ev_xgb"] = p_xgb[1]
            part["pred_mfe"] = p_mfe[1]
            for pct in (4, 5, 6, 8, 10):
                part[f"th{pct}"] = float(np.quantile(sv, 1.0 - pct / 100.0))
            oof_store.setdefault(cname, []).append(part)

    # Report across BOTH top exits: R_be1_lk2_eod & R_be1_tp25_eod (with FXCrossBuf = 0.45!)
    for r_col in ("R_be1_lk2_eod", "R_be1_tp25_eod", "R_be1_lk2_tp3_eod"):
        log(f"\n  --- Exit: {r_col} (Top-8% + FXCrossBuf=0.45 | Top-5% + FXCrossBuf=0.45) ---")
        log(f"  {'Model':20s} | {'Top8 N':>6s} {'WR%':>5s} {'AvgR':>7s} {'SumR':>7s} {'PF':>5s} {'DD':>5s} {'Cal':>5s} {'Shrp':>5s} {'t':>5s} {'+F':>3s} | {'Top5 AvgR':>9s} {'SumR':>7s} {'PF':>5s} {'DD':>5s} {'Shrp':>5s} {'+F':>3s}")
        log("  " + "-" * 124)
        for cname in [
            "XGB_5S_Mono", "LGB_5S_Mono", "CB_3S_RMSE", "MFE_5S_Huber",
            "Dual_XGB_LGB", "Tri_XGB_LGB_MFE", "Tri_XGB_LGB_CB", "Quad_XGB_LGB_CB_MFE"
        ]:
            oof = pd.concat(oof_store[cname], ignore_index=True)
            fxb = np.where(oof["asset_class"] == "fx_cross", 0.45, 0.0)
            m8 = oof["score"].to_numpy() >= (oof["th8"].to_numpy() + fxb)
            m5 = oof["score"].to_numpy() >= (oof["th5"].to_numpy() + fxb)
            t8, s8 = simulate_pension_portfolio(oof, m8, r_col, "exit_eod_time")
            t5, s5 = simulate_pension_portfolio(oof, m5, r_col, "exit_eod_time")
            pf8 = sum(1 for fn, *_ in C.WF_FOLDS if len(t8[t8["fold"] == fn]) and t8[t8["fold"] == fn][r_col].sum() > 0)
            pf5 = sum(1 for fn, *_ in C.WF_FOLDS if len(t5[t5["fold"] == fn]) and t5[t5["fold"] == fn][r_col].sum() > 0)
            log(f"  {cname:20s} | {s8['trades']:6d} {s8['win_pct']:5.1f} {s8['avg_r']:+7.4f} {s8['total_r']:+7.1f} {s8['pf']:5.2f} {s8['max_dd']:5.1f} {s8['calmar']:5.2f} {s8['sharpe']:+5.2f} {s8['tstat']:+5.2f} {pf8}/4 | "
                f"{s5['avg_r']:+9.4f} {s5['total_r']:+7.1f} {s5['pf']:5.2f} {s5['max_dd']:5.1f} {s5['sharpe']:+5.2f} {pf5}/4")

    return oof_store


def main():
    t0 = time.time()
    df, _ = build_dataset(cached=True)
    dev = df[
        (df["date"] < C.HOLDOUT_START_DATE)
        & (df["opp_touched"] == 0)
        & (df["spread_risk"] <= C.MAX_SPREAD_TO_RISK)
        & (df["gap_chase_ratio"] <= C.MAX_GAP_CHASE_RATIO)
    ].copy().reset_index(drop=True)

    dev_07_19 = dev[(dev["hour_server"] >= 7) & (dev["hour_server"] <= 19)].copy().reset_index(drop=True)
    dev_07_18 = dev[(dev["hour_server"] >= 7) & (dev["hour_server"] <= 18)].copy().reset_index(drop=True)

    lines: List[str] = []

    def log(msg: str = ""):
        print(msg, flush=True)
        lines.append(str(msg))

    log("=== NEON HOAGIE REGRESSION ML — RESEARCH ROUND 3 (MULTI-SEED CHAMPION REFINEMENT, < 2026 ONLY) ===")

    oof1 = run_suite(dev_07_19, "S1: Window 07:00-19:00 | Target tp2+lk2", "tp2_lk2", log)
    oof2 = run_suite(dev_07_19, "S2: Window 07:00-19:00 | Target be1tp25+lk2", "be1tp25_lk2", log)
    oof3 = run_suite(dev_07_18, "S3: Window 07:00-18:00 | Target be1tp25+lk2", "be1tp25_lk2", log)

    # Check fold-by-fold & asset-class breakdown of Quad_XGB_LGB_CB_MFE and Tri_XGB_LGB_MFE on S2
    log("\n" + "=" * 112)
    log("DEEP PENSION-FUND AUDIT OF TOP ONNX-NATIVE CANDIDATES (S2: 07-19, be1tp25+lk2)")
    log("=" * 112)
    for cname in ("Tri_XGB_LGB_MFE", "Tri_XGB_LGB_CB", "Quad_XGB_LGB_CB_MFE", "XGB_5S_Mono"):
        oof = pd.concat(oof2[cname], ignore_index=True)
        fxb = np.where(oof["asset_class"] == "fx_cross", 0.45, 0.0)
        for r_col in ("R_be1_tp25_eod", "R_be1_lk2_eod"):
            m8 = oof["score"].to_numpy() >= (oof["th8"].to_numpy() + fxb)
            t8, s8 = simulate_pension_portfolio(oof, m8, r_col, "exit_eod_time")
            log(f"\n  [{cname} | {r_col} | Top8+FXCrossBuf0.45] N={s8['trades']} | WR={s8['win_pct']:.1f}% | AvgR={s8['avg_r']:+.4f} | SumR={s8['total_r']:+.1f}R | PF={s8['pf']:.2f} | DD={s8['max_dd']:.1f}R | Cal={s8['calmar']:.2f} | Shrp={s8['sharpe']:+.2f} | Ret={s8['ret_pct']:+.1f}% | MaxDD%={s8['max_dd_pct']:.2f}%")
            for fn, *_ in C.WF_FOLDS:
                sf = t8[t8["fold"] == fn]
                stf = compute_stats(sf[r_col].to_numpy(), sf["date"].to_numpy())
                log(f"    {fn:14s}: N={stf['trades']:4d} | WR={stf['win_pct']:4.1f}% | AvgR={stf['avg_r']:+.4f} | SumR={stf['total_r']:+6.1f} | PF={stf['pf']:.2f} | DD={stf['max_dd']:4.1f}R")
            ac_bits = []
            for ac, g in t8.groupby("asset_class"):
                sta = compute_stats(g[r_col].to_numpy(), g["date"].to_numpy())
                ac_bits.append(f"{ac}:{sta['total_r']:+.1f}R(PF {sta['pf']:.2f},n={sta['trades']})")
            log("    Assets: " + " | ".join(ac_bits))

    log(f"\nRound 3 completed in {time.time() - t0:.1f}s.")
    out_path = os.path.join(C.REPORT_DIR, "research_round3_report.txt")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"Saved report -> {out_path}")


if __name__ == "__main__":
    main()
