"""
Neon Hoagie Regression ML — Research Round 2 (`research_round2.py`).

Tests the 3 Chief Quant hypotheses uncovered in Round 1 (strictly on Development < 2026-01-01;
2026 remains 100% LOCKED!):
  1. Eliminating EOD-23:00 time-truncation distortion via:
       (A) Fixed-Horizon 24h Blended Mean-EV Target (`0.50*clip(R_h24_tp2) + 0.50*clip(R_h24_lk2)`)
       (B) Fixed-Horizon 24h 3R Trend Target (`clip(R_h24_tp3, -1.15, 3.10)`)
       (C) Institutional Session Window (`07:00-19:00` Server Time) + Clean Blended EOD/24h Target
  2. Proper Mean-Targeting L2 Regression Families (LGBM_L2_Mono, XGB_L2_Mono, CatBoost_RMSE,
     ExtraTrees_Reg, Ridge_Reg, plus Orthogonal Multi-Family Regression Ensemble & Multi-Seed LGBM).
  3. Asset-Class Friction Buffer, Selectivity Grid (Top 2%..10%), and 4/4 Fold Consistency.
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
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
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


def get_target(df: pd.DataFrame, mode: str) -> np.ndarray:
    if mode == "h24_blend":
        r1 = np.clip(df["R_h24_tp2"].to_numpy(dtype=np.float64), -1.15, 2.15)
        r2 = np.clip(df["R_h24_lk2"].to_numpy(dtype=np.float64), -1.15, 3.50)
        return 0.50 * r1 + 0.50 * r2
    if mode == "h24_tp3_blend":
        r1 = np.clip(df["R_h24_tp3"].to_numpy(dtype=np.float64), -1.15, 3.15)
        r2 = np.clip(df["R_h24_lk2"].to_numpy(dtype=np.float64), -1.15, 3.50)
        return 0.50 * r1 + 0.50 * r2
    if mode == "eod_blend":
        r1 = np.clip(df["R_tp2_eod"].to_numpy(dtype=np.float64), -1.15, 2.15)
        r2 = np.clip(df["R_be1_lk2_eod"].to_numpy(dtype=np.float64), -1.15, 3.50)
        return 0.50 * r1 + 0.50 * r2
    if mode == "eod_tp25_blend":
        r1 = np.clip(df["R_be1_tp25_eod"].to_numpy(dtype=np.float64), -1.15, 2.65)
        r2 = np.clip(df["R_tp3_eod"].to_numpy(dtype=np.float64), -1.15, 3.15)
        return 0.50 * r1 + 0.50 * r2
    raise ValueError(mode)


def eval_experiment(
    dev_sub: pd.DataFrame,
    exp_name: str,
    target_mode: str,
    eval_r_col: str,
    eval_exit_col: str,
    fcols: List[str],
    log,
):
    log(f"\n{'=' * 108}")
    log(f"EXPERIMENT: {exp_name} | N_dev={len(dev_sub):,d} | Target={target_mode} | Eval={eval_r_col} | Feats={len(fcols)}")
    log("=" * 108)

    # First check top 10 feature yearly Spearman IC on THIS clean target (verify no EOD distortion!)
    y_all = get_target(dev_sub, target_mode)
    years = sorted(dev_sub["date"].dt.year.unique())
    f_ics = []
    for f in fcols:
        if f in ("symbol_code", "asset_code"):
            continue
        ics = []
        for yr in years:
            ym = (dev_sub["date"].dt.year == yr).to_numpy()
            v = dev_sub.loc[ym, f].to_numpy(dtype=np.float64)
            ok = np.isfinite(v)
            if ok.sum() > 100 and np.std(v[ok]) > 1e-12:
                ic = spearmanr(v[ok], y_all[ym][ok]).statistic
                if np.isfinite(ic):
                    ics.append(float(ic))
        if ics:
            f_ics.append((f, float(np.mean(ics)), float(np.mean([np.sign(x) == np.sign(np.mean(ics)) for x in ics]))))
    f_ics.sort(key=lambda x: -abs(x[1]))
    top10_str = ", ".join(f"{f}({ic:+.3f},{int(sc*100)}%)" for f, ic, sc in f_ics[:10])
    log(f"  Top-10 Clean Yearly ICs: {top10_str}")

    mono_vec = [DOMAIN_MONOTONE.get(c, 0) for c in fcols]
    cat_idx = [i for i, c in enumerate(fcols) if c in ("symbol_code", "asset_code")]

    fold_oof: Dict[str, List[pd.DataFrame]] = {}
    for fname, tr_e, va_s, va_e, oo_s, oo_e in C.WF_FOLDS:
        tr = dev_sub[(dev_sub["date"] <= tr_e) & (dev_sub["purge_exit_time"] < va_s)].copy()
        va = dev_sub[(dev_sub["date"] >= va_s) & (dev_sub["date"] <= va_e) & (dev_sub["purge_exit_time"] < oo_s)].copy()
        oo = dev_sub[(dev_sub["date"] >= oo_s) & (dev_sub["date"] <= oo_e)].copy()

        Xtr, Xva, Xoo = prep_xy(tr, va, oo, fcols)
        w_tr = recency_weights(tr["date"], tr["date"].max())
        ytr = get_target(tr, target_mode)
        yva = get_target(va, target_mode)
        mfe_tr = np.clip(tr["mfe_24h" if "h24" in target_mode else "mfe_eod"].to_numpy(dtype=np.float64), 0.0, 4.5)
        mfe_va = np.clip(va["mfe_24h" if "h24" in target_mode else "mfe_eod"].to_numpy(dtype=np.float64), 0.0, 4.5)

        preds: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

        # 1. Ridge L2 Linear
        m_ri = Pipeline([("sc", RobustScaler()), ("reg", Ridge(alpha=1000.0))])
        m_ri.fit(Xtr, ytr, reg__sample_weight=w_tr)
        preds["Ridge_L2"] = (m_ri.predict(Xva), m_ri.predict(Xoo))

        # 2. LightGBM 3-Seed Monotone Direct-EV
        lgb_p = dict(
            objective="regression", metric="rmse",
            learning_rate=0.02, num_leaves=15, max_depth=5,
            min_data_in_leaf=150, feature_fraction=0.65,
            bagging_fraction=0.80, bagging_freq=1,
            lambda_l1=3.0, lambda_l2=25.0, cat_l2=50.0, cat_smooth=50.0,
            monotone_constraints=mono_vec, verbose=-1, n_jobs=-1,
        )
        va_l, oo_l = [], []
        va_m, oo_m = [], []
        for s in (42, 137, 2026):
            dtr = lgb.Dataset(Xtr, ytr, weight=w_tr, categorical_feature=cat_idx, free_raw_data=False)
            dva = lgb.Dataset(Xva, yva, categorical_feature=cat_idx, reference=dtr)
            m = lgb.train(dict(lgb_p, seed=s), dtr, 1500, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
            it = max(int(m.best_iteration), 40)
            va_l.append(m.predict(Xva, num_iteration=it))
            oo_l.append(m.predict(Xoo, num_iteration=it))

            # Companion MFE Regressor (Huber on MFE_R)
            dtr_m = lgb.Dataset(Xtr, mfe_tr, weight=w_tr, categorical_feature=cat_idx, free_raw_data=False)
            dva_m = lgb.Dataset(Xva, mfe_va, categorical_feature=cat_idx, reference=dtr_m)
            pm = dict(lgb_p, objective="huber", metric="mae", alpha=1.35, monotone_constraints=None, seed=s)
            mm = lgb.train(pm, dtr_m, 1200, valid_sets=[dva_m], callbacks=[lgb.early_stopping(100, verbose=False)])
            itm = max(int(mm.best_iteration), 40)
            va_m.append(mm.predict(Xva, num_iteration=itm))
            oo_m.append(mm.predict(Xoo, num_iteration=itm))
        preds["LGBM_3S_Mono"] = (np.mean(va_l, axis=0), np.mean(oo_l, axis=0))
        preds["LGBM_MFE_Reg"] = (np.mean(va_m, axis=0), np.mean(oo_m, axis=0))

        # 3. XGBoost L2 Monotone Direct-EV
        m_xg = xgb.XGBRegressor(
            objective="reg:squarederror", eval_metric="rmse",
            n_estimators=1200, learning_rate=0.02, max_depth=4,
            min_child_weight=160, subsample=0.80, colsample_bytree=0.65,
            reg_alpha=3.0, reg_lambda=30.0, monotone_constraints=tuple(mono_vec),
            early_stopping_rounds=80, tree_method="hist", n_jobs=-1, random_state=42,
        )
        m_xg.fit(Xtr, ytr, sample_weight=w_tr, eval_set=[(Xva, yva)], verbose=False)
        preds["XGB_L2_Mono"] = (m_xg.predict(Xva), m_xg.predict(Xoo))

        # 4. CatBoost Oblivious-Tree RMSE
        m_cb = CatBoostRegressor(
            loss_function="RMSE", iterations=1400, learning_rate=0.025,
            depth=5, l2_leaf_reg=30.0, random_strength=2.0, subsample=0.80,
            early_stopping_rounds=100, random_seed=42, thread_count=-1, verbose=False,
        )
        m_cb.fit(Xtr, ytr, sample_weight=w_tr, eval_set=(Xva, yva), verbose=False)
        preds["CatBoost_RMSE"] = (m_cb.predict(Xva), m_cb.predict(Xoo))

        # 5. ExtraTrees Bagged Regressor
        m_et = ExtraTreesRegressor(
            n_estimators=220, max_depth=10, min_samples_leaf=120,
            max_features=0.5, n_jobs=-1, random_state=42,
        )
        m_et.fit(Xtr, ytr, sample_weight=w_tr)
        preds["ExtraTrees_Reg"] = (m_et.predict(Xva), m_et.predict(Xoo))

        # Normalized composites (z-scored strictly on validation split `va`!)
        def _zn(k):
            pv, po = preds[k]
            mu, sd = float(np.mean(pv)), float(np.std(pv))
            return zscore(pv, mu, sd), zscore(po, mu, sd)

        vl, ol = _zn("LGBM_3S_Mono")
        vm, om = _zn("LGBM_MFE_Reg")
        vx, ox = _zn("XGB_L2_Mono")
        vc, oc = _zn("CatBoost_RMSE")
        ve, oe = _zn("ExtraTrees_Reg")
        vr, or_ = _zn("Ridge_L2")

        preds["LGBM_EV_plus_MFE"] = (0.70 * vl + 0.30 * vm, 0.70 * ol + 0.30 * om)
        preds["Ens_LGB_XGB_CB"] = (0.40 * vl + 0.30 * vx + 0.30 * vc, 0.40 * ol + 0.30 * ox + 0.30 * oc)
        preds["Ens_Chief_5Fam"] = (
            0.30 * vl + 0.20 * vx + 0.20 * vc + 0.20 * ve + 0.10 * vr,
            0.30 * ol + 0.20 * ox + 0.20 * oc + 0.20 * oe + 0.10 * or_,
        )
        preds["Ens_Chief_PlusMFE"] = (
            0.25 * vl + 0.20 * vx + 0.15 * vc + 0.15 * ve + 0.10 * vr + 0.15 * vm,
            0.25 * ol + 0.20 * ox + 0.15 * oc + 0.15 * oe + 0.10 * or_ + 0.15 * om,
        )

        keep_cols = [
            "time", "date", "exit_eod_time", "exit_24h_time", "symbol", "asset_class",
            "R_tp2_eod", "R_tp3_eod", "R_be1_eod", "R_be15_eod", "R_be1_lk2_eod",
            "R_be1_lk2_tp3_eod", "R_be1_tp25_eod", "R_h24_tp2", "R_h24_tp3", "R_h24_lk2", "R_h48_lk2"
        ]
        for mname, (p_va, p_oo) in preds.items():
            part = oo[keep_cols].copy()
            part["fold"] = fname
            part["pred"] = p_oo
            for pct in (3, 5, 8, 10, 15):
                th = float(np.quantile(p_va, 1.0 - pct / 100.0))
                part[f"top{pct}"] = p_oo >= th
            # Also store validation z-score for FX-buffer test
            mu_v, sd_v = float(np.mean(p_va)), float(np.std(p_va))
            part["zscore"] = zscore(p_oo, mu_v, sd_v)
            part["zth5"] = float(np.quantile(zscore(p_va, mu_v, sd_v), 0.95))
            part["zth8"] = float(np.quantile(zscore(p_va, mu_v, sd_v), 0.92))
            fold_oof.setdefault(mname, []).append(part)

    log(f"\n  {'Model':18s} | {'IC':>6s} | {'Top5% N':>7s} {'AvgR':>7s} {'SumR':>7s} {'PF':>5s} {'DD':>5s} {'Cal':>5s} {'Shrp':>5s} {'+F':>3s} | {'Top8% AvgR':>10s} {'SumR':>7s} {'PF':>5s} {'Shrp':>5s} {'+F':>3s}")
    log("  " + "-" * 124)

    best_name, best_key, best_oof = None, -1e9, None
    for mname in [
        "Ridge_L2", "LGBM_3S_Mono", "LGBM_MFE_Reg", "XGB_L2_Mono", "CatBoost_RMSE",
        "ExtraTrees_Reg", "LGBM_EV_plus_MFE", "Ens_LGB_XGB_CB", "Ens_Chief_5Fam", "Ens_Chief_PlusMFE"
    ]:
        oof = pd.concat(fold_oof[mname], ignore_index=True)
        ic = float(spearmanr(oof["pred"].to_numpy(), oof[eval_r_col].to_numpy()).statistic)
        t5, s5 = simulate_pension_portfolio(oof, oof["top5"].to_numpy(), eval_r_col, eval_exit_col)
        t8, s8 = simulate_pension_portfolio(oof, oof["top8"].to_numpy(), eval_r_col, eval_exit_col)
        pf5 = sum(1 for fn, *_ in C.WF_FOLDS if len(t5[t5["fold"] == fn]) and t5[t5["fold"] == fn][eval_r_col].sum() > 0)
        pf8 = sum(1 for fn, *_ in C.WF_FOLDS if len(t8[t8["fold"] == fn]) and t8[t8["fold"] == fn][eval_r_col].sum() > 0)
        log(f"  {mname:18s} | {ic:+6.3f} | {s5['trades']:7d} {s5['avg_r']:+7.4f} {s5['total_r']:+7.1f} {s5['pf']:5.2f} {s5['max_dd']:5.1f} {s5['calmar']:5.2f} {s5['sharpe']:+5.2f} {pf5}/4 | "
            f"{s8['avg_r']:+10.4f} {s8['total_r']:+7.1f} {s8['pf']:5.2f} {s8['sharpe']:+5.2f} {pf8}/4")
        score_k = s5["sharpe"] + s8["sharpe"] + 0.3 * (pf5 + pf8)
        if score_k > best_key:
            best_key, best_name, best_oof = score_k, mname, oof

    # Deep audit of experiment winner across selectivity, FX buffer, exits, folds & asset classes
    log(f"\n  >>> Experiment Winner Detail: {best_name} <<<")
    for pct in (3, 5, 8, 10, 15):
        _, st = simulate_pension_portfolio(best_oof, best_oof[f"top{pct}"].to_numpy(), eval_r_col, eval_exit_col)
        log(f"    Top-{pct:2d}% ({eval_r_col:14s}): N={st['trades']:4d} | WR={st['win_pct']:4.1f}% | AvgR={st['avg_r']:+.4f} | SumR={st['total_r']:+7.1f} | PF={st['pf']:.2f} | DD={st['max_dd']:4.1f}R | Cal={st['calmar']:4.2f} | Shrp={st['sharpe']:+.2f} | t={st['tstat']:+.2f}")

    # Test FX friction buffer (+0.25 z-score hurdle on fx_cross / all fx)
    for b_lbl, b_vec in [
        ("Top8 + FXCrossBuf(0.35)", np.where(best_oof["asset_class"] == "fx_cross", 0.35, 0.0)),
        ("Top8 + AllFXBuf(0.25)", np.where(best_oof["asset_class"].str.startswith("fx_"), 0.25, 0.0)),
        ("Top5 + FXCrossBuf(0.35)", np.where(best_oof["asset_class"] == "fx_cross", 0.35, 0.0)),
    ]:
        th_col = "zth8" if "Top8" in b_lbl else "zth5"
        m = best_oof["zscore"].to_numpy() >= (best_oof[th_col].to_numpy() + b_vec)
        tb, sb = simulate_pension_portfolio(best_oof, m, eval_r_col, eval_exit_col)
        pfb = sum(1 for fn, *_ in C.WF_FOLDS if len(tb[tb["fold"] == fn]) and tb[tb["fold"] == fn][eval_r_col].sum() > 0)
        log(f"    {b_lbl:26s}: N={sb['trades']:4d} | WR={sb['win_pct']:4.1f}% | AvgR={sb['avg_r']:+.4f} | SumR={sb['total_r']:+7.1f} | PF={sb['pf']:.2f} | DD={sb['max_dd']:4.1f}R | Cal={sb['calmar']:4.2f} | Shrp={sb['sharpe']:+.2f} | +F={pfb}/4")

    # Compare exits on Top-5% & Top-8%
    log("    Exit Profile Check (Top-8%):")
    for rcol, ecol in [
        ("R_tp2_eod", "exit_eod_time"), ("R_tp3_eod", "exit_eod_time"),
        ("R_be1_eod", "exit_eod_time"), ("R_be15_eod", "exit_eod_time"),
        ("R_be1_lk2_eod", "exit_eod_time"), ("R_be1_tp25_eod", "exit_eod_time"),
        ("R_h24_tp2", "exit_24h_time"), ("R_h24_tp3", "exit_24h_time"),
        ("R_h24_lk2", "exit_24h_time"), ("R_h48_lk2", "exit_24h_time"),
    ]:
        t8x, s8x = simulate_pension_portfolio(best_oof, best_oof["top8"].to_numpy(), rcol, ecol)
        pf_x = sum(1 for fn, *_ in C.WF_FOLDS if len(t8x[t8x["fold"] == fn]) and t8x[t8x["fold"] == fn][rcol].sum() > 0)
        log(f"      {rcol:16s}: N={s8x['trades']:4d} | WR={s8x['win_pct']:4.1f}% | AvgR={s8x['avg_r']:+.4f} | SumR={s8x['total_r']:+7.1f} | PF={s8x['pf']:.2f} | DD={s8x['max_dd']:4.1f}R | Cal={s8x['calmar']:4.2f} | Shrp={s8x['sharpe']:+.2f} | +F={pf_x}/4")

    # Fold-by-fold & Asset class on Top-8%
    t8_df, _ = simulate_pension_portfolio(best_oof, best_oof["top8"].to_numpy(), eval_r_col, eval_exit_col)
    log(f"    Fold-by-Fold (Top-8%, {eval_r_col}):")
    for fn, *_ in C.WF_FOLDS:
        sf = t8_df[t8_df["fold"] == fn]
        stf = compute_stats(sf[eval_r_col].to_numpy(), sf["date"].to_numpy())
        log(f"      {fn:14s}: N={stf['trades']:4d} | WR={stf['win_pct']:4.1f}% | AvgR={stf['avg_r']:+.4f} | SumR={stf['total_r']:+6.1f} | PF={stf['pf']:.2f} | DD={stf['max_dd']:4.1f}R")
    log(f"    Asset Classes (Top-8%, {eval_r_col}):")
    for ac, g in t8_df.groupby("asset_class"):
        sta = compute_stats(g[eval_r_col].to_numpy(), g["date"].to_numpy())
        log(f"      {ac:10s}: N={sta['trades']:4d} | WR={sta['win_pct']:4.1f}% | AvgR={sta['avg_r']:+.4f} | SumR={sta['total_r']:+6.1f} | PF={sta['pf']:.2f}")


def main():
    t0 = time.time()
    df, _ = build_dataset(cached=True)
    dev = df[
        (df["date"] < C.HOLDOUT_START_DATE)
        & (df["opp_touched"] == 0)
        & (df["spread_risk"] <= C.MAX_SPREAD_TO_RISK)
        & (df["gap_chase_ratio"] <= C.MAX_GAP_CHASE_RATIO)
    ].copy().reset_index(drop=True)

    # Windowed subsets (strictly institutional liquidity hours)
    dev_h07_19 = dev[(dev["hour_server"] >= 7) & (dev["hour_server"] <= 19)].copy().reset_index(drop=True)
    dev_h01_21 = dev[(dev["hour_server"] >= 1) & (dev["hour_server"] <= 21)].copy().reset_index(drop=True)

    lines: List[str] = []

    def log(msg: str = ""):
        print(msg, flush=True)
        lines.append(str(msg))

    log("=== NEON HOAGIE REGRESSION ML — RESEARCH ROUND 2 (DISTORTION-FREE TARGETS, < 2026 ONLY) ===")

    # Exp 1: All clean hours (01..21) trained on CLEAN 24h Blended Target (ZERO EOD truncation distortion!)
    eval_experiment(dev_h01_21, "EXP1: AllHours(01-21) + Clean 24h Blended-EV Target", "h24_blend", "R_h24_lk2", "exit_24h_time", FEATURES, log)

    # Exp 2: Institutional Session (07..19) trained on Clean 24h Blended Target
    eval_experiment(dev_h07_19, "EXP2: Session(07-19) + Clean 24h Blended-EV Target", "h24_blend", "R_h24_lk2", "exit_24h_time", FEATURES, log)

    # Exp 3: Institutional Session (07..19) trained on Clean EOD Blended Target (4-16h runway, no 22:00 trap!)
    eval_experiment(dev_h07_19, "EXP3: Session(07-19) + Clean EOD Blended-EV Target", "eod_blend", "R_be1_lk2_eod", "exit_eod_time", FEATURES, log)

    # Exp 4: Institutional Session (07..19) + Universal 59 features (no symbol memorization!) + 24h Target
    eval_experiment(dev_h07_19, "EXP4: Session(07-19) + UNIVERSAL_59 + 24h Blended-EV", "h24_blend", "R_h24_lk2", "exit_24h_time", UNIVERSAL_FEATURES, log)

    log(f"\nRound 2 completed in {time.time() - t0:.1f}s.")
    out_path = os.path.join(C.REPORT_DIR, "research_round2_report.txt")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"Saved report -> {out_path}")


if __name__ == "__main__":
    main()
