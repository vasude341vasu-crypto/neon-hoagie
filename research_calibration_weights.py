"""
Standalone Zero-Leakage Research: Per-Asset-Class Calibration & Head Weighting (`< 2026-01-01`).

Strictly evaluates ONLY on the 4-Fold Purged Expanding Walk-Forward (`2023-01-01 .. 2025-12-31`).
The 2026 holdout (`>= 2026-01-01`) is NEVER touched or inspected here.

Tests two high-value hypotheses from the independent cross-review:
  1. Per-Asset-Class Z-Score & Threshold Calibration vs Global Z-Score (fixing crypto/index/energy concentration).
  2. Orthogonal 4-Head Ensemble Weighting (XGB / LGB / CB / MFE) across all 4 WF folds.
"""
from __future__ import annotations

import os
import time
import warnings
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import config as C
from strategy import FEATURES, build_dataset, compute_stats, simulate_pension_portfolio
from train import (
    FX_CROSS_BUFFER,
    SEEDS_5,
    filter_institutional_universe,
    fit_quad_bundle,
    predict_quad_bundle,
    zscore,
)

warnings.filterwarnings("ignore")

# Use 3 seeds for fast, low-variance ablation on < 2026 WF folds (or all 5 for exact match)
SEEDS_RES = SEEDS_5


def _ac_array(df: pd.DataFrame) -> np.ndarray:
    return df["asset_code"].to_numpy(dtype=np.int32)


def _shrunk_ac_stats(vals: np.ndarray, acs: np.ndarray, min_n: int = 80) -> Dict[int, Tuple[float, float]]:
    g_mu = float(np.mean(vals))
    g_sd = max(float(np.std(vals)), 1e-9)
    stats: Dict[int, Tuple[float, float]] = {}
    for ac in range(len(C.ASSET_CODES)):
        m = (acs == ac)
        n = int(m.sum())
        if n == 0:
            stats[ac] = (g_mu, g_sd)
            continue
        w = min(1.0, n / float(min_n))
        mu = w * float(np.mean(vals[m])) + (1.0 - w) * g_mu
        sd = w * max(float(np.std(vals[m])), 1e-9) + (1.0 - w) * g_sd
        stats[ac] = (mu, max(sd, 1e-9))
    return stats


def _apply_ac_z(vals: np.ndarray, acs: np.ndarray, stats: Dict[int, Tuple[float, float]]) -> np.ndarray:
    out = np.empty_like(vals, dtype=np.float64)
    for ac, (mu, sd) in stats.items():
        m = (acs == ac)
        if np.any(m):
            out[m] = (vals[m] - mu) / sd
    return out


def score_variant(
    va_df: pd.DataFrame,
    oo_df: pd.DataFrame,
    va_preds: Dict[str, np.ndarray],
    oo_preds: Dict[str, np.ndarray],
    weights: Dict[str, float],
    cal_mode: str,
    fx_buf: float,
    q_top: float = 0.92,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calibrate strictly on `va_df` and return (oo_scores, oo_mask) on `oo_df`.
    cal_mode:
      - 'global'         : Global z-score + Global quantile threshold (+ fx_buf on fx_cross)
      - 'per_ac_z'       : Per-asset-class shrunk z-score + Global quantile threshold
      - 'per_ac_th'      : Global z-score + Per-asset-class quantile threshold
      - 'per_ac_both'    : Per-asset-class shrunk z-score + Per-asset-class quantile threshold
      - 'hybrid_50_50'   : 50% Global z-score + 50% Per-asset-class z-score + Global quantile threshold
    """
    ac_va = _ac_array(va_df)
    ac_oo = _ac_array(oo_df)

    # Global z-scores
    z_va_g = np.zeros(len(va_df), dtype=np.float64)
    z_oo_g = np.zeros(len(oo_df), dtype=np.float64)
    for k in ("xgb", "lgb", "cb", "mfe"):
        mu = float(np.mean(va_preds[k]))
        sd = max(float(np.std(va_preds[k])), 1e-9)
        z_va_g += weights[k] * zscore(va_preds[k], mu, sd)
        z_oo_g += weights[k] * zscore(oo_preds[k], mu, sd)

    # Per-asset-class z-scores (shrunk toward global when val count < 80)
    z_va_ac = np.zeros(len(va_df), dtype=np.float64)
    z_oo_ac = np.zeros(len(oo_df), dtype=np.float64)
    for k in ("xgb", "lgb", "cb", "mfe"):
        st = _shrunk_ac_stats(va_preds[k], ac_va, min_n=80)
        z_va_ac += weights[k] * _apply_ac_z(va_preds[k], ac_va, st)
        z_oo_ac += weights[k] * _apply_ac_z(oo_preds[k], ac_oo, st)

    if cal_mode == "global":
        sc_va, sc_oo = z_va_g, z_oo_g
        th_g = float(np.quantile(sc_va, q_top))
        eff_th = np.where(ac_oo == 1, th_g + fx_buf, th_g)
        return sc_oo, (sc_oo >= eff_th)

    if cal_mode == "per_ac_z":
        sc_va, sc_oo = z_va_ac, z_oo_ac
        th_g = float(np.quantile(sc_va, q_top))
        eff_th = np.where(ac_oo == 1, th_g + fx_buf, th_g)
        return sc_oo, (sc_oo >= eff_th)

    if cal_mode == "hybrid_50_50":
        sc_va = 0.50 * z_va_g + 0.50 * z_va_ac
        sc_oo = 0.50 * z_oo_g + 0.50 * z_oo_ac
        th_g = float(np.quantile(sc_va, q_top))
        eff_th = np.where(ac_oo == 1, th_g + fx_buf, th_g)
        return sc_oo, (sc_oo >= eff_th)

    if cal_mode in ("per_ac_th", "per_ac_both"):
        sc_va = z_va_g if cal_mode == "per_ac_th" else z_va_ac
        sc_oo = z_oo_g if cal_mode == "per_ac_th" else z_oo_ac
        th_g = float(np.quantile(sc_va, q_top))
        eff_th = np.full(len(oo_df), th_g, dtype=np.float64)
        for ac in range(len(C.ASSET_CODES)):
            m_va = (ac_va == ac)
            m_oo = (ac_oo == ac)
            if np.any(m_oo):
                th_ac = float(np.quantile(sc_va[m_va], q_top)) if int(m_va.sum()) >= 40 else th_g
                if ac == 1:
                    th_ac += fx_buf
                eff_th[m_oo] = th_ac
        return sc_oo, (sc_oo >= eff_th)

    raise ValueError(f"Unknown cal_mode: {cal_mode}")


def eval_wf_variant(
    fold_cache: List[dict],
    weights: Dict[str, float],
    cal_mode: str,
    fx_buf: float,
    q_top: float = 0.92,
) -> dict:
    oo_parts = []
    pos_folds = 0
    for fc in fold_cache:
        sc_oo, mask_oo = score_variant(
            fc["va"], fc["oo"], fc["va_p"], fc["oo_p"],
            weights=weights, cal_mode=cal_mode, fx_buf=fx_buf, q_top=q_top,
        )
        sub = fc["oo"].copy()
        sub["score"] = sc_oo
        sub["sel"] = mask_oo
        st_f = compute_stats(sub.loc[mask_oo, "R_be1_lk2_eod"], sub.loc[mask_oo, "date"])
        if st_f["total_r"] > 0:
            pos_folds += 1
        oo_parts.append(sub)

    wf_all = pd.concat(oo_parts, ignore_index=True).sort_values("time").reset_index(drop=True)
    m_all = wf_all["sel"].to_numpy(dtype=bool)
    sel_df = wf_all[m_all]

    taken_df, port = simulate_pension_portfolio(wf_all, m_all, "R_be1_lk2_eod", "exit_eod_time")
    st_raw = compute_stats(taken_df["R_be1_lk2_eod"], taken_df["date"])

    # Ex-Crypto stats & Asset-Class Concentration (on actual portfolio-taken trades)
    ex_c = taken_df[taken_df["asset_code"] != 4]
    st_exc = compute_stats(ex_c["R_be1_lk2_eod"], ex_c["date"])

    ac_counts = taken_df["asset_code"].value_counts()
    n_sel = max(len(taken_df), 1)
    max_ac_pct = 100.0 * float(ac_counts.max()) / n_sel if len(ac_counts) else 0.0
    crypto_pct = 100.0 * float((taken_df["asset_code"] == 4).sum()) / n_sel
    fx_pct = 100.0 * float(taken_df["asset_code"].isin([0, 1, 2]).sum()) / n_sel

    ac_r = {}
    for ac_i, ac_name in enumerate(C.ASSET_CODES):
        s_ac = taken_df[taken_df["asset_code"] == ac_i]
        ac_r[ac_name] = (len(s_ac), round(float(s_ac["R_be1_lk2_eod"].sum()), 1))

    return dict(
        trades=st_raw["trades"],
        total_r=st_raw["total_r"],
        pf=st_raw["pf"],
        calmar=st_raw["calmar"],
        sharpe=st_raw["sharpe"],
        port_ret=port["ret_pct"],
        port_dd=port["max_dd_pct"],
        port_pf=port["pf"],
        pos_folds=pos_folds,
        exc_trades=st_exc["trades"],
        exc_r=st_exc["total_r"],
        exc_pf=st_exc["pf"],
        crypto_pct=round(crypto_pct, 1),
        fx_pct=round(fx_pct, 1),
        max_ac_pct=round(max_ac_pct, 1),
        ac_r=ac_r,
    )


def main():
    t0 = time.time()
    df_raw, _ = build_dataset(cached=True)
    df = filter_institutional_universe(df_raw)
    # STRICT ZERO-LEAKAGE GUARD: discard ALL >= 2026-01-01 data before doing anything!
    df = df[df["date"] < pd.Timestamp(C.HOLDOUT_START_DATE)].copy().reset_index(drop=True)

    lines = []
    def log(msg: str = ""):
        print(msg, flush=True)
        lines.append(msg)

    log("=" * 124)
    log("NEON HOAGIE — STANDALONE ZERO-LEAKAGE CALIBRATION & HEAD-WEIGHT RESEARCH (< 2026-01-01 ONLY)")
    log("=" * 124)
    log(f"Research Universe: {len(df):,d} guarded setups [{df['date'].min().date()} .. {df['date'].max().date()}] (2026 Holdout UNTOUCHED)")

    # Fit exact 4-Fold Purged Expanding WF models once and cache raw 4-head predictions on Val + OOS
    cache_path = os.path.join(C.DATA_DIR, "wf_fold_preds_cache_v131.pkl")
    if os.path.exists(cache_path):
        fold_cache = pd.read_pickle(cache_path)
        log(f"  Loaded cached 4-fold WF predictions from {cache_path}")
    else:
        fold_cache = []
        for fname, tr_end, va_s, va_e, oo_s, oo_e in C.WF_FOLDS:
            tr = df[df["date"] <= pd.Timestamp(tr_end)]
            va = df[(df["date"] >= pd.Timestamp(va_s)) & (df["date"] <= pd.Timestamp(va_e))]
            oo = df[(df["date"] >= pd.Timestamp(oo_s)) & (df["date"] <= pd.Timestamp(oo_e))]
            bundle = fit_quad_bundle(tr, va, SEEDS_RES)
            va_raw = predict_quad_bundle(bundle, va)
            oo_raw = predict_quad_bundle(bundle, oo)
            va_p = {"xgb": va_raw["pred_ev_xgb"], "lgb": va_raw["pred_ev_lgb"], "cb": va_raw["pred_ev_cb"], "mfe": va_raw["pred_mfe"]}
            oo_p = {"xgb": oo_raw["pred_ev_xgb"], "lgb": oo_raw["pred_ev_lgb"], "cb": oo_raw["pred_ev_cb"], "mfe": oo_raw["pred_mfe"]}
            fold_cache.append({"name": fname, "va": va, "oo": oo, "va_p": va_p, "oo_p": oo_p})
            log(f"  Fitted {fname}: Train={len(tr):,d} | Val={len(va):,d} | OOS={len(oo):,d}")
        pd.to_pickle(fold_cache, cache_path)

    w_base = {"xgb": 0.35, "lgb": 0.25, "cb": 0.25, "mfe": 0.15}

    log("\n" + "=" * 124)
    log("EXPERIMENT 1: PER-ASSET-CLASS CALIBRATION vs GLOBAL Z-SCORE (3-Year Purged WF 2023-2025, Top-8%)")
    log("=" * 124)
    hdr = f"  {'Variant':28s} | {'N':4s} | {'TotR':7s} | {'PF':5s} | {'Cal':4s} | {'Shrp':5s} | {'PortRet':7s} | {'DD%':5s} | {'Folds':5s} | {'ExCryR':7s} | {'Cry%':5s} | {'FX%':5s}"
    log(hdr)
    log("  " + "-" * 116)

    cal_experiments = [
        ("A0_Global_Baseline (buf=.45)", "global",       FX_CROSS_BUFFER),
        ("A1_PerAC_ZScore (buf=.45)",    "per_ac_z",     FX_CROSS_BUFFER),
        ("A1b_PerAC_ZScore (buf=0)",     "per_ac_z",     0.0),
        ("A2_GlobalZ_PerAC_Th (buf=.45)","per_ac_th",    FX_CROSS_BUFFER),
        ("A2b_GlobalZ_PerAC_Th (buf=0)", "per_ac_th",    0.0),
        ("A3_PerAC_Both (buf=0)",        "per_ac_both",  0.0),
        ("A4_Hybrid_50_50 (buf=.45)",    "hybrid_50_50", FX_CROSS_BUFFER),
        ("A4b_Hybrid_50_50 (buf=.25)",   "hybrid_50_50", 0.25),
    ]
    cal_results = {}
    for label, mode, buf in cal_experiments:
        res = eval_wf_variant(fold_cache, w_base, mode, buf, q_top=0.92)
        cal_results[label] = res
        log(
            f"  {label:28s} | {res['trades']:4d} | {res['total_r']:+6.1f}R | {res['pf']:5.2f} | "
            f"{res['calmar']:4.2f} | {res['sharpe']:+5.2f} | {res['port_ret']:+6.1f}% | {res['port_dd']:4.1f}% | "
            f"{res['pos_folds']}/4   | {res['exc_r']:+6.1f}R | {res['crypto_pct']:4.1f}% | {res['fx_pct']:4.1f}%"
        )

    log("\n" + "=" * 124)
    log("EXPERIMENT 2: 4-HEAD ENSEMBLE WEIGHTING ABLATION (3-Year Purged WF 2023-2025, Top-8%)")
    log("=" * 124)
    log(hdr)
    log("  " + "-" * 116)

    weight_experiments = [
        ("W0_Current (35/25/25/15)",     {"xgb": 0.35, "lgb": 0.25, "cb": 0.25, "mfe": 0.15}, "global", FX_CROSS_BUFFER),
        ("W1_EqualQuad (25/25/25/25)",   {"xgb": 0.25, "lgb": 0.25, "cb": 0.25, "mfe": 0.25}, "global", FX_CROSS_BUFFER),
        ("W2_HigherMFE (25/20/20/35)",   {"xgb": 0.25, "lgb": 0.20, "cb": 0.20, "mfe": 0.35}, "global", FX_CROSS_BUFFER),
        ("W3_MFE_Dom (20/15/15/50)",     {"xgb": 0.20, "lgb": 0.15, "cb": 0.15, "mfe": 0.50}, "global", FX_CROSS_BUFFER),
        ("W4_NoMFE (40/30/30/00)",       {"xgb": 0.40, "lgb": 0.30, "cb": 0.30, "mfe": 0.00}, "global", FX_CROSS_BUFFER),
        ("W5_Hyb50+EqQuad (25/25/25/25)",{"xgb": 0.25, "lgb": 0.25, "cb": 0.25, "mfe": 0.25}, "hybrid_50_50", FX_CROSS_BUFFER),
        ("W6_Hyb50+HiMFE (25/20/20/35)", {"xgb": 0.25, "lgb": 0.20, "cb": 0.20, "mfe": 0.35}, "hybrid_50_50", FX_CROSS_BUFFER),
        ("W7_PerACZ+HiMFE (25/20/20/35)",{"xgb": 0.25, "lgb": 0.20, "cb": 0.20, "mfe": 0.35}, "per_ac_z", FX_CROSS_BUFFER),
    ]
    for label, wts, mode, buf in weight_experiments:
        res = eval_wf_variant(fold_cache, wts, mode, buf, q_top=0.92)
        log(
            f"  {label:28s} | {res['trades']:4d} | {res['total_r']:+6.1f}R | {res['pf']:5.2f} | "
            f"{res['calmar']:4.2f} | {res['sharpe']:+5.2f} | {res['port_ret']:+6.1f}% | {res['port_dd']:4.1f}% | "
            f"{res['pos_folds']}/4   | {res['exc_r']:+6.1f}R | {res['crypto_pct']:4.1f}% | {res['fx_pct']:4.1f}%"
        )

    log("\nPer-Asset-Class WF Breakdown (Baseline vs Per-AC Z vs Hybrid 50/50):")
    for lbl in ("A0_Global_Baseline (buf=.45)", "A1_PerAC_ZScore (buf=.45)", "A4_Hybrid_50_50 (buf=.45)"):
        parts = [f"{ac}:{n:3d}({r:+5.1f}R)" for ac, (n, r) in cal_results[lbl]["ac_r"].items()]
        log(f"  {lbl:28s} -> " + " | ".join(parts))

    log(f"\nCompleted in {time.time() - t0:.1f}s.")
    rep = os.path.join(C.REPORT_DIR, "research_calibration_weights_report.txt")
    with open(rep, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"Saved report -> {rep}")


if __name__ == "__main__":
    main()
