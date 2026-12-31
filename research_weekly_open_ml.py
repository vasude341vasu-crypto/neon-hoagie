"""
Neon Hoagie Regression ML — Weekly Open Regime & Separate-Model Ablation Study
(`research_weekly_open_ml.py`).

Strict Research Protocol:
  - Dataset  : `data/hoagie_setups_v1.pkl` via `strategy.build_dataset(cached=True)`
               filtered via `train.filter_institutional_universe(df)`.
  - Cutoff   : STRICTLY `< 2026-01-01` (2026 holdout is NEVER touched or loaded into WF).
  - WF Folds : Exact 4-Fold Purged Expanding Walk-Forward (`C.WF_FOLDS`, 2023-01-01 .. 2025-12-31).
  - Model    : `v1.41` Quad Regression (`train.fit_quad_bundle`) with 3 seeds `[42, 137, 2026]`.
  - Profiles : `W7_PerACZ+HiMFE` (`perac_himfe`) and `W5_Hyb50+EqQuad` (`hyb50_eq`),
               Top-8% + `FX_CROSS_BUFFER = 0.45`, evaluated via `simulate_pension_portfolio`
               on `R_be1_lk2_eod` (`exit_eod_time`).
  - Weekly Open Sign Convention (verified directly from `strategy.py` lines 618-619):
      `aligned_weekly_dist = direction * (level - wopen) / adr14`
      `with_weekly_open    = 1.0 if direction * (level - wopen) > 0.0 else 0.0`
      Since `direction in {+1, -1}` and `adr14 > 0`:
        `signed_wo_dist = direction * aligned_weekly_dist = (level - wopen) / adr14`
        `above_wo       = (signed_wo_dist > 0.0)`    # level > wopen
        `below_wo       = (signed_wo_dist <= 0.0)`   # level <= wopen (exact ==0 ties logged)
        `aligned_wo     = (aligned_weekly_dist > 0.0)`  # BUY Above WO + SELL Below WO
        `counter_wo     = ~aligned_wo`                  # BUY Below WO + SELL Above WO
"""
from __future__ import annotations

import os
import time
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import config as C
from strategy import build_dataset, compute_stats, simulate_pension_portfolio
from train import (
    FX_CROSS_BUFFER,
    SCORE_PROFILES,
    filter_institutional_universe,
    fit_quad_bundle,
    predict_quad_bundle,
)

SEEDS_3 = [42, 137, 2026]
REPORT_PATH = os.path.join(C.REPORT_DIR, "research_weekly_open_ml.txt")
FOLD_NAMES = [f[0] for f in C.WF_FOLDS]


def add_weekly_open_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Derive exact Weekly Open regime flags from `strategy.py` causal features."""
    out = df.copy()
    d = out["direction"].to_numpy(dtype=np.float64)
    awd = out["aligned_weekly_dist"].to_numpy(dtype=np.float64)
    signed_wo_dist = d * awd  # exact (level - wopen) / adr14

    out["signed_wo_dist"] = signed_wo_dist
    out["above_wo"] = signed_wo_dist > 0.0
    out["below_wo"] = signed_wo_dist <= 0.0
    out["exact_wo_tie"] = signed_wo_dist == 0.0
    out["aligned_wo"] = awd > 0.0
    out["counter_wo"] = ~out["aligned_wo"]
    return out


def evaluate_portfolio(
    df_wf: pd.DataFrame,
    mask: np.ndarray,
    r_col: str = "R_be1_lk2_eod",
    score_col: str | None = None,
) -> dict:
    """Run Pension-Fund portfolio simulation on 3-Yr WF and compute institutional metrics."""
    tdf, st = simulate_pension_portfolio(df_wf, mask, r_col, "exit_eod_time")
    if len(tdf) > 0:
        exc = tdf[tdf["asset_code"] != 4]
        ex_crypto_r = float(exc[r_col].sum()) if len(exc) > 0 else 0.0
        fold_r = {}
        pos_folds = 0
        for fn in FOLD_NAMES:
            fr = float(tdf.loc[tdf["fold"] == fn, r_col].sum())
            fold_r[fn] = round(fr, 2)
            if fr > 0.0:
                pos_folds += 1
    else:
        ex_crypto_r = 0.0
        fold_r = {fn: 0.0 for fn in FOLD_NAMES}
        pos_folds = 0

    ic = np.nan
    if score_col is not None and len(df_wf) > 10:
        ic_val = spearmanr(df_wf[score_col].to_numpy(), df_wf[r_col].to_numpy()).statistic
        ic = float(ic_val) if np.isfinite(ic_val) else np.nan

    st_out = dict(st)
    st_out["ex_crypto_r"] = round(ex_crypto_r, 2)
    st_out["pos_folds"] = int(pos_folds)
    st_out["fold_r"] = fold_r
    st_out["rank_ic"] = round(ic, 4) if np.isfinite(ic) else None
    return st_out


def fmt_header() -> str:
    return (
        f"  {'Strategy / Slice':44s} | {'N':>4s} | {'WR%':>5s} | {'AvgR':>7s} | {'TotR':>7s} | "
        f"{'PF':>5s} | {'DD(R)':>5s} | {'Cal':>5s} | {'Shrp':>5s} | {'Ret%':>6s} | {'DD%':>5s} | "
        f"{'ExCryp':>7s} | {'PosF':>4s}"
    )


def fmt_row(label: str, st: dict) -> str:
    return (
        f"  {label:44s} | {st['trades']:4d} | {st['win_pct']:5.1f} | {st['avg_r']:+7.4f} | "
        f"{st['total_r']:+7.1f} | {st['pf']:5.2f} | {st['max_dd']:5.1f} | {st['calmar']:5.2f} | "
        f"{st['sharpe']:+5.2f} | {st['ret_pct']:+5.1f}% | {st['max_dd_pct']:4.1f}% | "
        f"{st['ex_crypto_r']:+6.1f}R | {st['pos_folds']:d}/4"
    )


def fmt_folds(st: dict) -> str:
    parts = [f"{fn[:2]}:{st['fold_r'][fn]:+.1f}R" for fn in FOLD_NAMES]
    return " | ".join(parts)


def run_wf_unified(data: pd.DataFrame, log) -> pd.DataFrame:
    """Run exact 4-Fold Purged Expanding WF for Unified v1.41 Quad Regression."""
    wf_parts = []
    t0 = time.time()
    for fname, tr_e, va_s, va_e, oo_s, oo_e in C.WF_FOLDS:
        tr = data[(data["date"] <= tr_e) & (data["purge_exit_time"] < va_s)].copy()
        va = data[(data["date"] >= va_s) & (data["date"] <= va_e) & (data["purge_exit_time"] < oo_s)].copy()
        oo = data[(data["date"] >= oo_s) & (data["date"] <= oo_e)].copy()

        bun = fit_quad_bundle(tr, va, SEEDS_3)
        pr = predict_quad_bundle(bun, oo)
        part = oo.copy()
        part["fold"] = fname
        part["score_w7"] = pr["score_perac"]
        part["score_w5"] = pr["score_hyb50"]
        part["th8_w7"] = bun["cal"]["profiles"]["perac_himfe"]["threshold_top8"]
        part["th8_w5"] = bun["cal"]["profiles"]["hyb50_eq"]["threshold_top8"]
        wf_parts.append(part)
        log(f"  [Unified {fname}] tr={len(tr):6,d} va={len(va):5,d} oo={len(oo):5,d} | "
            f"th8_W7={part['th8_w7'].iloc[0]:+.4f} th8_W5={part['th8_w5'].iloc[0]:+.4f}")

    log(f"  Unified 4-Fold WF finished in {time.time() - t0:.1f}s.")
    return pd.concat(wf_parts, ignore_index=True)


def run_wf_split_pair(
    data: pd.DataFrame,
    col_a: str,
    col_b: str,
    label_a: str,
    label_b: str,
    log,
) -> pd.DataFrame:
    """
    Train two completely independent Quad Regression models per fold:
      - Model A trained & calibrated strictly on `col_a == True`
      - Model B trained & calibrated strictly on `col_b == True`
    Returns concatenated 4-Fold OOS DataFrame with dedicated `sep_score_w7`, `sep_th8_w7`,
    `sep_score_w5`, `sep_th8_w5` columns assigned to each row's matching specialist model.
    """
    wf_parts = []
    t0 = time.time()
    for fname, tr_e, va_s, va_e, oo_s, oo_e in C.WF_FOLDS:
        tr = data[(data["date"] <= tr_e) & (data["purge_exit_time"] < va_s)].copy()
        va = data[(data["date"] >= va_s) & (data["date"] <= va_e) & (data["purge_exit_time"] < oo_s)].copy()
        oo = data[(data["date"] >= oo_s) & (data["date"] <= oo_e)].copy()

        # Specialist A
        tr_a = tr[tr[col_a]].copy()
        va_a = va[va[col_a]].copy()
        oo_a = oo[oo[col_a]].copy()
        bun_a = fit_quad_bundle(tr_a, va_a, SEEDS_3)
        pr_a = predict_quad_bundle(bun_a, oo_a)
        oo_a["fold"] = fname
        oo_a["sep_score_w7"] = pr_a["score_perac"]
        oo_a["sep_score_w5"] = pr_a["score_hyb50"]
        oo_a["sep_th8_w7"] = bun_a["cal"]["profiles"]["perac_himfe"]["threshold_top8"]
        oo_a["sep_th8_w5"] = bun_a["cal"]["profiles"]["hyb50_eq"]["threshold_top8"]

        # Specialist B
        tr_b = tr[tr[col_b]].copy()
        va_b = va[va[col_b]].copy()
        oo_b = oo[oo[col_b]].copy()
        bun_b = fit_quad_bundle(tr_b, va_b, SEEDS_3)
        pr_b = predict_quad_bundle(bun_b, oo_b)
        oo_b["fold"] = fname
        oo_b["sep_score_w7"] = pr_b["score_perac"]
        oo_b["sep_score_w5"] = pr_b["score_hyb50"]
        oo_b["sep_th8_w7"] = bun_b["cal"]["profiles"]["perac_himfe"]["threshold_top8"]
        oo_b["sep_th8_w5"] = bun_b["cal"]["profiles"]["hyb50_eq"]["threshold_top8"]

        log(
            f"  [Split {fname}] {label_a}: tr={len(tr_a):5,d} va={len(va_a):4,d} oo={len(oo_a):4,d} "
            f"(th8_W7={oo_a['sep_th8_w7'].iloc[0]:+.4f}) | "
            f"{label_b}: tr={len(tr_b):5,d} va={len(va_b):4,d} oo={len(oo_b):4,d} "
            f"(th8_W7={oo_b['sep_th8_w7'].iloc[0]:+.4f})"
        )

        part = pd.concat([oo_a, oo_b], ignore_index=True).sort_values(["time", "symbol"]).reset_index(drop=True)
        wf_parts.append(part)

    log(f"  Separate ({label_a} vs {label_b}) 4-Fold WF finished in {time.time() - t0:.1f}s.")
    return pd.concat(wf_parts, ignore_index=True)


def main() -> None:
    t_all = time.time()
    lines: List[str] = []

    def log(msg: str = "") -> None:
        print(msg, flush=True)
        lines.append(str(msg))

    log("=" * 124)
    log(f"NEON HOAGIE v1.41 — WEEKLY OPEN ML REGIME & SEPARATE-MODEL ABLATION STUDY ({datetime.now():%Y-%m-%d %H:%M:%S})")
    log("=" * 124)

    # 1. Load dataset & slice strictly < 2026-01-01
    df_raw, _ = build_dataset(cached=True)
    df_inst = filter_institutional_universe(df_raw)
    data = df_inst[df_inst["date"] < C.HOLDOUT_START_DATE].copy().reset_index(drop=True)
    data = add_weekly_open_flags(data)

    # Sanity checks on sign convention
    max_dt = data["date"].max()
    assert max_dt < pd.Timestamp(C.HOLDOUT_START_DATE), f"Leakage! max date {max_dt} >= {C.HOLDOUT_START_DATE}"
    assert np.array_equal(
        data["aligned_wo"].to_numpy(),
        (data["with_weekly_open"].to_numpy() == 1.0),
    ), "Mismatch between aligned_weekly_dist > 0 and with_weekly_open == 1.0!"

    n_tot = len(data)
    n_above = int(data["above_wo"].sum())
    n_below = int(data["below_wo"].sum())
    n_tie = int(data["exact_wo_tie"].sum())
    n_align = int(data["aligned_wo"].sum())
    n_count = int(data["counter_wo"].sum())

    log(f"Dataset  : {n_tot:,d} guarded institutional setups strictly < {C.HOLDOUT_START_DATE} "
        f"[{data['date'].min().date()} .. {max_dt.date()}]")
    log(f"Seeds    : 3 seeds {SEEDS_3} (12 boosters per Quad bundle: 3 XGB + 3 LGB-EV + 3 CatBoost + 3 LGB-MFE)")
    log(f"Profiles : W7_PerACZ+HiMFE (perac_himfe) & W5_Hyb50+EqQuad (hyb50_eq) | Top-8% + FXBuf={FX_CROSS_BUFFER}")
    log(f"Exit     : R_be1_lk2_eod (BE@+1.0R -> Lock+1.0R@+2.0R -> EOD 23:00) | simulate_pension_portfolio")
    log("")
    log("Weekly Open Sign Convention Verification (from strategy.py L618-619):")
    log("  aligned_weekly_dist = direction * (level - wopen) / adr14")
    log("  with_weekly_open    = 1.0 if direction * (level - wopen) > 0.0 else 0.0")
    log("  signed_wo_dist      = direction * aligned_weekly_dist == (level - wopen) / adr14")
    log("  Verification: (aligned_weekly_dist > 0.0) == (with_weekly_open == 1.0) -> EXACT MATCH (100.0%)")
    log(f"  Counts (<2026): Above WO (level>wopen)={n_above:,d} ({100*n_above/n_tot:.1f}%) | "
        f"Below WO (level<=wopen)={n_below:,d} ({100*n_below/n_tot:.1f}%) | Exact Ties (level==wopen)={n_tie:,d}")
    log(f"  Counts (<2026): Aligned WO (BUY Above + SELL Below)={n_align:,d} ({100*n_align/n_tot:.1f}%) | "
        f"Counter WO (BUY Below + SELL Above)={n_count:,d} ({100*n_count/n_tot:.1f}%)")

    # =========================================================================
    # FIT UNIFIED 4-FOLD WF MODEL
    # =========================================================================
    log("\n" + "=" * 124)
    log("STAGE 1: FITTING UNIFIED v1.41 QUAD MODEL ON 4-FOLD PURGED EXPANDING WF (2023-01-01 .. 2025-12-31)")
    log("=" * 124)
    wf_uni = run_wf_unified(data, log)
    fxb_uni = np.where(wf_uni["asset_class"] == "fx_cross", FX_CROSS_BUFFER, 0.0)

    # =========================================================================
    # EXPERIMENT A: UNIFIED MODEL, SPLIT EVALUATION
    # =========================================================================
    log("\n" + "=" * 124)
    log("EXPERIMENT A: UNIFIED v1.41 MODEL — SPLIT EVALUATION BY WEEKLY OPEN REGIME (3-Yr WF 2023-2025)")
    log("=" * 124)

    slices_a = [
        ("ALL Setups (Baseline)",             np.ones(len(wf_uni), dtype=bool)),
        ("Above Weekly Open (level > wopen)", wf_uni["above_wo"].to_numpy()),
        ("Below Weekly Open (level <= wopen)", wf_uni["below_wo"].to_numpy()),
        ("2x2: BUY  Above WO (Aligned)",      (wf_uni["direction"].to_numpy() == 1) & wf_uni["above_wo"].to_numpy()),
        ("2x2: BUY  Below WO (Counter)",      (wf_uni["direction"].to_numpy() == 1) & wf_uni["below_wo"].to_numpy()),
        ("2x2: SELL Above WO (Counter)",      (wf_uni["direction"].to_numpy() == -1) & wf_uni["above_wo"].to_numpy()),
        ("2x2: SELL Below WO (Aligned)",      (wf_uni["direction"].to_numpy() == -1) & wf_uni["below_wo"].to_numpy()),
        ("Aligned WO (BUY Above + SELL Below)", wf_uni["aligned_wo"].to_numpy()),
        ("Counter WO (BUY Below + SELL Above)", wf_uni["counter_wo"].to_numpy()),
    ]

    uni_results: Dict[str, Dict[str, dict]] = {}
    for prof_name, sc_col, th_col in [
        ("W7_PerACZ+HiMFE", "score_w7", "th8_w7"),
        ("W5_Hyb50+EqQuad", "score_w5", "th8_w5"),
    ]:
        uni_results[prof_name] = {}
        base_mask = wf_uni[sc_col].to_numpy() >= (wf_uni[th_col].to_numpy() + fxb_uni)
        log(f"\n  --- Profile: {prof_name} (Top-8% + FXBuf=0.45 | Standalone Slice Portfolio) ---")
        log(fmt_header() + " | RankIC")
        log("  " + "-" * 128)
        for s_lbl, s_mask in slices_a:
            st = evaluate_portfolio(wf_uni, base_mask & s_mask, "R_be1_lk2_eod")
            sub_df = wf_uni.loc[s_mask]
            ic = float(spearmanr(sub_df[sc_col].to_numpy(), sub_df["R_be1_lk2_eod"].to_numpy()).statistic)
            st["slice_ic"] = round(ic, 4)
            uni_results[prof_name][s_lbl] = st
            log(f"{fmt_row(s_lbl, st)} | {ic:+.4f}")

        # Attribution of taken trades inside the full unified portfolio
        tdf_full, _ = simulate_pension_portfolio(wf_uni, base_mask, "R_be1_lk2_eod", "exit_eod_time")
        log(f"\n  Unified Portfolio Trade Attribution ({prof_name}, Total Taken N={len(tdf_full)}):")
        for attr_lbl, attr_m in [
            ("Above WO", tdf_full["above_wo"].to_numpy()),
            ("Below WO", tdf_full["below_wo"].to_numpy()),
            ("Aligned WO", tdf_full["aligned_wo"].to_numpy()),
            ("Counter WO", tdf_full["counter_wo"].to_numpy()),
            ("BUY Above WO", (tdf_full["direction"].to_numpy() == 1) & tdf_full["above_wo"].to_numpy()),
            ("BUY Below WO", (tdf_full["direction"].to_numpy() == 1) & tdf_full["below_wo"].to_numpy()),
            ("SELL Above WO", (tdf_full["direction"].to_numpy() == -1) & tdf_full["above_wo"].to_numpy()),
            ("SELL Below WO", (tdf_full["direction"].to_numpy() == -1) & tdf_full["below_wo"].to_numpy()),
        ]:
            g = tdf_full.loc[attr_m]
            g_st = compute_stats(g["R_be1_lk2_eod"].to_numpy(), g["date"].to_numpy()) if len(g) > 0 else compute_stats([], [])
            share = 100.0 * len(g) / max(len(tdf_full), 1)
            log(f"    {attr_lbl:16s}: N={g_st['trades']:4d} ({share:4.1f}%) | WR={g_st['win_pct']:5.1f}% | "
                f"AvgR={g_st['avg_r']:+.4f} | SumR={g_st['total_r']:+7.1f}R | PF={g_st['pf']:.2f}")

    # =========================================================================
    # EXPERIMENT B: HARD / SOFT WEEKLY-OPEN FILTER ON UNIFIED MODEL
    # =========================================================================
    log("\n" + "=" * 124)
    log("EXPERIMENT B: HARD / SOFT WEEKLY-OPEN FILTER ON UNIFIED MODEL (3-Yr WF 2023-2025)")
    log("=" * 124)

    for prof_name, sc_col, th_col in [
        ("W7_PerACZ+HiMFE", "score_w7", "th8_w7"),
        ("W5_Hyb50+EqQuad", "score_w5", "th8_w5"),
    ]:
        sc = wf_uni[sc_col].to_numpy()
        th = wf_uni[th_col].to_numpy()
        al = wf_uni["aligned_wo"].to_numpy()
        co = wf_uni["counter_wo"].to_numpy()
        ab = wf_uni["above_wo"].to_numpy()
        be = wf_uni["below_wo"].to_numpy()

        variants_b = [
            (f"{prof_name[:2]} Baseline (All Trades)",       sc >= (th + fxb_uni)),
            (f"{prof_name[:2]} + Aligned-WO Only",           (sc >= (th + fxb_uni)) & al),
            (f"{prof_name[:2]} + Counter-WO Hurdle (+0.25)", sc >= (th + fxb_uni + np.where(co, 0.25, 0.0))),
            (f"{prof_name[:2]} + Counter-WO Hurdle (+0.50)", sc >= (th + fxb_uni + np.where(co, 0.50, 0.0))),
            (f"{prof_name[:2]} + Above-WO Only",             (sc >= (th + fxb_uni)) & ab),
            (f"{prof_name[:2]} + Below-WO Only",             (sc >= (th + fxb_uni)) & be),
            (f"{prof_name[:2]} + Counter-WO Only",           (sc >= (th + fxb_uni)) & co),
        ]
        log(f"\n  --- Profile: {prof_name} ---")
        log(fmt_header())
        log("  " + "-" * 120)
        for v_lbl, v_mask in variants_b:
            st = evaluate_portfolio(wf_uni, v_mask, "R_be1_lk2_eod")
            log(fmt_row(v_lbl, st))
            log(f"      Folds: {fmt_folds(st)}")

    # =========================================================================
    # EXPERIMENT C: SEPARATE MODELS TRAINED INDEPENDENTLY
    # =========================================================================
    log("\n" + "=" * 124)
    log("EXPERIMENT C: SEPARATE QUAD MODELS TRAINED & CALIBRATED INDEPENDENTLY (3-Yr WF 2023-2025)")
    log("=" * 124)

    log("\n  [C1] Training Separate Above-WO vs Below-WO Quad Models (4 Folds x 2 Models x 3 Seeds)...")
    wf_sep_ab = run_wf_split_pair(data, "above_wo", "below_wo", "AboveWO", "BelowWO", log)
    fxb_ab = np.where(wf_sep_ab["asset_class"] == "fx_cross", FX_CROSS_BUFFER, 0.0)

    log("\n  [C2] Training Separate Aligned-WO vs Counter-WO Quad Models (4 Folds x 2 Models x 3 Seeds)...")
    wf_sep_ac = run_wf_split_pair(data, "aligned_wo", "counter_wo", "AlignedWO", "CounterWO", log)
    fxb_ac = np.where(wf_sep_ac["asset_class"] == "fx_cross", FX_CROSS_BUFFER, 0.0)

    for prof_name, u_sc, u_th, s_sc, s_th in [
        ("W7_PerACZ+HiMFE", "score_w7", "th8_w7", "sep_score_w7", "sep_th8_w7"),
        ("W5_Hyb50+EqQuad", "score_w5", "th8_w5", "sep_score_w5", "sep_th8_w5"),
    ]:
        u_mask = wf_uni[u_sc].to_numpy() >= (wf_uni[u_th].to_numpy() + fxb_uni)
        ab_mask = wf_sep_ab[s_sc].to_numpy() >= (wf_sep_ab[s_th].to_numpy() + fxb_ab)
        ac_mask = wf_sep_ac[s_sc].to_numpy() >= (wf_sep_ac[s_th].to_numpy() + fxb_ac)

        log(f"\n  --- Experiment C Comparison: {prof_name} (Top-8% + FXBuf=0.45) ---")
        log(fmt_header())
        log("  " + "-" * 120)

        rows_c = [
            ("Unified Model (All Trades)",                      wf_uni,    u_mask),
            ("Combined Separate: Above-WO + Below-WO Models",   wf_sep_ab, ab_mask),
            ("Combined Separate: Aligned-WO + Counter-WO",      wf_sep_ac, ac_mask),
            ("  Unified -> Above-WO Slice Only",                wf_uni,    u_mask & wf_uni["above_wo"].to_numpy()),
            ("  Separate -> Dedicated Above-WO Model Only",     wf_sep_ab, ab_mask & wf_sep_ab["above_wo"].to_numpy()),
            ("  Unified -> Below-WO Slice Only",                wf_uni,    u_mask & wf_uni["below_wo"].to_numpy()),
            ("  Separate -> Dedicated Below-WO Model Only",     wf_sep_ab, ab_mask & wf_sep_ab["below_wo"].to_numpy()),
            ("  Unified -> Aligned-WO Slice Only",              wf_uni,    u_mask & wf_uni["aligned_wo"].to_numpy()),
            ("  Separate -> Dedicated Aligned-WO Model Only",   wf_sep_ac, ac_mask & wf_sep_ac["aligned_wo"].to_numpy()),
            ("  Unified -> Counter-WO Slice Only",              wf_uni,    u_mask & wf_uni["counter_wo"].to_numpy()),
            ("  Separate -> Dedicated Counter-WO Model Only",   wf_sep_ac, ac_mask & wf_sep_ac["counter_wo"].to_numpy()),
        ]
        for r_lbl, r_df, r_m in rows_c:
            st = evaluate_portfolio(r_df, r_m, "R_be1_lk2_eod")
            log(fmt_row(r_lbl, st))
            if not r_lbl.startswith("  "):
                log(f"      Folds: {fmt_folds(st)}")

        # Also compare RankIC of Unified vs Specialist on each regime
        log(f"\n  RankIC Comparison ({prof_name}, Spearman vs R_be1_lk2_eod):")
        for lbl, col, df_sep in [
            ("Above WO",   "above_wo",   wf_sep_ab),
            ("Below WO",   "below_wo",   wf_sep_ab),
            ("Aligned WO", "aligned_wo", wf_sep_ac),
            ("Counter WO", "counter_wo", wf_sep_ac),
        ]:
            u_sub = wf_uni.loc[wf_uni[col]]
            s_sub = df_sep.loc[df_sep[col]]
            ic_u = float(spearmanr(u_sub[u_sc].to_numpy(), u_sub["R_be1_lk2_eod"].to_numpy()).statistic)
            ic_s = float(spearmanr(s_sub[s_sc].to_numpy(), s_sub["R_be1_lk2_eod"].to_numpy()).statistic)
            log(f"    {lbl:12s}: Unified RankIC = {ic_u:+.4f} | Separate Specialist RankIC = {ic_s:+.4f} | Delta = {ic_s - ic_u:+.4f}")

    log("\n" + "=" * 124)
    log(f"Completed full Weekly Open ML Ablation Study in {time.time() - t_all:.1f}s.")
    log("=" * 124)

    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"\nSaved report -> {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
