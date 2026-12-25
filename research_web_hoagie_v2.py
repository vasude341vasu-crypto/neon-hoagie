"""
Neon Hoagie Regression ML — Separate Web-Inspired Research Suite (`research_web_hoagie_v2.py`).

STRICT RESEARCH ISOLATION & ZERO-LEAKAGE PROTOCOL:
  * Standalone script — does NOT modify any production model, ONNX bundle, or MQL5 EA.
  * ALL evaluations run STRICTLY on Stage 1 Development (`< 2026-01-01`, 4-Fold Purged Expanding
    Walk-Forward across 3 FULL YEARS: 2023-01-01 .. 2025-12-31).
  * Stage 2 Final Holdout (`>= 2026-01-01`) is NEVER touched or peeked at in this script.

Tests 4 concrete hypotheses inspired by public Hoagie price-action creators
(Quant Trade Edge, Zeffs Trading, LNL Scalper Arrows, Al Brooks `ii`/`iii`, Linda Raschke NR4/NR7):
  Exp 1 — Causal Web Feature Clusters added to `HOAGIE_60`:
      * Cluster A (MTF Hoagie Cascade): D1 Hoagie, H4 Hoagie, nested M5 Hoagie, MTF stack
      * Cluster B (Context & Momentum): H1/M5 Regular & Hidden RSI Divergence, WMA21 pullback,
                                        pre-mother flag impulse
      * Cluster C (Structure & Traps) : NR4/NR7 compression, mother range rank, Gann bar streak,
                                        PDH/PDL liquidity sweep, Weekly Open straddle, opposite-wick trap
  Exp 2 — Web Stop-Loss Geometry & High-R Runner Study:
      * Full Mother SL (`SL_FULL_RANGE`) vs Inner Hoagie Extreme SL (`SL_INNER_EXTREME`)
        vs Half-Mother SL (`SL_HALF_RANGE`), plus 3-stage `4R/6R` runner exits.
  Exp 3 — Alternative Pattern Timeframes (`M30 -> M5` vs `H1 -> M5` vs `H4 -> M5`).
  Exp 4 — Full 5-Seed Head-to-Head Verification + Portfolio Asset-Class Cap (`max_per_ac=2` vs `3`).
"""
from __future__ import annotations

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
    _compute_excursions,
    _cutler_rsi,
    _find_nearest_hoagie,
    _rolling_mean,
    _sim_single_exit,
    build_dataset,
    compute_h1_context,
    compute_m5_indicators,
    simulate_pension_portfolio,
)
from train import (
    ENSEMBLE_WEIGHTS,
    FX_CROSS_BUFFER,
    SEEDS_5,
    filter_institutional_universe,
    make_blended_ev_target,
    make_mfe_target,
    recency_weights,
    zscore,
)

warnings.filterwarnings("ignore")

SEEDS_FAST = [42, 137]

CLUSTER_A_MTF = [
    "d1_inside_cnt",
    "is_d1_hoagie",
    "d1_hoagie_break_align",
    "h4_inside_cnt",
    "is_h4_hoagie",
    "h4_break_align",
    "m5_inside_cnt",
    "mtf_hoagie_stack",
]

CLUSTER_B_CONTEXT = [
    "h1_rsi_div_align",
    "h1_rsi_hidden_div",
    "m5_rsi_div_align",
    "h1_wma21_dist_dir",
    "h1_wma21_pullback_prox",
    "h1_pre_mother_impulse",
]

CLUSTER_C_STRUCT = [
    "is_nr4_h1",
    "is_nr7_h1",
    "mother_range_rank20",
    "gann_streak_dir",
    "pdhl_sweep_align",
    "weekly_open_hug",
    "opp_edge_trap_tests",
    "opp_wick_reject",
]

ALL_WEB_FEATURES = CLUSTER_A_MTF + CLUSTER_B_CONTEXT + CLUSTER_C_STRUCT

WEB_CACHE = os.path.join(C.DATA_DIR, "web_hoagie_v2_features_dev.pkl")
MTF_TF_CACHE = os.path.join(C.DATA_DIR, "web_hoagie_tf_compare_dev.pkl")


def _wma(close: np.ndarray, period: int = 21) -> np.ndarray:
    """Exact fixed-window Linearly Weighted Moving Average (zero warmup drift, EMA21 proxy)."""
    n = len(close)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < period:
        return out
    weights = np.arange(1, period + 1, dtype=np.float64)
    weights /= weights.sum()
    conv = np.convolve(close.astype(np.float64), weights[::-1], mode="valid")
    out[period - 1 :] = conv
    return out


def _compute_h1_web_arrays(df_h1: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Precompute strictly causal D1/H4 Hoagie, WMA21, RSI14, NR4/NR7, Gann streaks on H1."""
    o = df_h1["open"].to_numpy(dtype=np.float64)
    h = df_h1["high"].to_numpy(dtype=np.float64)
    l = df_h1["low"].to_numpy(dtype=np.float64)
    c = df_h1["close"].to_numpy(dtype=np.float64)
    n = len(df_h1)
    sec = (df_h1.index.asi8 // 10**9).astype(np.int64)
    day_id = sec // 86400
    h4_id = sec // 14400  # Exact MT5 4-hour block boundaries (00, 04, 08, 12, 16, 20)

    rng = h - l
    rsi14 = _cutler_rsi(c, 14)
    wma21 = _wma(c, 21)

    # NR4 / NR7 (closed H1 bar i is strictly narrowest of last 4 / 7 bars)
    is_nr4 = np.zeros(n, dtype=np.float64)
    is_nr7 = np.zeros(n, dtype=np.float64)
    rng_rank20 = np.full(n, 0.5, dtype=np.float64)
    for i in range(6, n):
        r_i = rng[i]
        if r_i <= rng[i - 3 : i + 1].min() + 1e-12:
            is_nr4[i] = 1.0
        if r_i <= rng[i - 6 : i + 1].min() + 1e-12:
            is_nr7[i] = 1.0
        if i >= 20:
            win = rng[i - 20 : i]
            rng_rank20[i] = float(np.mean(win < r_i))

    # Gann bar-count streak: +k for consecutive HH+HL, -k for consecutive LH+LL
    gann_streak = np.zeros(n, dtype=np.float64)
    st = 0
    for i in range(1, n):
        hh = h[i] > h[i - 1]
        hl = l[i] > l[i - 1]
        lh = h[i] < h[i - 1]
        ll = l[i] < l[i - 1]
        if hh and hl:
            st = st + 1 if st > 0 else 1
        elif lh and ll:
            st = st - 1 if st < 0 else -1
        elif hh and not ll:
            st = max(st, 0) + 0.5
        elif ll and not hh:
            st = min(st, 0) - 0.5
        else:
            st = 0
        gann_streak[i] = float(np.clip(st, -8.0, 8.0))

    # --- Strictly completed D1 table -> D1 Hoagie (inside_cnt, mother_high, mother_low) ---
    u_days, d_first, d_cnt = np.unique(day_id, return_index=True, return_counts=True)
    nd = len(u_days)
    d_hi = np.empty(nd, dtype=np.float64)
    d_lo = np.empty(nd, dtype=np.float64)
    for k in range(nd):
        fi = int(d_first[k])
        li = fi + int(d_cnt[k])
        d_hi[k] = float(h[fi:li].max())
        d_lo[k] = float(l[fi:li].min())

    d1_ins = np.zeros(nd, dtype=np.float64)
    d1_mh = np.full(nd, np.nan, dtype=np.float64)
    d1_ml = np.full(nd, np.nan, dtype=np.float64)
    for k in range(2, nd):
        # Strictly completed prior days <= k - 1
        found = _find_nearest_hoagie(d_hi, d_lo, k - 1, min_inside=1, max_lookback=8, strict=True)
        if found is not None:
            m_d, ins_d = found
            d1_ins[k] = float(ins_d)
            d1_mh[k] = d_hi[m_d]
            d1_ml[k] = d_lo[m_d]

    bar_d_idx = np.searchsorted(u_days, day_id)

    # --- Strictly completed H4 table -> H4 Hoagie (inside_cnt, mother_high, mother_low) ---
    u_h4, h4_first, h4_cnt = np.unique(h4_id, return_index=True, return_counts=True)
    nh4 = len(u_h4)
    h4_hi = np.empty(nh4, dtype=np.float64)
    h4_lo = np.empty(nh4, dtype=np.float64)
    for k in range(nh4):
        fi = int(h4_first[k])
        li = fi + int(h4_cnt[k])
        h4_hi[k] = float(h[fi:li].max())
        h4_lo[k] = float(l[fi:li].min())

    h4_ins = np.zeros(nh4, dtype=np.float64)
    h4_mh = np.full(nh4, np.nan, dtype=np.float64)
    h4_ml = np.full(nh4, np.nan, dtype=np.float64)
    for k in range(2, nh4):
        # Strictly completed prior H4 bars <= k - 1 (zero leak into forming H4 bar k!)
        found = _find_nearest_hoagie(h4_hi, h4_lo, k - 1, min_inside=1, max_lookback=10, strict=True)
        if found is not None:
            m_4, ins_4 = found
            h4_ins[k] = float(ins_4)
            h4_mh[k] = h4_hi[m_4]
            h4_ml[k] = h4_lo[m_4]

    bar_h4_idx = np.searchsorted(u_h4, h4_id)

    return {
        "open": o, "high": h, "low": l, "close": c, "sec": sec, "day_id": day_id,
        "rsi14": rsi14, "wma21": wma21,
        "is_nr4": is_nr4, "is_nr7": is_nr7, "rng_rank20": rng_rank20,
        "gann_streak": gann_streak,
        "d1_ins": d1_ins[bar_d_idx], "d1_mh": d1_mh[bar_d_idx], "d1_ml": d1_ml[bar_d_idx],
        "h4_ins": h4_ins[bar_h4_idx], "h4_mh": h4_mh[bar_h4_idx], "h4_ml": h4_ml[bar_h4_idx],
    }


def _calc_rsi_divergences(
    h: np.ndarray, l: np.ndarray, rsi: np.ndarray, end_idx: int, direction: int, lookback: int = 24
) -> Tuple[float, float]:
    """
    Strictly causal regular & hidden RSI divergence over closed bars [end_idx - lookback + 1 .. end_idx].
    Compares recent half vs prior half swings (fixed-window, zero lookahead, MQL5-portable!).
    Returns (regular_div_aligned, hidden_div_aligned) in [-1, +1].
    """
    if end_idx < lookback:
        return 0.0, 0.0
    half = lookback // 2
    # Prior window [end_idx - lookback + 1 .. end_idx - half], Recent window [end_idx - half + 1 .. end_idx]
    p_s, p_e = end_idx - lookback + 1, end_idx - half + 1
    r_s, r_e = end_idx - half + 1, end_idx + 1

    # Low swing comparison (bullish regular div: lower price low + higher RSI; bullish hidden: higher price low + lower RSI)
    pl_i = p_s + int(np.argmin(l[p_s:p_e]))
    rl_i = r_s + int(np.argmin(l[r_s:r_e]))
    # High swing comparison (bearish regular div: higher price high + lower RSI; bearish hidden: lower price high + higher RSI)
    ph_i = p_s + int(np.argmax(h[p_s:p_e]))
    rh_i = r_s + int(np.argmax(h[r_s:r_e]))

    bull_reg = 0.0
    if l[rl_i] < l[pl_i] and rsi[rl_i] > rsi[pl_i] + 2.0:
        bull_reg = min(1.0, (rsi[rl_i] - rsi[pl_i]) / 20.0)
    bear_reg = 0.0
    if h[rh_i] > h[ph_i] and rsi[rh_i] < rsi[ph_i] - 2.0:
        bear_reg = min(1.0, (rsi[ph_i] - rsi[rh_i]) / 20.0)

    bull_hid = 0.0
    if l[rl_i] > l[pl_i] and rsi[rl_i] < rsi[pl_i] - 2.0:
        bull_hid = min(1.0, (rsi[pl_i] - rsi[rl_i]) / 20.0)
    bear_hid = 0.0
    if h[rh_i] < h[ph_i] and rsi[rh_i] > rsi[ph_i] + 2.0:
        bear_hid = min(1.0, (rsi[rh_i] - rsi[ph_i]) / 20.0)

    if direction == 1:
        return float(bull_reg - bear_reg), float(bull_hid - bear_hid)
    return float(bear_reg - bull_reg), float(bear_hid - bull_hid)


def build_web_augmented_dev_dataset(cached: bool = True) -> pd.DataFrame:
    """
    Build strictly `< 2026-01-01` development dataset augmented with:
      - All 22 strictly-causal Web-Inspired features (Clusters A, B, C)
      - Alternative SL geometry & high-R exit targets (SL_INNER_EXTREME, SL_HALF_RANGE, 3-stage 4R/6R)
    """
    if cached and os.path.exists(WEB_CACHE):
        return pd.read_pickle(WEB_CACHE)

    t0 = time.time()
    df_base, specs = build_dataset(cached=True)
    # STRICT ZERO-LEAKAGE GUARD: drop ALL >= 2026-01-01 rows BEFORE any feature/exit research!
    dev_all = filter_institutional_universe(df_base)
    dev_all = dev_all[dev_all["date"] < C.HOLDOUT_START_DATE].copy().reset_index(drop=True)

    print(f"Augmenting {len(dev_all):,d} strictly < {C.HOLDOUT_START_DATE} setups with 22 web-inspired features + SL/Exit targets ...", flush=True)
    eod_min = C.CLOSE_HOUR_EOD * 60

    aug_parts = []
    for sym, grp in dev_all.groupby("symbol", sort=False):
        h1_df = pd.read_pickle(os.path.join(C.DATA_DIR, f"{sym}_H1.pkl"))
        m5_df = pd.read_pickle(os.path.join(C.DATA_DIR, f"{sym}_M5.pkl"))
        pt = float(specs[sym]["point"])
        fb_sp = C.fallback_spread_pts(sym)

        h1_ctx = compute_h1_context(h1_df)
        h1_web = _compute_h1_web_arrays(h1_df)
        m5 = compute_m5_indicators(m5_df, pt, fb_sp)

        h1_sec = h1_web["sec"]
        m5_sec = m5["sec"]
        h1_o, h1_h, h1_l, h1_c = h1_web["open"], h1_web["high"], h1_web["low"], h1_web["close"]
        m5_o, m5_h, m5_l, m5_c, m5_sp = m5["open"], m5["high"], m5["low"], m5["close"], m5["sp_px"]
        m5_mins, m5_day = m5["mins"], m5["day_id"]

        h1_sec_to_idx = {int(s): i for i, s in enumerate(h1_sec)}
        m5_sec_to_idx = {int(s): i for i, s in enumerate(m5_sec)}

        extra_rows = []
        for idx_row, row in grp.iterrows():
            t_sec = int(row["time"].value // 10**9)
            h1_bar_sec = (t_sec // 3600) * 3600
            m_sec = int(row["mother_time"].value // 10**9)

            b = h1_sec_to_idx.get(h1_bar_sec, -1)
            m_idx = h1_sec_to_idx.get(m_sec, -1)
            k = m5_sec_to_idx.get(t_sec, -1)
            if b < 30 or m_idx < 10 or k < 28:
                extra_rows.append({"_idx": idx_row, "_valid": False})
                continue

            c_idx = b - 1
            d = int(row["direction"])
            mh = float(row["mother_high"])
            ml = float(row["mother_low"])
            rng = mh - ml
            level = mh if d == 1 else ml
            atr14_h1 = float(h1_ctx["atr14"][c_idx])
            sp_px = float(row["spread_px"])
            entry = float(row["entry_price"])
            sl_full = float(row["sl_price"])
            risk_full = float(row["risk_px"])

            # --- Cluster A: Nested MTF Hoagie Cascade (D1, H4, M5) ---
            d1_ins = float(h1_web["d1_ins"][b])
            is_d1_h = 1.0 if d1_ins >= 2.0 else 0.0
            d1_mh_v, d1_ml_v = h1_web["d1_mh"][b], h1_web["d1_ml"][b]
            if np.isfinite(d1_mh_v) and d1_mh_v > d1_ml_v:
                d1_r = d1_mh_v - d1_ml_v
                d1_align = ((level - d1_ml_v) / d1_r - 0.5) * 2.0 if d == 1 else ((d1_mh_v - level) / d1_r - 0.5) * 2.0
                d1_align = float(np.clip(d1_align, -2.0, 2.0))
            else:
                d1_align = 0.0

            h4_ins = float(h1_web["h4_ins"][b])
            is_h4_h = 1.0 if h4_ins >= 2.0 else 0.0
            h4_mh_v, h4_ml_v = h1_web["h4_mh"][b], h1_web["h4_ml"][b]
            if np.isfinite(h4_mh_v) and h4_mh_v > h4_ml_v:
                h4_r = h4_mh_v - h4_ml_v
                h4_align = ((level - h4_ml_v) / h4_r - 0.5) * 2.0 if d == 1 else ((h4_mh_v - level) / h4_r - 0.5) * 2.0
                h4_align = float(np.clip(h4_align, -2.0, 2.0))
            else:
                h4_align = 0.0

            # Nested M5 Hoagie on strictly closed M5 bars <= k-1
            m5_found = _find_nearest_hoagie(m5_h, m5_l, k - 1, min_inside=1, max_lookback=10, strict=True)
            m5_ins = float(m5_found[1]) if m5_found is not None else 0.0
            mtf_stack = float((d1_ins >= 1.0) + (h4_ins >= 1.0) + (m5_ins >= 2.0))

            # --- Cluster B: RSI Divergences, WMA21 Pullback & Pre-Mother Flag Impulse ---
            h1_reg_div, h1_hid_div = _calc_rsi_divergences(h1_h, h1_l, h1_web["rsi14"], c_idx, d, lookback=24)
            m5_reg_div, _ = _calc_rsi_divergences(m5_h, m5_l, m5["rsi14"], k - 1, d, lookback=24)

            wma21_v = float(h1_web["wma21"][c_idx])
            if np.isfinite(wma21_v) and atr14_h1 > 0.0:
                wma21_dist = float(d * (h1_c[c_idx] - wma21_v) / atr14_h1)
                wma21_prox = float(np.exp(-abs(wma21_dist)))
            else:
                wma21_dist, wma21_prox = 0.0, 0.0

            # Impulse of the 6 closed H1 bars immediately BEFORE mother bar (flag continuation context)
            pre_imp = float(d * (h1_c[m_idx] - h1_c[m_idx - 6]) / max(atr14_h1, 1e-12)) if m_idx >= 6 else 0.0

            # --- Cluster C: NR4/NR7, Mother Rank, Gann Streak, PDH/PDL Sweep, WOP Hug, Opposite Trap ---
            is_nr4 = float(h1_web["is_nr4"][c_idx])
            is_nr7 = float(h1_web["is_nr7"][c_idx])
            mot_rank20 = float(h1_web["rng_rank20"][m_idx])
            gann_dir = float(d * h1_web["gann_streak"][m_idx])

            # PDH/PDL liquidity sweep strictly from today's closed H1 bars (<= c_idx)
            pdhl_sw = 0.0
            if h1_ctx["day_id"][c_idx] == h1_ctx["day_id"][b]:
                d_hi_now = float(h1_ctx["day_hi_sofar"][c_idx])
                d_lo_now = float(h1_ctx["day_lo_sofar"][c_idx])
                pdh = float(h1_ctx["prev_dh"][b])
                pdl = float(h1_ctx["prev_dl"][b])
                swept_lo = (d_lo_now < pdl and h1_c[c_idx] > pdl)
                swept_hi = (d_hi_now > pdh and h1_c[c_idx] < pdh)
                if d == 1:
                    pdhl_sw = (1.0 if swept_lo else 0.0) - (1.0 if swept_hi else 0.0)
                else:
                    pdhl_sw = (1.0 if swept_hi else 0.0) - (1.0 if swept_lo else 0.0)

            wopen = float(h1_ctx["weekly_open"][b])
            mid_box = 0.5 * (mh + ml)
            wop_hug = float(np.exp(-abs(mid_box - wopen) / max(rng, 1e-12)))

            # Opposite-side trap tests & rejection wicks inside [m_idx+1 .. c_idx]
            in_o = h1_o[m_idx + 1 : c_idx + 1]
            in_h = h1_h[m_idx + 1 : c_idx + 1]
            in_l = h1_l[m_idx + 1 : c_idx + 1]
            in_c = h1_c[m_idx + 1 : c_idx + 1]
            in_r = np.maximum(in_h - in_l, 1e-12)
            if d == 1:
                opp_tests = float(np.mean(in_l <= (ml + 0.15 * rng)))
                # Lower-wick rejections near mother low trap shorts before bullish breakout
                lwick = (np.minimum(in_o, in_c) - in_l) / in_r
                opp_reject = float(np.max(lwick)) if len(lwick) else 0.0
            else:
                opp_tests = float(np.mean(in_h >= (mh - 0.15 * rng)))
                uwick = (in_h - np.maximum(in_o, in_c)) / in_r
                opp_reject = float(np.max(uwick)) if len(uwick) else 0.0

            # --- Experiment 2: Alternative Web Stop Geometries & 3-Stage High-R Exits ---
            # 1) 3-Stage High-R Runner on Full Mother SL: BE@+1R -> Lock+1R@+2R -> Lock+2.5R@+4R -> EOD
            #    (and fixed 4R / 6R targets, and 24h runner)
            r_full_tp4_eod, _ = _sim_single_exit(
                m5_o, m5_h, m5_l, m5_c, m5_sp, m5_mins, m5_day,
                k, d, entry, sl_full, risk_full, 4.0, True, eod_min, 288, be_trigger_r=1.0, lock2_trigger_r=2.0, lock2_profit_r=1.0
            )
            r_full_tp6_24h, _ = _sim_single_exit(
                m5_o, m5_h, m5_l, m5_c, m5_sp, m5_mins, m5_day,
                k, d, entry, sl_full, risk_full, 6.0, False, eod_min, 288, be_trigger_r=1.0, lock2_trigger_r=2.0, lock2_profit_r=1.0
            )

            # 2) Inner-Bar Extreme SL (`SL_INNER_EXTREME`: Quant Trade Edge tighter stop -> larger R!)
            sl_inner = float(in_l.min()) if d == 1 else float(in_h.max())
            risk_inner = abs(entry - sl_inner)
            if risk_inner <= sp_px * 1.5 or risk_inner <= 0.15 * rng:
                sl_inner = sl_full
                risk_inner = risk_full
            r_inner_lk2_eod, _ = _sim_single_exit(
                m5_o, m5_h, m5_l, m5_c, m5_sp, m5_mins, m5_day,
                k, d, entry, sl_inner, risk_inner, 0.0, True, eod_min, 288, be_trigger_r=1.0, lock2_trigger_r=2.0, lock2_profit_r=1.0
            )
            r_inner_tp4_eod, _ = _sim_single_exit(
                m5_o, m5_h, m5_l, m5_c, m5_sp, m5_mins, m5_day,
                k, d, entry, sl_inner, risk_inner, 4.0, True, eod_min, 288, be_trigger_r=1.0
            )

            # 3) Half-Mother SL (`SL_HALF_RANGE`)
            sl_half = mid_box
            risk_half = abs(entry - sl_half)
            if risk_half <= sp_px * 1.5:
                sl_half = sl_full
                risk_half = risk_full
            r_half_lk2_eod, _ = _sim_single_exit(
                m5_o, m5_h, m5_l, m5_c, m5_sp, m5_mins, m5_day,
                k, d, entry, sl_half, risk_half, 0.0, True, eod_min, 288, be_trigger_r=1.0, lock2_trigger_r=2.0, lock2_profit_r=1.0
            )

            extra_rows.append({
                "_idx": idx_row, "_valid": True,
                "d1_inside_cnt": d1_ins,
                "is_d1_hoagie": is_d1_h,
                "d1_hoagie_break_align": d1_align,
                "h4_inside_cnt": h4_ins,
                "is_h4_hoagie": is_h4_h,
                "h4_break_align": h4_align,
                "m5_inside_cnt": m5_ins,
                "mtf_hoagie_stack": mtf_stack,
                "h1_rsi_div_align": h1_reg_div,
                "h1_rsi_hidden_div": h1_hid_div,
                "m5_rsi_div_align": m5_reg_div,
                "h1_wma21_dist_dir": wma21_dist,
                "h1_wma21_pullback_prox": wma21_prox,
                "h1_pre_mother_impulse": pre_imp,
                "is_nr4_h1": is_nr4,
                "is_nr7_h1": is_nr7,
                "mother_range_rank20": mot_rank20,
                "gann_streak_dir": gann_dir,
                "pdhl_sweep_align": pdhl_sw,
                "weekly_open_hug": wop_hug,
                "opp_edge_trap_tests": opp_tests,
                "opp_wick_reject": opp_reject,
                "R_full_tp4_eod": r_full_tp4_eod,
                "R_full_tp6_24h": r_full_tp6_24h,
                "R_inner_lk2_eod": r_inner_lk2_eod,
                "R_inner_tp4_eod": r_inner_tp4_eod,
                "R_half_lk2_eod": r_half_lk2_eod,
            })

        ex_df = pd.DataFrame(extra_rows).set_index("_idx")
        part = grp.join(ex_df)
        part = part[part["_valid"]].drop(columns=["_valid"])
        aug_parts.append(part)

    out = pd.concat(aug_parts, ignore_index=True).sort_values(["time", "symbol"]).reset_index(drop=True)
    for col in ALL_WEB_FEATURES:
        out[col] = pd.to_numeric(out[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    out.to_pickle(WEB_CACHE)
    print(f"Built & cached {len(out):,d} dev setups with 22 web features in {time.time() - t0:.1f}s.", flush=True)
    return out


def eval_wf_feature_set(
    data: pd.DataFrame,
    feat_cols: List[str],
    seeds: List[int],
    r_col: str = "R_be1_lk2_eod",
    target_mode: str = "blended_full",
    max_per_ac: int = C.MAX_PER_ASSET_CLASS,
    fx_buf: float = FX_CROSS_BUFFER,
) -> Tuple[dict, List[dict], dict]:
    """Exact 4-Fold Purged Expanding Walk-Forward (`2023-01 .. 2025-12`) matching `train.py`."""
    mono_vec = [DOMAIN_MONOTONE.get(c, 0) for c in feat_cols]
    cat_idx = [feat_cols.index(c) for c in ["symbol_code", "asset_code"] if c in feat_cols]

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

    wf_parts = []
    fold_stats = []
    gain_acc = np.zeros(len(feat_cols), dtype=np.float64)

    for fname, tr_e, va_s, va_e, oo_s, oo_e in C.WF_FOLDS:
        tr = data[(data["date"] <= tr_e) & (data["purge_exit_time"] < va_s)].copy()
        va = data[(data["date"] >= va_s) & (data["date"] <= va_e) & (data["purge_exit_time"] < oo_s)].copy()
        oo = data[(data["date"] >= oo_s) & (data["date"] <= oo_e)].copy()

        Xtr = tr[feat_cols].to_numpy(dtype=np.float32)
        Xva = va[feat_cols].to_numpy(dtype=np.float32)
        Xoo = oo[feat_cols].to_numpy(dtype=np.float32)
        w_tr = recency_weights(tr["date"], tr["date"].max())

        if target_mode == "blended_full":
            y_tr = make_blended_ev_target(tr)
            y_va = make_blended_ev_target(va)
        elif target_mode == "inner_sl":
            y_tr = np.clip(tr["R_inner_lk2_eod"].to_numpy(dtype=np.float64), -1.15, 4.50)
            y_va = np.clip(va["R_inner_lk2_eod"].to_numpy(dtype=np.float64), -1.15, 4.50)
        elif target_mode == "half_sl":
            y_tr = np.clip(tr["R_half_lk2_eod"].to_numpy(dtype=np.float64), -1.15, 4.50)
            y_va = np.clip(va["R_half_lk2_eod"].to_numpy(dtype=np.float64), -1.15, 4.50)
        else:
            y_tr = np.clip(tr[r_col].to_numpy(dtype=np.float64), -1.15, 3.50)
            y_va = np.clip(va[r_col].to_numpy(dtype=np.float64), -1.15, 3.50)

        ym_tr = make_mfe_target(tr)
        ym_va = make_mfe_target(va)

        vx, vl, vc, vm = [], [], [], []
        ox, ol, oc, om = [], [], [], []

        for s in seeds:
            # 1. XGBoost Monotone L2 (with 40-tree floor)
            mx = xgb.XGBRegressor(
                objective="reg:squarederror", eval_metric="rmse",
                n_estimators=1200, learning_rate=0.02, max_depth=4,
                min_child_weight=160, subsample=0.80, colsample_bytree=0.65,
                reg_alpha=3.0, reg_lambda=30.0, monotone_constraints=tuple(mono_vec),
                early_stopping_rounds=80, tree_method="hist", n_jobs=-1, random_state=s,
            )
            mx.fit(Xtr, y_tr, sample_weight=w_tr, eval_set=[(Xva, y_va)], verbose=False)
            if int(getattr(mx, "best_iteration", 0)) + 1 < 40:
                mx = xgb.XGBRegressor(
                    objective="reg:squarederror", eval_metric="rmse",
                    n_estimators=40, learning_rate=0.02, max_depth=4,
                    min_child_weight=160, subsample=0.80, colsample_bytree=0.65,
                    reg_alpha=3.0, reg_lambda=30.0, monotone_constraints=tuple(mono_vec),
                    tree_method="hist", n_jobs=-1, random_state=s,
                )
                mx.fit(Xtr, y_tr, sample_weight=w_tr, verbose=False)
            vx.append(mx.predict(Xva))
            ox.append(mx.predict(Xoo))

            # 2. LightGBM Monotone L2
            dtr1 = lgb.Dataset(Xtr, y_tr, weight=w_tr, categorical_feature=cat_idx, free_raw_data=False)
            dva1 = lgb.Dataset(Xva, y_va, categorical_feature=cat_idx, reference=dtr1)
            ml = lgb.train(dict(lgb_ev_params, seed=s), dtr1, 1500, valid_sets=[dva1], callbacks=[lgb.early_stopping(100, verbose=False)])
            it1 = max(int(ml.best_iteration), 40)
            vl.append(ml.predict(Xva, num_iteration=it1))
            ol.append(ml.predict(Xoo, num_iteration=it1))
            gain_acc += ml.feature_importance(importance_type="gain")

            # 3. CatBoost RMSE
            mc = CatBoostRegressor(
                loss_function="RMSE", iterations=1400, learning_rate=0.025,
                depth=5, l2_leaf_reg=30.0, random_strength=2.0, subsample=0.80,
                early_stopping_rounds=100, random_seed=s, thread_count=-1, verbose=False,
            )
            mc.fit(Xtr, y_tr, sample_weight=w_tr, eval_set=(Xva, y_va), verbose=False)
            vc.append(mc.predict(Xva))
            oc.append(mc.predict(Xoo))

            # 4. LightGBM Huber MFE
            dtr2 = lgb.Dataset(Xtr, ym_tr, weight=w_tr, categorical_feature=cat_idx, free_raw_data=False)
            dva2 = lgb.Dataset(Xva, ym_va, categorical_feature=cat_idx, reference=dtr2)
            mm = lgb.train(dict(lgb_mfe_params, seed=s), dtr2, 1200, valid_sets=[dva2], callbacks=[lgb.early_stopping(100, verbose=False)])
            it2 = max(int(mm.best_iteration), 40)
            vm.append(mm.predict(Xva, num_iteration=it2))
            om.append(mm.predict(Xoo, num_iteration=it2))

        px_v, pl_v, pc_v, pm_v = np.mean(vx, 0), np.mean(vl, 0), np.mean(vc, 0), np.mean(vm, 0)
        px_o, pl_o, pc_o, pm_o = np.mean(ox, 0), np.mean(ol, 0), np.mean(oc, 0), np.mean(om, 0)

        w = ENSEMBLE_WEIGHTS
        sc_v = (
            w["xgb"] * zscore(px_v, px_v.mean(), px_v.std())
            + w["lgb"] * zscore(pl_v, pl_v.mean(), pl_v.std())
            + w["cb"]  * zscore(pc_v, pc_v.mean(), pc_v.std())
            + w["mfe"] * zscore(pm_v, pm_v.mean(), pm_v.std())
        )
        sc_o = (
            w["xgb"] * zscore(px_o, px_v.mean(), px_v.std())
            + w["lgb"] * zscore(pl_o, pl_v.mean(), pl_v.std())
            + w["cb"]  * zscore(pc_o, pc_v.mean(), pc_v.std())
            + w["mfe"] * zscore(pm_o, pm_v.mean(), pm_v.std())
        )
        th5 = float(np.quantile(sc_v, 0.95))
        th8 = float(np.quantile(sc_v, 0.92))
        th10 = float(np.quantile(sc_v, 0.90))

        part = oo[["time", "date", "exit_eod_time", "exit_24h_time", "symbol", "asset_class", r_col]].copy()
        part["fold"] = fname
        part["score"] = sc_o
        part["th5"] = th5
        part["th8"] = th8
        part["th10"] = th10
        wf_parts.append(part)

        fxb = np.where(part["asset_class"] == "fx_cross", fx_buf, 0.0)
        ex_c = "exit_24h_time" if "24h" in r_col else "exit_eod_time"
        _, sf = simulate_pension_portfolio(part, sc_o >= (th8 + fxb), r_col, ex_c, max_per_ac=max_per_ac)
        sf["fold"] = fname
        fold_stats.append(sf)

    wf_df = pd.concat(wf_parts, ignore_index=True)
    fxb = np.where(wf_df["asset_class"] == "fx_cross", fx_buf, 0.0)
    ex_c = "exit_24h_time" if "24h" in r_col else "exit_eod_time"
    _, st8 = simulate_pension_portfolio(wf_df, wf_df["score"] >= (wf_df["th8"] + fxb), r_col, ex_c, max_per_ac=max_per_ac)
    _, st5 = simulate_pension_portfolio(wf_df, wf_df["score"] >= (wf_df["th5"] + fxb), r_col, ex_c, max_per_ac=max_per_ac)
    ic = float(spearmanr(wf_df["score"], wf_df[r_col]).statistic)
    st8["ic"] = round(ic, 4)
    st8["pos_folds"] = sum(1 for f in fold_stats if f["total_r"] > 0)
    st8["top5_sum_r"] = st5["total_r"]
    st8["top5_pf"] = st5["pf"]
    st8["top5_shrp"] = st5["sharpe"]

    gain_norm = gain_acc / max(gain_acc.sum(), 1e-12) * 100.0
    imp = {feat_cols[j]: round(float(gain_norm[j]), 3) for j in range(len(feat_cols))}
    return st8, fold_stats, imp


def _resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    agg = df.resample(rule, label="left", closed="left").agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "tick_volume": "sum",
        "spread": "median",
    }).dropna(subset=["open", "high", "low", "close"])
    return agg


def run_tf_comparison_dev(log) -> None:
    """
    Experiment 3: Scientifically benchmark Web-advocated Pattern Timeframes
    (`M30 -> M5` vs `H1 -> M5` vs `H4 -> M5`) strictly `< 2026-01-01` across all 37 symbols!
    """
    log("\n" + "=" * 116)
    log("EXPERIMENT 3: PATTERN TIMEFRAME BENCHMARK (M30->M5 vs H1->M5 vs H4->M5, STRICTLY < 2026-01-01)")
    log("=" * 116)

    with open(C.POINTS_FILE, "r", encoding="utf-8") as fh:
        specs = json.load(fh)

    if os.path.exists(MTF_TF_CACHE):
        tf_datasets = pd.read_pickle(MTF_TF_CACHE)
    else:
        tf_datasets = {}
        for tf_name, src_tf, rule, bar_sec in [
            ("M30", "M5", "30min", 1800),
            ("H4",  "H1", "4h",   14400),
        ]:
            t0 = time.time()
            parts = []
            for code, sym in enumerate(C.SYMBOLS_TO_TRAIN):
                m5_path = os.path.join(C.DATA_DIR, f"{sym}_M5.pkl")
                src_path = os.path.join(C.DATA_DIR, f"{sym}_{src_tf}.pkl")
                if not (os.path.exists(m5_path) and os.path.exists(src_path)):
                    continue
                df_m5 = pd.read_pickle(m5_path)
                df_src = pd.read_pickle(src_path)
                # Strictly < 2026-01-01
                df_m5 = df_m5[df_m5.index < C.HOLDOUT_START_DATE]
                df_src = df_src[df_src.index < C.HOLDOUT_START_DATE]
                df_pat = _resample_ohlcv(df_src, rule)
                if len(df_pat) < 300:
                    continue

                pt = float(specs[sym]["point"])
                fb_sp = C.fallback_spread_pts(sym)
                ac_name = C.asset_class(sym)
                ac_code = C.ASSET_CODES.index(ac_name)

                # Extract compact causal setup features + M5-exact R_be1_lk2_eod & R_tp2_eod & mfe_eod
                pat = compute_h1_context(df_pat)
                m5 = compute_m5_indicators(df_m5, pt, fb_sp)
                p_o, p_h, p_l, p_c, p_tv, p_sec = pat["open"], pat["high"], pat["low"], pat["close"], pat["tv"], pat["sec"]
                m5_o, m5_h, m5_l, m5_c, m5_sp = m5["open"], m5["high"], m5["low"], m5["close"], m5["sp_px"]
                m5_sec, m5_mins, m5_day = m5["sec"], m5["mins"], m5["day_id"]

                starts = np.searchsorted(m5_sec, p_sec, side="left")
                ends = np.searchsorted(m5_sec, p_sec + bar_sec, side="left")
                sample_s = int(pd.Timestamp(C.SAMPLE_START_DATE).timestamp())
                eod_min = C.CLOSE_HOUR_EOD * 60
                n_pat, n_m5 = len(df_pat), len(df_m5)
                eval_m = set()
                rows = []

                for b in range(210, n_pat - 2):
                    if p_sec[b] < sample_s:
                        continue
                    hr = int(pat["hours"][b])
                    if hr < 7 or hr > 19:
                        continue
                    k0, k1 = int(starts[b]), int(ends[b])
                    if k0 >= k1 or k0 < 30 or k1 >= n_m5 - 12:
                        continue
                    c_idx = b - 1
                    found = _find_nearest_hoagie(p_h, p_l, c_idx)
                    if found is None:
                        continue
                    m_idx, ins_cnt = found
                    if m_idx in eval_m:
                        continue
                    mh, ml = p_h[m_idx], p_l[m_idx]
                    rng = mh - ml
                    if rng <= 0.0 or (p_h[b] < mh and p_l[b] > ml):
                        continue

                    k_hit, d_hit = -1, 0
                    for k in range(k0, k1):
                        bh, bl = (m5_h[k] >= mh), (m5_l[k] <= ml)
                        if bh and bl:
                            break
                        if bh:
                            k_hit, d_hit = k, 1
                            break
                        if bl:
                            k_hit, d_hit = k, -1
                            break
                    if k_hit < 30 or d_hit == 0:
                        continue
                    eval_m.add(m_idx)

                    sp_px = m5_sp[k_hit]
                    spr_r = sp_px / rng
                    if spr_r > C.MAX_SPREAD_TO_RISK:
                        continue
                    gap_ch = ((m5_o[k_hit] - mh) / rng) if d_hit == 1 else ((ml - m5_o[k_hit]) / rng)
                    if gap_ch > C.MAX_GAP_CHASE_RATIO:
                        continue
                    entry = (max(m5_o[k_hit], mh) + sp_px) if d_hit == 1 else min(m5_o[k_hit], ml)
                    sl = ml if d_hit == 1 else mh
                    risk = abs(entry - sl)
                    if risk <= sp_px * 1.5 or risk <= 0.0:
                        continue

                    atr14 = pat["atr14"][c_idx]
                    atr50 = pat["atr50"][c_idx]
                    adr14 = pat["adr14"][b]
                    atr_m5 = m5["atr14"][k_hit - 1]
                    rsi_m5 = m5["rsi14"][k_hit - 1]
                    if not (np.isfinite(atr14) and atr14 > 0 and np.isfinite(atr50) and atr50 > 0 and
                            np.isfinite(adr14) and adr14 > 0 and np.isfinite(atr_m5) and atr_m5 > 0 and np.isfinite(rsi_m5) and
                            np.isfinite(pat["sma200"][c_idx]) and np.isfinite(pat["d1_sma20"][b])):
                        continue

                    r_lk2, ex_idx = _sim_single_exit(
                        m5_o, m5_h, m5_l, m5_c, m5_sp, m5_mins, m5_day,
                        k_hit, d_hit, entry, sl, risk, 0.0, True, eod_min, 288,
                        be_trigger_r=1.0, lock2_trigger_r=2.0, lock2_profit_r=1.0
                    )
                    r_tp2, _ = _sim_single_exit(
                        m5_o, m5_h, m5_l, m5_c, m5_sp, m5_mins, m5_day,
                        k_hit, d_hit, entry, sl, risk, 2.0, True, eod_min, 288
                    )
                    mfe_v, _ = _compute_excursions(
                        m5_o, m5_h, m5_l, m5_c, m5_sp, m5_mins, m5_day,
                        k_hit, d_hit, entry, sl, risk, True, eod_min, 288
                    )
                    in_r = p_h[m_idx + 1 : c_idx + 1] - p_l[m_idx + 1 : c_idx + 1]
                    d = float(d_hit)
                    lvl = mh if d_hit == 1 else ml
                    c_prev = p_c[c_idx]
                    day_ex = (pat["day_hi_sofar"][c_idx] - pat["day_lo_sofar"][c_idx]) / adr14 if pat["day_id"][c_idx] == pat["day_id"][b] else 0.0
                    t_ts = pd.Timestamp(int(m5_sec[k_hit]), unit="s")
                    ex_ts = pd.Timestamp(int(m5_sec[ex_idx]), unit="s")
                    rows.append({
                        "time": t_ts, "date": t_ts.normalize(),
                        "exit_eod_time": ex_ts, "exit_24h_time": ex_ts, "purge_exit_time": ex_ts,
                        "symbol": sym, "asset_class": ac_name,
                        "symbol_code": float(code), "asset_code": float(ac_code), "direction": d,
                        "hour_server": float(hr),
                        "hours_to_eod": max(0.0, float(C.CLOSE_HOUR_EOD) - hr - ((m5_sec[k_hit] - p_sec[b]) // 60) / 60.0),
                        "dow": float(pat["dows"][b]), "inside_bars": float(ins_cnt),
                        "mother_range_atr": rng / atr14, "mother_range_adr": rng / adr14,
                        "compression": float(in_r.mean() / rng),
                        "last_inside_ratio": float(in_r[-1] / rng),
                        "aligned_close_loc": ((c_prev - ml) / rng) if d_hit == 1 else ((mh - c_prev) / rng),
                        "m5_gap_to_level": d * (lvl - m5_o[k_hit]) / rng,
                        "m5_close_to_level": d * (lvl - m5_c[k_hit - 1]) / rng,
                        "m5_rsi_dir": d * (rsi_m5 - 50.0) / 50.0,
                        "m5_atr_to_h1_atr": atr_m5 / atr14,
                        "spread_risk": spr_r, "gap_chase_ratio": max(0.0, gap_ch),
                        "aligned_sma20_dist": d * (c_prev - pat["sma20"][c_idx]) / atr14,
                        "aligned_sma50_dist": d * (c_prev - pat["sma50"][c_idx]) / atr14,
                        "aligned_sma200_dist": d * (c_prev - pat["sma200"][c_idx]) / atr14,
                        "h1_rsi_dir": d * (pat["rsi14"][c_idx] - 50.0) / 50.0,
                        "h1_vol_regime": atr14 / atr50,
                        "aligned_weekly_dist": d * (lvl - pat["weekly_open"][b]) / adr14,
                        "dist_daily_open": d * (lvl - pat["daily_open"][b]) / adr14,
                        "d1_trend_dir": d * (pat["prev_dc"][b] - pat["d1_sma20"][b]) / adr14,
                        "day_exhaustion": day_ex,
                        "R_be1_lk2_eod": r_lk2, "R_tp2_eod": r_tp2, "mfe_eod": mfe_v,
                    })
                if rows:
                    parts.append(pd.DataFrame(rows))
            df_tf = pd.concat(parts, ignore_index=True).sort_values(["time", "symbol"]).reset_index(drop=True)
            tf_datasets[tf_name] = df_tf
            print(f"  Built {tf_name}->M5 dev dataset: {len(df_tf):,d} setups in {time.time() - t0:.1f}s", flush=True)
        pd.to_pickle(tf_datasets, MTF_TF_CACHE)

    common_feats = [
        "symbol_code", "asset_code", "direction", "hour_server", "hours_to_eod", "dow",
        "inside_bars", "mother_range_atr", "mother_range_adr", "compression", "last_inside_ratio",
        "aligned_close_loc", "m5_gap_to_level", "m5_close_to_level", "m5_rsi_dir", "m5_atr_to_h1_atr",
        "spread_risk", "gap_chase_ratio", "aligned_sma20_dist", "aligned_sma50_dist", "aligned_sma200_dist",
        "h1_rsi_dir", "h1_vol_regime", "aligned_weekly_dist", "dist_daily_open", "d1_trend_dir", "day_exhaustion",
    ]

    df_h1_base = build_web_augmented_dev_dataset(cached=True)
    log(f"  {'Pattern TF (27 Common Feats, 2023-2025 WF)':44s} | {'RawN':>6s} | {'N':>4s} | {'WR%':>5s} | {'AvgR':>7s} | {'SumR':>7s} | {'PF':>5s} | {'DD(R)':>5s} | {'Cal':>5s} | {'Shrp':>5s} | {'Flds':>4s}")
    log("  " + "-" * 116)
    for tf_name, d_tf in [("M30 -> M5 (Web QTE Intermediate)", tf_datasets["M30"]),
                          ("H1  -> M5 (Current Champion TF)",  df_h1_base),
                          ("H4  -> M5 (Higher-TF Macro)",      tf_datasets["H4"])]:
        # Unfiltered baseline on 2023-2025
        oo_all = d_tf[(d_tf["date"] >= "2023-01-01") & (d_tf["date"] <= "2025-12-31")]
        _, s_raw = simulate_pension_portfolio(oo_all, np.ones(len(oo_all), bool), "R_be1_lk2_eod", "exit_eod_time")
        st, _, _ = eval_wf_feature_set(d_tf, common_feats, SEEDS_FAST)
        log(f"  {tf_name + ' [Unfilt]':44s} | {len(oo_all):6d} | {s_raw['trades']:4d} | {s_raw['win_pct']:5.1f} | {s_raw['avg_r']:+7.4f} | {s_raw['total_r']:+7.1f} | {s_raw['pf']:5.2f} | {s_raw['max_dd']:5.1f} | {s_raw['calmar']:5.2f} | {s_raw['sharpe']:+5.2f} |  -- ")
        log(f"  {tf_name + ' [QuadML Top8]':44s} | {len(oo_all):6d} | {st['trades']:4d} | {st['win_pct']:5.1f} | {st['avg_r']:+7.4f} | {st['total_r']:+7.1f} | {st['pf']:5.2f} | {st['max_dd']:5.1f} | {st['calmar']:5.2f} | {st['sharpe']:+5.2f} | {st['pos_folds']}/4")


def main():
    t0 = time.time()
    lines: List[str] = []

    def log(msg: str = ""):
        print(msg, flush=True)
        lines.append(str(msg))

    log("=" * 116)
    log(f"NEON HOAGIE — SEPARATE WEB-INSPIRED RESEARCH SUITE ({datetime.now():%Y-%m-%d %H:%M:%S})")
    log("STRICT ZERO-LEAKAGE: ALL TESTS RUN EXCLUSIVELY ON < 2026-01-01 (4-FOLD PURGED WF 2023-2025). 2026 HOLDOUT LOCKED!")
    log("=" * 116)

    dev = build_web_augmented_dev_dataset(cached=True)
    log(f"Dev Setups (< 2026-01-01): {len(dev):,d} [{dev['date'].min().date()} .. {dev['date'].max().date()}] | 37 Symbols")

    # =========================================================================
    # DIAGNOSTIC 0: UNIVARIATE SIGNAL OF ALL 22 WEB-INSPIRED FEATURES (<2026)
    # =========================================================================
    log("\n" + "=" * 116)
    log("DIAGNOSTIC 0: UNIVARIATE SIGNAL OF 22 WEB-INSPIRED FEATURES (2020-2025 DEV ONLY)")
    log("=" * 116)
    log(f"  {'Feature':26s} | {'Cluster':9s} | {'RankIC(R)':>9s} | {'RankIC(MFE)':>11s} | {'Active%':>7s} | {'Top20% AvgR':>11s} | {'Bot20% AvgR':>11s} | {'Spread':>8s}")
    log("  " + "-" * 106)
    r_arr = dev["R_be1_lk2_eod"].to_numpy()
    mfe_arr = dev["mfe_eod"].to_numpy()
    feat_ic_scores = {}
    for col in ALL_WEB_FEATURES:
        cl = "A_MTF" if col in CLUSTER_A_MTF else ("B_CTX" if col in CLUSTER_B_CONTEXT else "C_STR")
        v = dev[col].to_numpy(dtype=np.float64)
        ic_r = float(spearmanr(v, r_arr).statistic) if np.std(v) > 1e-12 else 0.0
        ic_m = float(spearmanr(v, mfe_arr).statistic) if np.std(v) > 1e-12 else 0.0
        act = float(np.mean(v != 0.0) * 100.0)
        q80, q20 = np.quantile(v, 0.80), np.quantile(v, 0.20)
        top_r = float(r_arr[v >= q80].mean()) if (v >= q80).sum() > 50 else 0.0
        bot_r = float(r_arr[v <= q20].mean()) if (v <= q20).sum() > 50 else 0.0
        feat_ic_scores[col] = (abs(ic_r), abs(ic_m), ic_r, ic_m)
        log(f"  {col:26s} | {cl:9s} | {ic_r:+9.4f} | {ic_m:+11.4f} | {act:6.1f}% | {top_r:+11.4f} | {bot_r:+11.4f} | {top_r - bot_r:+8.4f}")

    # =========================================================================
    # EXPERIMENT 1: FEATURE CLUSTER ABLATION (4-FOLD PURGED WF 2023-2025)
    # =========================================================================
    log("\n" + "=" * 116)
    log("EXPERIMENT 1: WEB FEATURE CLUSTER ABLATION ON 3-YEAR PURGED WF (2023-2025, 2-SEED FAST SCREEN)")
    log("=" * 116)
    log(f"  {'Feature Configuration':38s} | {'Feats':>5s} | {'IC':>7s} | {'N':>4s} | {'WR%':>5s} | {'AvgR':>7s} | {'SumR':>7s} | {'PF':>5s} | {'DD(R)':>5s} | {'Cal':>5s} | {'Shrp':>5s} | {'Flds':>4s} | {'Top5 PF':>7s}")
    log("  " + "-" * 116)

    # Top-IC web subset (|RankIC(R)| >= 0.012 or |RankIC(MFE)| >= 0.030)
    top_ic_web = [c for c in ALL_WEB_FEATURES if feat_ic_scores[c][0] >= 0.012 or feat_ic_scores[c][1] >= 0.030]

    configs = [
        ("0. Baseline HOAGIE_60 (Champion)",        FEATURES),
        ("1. +Cluster A: MTF Hoagie Cascade",     FEATURES + CLUSTER_A_MTF),
        ("2. +Cluster B: RSI-Div + WMA21 + Flag", FEATURES + CLUSTER_B_CONTEXT),
        ("3. +Cluster C: NR4/7 + Gann + PDHL",    FEATURES + CLUSTER_C_STRUCT),
        ("4. +ALL 22 Web Features (HOAGIE_82)",   FEATURES + ALL_WEB_FEATURES),
        (f"5. +Top-IC Web Subset (+{len(top_ic_web)} feats)", FEATURES + top_ic_web),
    ]
    exp1_results = {}
    all_web_imp = {}
    for name, fcols in configs:
        st, flds, imp = eval_wf_feature_set(dev, fcols, SEEDS_FAST)
        exp1_results[name] = (st, fcols, flds)
        if "HOAGIE_82" in name:
            all_web_imp = imp
        log(f"  {name:38s} | {len(fcols):5d} | {st['ic']:+7.4f} | {st['trades']:4d} | {st['win_pct']:5.1f} | {st['avg_r']:+7.4f} | {st['total_r']:+7.1f} | {st['pf']:5.2f} | {st['max_dd']:5.1f} | {st['calmar']:5.2f} | {st['sharpe']:+5.2f} | {st['pos_folds']}/4 | {st['top5_pf']:7.2f}")

    # Show LGBM gain importance of the 22 web features inside HOAGIE_82
    log("\n  Top Web-Inspired Features by LightGBM Gain Share inside HOAGIE_82:")
    web_imps = sorted([(c, all_web_imp.get(c, 0.0)) for c in ALL_WEB_FEATURES], key=lambda x: x[1], reverse=True)
    log("    " + ", ".join(f"{c}({g:.2f}%)" for c, g in web_imps[:10]))

    # =========================================================================
    # EXPERIMENT 2: WEB STOP-LOSS GEOMETRY & HIGH-R RUNNERS (2023-2025 WF)
    # =========================================================================
    log("\n" + "=" * 116)
    log("EXPERIMENT 2: WEB STOP-LOSS GEOMETRY & HIGH-R RUNNERS (QUANT TRADE EDGE INNER-SL vs FULL MOTHER SL)")
    log("=" * 116)
    log(f"  {'SL Geometry & Exit Profile':42s} | {'N':>4s} | {'WR%':>5s} | {'AvgR':>7s} | {'SumR':>7s} | {'PF':>5s} | {'DD(R)':>5s} | {'Cal':>5s} | {'Shrp':>5s} | {'Ret%':>6s} | {'DD%':>5s} | {'Flds':>4s}")
    log("  " + "-" * 116)
    sl_exps = [
        ("Full Mother SL | BE1+Lock2+EOD (Champ)",   "R_be1_lk2_eod",  "blended_full"),
        ("Full Mother SL | BE1+Lock2+TP4+EOD",       "R_full_tp4_eod", "blended_full"),
        ("Full Mother SL | BE1+Lock2+TP6+24h",       "R_full_tp6_24h", "blended_full"),
        ("Inner Hoagie SL (QTE) | BE1+Lock2+EOD",    "R_inner_lk2_eod","inner_sl"),
        ("Inner Hoagie SL (QTE) | BE1+TP4+EOD",      "R_inner_tp4_eod","inner_sl"),
        ("Half Mother SL | BE1+Lock2+EOD",           "R_half_lk2_eod", "half_sl"),
    ]
    for sname, rcol, tmode in sl_exps:
        st, _, _ = eval_wf_feature_set(dev, FEATURES, SEEDS_FAST, r_col=rcol, target_mode=tmode)
        log(f"  {sname:42s} | {st['trades']:4d} | {st['win_pct']:5.1f} | {st['avg_r']:+7.4f} | {st['total_r']:+7.1f} | {st['pf']:5.2f} | {st['max_dd']:5.1f} | {st['calmar']:5.2f} | {st['sharpe']:+5.2f} | {st['ret_pct']:+5.1f}% | {st['max_dd_pct']:4.1f}% | {st['pos_folds']}/4")

    # =========================================================================
    # EXPERIMENT 3: PATTERN TIMEFRAME BENCHMARK (M30 vs H1 vs H4)
    # =========================================================================
    run_tf_comparison_dev(log)

    # =========================================================================
    # EXPERIMENT 4: FULL 5-SEED VERIFICATION (CHAMPION vs BEST WEB CANDIDATE + AC CAP)
    # =========================================================================
    log("\n" + "=" * 116)
    log("EXPERIMENT 4: FULL 5-SEED VERIFICATION — CHAMPION vs BEST WEB CANDIDATE & ASSET-CLASS CAP (2023-2025 WF)")
    log("=" * 116)
    # Pick best non-baseline feature config from Exp 1 by Sharpe + Calmar composite
    cand_items = [(k, v) for k, v in exp1_results.items() if not k.startswith("0.")]
    best_name, (_, best_fcols, _) = max(cand_items, key=lambda kv: (kv[1][0]["sharpe"] + 0.15 * kv[1][0]["calmar"]))
    log(f"  Best Web Feature Candidate from Exp 1: {best_name} ({len(best_fcols)} features)")
    log(f"  {'5-Seed Head-to-Head Configuration':44s} | {'N':>4s} | {'WR%':>5s} | {'AvgR':>7s} | {'SumR':>7s} | {'PF':>5s} | {'DD(R)':>5s} | {'Cal':>5s} | {'Shrp':>5s} | {'Ret%':>6s} | {'DD%':>5s} | {'Flds':>4s}")
    log("  " + "-" * 116)

    for lbl, fcols, ac_cap in [
        ("Champion HOAGIE_60 (max_per_ac=3)",         FEATURES,    3),
        ("Champion HOAGIE_60 (max_per_ac=2)",         FEATURES,    2),
        (f"Best Web ({best_name[:20]}) (ac=3)",       best_fcols,  3),
        (f"Best Web ({best_name[:20]}) (ac=2)",       best_fcols,  2),
    ]:
        st, flds, _ = eval_wf_feature_set(dev, fcols, SEEDS_5, max_per_ac=ac_cap)
        log(f"  {lbl:44s} | {st['trades']:4d} | {st['win_pct']:5.1f} | {st['avg_r']:+7.4f} | {st['total_r']:+7.1f} | {st['pf']:5.2f} | {st['max_dd']:5.1f} | {st['calmar']:5.2f} | {st['sharpe']:+5.2f} | {st['ret_pct']:+5.1f}% | {st['max_dd_pct']:4.1f}% | {st['pos_folds']}/4")
        f_str = " | ".join(f"{f['fold']}:{f['total_r']:+.1f}R(PF={f['pf']:.2f})" for f in flds)
        log(f"      Folds -> {f_str}")

    log(f"\nResearch completed in {time.time() - t0:.1f}s. (2026 Holdout was NOT touched — 0% leakage!)")
    rep_path = os.path.join(C.REPORT_DIR, "research_web_hoagie_v2_report.txt")
    with open(rep_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"Saved report -> {rep_path}")


if __name__ == "__main__":
    main()
