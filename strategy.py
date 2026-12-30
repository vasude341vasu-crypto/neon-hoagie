"""
Neon Hoagie Regression ML — Strictly Causal Feature Engine (`HOAGIE_60`) & M5-Exact Simulator (`strategy.py`).

Design Guarantees:
  1. Pattern Detection (H1):
       Matches `Hoagie_Pattern.mq5` & `hoagie.mq5`:
       Mother candle `m` followed by `inside_bars` in [2..12] consecutive strictly-inside H1 bars
       (`high[j] < high[m]` and `low[j] > low[m]`), selecting nearest valid mother before forming H1 bar `b`.
  2. Trigger & Exact M5 Intrabar Resolution:
       Inside forming H1 bar `b`, scans M5 bars chronologically for the first Bid touch of
       `motherHigh` (BUY, `high_m5 >= mh`) or `motherLow` (SELL, `low_m5 <= ml`).
       Ambiguous same-M5-bar double-pierces are skipped.
  3. Zero Intrabar Lookahead & Zero Warmup Drift (< 1e-13 Python <-> MQL5 Parity):
       - All H1 indicators use exact fixed rolling windows on closed H1 bars `<= b - 1`.
       - All M5 micro-approach indicators use exact fixed rolling windows on closed M5 bars `<= k - 1`.
       - Only causal values from touch M5 bar `k` are `open_m5[k]`, `time_m5[k]`, and `spread_m5[k]`.
       - All D1 & W1 stats are derived directly from H1 bars (Sunday 00:00 server time = MT5 W1 open,
         exact `0.0` match to `PERIOD_W1` and `PERIOD_D1`).
  4. Realistic Bid/Ask + Conservative M5 Path Simulation:
       - BUY enters at `max(open_m5[k], mh) + spread_px`, exits on Bid.
       - SELL enters at `min(open_m5[k], ml)`, exits on Ask (`price + spread_px`).
       - Conservative SL-before-TP ordering on every bar; BE/Lock/TP checked from `i >= 1` after touch bar.
       - Simulates multiple institutional exit profiles + continuous excursion targets (`mfe`, `mae`).
"""
from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import config as C

# 60 strictly causal, fixed-window features (exact order shared with ONNX & MQL5 EA)
FEATURES: List[str] = [
    # Group 1: Identity & direction (0..2)
    "symbol_code",
    "asset_code",
    "direction",
    # Group 2: Time & session geometry (3..8)
    "hour_server",
    "mins_into_hour",
    "hours_to_eod",
    "dow",
    "mother_hour",
    "is_london_ny",
    # Group 3: Hoagie mother & inside-bar coiling geometry (9..26)
    "inside_bars",
    "mother_range_atr",
    "mother_range_pct",
    "mother_range_adr",
    "mother_body_ratio",
    "aligned_mother_close",
    "with_mother",
    "mother_vol_ratio",
    "compression",
    "inside_span_ratio",
    "last_inside_ratio",
    "coiling_ratio",
    "aligned_cluster_pos",
    "aligned_close_loc",
    "inside_edge_tests",
    "inside_vol_ratio",
    "inside_bull_frac",
    "inside_wick_imb",
    # Group 4: M5 pre-touch micro-approach (27..36)
    "m5_gap_to_level",
    "m5_close_to_level",
    "m5_prior3_coil",
    "m5_ret3_dir",
    "m5_ret12_dir",
    "m5_rsi_dir",
    "m5_tv_ratio",
    "m5_atr_to_h1_atr",
    "spread_risk",
    "gap_chase_ratio",
    # Group 5: H1 trend, momentum, volatility & clearance (37..46)
    "aligned_sma20_dist",
    "aligned_sma50_dist",
    "aligned_sma200_dist",
    "aligned_sma20_slope",
    "aligned_ret4_h1",
    "aligned_ret12_h1",
    "aligned_ret24_h1",
    "h1_rsi_dir",
    "h1_vol_regime",
    "breakout_clearance",
    # Group 6: Daily/Weekly institutional context (47..59)
    "aligned_weekly_dist",
    "with_weekly_open",
    "dist_daily_open",
    "dist_pdhl_dir",
    "dist_5d_extreme",
    "d1_trend_dir",
    "d1_ret5_dir",
    "adr5_vs_adr14",
    "prev_day_body_ratio",
    "prev_day_range_adr",
    "day_exhaustion",
    "dist_psy_level",
    "opp_touched",
]

CATEGORICAL_COLS = ["symbol_code", "asset_code"]
UNIVERSAL_FEATURES = [f for f in FEATURES if f != "symbol_code"]

# Economically grounded monotone constraints (verified on Development WF folds before locking)
DOMAIN_MONOTONE: Dict[str, int] = {
    "spread_risk": -1,         # Lower transaction cost per 1R risk strictly improves net R
    "m5_gap_to_level": -1,     # Tight pre-breakout proximity beats exhausted gap-chasing bar
    "m5_close_to_level": -1,   # Tighter prior M5 close to Hoagie boundary beats distant launch
    "opp_touched": -1,         # Clean first-side breakout beats intrabar whipsaw double-sweep
    "day_exhaustion": -1,      # Fresh intraday ADR room beats already-exhausted daily range
}


def _cutler_rsi(close: np.ndarray, period: int = 14) -> np.ndarray:
    """Exact fixed-window Cutler RSI (ZERO warmup drift between Python & MQL5!)."""
    n = len(close)
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= period:
        return out
    diff = np.diff(close, prepend=close[0])
    diff[0] = 0.0
    up = np.maximum(diff, 0.0)
    dn = np.maximum(-diff, 0.0)
    cs_up = np.cumsum(up)
    cs_dn = np.cumsum(dn)
    # Window [i-period+1 .. i] uses diff[i-period+1 .. i] -> valid for i >= period
    sum_up = cs_up[period:] - cs_up[:-period]
    sum_dn = cs_dn[period:] - cs_dn[:-period]
    denom = sum_up + sum_dn
    rsi = np.where(denom > 1e-15, 100.0 * sum_up / np.maximum(denom, 1e-15), 50.0)
    out[period:] = rsi
    return out


def _rolling_mean(arr: np.ndarray, w: int) -> np.ndarray:
    """Exact fixed-window rolling mean (matches simple backward loop in MQL5 to 1e-15)."""
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < w:
        return out
    cs = np.cumsum(np.insert(arr.astype(np.float64), 0, 0.0))
    out[w - 1 :] = (cs[w:] - cs[:-w]) / float(w)
    return out


def _rolling_max(arr: np.ndarray, w: int) -> np.ndarray:
    return pd.Series(arr).rolling(w, min_periods=w).max().to_numpy(dtype=np.float64)


def _rolling_min(arr: np.ndarray, w: int) -> np.ndarray:
    return pd.Series(arr).rolling(w, min_periods=w).min().to_numpy(dtype=np.float64)


def compute_h1_context(df_h1: pd.DataFrame) -> Dict[str, np.ndarray]:
    """
    Precompute exact fixed-window H1, D1, and W1 causal indicators.
    Every index `i` uses ONLY data from bars `<= i` (and completed prior days `< date[i]` for D1).
    """
    o = df_h1["open"].to_numpy(dtype=np.float64)
    h = df_h1["high"].to_numpy(dtype=np.float64)
    l = df_h1["low"].to_numpy(dtype=np.float64)
    c = df_h1["close"].to_numpy(dtype=np.float64)
    tv = df_h1["tick_volume"].to_numpy(dtype=np.float64)
    ts = df_h1.index
    n = len(df_h1)

    prev_c = np.empty(n, dtype=np.float64)
    prev_c[0] = c[0]
    prev_c[1:] = c[:-1]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    tr[0] = h[0] - l[0]

    atr14 = _rolling_mean(tr, 14)
    atr50 = _rolling_mean(tr, 50)
    tv_ma20 = _rolling_mean(tv, 20)
    sma20 = _rolling_mean(c, 20)
    sma50 = _rolling_mean(c, 50)
    sma200 = _rolling_mean(c, 200)
    rsi14 = _cutler_rsi(c, 14)
    high20 = _rolling_max(h, 20)
    low20 = _rolling_min(l, 20)

    # Exact server-day & Sunday-anchored weekly open (diff == 0.0 vs MT5 PERIOD_W1 & PERIOD_D1)
    sec = (ts.asi8 // 10**9).astype(np.int64)
    day_id = sec // 86400
    # Python timestamp 1970-01-01 was Thursday (dow_sun0 = 4): (day_id + 4) % 7 -> Sun=0..Sat=6
    dow_sun0 = (day_id + 4) % 7
    week_id = day_id - dow_sun0

    weekly_open = np.empty(n, dtype=np.float64)
    cur_wk = -1
    cur_wo = np.nan
    for i in range(n):
        if week_id[i] != cur_wk:
            cur_wk = week_id[i]
            cur_wo = o[i]
        weekly_open[i] = cur_wo

    # Causal intraday running high/low (up to and including closed H1 bar i)
    day_hi_sofar = np.empty(n, dtype=np.float64)
    day_lo_sofar = np.empty(n, dtype=np.float64)
    cur_d = -1
    rh_d, rl_d = -np.inf, np.inf
    for i in range(n):
        if day_id[i] != cur_d:
            cur_d = day_id[i]
            rh_d, rl_d = h[i], l[i]
        else:
            if h[i] > rh_d:
                rh_d = h[i]
            if l[i] < rl_d:
                rl_d = l[i]
        day_hi_sofar[i] = rh_d
        day_lo_sofar[i] = rl_d

    # Per-calendar-day completed OHLC table (strictly completed prior days!)
    u_days, first_i, counts = np.unique(day_id, return_index=True, return_counts=True)
    nd = len(u_days)
    d_op = np.empty(nd, dtype=np.float64)
    d_hi = np.empty(nd, dtype=np.float64)
    d_lo = np.empty(nd, dtype=np.float64)
    d_cl = np.empty(nd, dtype=np.float64)
    d_rng = np.empty(nd, dtype=np.float64)
    for k in range(nd):
        fi = int(first_i[k])
        li = fi + int(counts[k])
        d_op[k] = float(o[fi])
        d_hi[k] = float(h[fi:li].max())
        d_lo[k] = float(l[fi:li].min())
        d_cl[k] = float(c[li - 1])
        d_rng[k] = np.nan if k == 0 else (d_hi[k] - d_lo[k])

    # Fixed-window shifted prior-day stats (index k uses strictly completed days < k)
    prev_do = np.full(nd, np.nan, dtype=np.float64)
    prev_dh = np.full(nd, np.nan, dtype=np.float64)
    prev_dl = np.full(nd, np.nan, dtype=np.float64)
    prev_dc = np.full(nd, np.nan, dtype=np.float64)
    adr14 = np.full(nd, np.nan, dtype=np.float64)
    adr5 = np.full(nd, np.nan, dtype=np.float64)
    d1_sma20 = np.full(nd, np.nan, dtype=np.float64)
    d1_ret5 = np.full(nd, np.nan, dtype=np.float64)
    high_5d = np.full(nd, np.nan, dtype=np.float64)
    low_5d = np.full(nd, np.nan, dtype=np.float64)

    for k in range(1, nd):
        prev_do[k] = d_op[k - 1]
        prev_dh[k] = d_hi[k - 1]
        prev_dl[k] = d_lo[k - 1]
        prev_dc[k] = d_cl[k - 1]
        if k >= 15:
            adr14[k] = float(np.mean(d_rng[k - 14 : k]))
        if k >= 6:
            adr5[k] = float(np.mean(d_rng[k - 5 : k]))
            high_5d[k] = float(np.max(d_hi[k - 5 : k]))
            low_5d[k] = float(np.min(d_lo[k - 5 : k]))
            d1_ret5[k] = d_cl[k - 1] - d_cl[k - 6]
        if k >= 20:
            d1_sma20[k] = float(np.mean(d_cl[k - 20 : k]))

    # Map day index to each H1 bar
    bar_day_idx = np.searchsorted(u_days, day_id)

    return {
        "open": o, "high": h, "low": l, "close": c, "tv": tv, "tv_ma20": tv_ma20,
        "sec": sec, "day_id": day_id, "hours": ts.hour.to_numpy(dtype=np.int32),
        "dows": ts.dayofweek.to_numpy(dtype=np.int32),
        "atr14": atr14, "atr50": atr50, "sma20": sma20, "sma50": sma50, "sma200": sma200,
        "rsi14": rsi14, "high20": high20, "low20": low20,
        "weekly_open": weekly_open, "daily_open": d_op[bar_day_idx],
        "day_hi_sofar": day_hi_sofar, "day_lo_sofar": day_lo_sofar,
        "prev_do": prev_do[bar_day_idx], "prev_dh": prev_dh[bar_day_idx],
        "prev_dl": prev_dl[bar_day_idx], "prev_dc": prev_dc[bar_day_idx],
        "adr14": adr14[bar_day_idx], "adr5": adr5[bar_day_idx],
        "d1_sma20": d1_sma20[bar_day_idx], "d1_ret5": d1_ret5[bar_day_idx],
        "high_5d": high_5d[bar_day_idx], "low_5d": low_5d[bar_day_idx],
    }


def compute_m5_indicators(df_m5: pd.DataFrame, point: float, fallback_sp_pts: float) -> Dict[str, np.ndarray]:
    """Exact fixed-window M5 indicators (ZERO warmup drift)."""
    o = df_m5["open"].to_numpy(dtype=np.float64)
    h = df_m5["high"].to_numpy(dtype=np.float64)
    l = df_m5["low"].to_numpy(dtype=np.float64)
    c = df_m5["close"].to_numpy(dtype=np.float64)
    tv = df_m5["tick_volume"].to_numpy(dtype=np.float64)
    sp_raw = df_m5["spread"].to_numpy(dtype=np.float64)
    sp_pts = np.where((np.isfinite(sp_raw)) & (sp_raw > 0.0), sp_raw, fallback_sp_pts)
    sp_px = sp_pts * point
    n = len(df_m5)

    prev_c = np.empty(n, dtype=np.float64)
    prev_c[0] = c[0]
    prev_c[1:] = c[:-1]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    tr[0] = h[0] - l[0]

    atr14 = _rolling_mean(tr, 14)
    rsi14 = _cutler_rsi(c, 14)
    tv_ma24 = _rolling_mean(tv, 24)
    sec = (df_m5.index.asi8 // 10**9).astype(np.int64)
    mins_of_day = ((sec % 86400) // 60).astype(np.int32)
    day_id = sec // 86400

    return {
        "open": o, "high": h, "low": l, "close": c, "tv": tv,
        "sp_px": sp_px, "atr14": atr14, "rsi14": rsi14, "tv_ma24": tv_ma24,
        "sec": sec, "mins": mins_of_day, "day_id": day_id,
    }


def _find_nearest_hoagie(
    h: np.ndarray, l: np.ndarray, completed_idx: int,
    min_inside: int = C.MIN_INSIDE_BARS,
    max_lookback: int = C.MAX_LOOKBACK_BARS,
    strict: bool = C.STRICT_INSIDE,
) -> Optional[Tuple[int, int]]:
    """
    Finds the FIRST (earliest/outermost) active mother candle `m` such that bars
    `m+1 .. completed_idx` are all inside `[low[m], high[m]]`, with
    `min_inside <= inside_count <= max_lookback`.
    Scanning `inside_cnt` from `max_ins` down to `min_inside` guarantees that if a
    Hoagie has already formed and another nested Hoagie forms inside it, the inner
    pattern is ignored and the first Hoagie is kept alone.
    """
    max_ins = min(max_lookback, completed_idx)
    for inside_cnt in range(max_ins, min_inside - 1, -1):
        m = completed_idx - inside_cnt
        mh = h[m]
        ml = l[m]
        if mh <= ml:
            continue
        ok = True
        if strict:
            for j in range(m + 1, completed_idx + 1):
                if h[j] >= mh or l[j] <= ml:
                    ok = False
                    break
        else:
            for j in range(m + 1, completed_idx + 1):
                if h[j] > mh or l[j] < ml:
                    ok = False
                    break
        if ok:
            return m, inside_cnt
    return None


def _sim_single_exit(
    o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray,
    sp: np.ndarray, mins: np.ndarray, day_id: np.ndarray,
    k: int, direction: int, entry: float, sl_init: float, risk: float,
    tp_r: float, use_eod: bool, eod_min: int, max_m5_bars: int,
    be_trigger_r: float = 0.0, lock2_trigger_r: float = 0.0, lock2_profit_r: float = 1.0,
    be_buf_r: float = C.BE_BUFFER_R,
) -> Tuple[float, int]:
    """
    Conservative Bid/Ask M5 path simulator for one exit rule starting at touch M5 bar `k`.
    Returns `(realized_net_r, exit_m5_idx)`.
    Conservative rules:
      - SL checked BEFORE TP/BE on every bar.
      - Entry bar (i == 0): only SL checked (no phantom instant TP/BE on same 5-min bar).
      - BUY exits on Bid; SELL exits on Ask (`price + sp`).
    """
    n = len(o)
    entry_day = day_id[k]
    sl = sl_init
    stage = 0  # 0=init, 1=BE, 2=Lock2
    tp_px = (entry + direction * tp_r * risk) if tp_r > 0.0 else 0.0
    be_trig_px = (entry + direction * be_trigger_r * risk) if be_trigger_r > 0.0 else 0.0
    be_sl_px = entry + direction * be_buf_r * risk
    lk_trig_px = (entry + direction * lock2_trigger_r * risk) if lock2_trigger_r > 0.0 else 0.0
    lk_sl_px = entry + direction * lock2_profit_r * risk

    end_idx = min(n - 1, k + max_m5_bars)
    for idx in range(k, end_idx + 1):
        i = idx - k
        oi, hi, li, ci, spi = o[idx], h[idx], l[idx], c[idx], sp[idx]

        # EOD exit check (at open of >= 23:00 bar or next day rollover)
        if use_eod and (day_id[idx] > entry_day or mins[idx] >= eod_min):
            if i == 0:
                ex_px = ci if direction == 1 else (ci + spi)
            else:
                ex_px = oi if direction == 1 else (oi + spi)
            return direction * (ex_px - entry) / risk, idx

        if i > 0:
            # Open gap-through check
            if direction == 1:
                if oi <= sl:
                    return (oi - entry) / risk, idx
                if tp_r > 0.0 and oi >= tp_px:
                    return (oi - entry) / risk, idx
            else:
                ask_o = oi + spi
                if ask_o >= sl:
                    return (entry - ask_o) / risk, idx
                if tp_r > 0.0 and ask_o <= tp_px:
                    return (entry - ask_o) / risk, idx

        # Conservative SL check first
        if direction == 1:
            if li <= sl:
                return (sl - entry) / risk, idx
        else:
            if (hi + spi) >= sl:
                return (entry - sl) / risk, idx

        # TP and staged profit lock only on bars strictly after touch bar (i >= 1)
        if i >= 1:
            if tp_r > 0.0:
                if (direction == 1 and hi >= tp_px) or (direction == -1 and (li + spi) <= tp_px):
                    return direction * (tp_px - entry) / risk, idx

            # Stage 1 Breakeven, then Stage 2 Profit Lock (independent ifs so Stage 1 always arms!)
            if be_trigger_r > 0.0 and stage < 1:
                hit_be = (hi >= be_trig_px) if direction == 1 else ((li + spi) <= be_trig_px)
                if hit_be:
                    sl = be_sl_px
                    stage = 1
            if lock2_trigger_r > 0.0 and stage < 2:
                hit_lk = (hi >= lk_trig_px) if direction == 1 else ((li + spi) <= lk_trig_px)
                if hit_lk:
                    sl = lk_sl_px
                    stage = 2

    # Horizon exit at close of end_idx
    ex_px = c[end_idx] if direction == 1 else (c[end_idx] + sp[end_idx])
    return direction * (ex_px - entry) / risk, end_idx


def _compute_excursions(
    o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray,
    sp: np.ndarray, mins: np.ndarray, day_id: np.ndarray,
    k: int, direction: int, entry: float, sl_init: float, risk: float,
    use_eod: bool, eod_min: int, max_m5_bars: int,
) -> Tuple[float, float]:
    """Compute (MFE_R, MAE_R) strictly BEFORE hitting SL or horizon/EOD cutoff."""
    n = len(o)
    entry_day = day_id[k]
    end_idx = min(n - 1, k + max_m5_bars)
    mfe = 0.0
    mae = 0.0
    for idx in range(k, end_idx + 1):
        i = idx - k
        if use_eod and (day_id[idx] > entry_day or mins[idx] >= eod_min):
            break
        if direction == 1:
            adv = max(0.0, (entry - l[idx]) / risk)
            fav = max(0.0, (h[idx] - entry) / risk) if i >= 1 else 0.0
            if adv > mae:
                mae = adv
            if l[idx] <= sl_init:
                mae = max(mae, 1.0)
                break
            if fav > mfe:
                mfe = fav
        else:
            ask_h = h[idx] + sp[idx]
            ask_l = l[idx] + sp[idx]
            adv = max(0.0, (ask_h - entry) / risk)
            fav = max(0.0, (entry - ask_l) / risk) if i >= 1 else 0.0
            if adv > mae:
                mae = adv
            if ask_h >= sl_init:
                mae = max(mae, 1.0)
                break
            if fav > mfe:
                mfe = fav
    return float(min(mfe, 10.0)), float(min(mae, 3.0))


def extract_symbol_setups(
    symbol: str,
    sym_code: int,
    df_h1: pd.DataFrame,
    df_m5: pd.DataFrame,
    point: float,
) -> pd.DataFrame:
    """Extract all causal H1 Hoagie breakout touch setups with M5-exact targets for one symbol."""
    ac_name = C.asset_class(symbol)
    ac_code = C.ASSET_CODES.index(ac_name)
    fb_sp = C.fallback_spread_pts(symbol)

    h1 = compute_h1_context(df_h1)
    m5 = compute_m5_indicators(df_m5, point, fb_sp)

    h1_o, h1_h, h1_l, h1_c, h1_tv = h1["open"], h1["high"], h1["low"], h1["close"], h1["tv"]
    h1_sec = h1["sec"]
    m5_o, m5_h, m5_l, m5_c, m5_tv, m5_sp = m5["open"], m5["high"], m5["low"], m5["close"], m5["tv"], m5["sp_px"]
    m5_sec, m5_mins, m5_day = m5["sec"], m5["mins"], m5["day_id"]

    sample_start_sec = int(pd.Timestamp(C.SAMPLE_START_DATE).timestamp())
    eod_min = C.CLOSE_HOUR_EOD * 60
    n_h1 = len(df_h1)
    n_m5 = len(df_m5)

    # Pre-locate M5 start index for each H1 bar via vectorized searchsorted
    m5_starts = np.searchsorted(m5_sec, h1_sec, side="left")
    m5_ends = np.searchsorted(m5_sec, h1_sec + 3600, side="left")

    rows = []
    # Keep track of last mother index that broke out (prevents duplicate mother evaluation)
    evaluated_mothers = set()

    for b in range(210, n_h1 - 2):
        if h1_sec[b] < sample_start_sec:
            continue
        k0 = int(m5_starts[b])
        k1 = int(m5_ends[b])
        if k0 >= k1 or k0 < 30 or k1 >= n_m5 - 12:
            continue

        c_idx = b - 1
        found = _find_nearest_hoagie(h1_h, h1_l, c_idx)
        if found is None:
            continue
        m_idx, inside_cnt = found
        if m_idx in evaluated_mothers:
            continue

        mh = h1_h[m_idx]
        ml = h1_l[m_idx]
        rng = mh - ml
        if rng <= 0.0:
            continue

        # Fast check: did H1 bar `b` reach mh or ml at all?
        if h1_h[b] < mh and h1_l[b] > ml:
            continue

        # Scan M5 bars inside H1 bar `b` for exact first touch per direction
        touched_buy = False
        touched_sell = False
        touches = []
        for k in range(k0, k1):
            bh = m5_h[k] >= mh
            bl = m5_l[k] <= ml
            if bh and bl:
                # Ambiguous same-5min double pierce: invalidate this mother cleanly
                break
            if bh and not touched_buy:
                touches.append((k, 1, 1.0 if touched_sell else 0.0))
                touched_buy = True
            elif bl and not touched_sell:
                touches.append((k, -1, 1.0 if touched_buy else 0.0))
                touched_sell = True

        if not touches:
            continue
        evaluated_mothers.add(m_idx)

        # Validate H1 & D1 fixed-window indicators at closed bar c_idx = b - 1
        atr14_h1 = h1["atr14"][c_idx]
        atr50_h1 = h1["atr50"][c_idx]
        sma20_h1 = h1["sma20"][c_idx]
        sma50_h1 = h1["sma50"][c_idx]
        sma200_h1 = h1["sma200"][c_idx]
        sma20_prev5 = h1["sma20"][c_idx - 5]
        rsi14_h1 = h1["rsi14"][c_idx]
        high20_h1 = h1["high20"][c_idx]
        low20_h1 = h1["low20"][c_idx]
        adr14 = h1["adr14"][b]
        adr5 = h1["adr5"][b]
        prev_do = h1["prev_do"][b]
        prev_dh = h1["prev_dh"][b]
        prev_dl = h1["prev_dl"][b]
        prev_dc = h1["prev_dc"][b]
        d1_sma20 = h1["d1_sma20"][b]
        d1_ret5 = h1["d1_ret5"][b]
        high_5d = h1["high_5d"][b]
        low_5d = h1["low_5d"][b]
        wopen = h1["weekly_open"][b]
        dopen = h1["daily_open"][b]
        mot_tv_ma = h1["tv_ma20"][m_idx - 1] if m_idx >= 20 else np.nan

        if not (
            np.isfinite(atr14_h1) and atr14_h1 > 0.0 and
            np.isfinite(atr50_h1) and atr50_h1 > 0.0 and
            np.isfinite(sma20_h1) and np.isfinite(sma50_h1) and np.isfinite(sma200_h1) and
            np.isfinite(sma20_prev5) and np.isfinite(rsi14_h1) and
            np.isfinite(adr14) and adr14 > 0.0 and np.isfinite(adr5) and
            np.isfinite(prev_do) and np.isfinite(prev_dh) and np.isfinite(prev_dl) and np.isfinite(prev_dc) and
            np.isfinite(d1_sma20) and np.isfinite(d1_ret5) and
            np.isfinite(high_5d) and np.isfinite(low_5d) and np.isfinite(wopen) and np.isfinite(dopen)
        ):
            continue

        # Hoagie inside-bar geometry (strictly bars m_idx+1 .. c_idx)
        in_o = h1_o[m_idx + 1 : c_idx + 1]
        in_h = h1_h[m_idx + 1 : c_idx + 1]
        in_l = h1_l[m_idx + 1 : c_idx + 1]
        in_c = h1_c[m_idx + 1 : c_idx + 1]
        in_tv = h1_tv[m_idx + 1 : c_idx + 1]
        in_rngs = in_h - in_l
        in_hi = float(in_h.max())
        in_lo = float(in_l.min())
        cluster_mid = 0.5 * (in_hi + in_lo)
        compression = float(in_rngs.mean() / rng)
        inside_span_ratio = (in_hi - in_lo) / rng
        last_inside_ratio = float(in_rngs[-1] / rng)
        coiling_ratio = float(in_rngs[-1] / in_rngs[0]) if in_rngs[0] > 0.0 else 1.0
        inside_vol_ratio = float(in_tv.mean() / h1_tv[m_idx]) if h1_tv[m_idx] > 0.0 else 1.0
        mother_vol_ratio = float(h1_tv[m_idx] / mot_tv_ma) if (np.isfinite(mot_tv_ma) and mot_tv_ma > 0.0) else 1.0

        # Inside-bar bullish fraction & wick imbalance
        in_up_frac = float(np.mean(in_c >= in_o))
        in_uwick = in_h - np.maximum(in_o, in_c)
        in_lwick = np.minimum(in_o, in_c) - in_l
        safe_ir = np.maximum(in_rngs, 1e-12)
        raw_wick_imb = float(np.mean((in_lwick - in_uwick) / safe_ir))

        prev_day_rng = prev_dh - prev_dl
        prev_day_body_ratio = (abs(prev_dc - prev_do) / prev_day_rng) if prev_day_rng > 0.0 else 0.0
        prev_day_range_adr = prev_day_rng / adr14

        mot_body_ratio = abs(h1_c[m_idx] - h1_o[m_idx]) / rng
        mot_close_loc = (h1_c[m_idx] - ml) / rng
        mot_bull = 1 if h1_c[m_idx] >= h1_o[m_idx] else -1
        mot_hour = float(h1["hours"][m_idx])

        close_prev_h1 = h1_c[c_idx]
        ret4_h1 = (close_prev_h1 - h1_c[c_idx - 4]) / atr14_h1
        ret12_h1 = (close_prev_h1 - h1_c[c_idx - 12]) / atr14_h1
        ret24_h1 = (close_prev_h1 - h1_c[c_idx - 24]) / atr14_h1
        sma20_slope = (sma20_h1 - sma20_prev5) / atr14_h1

        # Causal today's intraday range so far (strictly closed H1 bars of today <= c_idx)
        if h1["day_id"][c_idx] == h1["day_id"][b]:
            day_exhaust = (h1["day_hi_sofar"][c_idx] - h1["day_lo_sofar"][c_idx]) / adr14
        else:
            day_exhaust = 0.0

        for (k, direction, opp_touched) in touches:
            sp_px = m5_sp[k]
            spread_risk = sp_px / rng
            if spread_risk > 0.35:
                continue

            level = mh if direction == 1 else ml
            # Realistic gap-aware Bid/Ask entry
            if direction == 1:
                gap_chase = (m5_o[k] - mh) / rng
                if gap_chase > 0.50:
                    continue
                entry = max(m5_o[k], mh) + sp_px
                sl_init = ml
            else:
                gap_chase = (ml - m5_o[k]) / rng
                if gap_chase > 0.50:
                    continue
                entry = min(m5_o[k], ml)
                sl_init = mh

            risk = abs(entry - sl_init)
            if risk <= sp_px * 1.5 or risk <= 0.0:
                continue

            # M5 causal pre-touch micro-approach (strictly closed M5 bars <= k-1!)
            atr14_m5 = m5["atr14"][k - 1]
            rsi14_m5 = m5["rsi14"][k - 1]
            tv_ma24_m5 = m5["tv_ma24"][k - 1]
            if not (np.isfinite(atr14_m5) and atr14_m5 > 0.0 and np.isfinite(rsi14_m5)):
                continue

            m5_gap_to_level = direction * (level - m5_o[k]) / rng
            m5_close_to_level = direction * (level - m5_c[k - 1]) / rng
            p3_hi = max(m5_h[k - 3], m5_h[k - 2], m5_h[k - 1])
            p3_lo = min(m5_l[k - 3], m5_l[k - 2], m5_l[k - 1])
            m5_prior3_coil = (p3_hi - p3_lo) / rng
            m5_ret3_dir = direction * (m5_c[k - 1] - m5_c[k - 4]) / atr14_m5
            m5_ret12_dir = direction * (m5_c[k - 1] - m5_c[k - 13]) / atr14_m5
            m5_rsi_dir = direction * (rsi14_m5 - 50.0) / 50.0
            m5_tv_ratio = (m5_tv[k - 1] / tv_ma24_m5) if (np.isfinite(tv_ma24_m5) and tv_ma24_m5 > 0.0) else 1.0

            # Direction-aligned Hoagie & institutional features
            d = float(direction)
            aligned_mother_close = mot_close_loc if direction == 1 else (1.0 - mot_close_loc)
            with_mother = 1.0 if direction == mot_bull else 0.0
            aligned_cluster_pos = ((cluster_mid - ml) / rng) if direction == 1 else ((mh - cluster_mid) / rng)
            aligned_close_loc = ((close_prev_h1 - ml) / rng) if direction == 1 else ((mh - close_prev_h1) / rng)
            if direction == 1:
                edge_tests = float(np.mean(in_h >= (mh - 0.15 * rng)))
                clearance = (high20_h1 - mh) / atr14_h1
                dist_pdhl = (level - prev_dh) / adr14
                dist_5d = (level - high_5d) / adr14
            else:
                edge_tests = float(np.mean(in_l <= (ml + 0.15 * rng)))
                clearance = (ml - low20_h1) / atr14_h1
                dist_pdhl = (prev_dl - level) / adr14
                dist_5d = (low_5d - level) / adr14

            hour_srv = float(h1["hours"][b])
            mins_into_h = float((m5_sec[k] - h1_sec[b]) // 60)
            hours_to_eod = max(0.0, float(C.CLOSE_HOUR_EOD) - hour_srv - mins_into_h / 60.0)
            dow = float(h1["dows"][b])
            is_lon_ny = 1.0 if (8 <= int(hour_srv) <= 19) else 0.0

            aligned_weekly_dist = d * (level - wopen) / adr14
            with_weekly_open = 1.0 if (d * (level - wopen) > 0.0) else 0.0

            psy_sc = C.psy_scale_for(symbol, level)
            rem = level % psy_sc
            dist_psy = min(rem, psy_sc - rem) / rng

            # --- Multi-Exit Realistic M5 Path Simulations ---
            # 1) Intraday EOD 23:00 exits (only meaningful if entry before 23:00)
            r_tp15_eod, ex_15 = _sim_single_exit(
                m5_o, m5_h, m5_l, m5_c, m5_sp, m5_mins, m5_day,
                k, direction, entry, sl_init, risk, 1.5, True, eod_min, 288
            )
            r_tp2_eod, ex_2 = _sim_single_exit(
                m5_o, m5_h, m5_l, m5_c, m5_sp, m5_mins, m5_day,
                k, direction, entry, sl_init, risk, 2.0, True, eod_min, 288
            )
            r_tp3_eod, ex_3 = _sim_single_exit(
                m5_o, m5_h, m5_l, m5_c, m5_sp, m5_mins, m5_day,
                k, direction, entry, sl_init, risk, 3.0, True, eod_min, 288
            )
            r_be1_eod, ex_be1 = _sim_single_exit(
                m5_o, m5_h, m5_l, m5_c, m5_sp, m5_mins, m5_day,
                k, direction, entry, sl_init, risk, 0.0, True, eod_min, 288,
                be_trigger_r=1.0
            )
            r_be15_eod, _ = _sim_single_exit(
                m5_o, m5_h, m5_l, m5_c, m5_sp, m5_mins, m5_day,
                k, direction, entry, sl_init, risk, 0.0, True, eod_min, 288,
                be_trigger_r=1.5
            )
            r_be1_lk2_eod, ex_lk2_eod = _sim_single_exit(
                m5_o, m5_h, m5_l, m5_c, m5_sp, m5_mins, m5_day,
                k, direction, entry, sl_init, risk, 0.0, True, eod_min, 288,
                be_trigger_r=1.0, lock2_trigger_r=2.0, lock2_profit_r=1.0
            )
            r_be1_lk2_tp3_eod, _ = _sim_single_exit(
                m5_o, m5_h, m5_l, m5_c, m5_sp, m5_mins, m5_day,
                k, direction, entry, sl_init, risk, 3.0, True, eod_min, 288,
                be_trigger_r=1.0, lock2_trigger_r=2.0, lock2_profit_r=1.0
            )
            r_be1_tp25_eod, _ = _sim_single_exit(
                m5_o, m5_h, m5_l, m5_c, m5_sp, m5_mins, m5_day,
                k, direction, entry, sl_init, risk, 2.5, True, eod_min, 288,
                be_trigger_r=1.0
            )

            # 2) Rolling 24h & 48h exits (no arbitrary 23:00 cutoff -> tests late NY/Asia Hoagies!)
            r_h24_tp2, ex_h24_2 = _sim_single_exit(
                m5_o, m5_h, m5_l, m5_c, m5_sp, m5_mins, m5_day,
                k, direction, entry, sl_init, risk, 2.0, False, eod_min, 288
            )
            r_h24_tp3, _ = _sim_single_exit(
                m5_o, m5_h, m5_l, m5_c, m5_sp, m5_mins, m5_day,
                k, direction, entry, sl_init, risk, 3.0, False, eod_min, 288
            )
            r_h24_lk2, ex_h24_lk2 = _sim_single_exit(
                m5_o, m5_h, m5_l, m5_c, m5_sp, m5_mins, m5_day,
                k, direction, entry, sl_init, risk, 0.0, False, eod_min, 288,
                be_trigger_r=1.0, lock2_trigger_r=2.0, lock2_profit_r=1.0
            )
            r_h48_lk2, ex_h48_lk2 = _sim_single_exit(
                m5_o, m5_h, m5_l, m5_c, m5_sp, m5_mins, m5_day,
                k, direction, entry, sl_init, risk, 0.0, False, eod_min, 576,
                be_trigger_r=1.0, lock2_trigger_r=2.0, lock2_profit_r=1.0
            )

            # 3) Fade (counter-breakout) simulation on 24h 2R geometry
            fade_dir = -direction
            if fade_dir == 1:
                f_entry = min(m5_o[k], ml) + sp_px
                f_sl = f_entry - rng
            else:
                f_entry = max(m5_o[k], mh)
                f_sl = f_entry + rng
            r_h24_fade, _ = _sim_single_exit(
                m5_o, m5_h, m5_l, m5_c, m5_sp, m5_mins, m5_day,
                k, fade_dir, f_entry, f_sl, rng, 2.0, False, eod_min, 288
            )
            r_eod_fade, _ = _sim_single_exit(
                m5_o, m5_h, m5_l, m5_c, m5_sp, m5_mins, m5_day,
                k, fade_dir, f_entry, f_sl, rng, 2.0, True, eod_min, 288
            )

            # 4) Continuous Excursion Targets (MFE / MAE)
            mfe_eod, mae_eod = _compute_excursions(
                m5_o, m5_h, m5_l, m5_c, m5_sp, m5_mins, m5_day,
                k, direction, entry, sl_init, risk, True, eod_min, 288
            )
            mfe_24h, mae_24h = _compute_excursions(
                m5_o, m5_h, m5_l, m5_c, m5_sp, m5_mins, m5_day,
                k, direction, entry, sl_init, risk, False, eod_min, 288
            )

            max_exit_idx = max(ex_15, ex_2, ex_3, ex_be1, ex_lk2_eod, ex_h24_2, ex_h24_lk2, ex_h48_lk2)
            touch_ts = pd.Timestamp(int(m5_sec[k]), unit="s")
            exit_eod_ts = pd.Timestamp(int(m5_sec[ex_lk2_eod]), unit="s")
            exit_24h_ts = pd.Timestamp(int(m5_sec[ex_h24_lk2]), unit="s")
            purge_ts = pd.Timestamp(int(m5_sec[max_exit_idx]), unit="s")

            rows.append({
                "time": touch_ts,
                "date": touch_ts.normalize(),
                "exit_eod_time": exit_eod_ts,
                "exit_24h_time": exit_24h_ts,
                "purge_exit_time": purge_ts,
                "symbol": symbol,
                "asset_class": ac_name,
                "mother_time": pd.Timestamp(int(h1_sec[m_idx]), unit="s"),
                "mother_high": mh,
                "mother_low": ml,
                "entry_price": entry,
                "sl_price": sl_init,
                "risk_px": risk,
                "spread_px": sp_px,
                "gap_chase": gap_chase,
                # --- 60 FEATURES ---
                "symbol_code": float(sym_code),
                "asset_code": float(ac_code),
                "direction": d,
                "hour_server": hour_srv,
                "mins_into_hour": mins_into_h,
                "hours_to_eod": hours_to_eod,
                "dow": dow,
                "mother_hour": mot_hour,
                "is_london_ny": is_lon_ny,
                "inside_bars": float(inside_cnt),
                "mother_range_atr": rng / atr14_h1,
                "mother_range_pct": rng / close_prev_h1,
                "mother_range_adr": rng / adr14,
                "mother_body_ratio": mot_body_ratio,
                "aligned_mother_close": aligned_mother_close,
                "with_mother": with_mother,
                "mother_vol_ratio": mother_vol_ratio,
                "compression": compression,
                "inside_span_ratio": inside_span_ratio,
                "last_inside_ratio": last_inside_ratio,
                "coiling_ratio": coiling_ratio,
                "aligned_cluster_pos": aligned_cluster_pos,
                "aligned_close_loc": aligned_close_loc,
                "inside_edge_tests": edge_tests,
                "inside_vol_ratio": inside_vol_ratio,
                "inside_bull_frac": in_up_frac if direction == 1 else (1.0 - in_up_frac),
                "inside_wick_imb": d * raw_wick_imb,
                "m5_gap_to_level": m5_gap_to_level,
                "m5_close_to_level": m5_close_to_level,
                "m5_prior3_coil": m5_prior3_coil,
                "m5_ret3_dir": m5_ret3_dir,
                "m5_ret12_dir": m5_ret12_dir,
                "m5_rsi_dir": m5_rsi_dir,
                "m5_tv_ratio": m5_tv_ratio,
                "m5_atr_to_h1_atr": atr14_m5 / atr14_h1,
                "spread_risk": spread_risk,
                "gap_chase_ratio": max(0.0, gap_chase),
                "aligned_sma20_dist": d * (close_prev_h1 - sma20_h1) / atr14_h1,
                "aligned_sma50_dist": d * (close_prev_h1 - sma50_h1) / atr14_h1,
                "aligned_sma200_dist": d * (close_prev_h1 - sma200_h1) / atr14_h1,
                "aligned_sma20_slope": d * sma20_slope,
                "aligned_ret4_h1": d * ret4_h1,
                "aligned_ret12_h1": d * ret12_h1,
                "aligned_ret24_h1": d * ret24_h1,
                "h1_rsi_dir": d * (rsi14_h1 - 50.0) / 50.0,
                "h1_vol_regime": atr14_h1 / atr50_h1,
                "breakout_clearance": clearance,
                "aligned_weekly_dist": aligned_weekly_dist,
                "with_weekly_open": with_weekly_open,
                "dist_daily_open": d * (level - dopen) / adr14,
                "dist_pdhl_dir": dist_pdhl,
                "dist_5d_extreme": dist_5d,
                "d1_trend_dir": d * (prev_dc - d1_sma20) / adr14,
                "d1_ret5_dir": d * d1_ret5 / adr14,
                "adr5_vs_adr14": adr5 / adr14,
                "prev_day_body_ratio": prev_day_body_ratio,
                "prev_day_range_adr": prev_day_range_adr,
                "day_exhaustion": day_exhaust,
                "dist_psy_level": dist_psy,
                "opp_touched": opp_touched,
                # --- REALIZED TARGETS ---
                "R_tp15_eod": r_tp15_eod,
                "R_tp2_eod": r_tp2_eod,
                "R_tp3_eod": r_tp3_eod,
                "R_be1_eod": r_be1_eod,
                "R_be15_eod": r_be15_eod,
                "R_be1_lk2_eod": r_be1_lk2_eod,
                "R_be1_lk2_tp3_eod": r_be1_lk2_tp3_eod,
                "R_be1_tp25_eod": r_be1_tp25_eod,
                "R_h24_tp2": r_h24_tp2,
                "R_h24_tp3": r_h24_tp3,
                "R_h24_lk2": r_h24_lk2,
                "R_h48_lk2": r_h48_lk2,
                "R_h24_fade": r_h24_fade,
                "R_eod_fade": r_eod_fade,
                "mfe_eod": mfe_eod,
                "mae_eod": mae_eod,
                "mfe_24h": mfe_24h,
                "mae_24h": mae_24h,
            })

    return pd.DataFrame(rows)


def build_dataset(cached: bool = True, refresh_mt5: bool = False) -> Tuple[pd.DataFrame, Dict[str, dict]]:
    """Build or load the complete 37-symbol Hoagie regression dataset."""
    if cached and not refresh_mt5 and os.path.exists(C.DATASET_CACHE) and os.path.exists(C.POINTS_FILE):
        with open(C.POINTS_FILE, "r", encoding="utf-8") as fh:
            specs = json.load(fh)
        df = pd.read_pickle(C.DATASET_CACHE)
        return df, specs

    if refresh_mt5 or not os.path.exists(C.POINTS_FILE):
        import mt5_utils as U
        _, specs = U.download_all_history(refresh=refresh_mt5)
    else:
        with open(C.POINTS_FILE, "r", encoding="utf-8") as fh:
            specs = json.load(fh)

    t0 = time.time()
    parts = []
    print(f"Building Hoagie H1->M5 dataset across {len(C.SYMBOLS_TO_TRAIN)} symbols ...")
    for code, sym in enumerate(C.SYMBOLS_TO_TRAIN):
        h1_path = os.path.join(C.DATA_DIR, f"{sym}_H1.pkl")
        m5_path = os.path.join(C.DATA_DIR, f"{sym}_M5.pkl")
        if not (os.path.exists(h1_path) and os.path.exists(m5_path)):
            print(f"  [skip] {sym}: missing H1/M5 pickle")
            continue
        df_h1 = pd.read_pickle(h1_path)
        df_m5 = pd.read_pickle(m5_path)
        pt = float(specs[sym]["point"])
        sub = extract_symbol_setups(sym, code, df_h1, df_m5, pt)
        if not sub.empty:
            parts.append(sub)
        print(f"  [{code + 1:2d}/{len(C.SYMBOLS_TO_TRAIN)}] {sym:7s}: {len(sub):5,d} touches", flush=True)

    df = pd.concat(parts, ignore_index=True).sort_values(["time", "symbol"]).reset_index(drop=True)
    # Clean any infinities
    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    df.to_pickle(C.DATASET_CACHE)
    print(f"Saved {len(df):,d} Hoagie breakout touches ({df['date'].min().date()} .. {df['date'].max().date()}) in {time.time() - t0:.1f}s.")
    return df, specs


def compute_stats(r_vals: np.ndarray, dates: np.ndarray) -> dict:
    """Institutional performance metrics (Pension-Fund standard)."""
    r = np.asarray(r_vals, dtype=np.float64)
    n = len(r)
    if n == 0:
        return dict(trades=0, win_pct=0.0, avg_r=0.0, total_r=0.0, pf=0.0, max_dd=0.0, calmar=0.0, sharpe=0.0, tstat=0.0)
    win_pct = float((r > 0.0).mean() * 100.0)
    avg_r = float(r.mean())
    total_r = float(r.sum())
    gw = float(r[r > 0.0].sum())
    gl = float(-r[r < 0.0].sum())
    pf = float(gw / gl) if gl > 0.0 else float("inf")

    # Daily equity curve in R (properly handles multiple simultaneous trades on same day!)
    tmp = pd.DataFrame({"date": pd.to_datetime(dates), "r": r})
    daily = tmp.groupby("date")["r"].sum()
    cum = daily.cumsum()
    dd = (cum.cummax() - cum)
    max_dd = float(dd.max()) if len(dd) else 0.0
    calmar = float(total_r / max_dd) if max_dd > 1e-9 else float("inf")

    # Annualized Sharpe on full active calendar (Mon-Fri business days UNION weekend Crypto trade days)
    all_bdays = pd.date_range(daily.index.min(), daily.index.max(), freq="B")
    all_days = all_bdays.union(daily.index).sort_values()
    daily_full = daily.reindex(all_days, fill_value=0.0)
    span_years = max((all_days[-1] - all_days[0]).days / 365.25, 1.0 / 252.0)
    periods_per_yr = len(all_days) / span_years
    sd = float(daily_full.std(ddof=1))
    sharpe = float((daily_full.mean() / sd) * np.sqrt(periods_per_yr)) if sd > 1e-12 else 0.0

    r_sd = float(r.std(ddof=1)) if n > 1 else 0.0
    tstat = float((avg_r / (r_sd / np.sqrt(n)))) if r_sd > 1e-12 else 0.0

    return dict(
        trades=int(n),
        win_pct=round(win_pct, 2),
        avg_r=round(avg_r, 4),
        total_r=round(total_r, 2),
        pf=round(pf, 3),
        max_dd=round(max_dd, 2),
        calmar=round(calmar, 2),
        sharpe=round(sharpe, 2),
        tstat=round(tstat, 2),
    )


def simulate_pension_portfolio(
    df: pd.DataFrame,
    mask: np.ndarray,
    r_col: str,
    exit_col: str = "exit_24h_time",
    risk_pct: float = C.RISK_PER_TRADE_PCT,
    max_open: int = C.MAX_OPEN_TRADES,
    max_per_ccy: int = C.MAX_PER_CURRENCY,
    max_per_ac: int = C.MAX_PER_ASSET_CLASS,
    max_daily_loss_pct: float = C.MAX_DAILY_LOSS_PCT,
    one_per_symbol_per_day: bool = False,
) -> Tuple[pd.DataFrame, dict]:
    """
    Event-driven Chief Pension Fund portfolio simulation with:
      - One open position per symbol at a time
      - Max simultaneous open trades (`max_open`)
      - FX currency concentration cap (`max_per_ccy`)
      - Non-FX asset class concentration cap (`max_per_ac`)
      - Daily realized drawdown circuit breaker (`max_daily_loss_pct`)
      - Compounded equity tracking (in %) and exact R-curve stats
    """
    sel = df.loc[mask].sort_values("time").reset_index(drop=True)
    if sel.empty:
        return sel, compute_stats(np.array([]), np.array([]))

    open_pos: List[dict] = []  # each: {symbol, ac, ccys, exit_time, r, risk_pct}
    taken_rows = []
    traded_sym_day = set()

    equity = 100.0
    peak_eq = 100.0
    max_eq_dd_pct = 0.0
    cur_day = None
    day_realized_pct = 0.0

    for idx, row in sel.iterrows():
        t = row["time"]
        d = row["date"]
        sym = row["symbol"]
        ac = row["asset_class"]

        # Advance calendar day BEFORE settling exits that occurred on day `d`
        if cur_day != d:
            cur_day = d
            day_realized_pct = 0.0

        # Settle positions that closed on or before `t` in strict chronological exit order
        closing = sorted((p for p in open_pos if p["exit_time"] <= t), key=lambda x: x["exit_time"])
        open_pos = [p for p in open_pos if p["exit_time"] > t]
        for p in closing:
            pnl_pct = p["r"] * p["risk_pct"]
            equity *= (1.0 + pnl_pct / 100.0)
            if equity > peak_eq:
                peak_eq = equity
            dd_now = (peak_eq - equity) / peak_eq * 100.0
            if dd_now > max_eq_dd_pct:
                max_eq_dd_pct = dd_now
            if p["exit_day"] == cur_day:
                day_realized_pct += pnl_pct

        # Circuit breaker
        if max_daily_loss_pct > 0 and day_realized_pct <= -max_daily_loss_pct:
            continue
        if one_per_symbol_per_day and (sym, d) in traded_sym_day:
            continue
        # One open position per symbol
        if any(p["symbol"] == sym for p in open_pos):
            continue
        # Portfolio concurrency cap
        if len(open_pos) >= max_open:
            continue
        # FX currency concentration guard
        ccys = C.currencies_of(sym)
        if ccys and max_per_ccy > 0:
            blocked = False
            for cc in ccys:
                cnt = sum(1 for p in open_pos if cc in p["ccys"])
                if cnt >= max_per_ccy:
                    blocked = True
                    break
            if blocked:
                continue
        # Non-FX asset class concentration guard
        if not ccys and max_per_ac > 0:
            if sum(1 for p in open_pos if p["ac"] == ac) >= max_per_ac:
                continue

        r_val = float(row[r_col])
        ex_t = row[exit_col]
        open_pos.append({
            "symbol": sym,
            "ac": ac,
            "ccys": ccys,
            "exit_time": ex_t,
            "exit_day": ex_t.normalize(),
            "r": r_val,
            "risk_pct": risk_pct,
        })
        traded_sym_day.add((sym, d))
        taken_rows.append(idx)

    # Flush remaining open positions
    for p in sorted(open_pos, key=lambda x: x["exit_time"]):
        pnl_pct = p["r"] * p["risk_pct"]
        equity *= (1.0 + pnl_pct / 100.0)
        if equity > peak_eq:
            peak_eq = equity
        dd_now = (peak_eq - equity) / peak_eq * 100.0
        if dd_now > max_eq_dd_pct:
            max_eq_dd_pct = dd_now

    taken_df = sel.iloc[taken_rows].copy()
    stats = compute_stats(taken_df[r_col].to_numpy(dtype=np.float64), taken_df["date"].to_numpy())
    stats["ret_pct"] = round(equity - 100.0, 2)
    stats["max_dd_pct"] = round(max_eq_dd_pct, 2)
    return taken_df, stats


if __name__ == "__main__":
    df, _ = build_dataset(cached=False)
    print("\n--- Quick Dataset Audit (All 37 Symbols, 2020-2026) ---")
    print("Total touches:", len(df))
    print("By year:\n", df["date"].dt.year.value_counts().sort_index())
    print("By asset_class:\n", df["asset_class"].value_counts())
    dev = df[df["date"] < C.HOLDOUT_START_DATE]
    print(f"\nDevelopment (< {C.HOLDOUT_START_DATE}) unfiltered baselines ({len(dev):,d} touches):")
    for col in ["R_tp15_eod", "R_tp2_eod", "R_tp3_eod", "R_be1_eod", "R_be15_eod", "R_be1_lk2_eod",
                "R_be1_lk2_tp3_eod", "R_be1_tp25_eod", "R_h24_tp2", "R_h24_tp3", "R_h24_lk2",
                "R_h48_lk2", "R_h24_fade", "R_eod_fade"]:
        st = compute_stats(dev[col].to_numpy(), dev["date"].to_numpy())
        print(f"  {col:16s}: N={st['trades']:6d} | WR={st['win_pct']:5.1f}% | AvgR={st['avg_r']:+.4f} | SumR={st['total_r']:+8.1f} | PF={st['pf']:.3f} | DD={st['max_dd']:6.1f}R")
