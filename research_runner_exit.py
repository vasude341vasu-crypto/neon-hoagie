"""
Neon Hoagie Regression ML — Risk-Free Overnight Runner Exit Research (`research_runner_exit.py`).

STRICT RESEARCH ISOLATION & ZERO-LEAKAGE PROTOCOL:
  * Standalone script — touches ZERO production models, ONNX bundles, or MQL5 EAs.
  * Runs STRICTLY on Stage 1 Development (`< 2026-01-01`, 4-Fold Purged Expanding Walk-Forward
    across 3 FULL YEARS: 2023-01-01 .. 2025-12-31) using full 5-seed `Quad_XGB_LGB_CB_MFE` (`HOAGIE_60`).
  * Stage 2 Final Holdout (`>= 2026-01-01`) is 100% LOCKED and NEVER touched!

Core Institutional Question:
  In `research_web_hoagie_v2.py`, holding past 23:00 up to 24h / TP=6R jumped 2-seed WF from
  +157.7R (3/4 folds, Sharpe +1.39) to +178.3R (4/4 folds, Sharpe +1.65).
  Did that gain come from:
    (A) Genuine protected breakout winners extending to 3R-6R overnight? (GOOD -> Risk-Free Runner wins!)
    (B) Unlocked losers recovering overnight? (RISK TRAP -> Full 24h wins while RF Runner stalls!)
  AND does the edge survive realistic overnight swap + midnight rollover spread friction (-0.05R and -0.10R/night)
  and Friday 23:00 weekend closure?
"""
from __future__ import annotations

import json
import os
import time
import warnings
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import config as C
from strategy import (
    FEATURES,
    build_dataset,
    compute_m5_indicators,
    compute_stats,
    simulate_pension_portfolio,
)
from train import (
    FX_CROSS_BUFFER,
    SEEDS_5,
    filter_institutional_universe,
    fit_quad_bundle,
    predict_quad_bundle,
)

warnings.filterwarnings("ignore")

RUNNER_CACHE = os.path.join(C.DATA_DIR, "research_runner_exits_dev.pkl")
WF_PREDS_CACHE = os.path.join(C.DATA_DIR, "research_runner_wf5_preds_dev.pkl")


def _sim_runner_exit(
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    sp: np.ndarray,
    mins: np.ndarray,
    day_id: np.ndarray,
    dow: np.ndarray,
    k: int,
    direction: int,
    entry: float,
    sl_init: float,
    risk: float,
    is_crypto: bool,
    eod_min: int = 1380,
    min_stage_for_overnight: int = 99,  # 99=never hold past 23:00, 1=hold BE+, 2=hold +1R+, 0=hold all
    max_m5_bars: int = 288,             # 288 = 24h, 576 = 48h
    tp_r: float = 0.0,
    be_trigger_r: float = 1.0,
    be_buf_r: float = C.BE_BUFFER_R,
    lock2_trigger_r: float = 2.0,
    lock2_profit_r: float = 1.0,
    lock3_trigger_r: float = 0.0,
    lock3_profit_r: float = 2.5,
) -> Tuple[float, int, int]:
    """
    Conservative M5 Bid/Ask simulator with conditional Risk-Free Overnight Runner + Friday 23:00 flat rule.
    Returns `(realized_net_r, exit_m5_idx, nights_held)`.
      - Conservative SL-before-TP/BE on every bar.
      - Open gap-through fills at actual bar open `oi` (so overnight gaps past BE/+1R are penalized realistically!).
      - At `23:00` (or next-day open if closed before 23:00):
          * If `stage < min_stage_for_overnight` -> FORCE CLOSE at EOD!
          * If Friday (`dow == 4`) and not crypto -> ALWAYS FORCE CLOSE at 23:00 (zero weekend gap exposure!).
          * Otherwise, position holds overnight (`nights_held` increments on day change) up to `max_m5_bars` / `tp_r`.
    """
    n = len(o)
    entry_day = day_id[k]
    sl = sl_init
    stage = 0  # 0=init, 1=BE, 2=Lock+1R, 3=Lock+2.5R
    tp_px = (entry + direction * tp_r * risk) if tp_r > 0.0 else 0.0
    be_trig_px = (entry + direction * be_trigger_r * risk) if be_trigger_r > 0.0 else 0.0
    be_sl_px = entry + direction * be_buf_r * risk
    lk2_trig_px = (entry + direction * lock2_trigger_r * risk) if lock2_trigger_r > 0.0 else 0.0
    lk2_sl_px = entry + direction * lock2_profit_r * risk
    lk3_trig_px = (entry + direction * lock3_trigger_r * risk) if lock3_trigger_r > 0.0 else 0.0
    lk3_sl_px = entry + direction * lock3_profit_r * risk

    end_idx = min(n - 1, k + max_m5_bars)
    nights_held = 0
    last_day = entry_day

    for idx in range(k, end_idx + 1):
        i = idx - k
        oi, hi, li, ci, spi = o[idx], h[idx], l[idx], c[idx], sp[idx]
        cur_day = day_id[idx]

        # Track actual overnight transitions
        if cur_day > last_day:
            nights_held += int(cur_day - last_day)
            last_day = cur_day

        # Check EOD 23:00 gate (or rollover across midnight if symbol closed early e.g. GER40 22:55)
        at_eod_or_roll = (mins[idx] >= eod_min) or (cur_day > entry_day and min_stage_for_overnight >= 99)
        # Never hold non-crypto over weekend: close Friday >= 21:55 (before BRENT/GER40 close!)
        must_close_weekend = (min_stage_for_overnight < 99) and (not is_crypto) and ((dow[idx] == 4 and mins[idx] >= 1315) or dow[idx] >= 5)
        must_close_unlocked = (mins[idx] >= eod_min or cur_day > entry_day) and (stage < min_stage_for_overnight)

        if (min_stage_for_overnight >= 99 and at_eod_or_roll) or must_close_weekend or must_close_unlocked:
            # If we crossed midnight before triggering (e.g. GER40 closed at 22:55), fill at open of new bar
            ex_px = (ci if direction == 1 else (ci + spi)) if i == 0 else (oi if direction == 1 else (oi + spi))
            return direction * (ex_px - entry) / risk, idx, nights_held

        if i > 0:
            # Realistic open gap-through fill (captures overnight rollover / 01:00 open gaps past BE or SL!)
            if direction == 1:
                if oi <= sl:
                    return (oi - entry) / risk, idx, nights_held
                if tp_r > 0.0 and oi >= tp_px:
                    return (oi - entry) / risk, idx, nights_held
            else:
                ask_o = oi + spi
                if ask_o >= sl:
                    return (entry - ask_o) / risk, idx, nights_held
                if tp_r > 0.0 and ask_o <= tp_px:
                    return (entry - ask_o) / risk, idx, nights_held

        # Conservative SL check first
        if direction == 1:
            if li <= sl:
                return (sl - entry) / risk, idx, nights_held
        else:
            if (hi + spi) >= sl:
                return (entry - sl) / risk, idx, nights_held

        # TP & Staged Profit Locks strictly on bars after entry bar (i >= 1)
        if i >= 1:
            if tp_r > 0.0:
                if (direction == 1 and hi >= tp_px) or (direction == -1 and (li + spi) <= tp_px):
                    return direction * (tp_px - entry) / risk, idx, nights_held

            if be_trigger_r > 0.0 and stage < 1:
                if (hi >= be_trig_px) if direction == 1 else ((li + spi) <= be_trig_px):
                    sl = be_sl_px
                    stage = 1
            if lock2_trigger_r > 0.0 and stage < 2:
                if (hi >= lk2_trig_px) if direction == 1 else ((li + spi) <= lk2_trig_px):
                    sl = lk2_sl_px
                    stage = 2
            if lock3_trigger_r > 0.0 and stage < 3:
                if (hi >= lk3_trig_px) if direction == 1 else ((li + spi) <= lk3_trig_px):
                    sl = lk3_sl_px
                    stage = 3

    # Horizon exit at close of end_idx (24h or 48h cap)
    ex_px = c[end_idx] if direction == 1 else (c[end_idx] + sp[end_idx])
    return direction * (ex_px - entry) / risk, end_idx, nights_held


PROFILES = [
    # (key, label, min_stage_ov, max_bars, tp_r, lk3_trig, lk3_prof)
    ("eod23",          "0. Baseline EOD 23:00 (Current Champ)",         99, 288, 0.0, 0.0, 0.0),
    ("rf_s1_24h_tp6",  "1. RF Runner S1+(BE/Lk2) -> 24h / TP=6R",        1, 288, 6.0, 0.0, 0.0),
    ("rf_s1_24h_tr3",  "2. RF Runner S1+(BE/Lk2/Lk3@4R) -> 24h",         1, 288, 0.0, 4.0, 2.5),
    ("rf_s1_24h_notp", "3. RF Runner S1+(BE/Lk2, No TP) -> 24h",         1, 288, 0.0, 0.0, 0.0),
    ("rf_s2_24h_tp6",  "4. Ultra-Safe Runner S2(+1R only) -> 24h/TP6",   2, 288, 6.0, 0.0, 0.0),
    ("rf_s1_48h_tr3",  "5. RF Runner S1+(BE/Lk2/Lk3@4R) -> 48h",         1, 576, 0.0, 4.0, 2.5),
    ("full_24h_tp6",   "6. Full Uncond 24h (incl. losers) / TP=6R",      0, 288, 6.0, 0.0, 0.0),
    ("full_24h_tr3",   "7. Full Uncond 24h (incl. losers) / Lk3@4R",     0, 288, 0.0, 4.0, 2.5),
]


def build_runner_dev_dataset(cached: bool = True) -> pd.DataFrame:
    """Compute all 8 M5-exact exit profiles strictly on `< 2026-01-01` development setups."""
    if cached and os.path.exists(RUNNER_CACHE):
        return pd.read_pickle(RUNNER_CACHE)

    t0 = time.time()
    df_all, specs = build_dataset(cached=True)
    dev = filter_institutional_universe(df_all)
    # STRICT ZERO-LEAKAGE GUARD: ONLY < 2026-01-01!
    dev = dev[dev["date"] < C.HOLDOUT_START_DATE].copy().reset_index(drop=True)
    print(f"Simulating {len(PROFILES)} exit profiles across {len(dev):,d} dev setups (< {C.HOLDOUT_START_DATE}) ...", flush=True)

    parts = []
    for sym, grp in dev.groupby("symbol", sort=False):
        m5_df = pd.read_pickle(os.path.join(C.DATA_DIR, f"{sym}_M5.pkl"))
        pt = float(specs[sym]["point"])
        fb_sp = C.fallback_spread_pts(sym)
        m5 = compute_m5_indicators(m5_df, pt, fb_sp)
        m5_o, m5_h, m5_l, m5_c, m5_sp = m5["open"], m5["high"], m5["low"], m5["close"], m5["sp_px"]
        m5_sec, m5_mins, m5_day = m5["sec"], m5["mins"], m5["day_id"]
        m5_dow = m5_df.index.dayofweek.to_numpy(dtype=np.int32)
        m5_map = {int(s): i for i, s in enumerate(m5_sec)}
        is_crypto = (C.asset_class(sym) == "crypto")

        rows = []
        for idx_r, row in grp.iterrows():
            t_sec = int(row["time"].value // 10**9)
            k = m5_map.get(t_sec, -1)
            if k < 0:
                continue
            d = int(row["direction"])
            entry = float(row["entry_price"])
            sl = float(row["sl_price"])
            risk = float(row["risk_px"])

            rec = {"_idx": idx_r}
            for key, _, min_st, max_b, tp_r, lk3_t, lk3_p in PROFILES:
                r_v, ex_i, nh = _sim_runner_exit(
                    m5_o, m5_h, m5_l, m5_c, m5_sp, m5_mins, m5_day, m5_dow,
                    k, d, entry, sl, risk, is_crypto,
                    eod_min=C.CLOSE_HOUR_EOD * 60,
                    min_stage_for_overnight=min_st,
                    max_m5_bars=max_b,
                    tp_r=tp_r,
                    lock3_trigger_r=lk3_t,
                    lock3_profit_r=lk3_p,
                )
                rec[f"R_{key}"] = r_v
                rec[f"EX_{key}"] = pd.Timestamp(int(m5_sec[ex_i]), unit="s")
                rec[f"NH_{key}"] = nh
            rows.append(rec)

        ex_df = pd.DataFrame(rows).set_index("_idx")
        parts.append(grp.join(ex_df, how="inner"))

    out = pd.concat(parts, ignore_index=True).sort_values(["time", "symbol"]).reset_index(drop=True)
    out.to_pickle(RUNNER_CACHE)
    print(f"Simulated & cached {len(out):,d} dev setups in {time.time() - t0:.1f}s.", flush=True)
    return out


def get_champion_wf5_predictions(dev: pd.DataFrame, cached: bool = True) -> pd.DataFrame:
    """Run exact 5-Seed Champion `HOAGIE_60` 4-Fold Purged WF (2023-2025) ONCE so all exit profiles are apples-to-apples."""
    if cached and os.path.exists(WF_PREDS_CACHE):
        return pd.read_pickle(WF_PREDS_CACHE)

    t0 = time.time()
    print("Running exact 5-Seed Champion HOAGIE_60 4-Fold Purged WF (2023-2025) ...", flush=True)
    wf_parts = []
    for fname, tr_e, va_s, va_e, oo_s, oo_e in C.WF_FOLDS:
        tr = dev[(dev["date"] <= tr_e) & (dev["purge_exit_time"] < va_s)].copy()
        va = dev[(dev["date"] >= va_s) & (dev["date"] <= va_e) & (dev["purge_exit_time"] < oo_s)].copy()
        oo = dev[(dev["date"] >= oo_s) & (dev["date"] <= oo_e)].copy()

        bun = fit_quad_bundle(tr, va, SEEDS_5)
        pr = predict_quad_bundle(bun, oo)
        part = oo.copy()
        part["fold"] = fname
        part["score"] = pr["score"]
        part["pred_mfe"] = pr["pred_mfe"]
        part["th5"] = bun["cal"]["threshold_top5"]
        part["th8"] = bun["cal"]["threshold_top8"]
        part["th10"] = bun["cal"]["threshold_top10"]
        wf_parts.append(part)
        print(f"  Completed fold {fname} ({len(oo):,d} OOS setups)", flush=True)

    wf_df = pd.concat(wf_parts, ignore_index=True).sort_values(["time", "symbol"]).reset_index(drop=True)
    wf_df.to_pickle(WF_PREDS_CACHE)
    print(f"Saved 5-seed WF predictions ({len(wf_df):,d} rows) in {time.time() - t0:.1f}s.", flush=True)
    return wf_df


def eval_profile_on_wf(wf_df: pd.DataFrame, key: str, tier_col: str = "th8", swap_pen_per_night: float = 0.0) -> Tuple[dict, List[dict], float, pd.DataFrame]:
    """Evaluate one exit profile on exact 5-seed WF predictions with optional per-night swap/rollover penalty."""
    r_col = f"R_{key}"
    ex_col = f"EX_{key}"
    nh_col = f"NH_{key}"

    tmp = wf_df.copy()
    if swap_pen_per_night > 0.0:
        tmp[r_col] = tmp[r_col] - swap_pen_per_night * tmp[nh_col]

    fxb = np.where(tmp["asset_class"] == "fx_cross", FX_CROSS_BUFFER, 0.0)
    mask = tmp["score"] >= (tmp[tier_col] + fxb)
    taken, st = simulate_pension_portfolio(tmp, mask, r_col, ex_col)

    ov_pct = float((taken[nh_col] > 0).mean() * 100.0) if len(taken) else 0.0
    fold_rows = []
    for fname, _, _, _, _, _ in C.WF_FOLDS:
        sub = tmp[tmp["fold"] == fname]
        m_sub = sub["score"] >= (sub[tier_col] + np.where(sub["asset_class"] == "fx_cross", FX_CROSS_BUFFER, 0.0))
        _, sf = simulate_pension_portfolio(sub, m_sub, r_col, ex_col)
        sf["fold"] = fname
        fold_rows.append(sf)
    st["pos_folds"] = sum(1 for f in fold_rows if f["total_r"] > 0)
    return st, fold_rows, ov_pct, taken


def main():
    t0 = time.time()
    lines: List[str] = []

    def log(msg: str = ""):
        print(msg, flush=True)
        lines.append(str(msg))

    log("=" * 124)
    log(f"NEON HOAGIE — RISK-FREE OVERNIGHT RUNNER EXIT RESEARCH ({datetime.now():%Y-%m-%d %H:%M:%S})")
    log("STRICT ZERO-LEAKAGE: EXACT 5-SEED CHAMPION HOAGIE_60 ON 3-YEAR PURGED WF (2023-2025). 2026 HOLDOUT 100% LOCKED!")
    log("=" * 124)

    dev = build_runner_dev_dataset(cached=True)
    wf_df = get_champion_wf5_predictions(dev, cached=True)

    # =========================================================================
    # TABLE 1: EXACT 5-SEED WF COMPARISON — TOP-8% CHAMPION TIER (RAW M5 BID/ASK)
    # =========================================================================
    log("\n" + "=" * 124)
    log("TABLE 1: 5-SEED 3-YEAR WF (2023-2025) — TOP-8% CHAMPION TIER (RAW M5 BID/ASK + FRIDAY 23:00 FLAT)")
    log("=" * 124)
    log(f"  {'Exit Profile':46s} | {'N':>4s} | {'Ov%':>5s} | {'WR%':>5s} | {'AvgR':>7s} | {'SumR':>7s} | {'PF':>5s} | {'DD(R)':>5s} | {'Cal':>5s} | {'Shrp':>5s} | {'t':>5s} | {'Ret%':>6s} | {'DD%':>5s} | {'Flds':>4s}")
    log("  " + "-" * 122)

    taken_map = {}
    for key, label, _, _, _, _, _ in PROFILES:
        st, flds, ov_pct, tdf = eval_profile_on_wf(wf_df, key, "th8", swap_pen_per_night=0.0)
        taken_map[key] = (st, flds, ov_pct, tdf)
        log(f"  {label:46s} | {st['trades']:4d} | {ov_pct:4.1f}% | {st['win_pct']:5.1f} | {st['avg_r']:+7.4f} | {st['total_r']:+7.1f} | {st['pf']:5.2f} | {st['max_dd']:5.1f} | {st['calmar']:5.2f} | {st['sharpe']:+5.2f} | {st['tstat']:+5.2f} | {st['ret_pct']:+5.1f}% | {st['max_dd_pct']:4.1f}% | {st['pos_folds']}/4")
        f_str = " | ".join(f"{f['fold']}:{f['total_r']:+.1f}R(PF={f['pf']:.2f})" for f in flds)
        log(f"      Folds -> {f_str}")

    # =========================================================================
    # TABLE 2: OVERNIGHT SWAP & ROLLOVER SPREAD FRICTION STRESS TEST (-0.05R & -0.10R / NIGHT)
    # =========================================================================
    log("\n" + "=" * 124)
    log("TABLE 2: REAL-WORLD OVERNIGHT SWAP / MIDNIGHT ROLLOVER STRESS TEST (-0.05R/night Realistic | -0.10R/night Harsh)")
    log("=" * 124)
    log(f"  {'Exit Profile':46s} | {'Raw SumR':>8s} | {'-0.05R/nt SumR (PF / Shrp / Ret%)':>34s} | {'-0.10R/nt SumR (PF / Shrp / Ret%)':>34s}")
    log("  " + "-" * 122)
    for key, label, _, _, _, _, _ in PROFILES:
        st0 = taken_map[key][0]
        st5, _, _, _ = eval_profile_on_wf(wf_df, key, "th8", swap_pen_per_night=0.05)
        st10, _, _, _ = eval_profile_on_wf(wf_df, key, "th8", swap_pen_per_night=0.10)
        s5 = f"{st5['total_r']:+6.1f}R ({st5['pf']:.2f} / {st5['sharpe']:+.2f} / {st5['ret_pct']:+5.1f}%)"
        s10 = f"{st10['total_r']:+6.1f}R ({st10['pf']:.2f} / {st10['sharpe']:+.2f} / {st10['ret_pct']:+5.1f}%)"
        log(f"  {label:46s} | {st0['total_r']:+7.1f}R | {s5:>34s} | {s10:>34s}")

    # =========================================================================
    # TABLE 3: SELECTIVITY TIER ROBUSTNESS (TOP-5% STRICT & TOP-10% ACTIVE)
    # =========================================================================
    log("\n" + "=" * 124)
    log("TABLE 3: SELECTIVITY TIER ROBUSTNESS (TOP-5% STRICT & TOP-10% ACTIVE, WITH -0.05R/NIGHT SWAP PENALTY)")
    log("=" * 124)
    log(f"  {'Exit Profile':46s} | {'Top-5% Strict (N / SumR / PF / Shrp / DD%)':>42s} | {'Top-10% Active (N / SumR / PF / Shrp / DD%)':>43s}")
    log("  " + "-" * 136)
    for key, label, _, _, _, _, _ in PROFILES:
        s5, _, _, _ = eval_profile_on_wf(wf_df, key, "th5", swap_pen_per_night=0.05)
        s10, _, _, _ = eval_profile_on_wf(wf_df, key, "th10", swap_pen_per_night=0.05)
        t5_s = f"N={s5['trades']:3d} {s5['total_r']:+6.1f}R PF={s5['pf']:.2f} Sh={s5['sharpe']:+.2f} DD={s5['max_dd_pct']:4.1f}%"
        t10_s = f"N={s10['trades']:4d} {s10['total_r']:+6.1f}R PF={s10['pf']:.2f} Sh={s10['sharpe']:+.2f} DD={s10['max_dd_pct']:4.1f}%"
        log(f"  {label:46s} | {t5_s:>42s} | {t10_s:>43s}")

    # =========================================================================
    # TABLE 4: FORENSIC DECOMPOSITION — WHERE DID THE OVERNIGHT DELTA COME FROM?
    # =========================================================================
    log("\n" + "=" * 124)
    log("TABLE 4: FORENSIC DECOMPOSITION — OVERNIGHT TRADES IN RF_RUNNER_S1 vs FULL_24H (TOP-8%)")
    log("=" * 124)
    for key, title in [("rf_s1_24h_tp6", "RF Runner S1+ (BE/Lk2 -> 24h/TP6)"),
                       ("rf_s2_24h_tp6", "Ultra-Safe S2 (+1R -> 24h/TP6)"),
                       ("full_24h_tp6",  "Full Unconditional 24h/TP6")]:
        tdf = taken_map[key][3]
        ov = tdf[tdf[f"NH_{key}"] > 0]
        if len(ov) == 0:
            continue
        r_eod = ov["R_eod23"].to_numpy()
        r_ov = ov[f"R_{key}"].to_numpy()
        delta = r_ov - r_eod
        worst_gap = float(r_ov.min())
        hit_3r = int((r_ov >= 3.0).sum())
        hit_5r = int((r_ov >= 5.0).sum())
        neg_after_ov = int((r_ov < -0.05).sum())
        log(f"  {title}:")
        log(f"    Overnight Trades={len(ov):3d}/{len(tdf)} ({100*len(ov)/len(tdf):.1f}%) | At-23:00 EOD Sum={r_eod.sum():+6.1f}R (Avg {r_eod.mean():+.3f}R) -> Final Overnight Sum={r_ov.sum():+6.1f}R (Avg {r_ov.mean():+.3f}R)")
        log(f"    Net Overnight Gain = {delta.sum():+6.1f}R ({delta.mean():+.3f}R/ov-trade) | >=3R hits={hit_3r} | >=5R hits={hit_5r} | Finished < -0.05R={neg_after_ov} | Worst Single Overnight Trade={worst_gap:+.2f}R")
        # Per-asset-class overnight delta
        ac_parts = []
        for ac, g in ov.groupby("asset_class"):
            d_ac = (g[f"R_{key}"] - g["R_eod23"]).sum()
            ac_parts.append(f"{ac}:{d_ac:+.1f}R(n={len(g)})")
        log(f"    Overnight Delta by Asset Class: {' | '.join(ac_parts)}")

    log(f"\nCompleted in {time.time() - t0:.1f}s. (2026 Holdout was NOT touched — 0% leakage!)")
    rep_path = os.path.join(C.REPORT_DIR, "research_runner_exit_report.txt")
    with open(rep_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"Saved report -> {rep_path}")


if __name__ == "__main__":
    main()
