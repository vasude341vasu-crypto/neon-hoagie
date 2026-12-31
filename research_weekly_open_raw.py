"""
Raw (Unfiltered) Weekly Open Breakout Research (`research_weekly_open_raw.py`).

Measures raw Hoagie breakout performance ABOVE vs BELOW the Weekly Open across the
37-symbol v1.41 First-Hoagie-Only institutional universe (`data/hoagie_setups_v1.pkl`,
loaded via `strategy.build_dataset(cached=True)` and filtered with
`train.filter_institutional_universe(df)`).

Exact Weekly Open Definition in `strategy.py`:
  - `weekly_open` (`wopen`): Sunday-anchored 00:00 MT5 server time H1 open
    (exact 0.0 match to MT5 `PERIOD_W1`).
  - Breakout trigger price `level`: `mother_high` for BUY (`direction == +1`),
    `mother_low` for SELL (`direction == -1`).
  - Stored features in `strategy.py`:
      `aligned_weekly_dist = direction * (level - wopen) / adr14`  (DIRECTION-SIGNED!)
      `with_weekly_open    = 1.0 if direction * (level - wopen) > 0.0 else 0.0`
  - Exact raw (non-direction-signed) Weekly Open distance:
      `raw_weekly_dist = direction * aligned_weekly_dist = (level - wopen) / adr14`
      `above_wo = (raw_weekly_dist > 0.0)`   # exact equivalent of `level > wopen`
      `below_wo = (raw_weekly_dist < 0.0)`   # exact equivalent of `level < wopen`
      `at_wo    = (raw_weekly_dist == 0.0)`  # exact tie `level == wopen`
  - Alignment with Weekly Open:
      `Aligned`    = `(BUY & Above WO)` OR `(SELL & Below WO)`  <=> `aligned_weekly_dist > 0.0`
      `Counter-WO` = `(BUY & Below WO)` OR `(SELL & Above WO)`  <=> `aligned_weekly_dist < 0.0`

Zero-Leakage Discipline:
  - Strictly `< 2026-01-01` ONLY (`2020-2025` full dev AND `2023-2025` WF window separately).
  - 2026 holdout is NEVER accessed or reported.

Output:
  - `reports/research_weekly_open_raw.txt`
"""
from __future__ import annotations

import os
from typing import List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

import config as C
from strategy import build_dataset, compute_stats
from train import filter_institutional_universe

REPORT_PATH = os.path.join(C.REPORT_DIR, "research_weekly_open_raw.txt")
ASSET_ORDER = ["fx_major", "fx_cross", "fx_jpy", "metal", "crypto", "energy", "index"]
TARGETS = [
    ("R_be1_lk2_eod", "Primary Exit: BE@+1R -> Lock+1R@+2R -> EOD 23:00"),
    ("R_tp2_eod", "Comparison Exit: Fixed TP 2.0R -> EOD 23:00"),
]


def _fmt_stats_row(label: str, st: dict, extra: str = "") -> str:
    pf_s = f"{st['pf']:6.3f}" if np.isfinite(st["pf"]) else "   inf"
    cal_s = f"{st['calmar']:6.2f}" if np.isfinite(st["calmar"]) else "   inf"
    base = (
        f"  {label:<28s} | {st['trades']:6,d} | {st['win_pct']:5.2f}% | "
        f"{st['avg_r']:+8.4f} | {st['total_r']:+9.2f} | {pf_s} | "
        f"{st['max_dd']:7.2f} | {cal_s} | {st['sharpe']:+6.2f} | {st['tstat']:+6.2f}"
    )
    return f"{base} | {extra}" if extra else base


def _table_header(extra_hdr: str = "") -> List[str]:
    hdr = (
        f"  {'Segment':<28s} | {'Trades':>6s} | {'Win%':>6s} | "
        f"{'AvgR':>8s} | {'TotalR':>9s} | {'PF':>6s} | "
        f"{'MaxDD':>7s} | {'Calmar':>6s} | {'Sharpe':>6s} | {'t-stat':>6s}"
    )
    if extra_hdr:
        hdr = f"{hdr} | {extra_hdr}"
    sep = "  " + "-" * (len(hdr) - 2)
    return [hdr, sep]


def _welch_diff(a: np.ndarray, b: np.ndarray) -> Tuple[float, float, float]:
    """Return (mean_a - mean_b, welch_t, two_sided_p)."""
    if len(a) < 2 or len(b) < 2:
        return float("nan"), float("nan"), float("nan")
    diff = float(np.mean(a) - np.mean(b))
    res = ttest_ind(a, b, equal_var=False)
    return diff, float(res.statistic), float(res.pvalue)


def _fmt_diff_line(label_a: str, label_b: str, a: np.ndarray, b: np.ndarray) -> str:
    diff, tval, pval = _welch_diff(a, b)
    if np.isnan(diff):
        return f"  Delta ({label_a} - {label_b}): insufficient samples"
    return (
        f"  Delta ({label_a} - {label_b}): AvgR = {diff:+.4f}R | "
        f"Welch t = {tval:+.2f} | p = {pval:.4g}"
    )


def _run_window_report(
    df_win: pd.DataFrame,
    window_title: str,
    r_col: str,
    r_desc: str,
) -> List[str]:
    lines: List[str] = []
    lines.append("=" * 116)
    lines.append(f"WINDOW: {window_title}  |  TARGET: {r_col} ({r_desc})")
    lines.append(
        f"Date Range: {df_win['date'].min().date()} .. {df_win['date'].max().date()} | "
        f"N = {len(df_win):,d} trades | Symbols = {df_win['symbol'].nunique()}"
    )
    lines.append("=" * 116)

    def _st(sub: pd.DataFrame) -> dict:
        return compute_stats(sub[r_col].to_numpy(dtype=np.float64), sub["date"].to_numpy())

    # ------------------------------------------------------------------
    # 1. Above WO vs Below WO overall
    # ------------------------------------------------------------------
    lines.append("\n[1] OVERALL: ABOVE WEEKLY OPEN vs BELOW WEEKLY OPEN")
    lines.extend(_table_header("Share%"))
    n_tot = len(df_win)
    sub_all = df_win
    sub_above = df_win[df_win["above_wo"]]
    sub_below = df_win[df_win["below_wo"]]
    sub_at = df_win[df_win["at_wo"]]

    lines.append(_fmt_stats_row("ALL (Unfiltered Raw)", _st(sub_all), "100.0%"))
    lines.append(_fmt_stats_row("Above WO (level > wopen)", _st(sub_above), f"{100.0 * len(sub_above) / n_tot:5.1f}%"))
    lines.append(_fmt_stats_row("Below WO (level < wopen)", _st(sub_below), f"{100.0 * len(sub_below) / n_tot:5.1f}%"))
    if len(sub_at) > 0:
        lines.append(_fmt_stats_row("Exact At WO (level == wopen)", _st(sub_at), f"{100.0 * len(sub_at) / n_tot:5.1f}%"))
    lines.append(
        _fmt_diff_line(
            "Above WO", "Below WO",
            sub_above[r_col].to_numpy(dtype=np.float64),
            sub_below[r_col].to_numpy(dtype=np.float64),
        )
    )

    # ------------------------------------------------------------------
    # 2. 2x2 Direction x Weekly Open Matrix
    # ------------------------------------------------------------------
    lines.append("\n[2] 2x2 DIRECTION x WEEKLY OPEN MATRIX")
    lines.extend(_table_header("Share%"))
    buy_above = df_win[(df_win["direction"] == 1) & df_win["above_wo"]]
    buy_below = df_win[(df_win["direction"] == 1) & df_win["below_wo"]]
    sell_above = df_win[(df_win["direction"] == -1) & df_win["above_wo"]]
    sell_below = df_win[(df_win["direction"] == -1) & df_win["below_wo"]]

    for lbl, sub in [
        ("BUY  Above WO (Aligned)", buy_above),
        ("BUY  Below WO (Counter-WO)", buy_below),
        ("SELL Above WO (Counter-WO)", sell_above),
        ("SELL Below WO (Aligned)", sell_below),
    ]:
        lines.append(_fmt_stats_row(lbl, _st(sub), f"{100.0 * len(sub) / n_tot:5.1f}%"))
    lines.append(
        _fmt_diff_line(
            "BUY Above WO", "BUY Below WO",
            buy_above[r_col].to_numpy(dtype=np.float64),
            buy_below[r_col].to_numpy(dtype=np.float64),
        )
    )
    lines.append(
        _fmt_diff_line(
            "SELL Below WO", "SELL Above WO",
            sell_below[r_col].to_numpy(dtype=np.float64),
            sell_above[r_col].to_numpy(dtype=np.float64),
        )
    )

    # ------------------------------------------------------------------
    # 3. Aligned vs Counter-WO
    # ------------------------------------------------------------------
    lines.append("\n[3] ALIGNED (BUY Above + SELL Below) vs COUNTER-WO (BUY Below + SELL Above)")
    lines.extend(_table_header("Share%"))
    sub_aligned = df_win[df_win["wo_aligned"]]
    sub_counter = df_win[df_win["wo_counter"]]
    lines.append(_fmt_stats_row("Aligned    (With WO)", _st(sub_aligned), f"{100.0 * len(sub_aligned) / n_tot:5.1f}%"))
    lines.append(_fmt_stats_row("Counter-WO (Against WO)", _st(sub_counter), f"{100.0 * len(sub_counter) / n_tot:5.1f}%"))
    if len(sub_at) > 0:
        lines.append(_fmt_stats_row("Exact At WO (Excluded)", _st(sub_at), f"{100.0 * len(sub_at) / n_tot:5.1f}%"))
    lines.append(
        _fmt_diff_line(
            "Aligned", "Counter-WO",
            sub_aligned[r_col].to_numpy(dtype=np.float64),
            sub_counter[r_col].to_numpy(dtype=np.float64),
        )
    )

    # ------------------------------------------------------------------
    # 4. Per-Asset-Class Breakdown (Aligned vs Counter-WO)
    # ------------------------------------------------------------------
    lines.append("\n[4] PER-ASSET-CLASS BREAKDOWN: ALIGNED vs COUNTER-WO")
    lines.extend(_table_header("Delta(Al-Ct) / Welch p"))
    for ac in ASSET_ORDER:
        sub_ac = df_win[df_win["asset_class"] == ac]
        a_sub = sub_ac[sub_ac["wo_aligned"]]
        c_sub = sub_ac[sub_ac["wo_counter"]]
        diff, tval, pval = _welch_diff(
            a_sub[r_col].to_numpy(dtype=np.float64),
            c_sub[r_col].to_numpy(dtype=np.float64),
        )
        delta_s = f"{diff:+.4f}R (t={tval:+.2f}, p={pval:.3g})" if np.isfinite(diff) else "n/a"
        lines.append(_fmt_stats_row(f"{ac:<10s} | Aligned", _st(a_sub), delta_s))
        lines.append(_fmt_stats_row(f"{ac:<10s} | Counter-WO", _st(c_sub), ""))

    # ------------------------------------------------------------------
    # 5. Distance-from-WO Buckets (|dist| in ADR units)
    # ------------------------------------------------------------------
    lines.append("\n[5] DISTANCE-FROM-WO BUCKETS (|level - wopen| / ADR14): ALIGNED vs COUNTER-WO")
    lines.extend(_table_header("Delta(Al-Ct) / Welch p"))
    dist_buckets = [
        ("Near (0-0.25 ADR)", (df_win["abs_wo_dist"] > 0.0) & (df_win["abs_wo_dist"] <= 0.25)),
        ("Mid  (0.25-0.75)", (df_win["abs_wo_dist"] > 0.25) & (df_win["abs_wo_dist"] <= 0.75)),
        ("Ext  (>0.75 ADR)", df_win["abs_wo_dist"] > 0.75),
    ]
    for b_lbl, b_mask in dist_buckets:
        sub_b = df_win[b_mask]
        a_sub = sub_b[sub_b["wo_aligned"]]
        c_sub = sub_b[sub_b["wo_counter"]]
        diff, tval, pval = _welch_diff(
            a_sub[r_col].to_numpy(dtype=np.float64),
            c_sub[r_col].to_numpy(dtype=np.float64),
        )
        delta_s = f"{diff:+.4f}R (t={tval:+.2f}, p={pval:.3g})" if np.isfinite(diff) else "n/a"
        lines.append(_fmt_stats_row(f"{b_lbl:<18s} | Algn", _st(a_sub), delta_s))
        lines.append(_fmt_stats_row(f"{b_lbl:<18s} | Cntr", _st(c_sub), ""))

    # ------------------------------------------------------------------
    # 6. Day-of-Week Breakdown (Mon-Fri + Weekend Crypto)
    # ------------------------------------------------------------------
    lines.append("\n[6] DAY-OF-WEEK BREAKDOWN (Mon-Fri + Weekend Crypto): ALIGNED vs COUNTER-WO")
    lines.extend(_table_header("Delta(Al-Ct) / Welch p"))
    dow_groups = [
        ("Mon (dow=0)", df_win["dow"] == 0),
        ("Tue (dow=1)", df_win["dow"] == 1),
        ("Wed (dow=2)", df_win["dow"] == 2),
        ("Thu (dow=3)", df_win["dow"] == 3),
        ("Fri (dow=4)", df_win["dow"] == 4),
        ("Wknd Crypto (Sat/Sun)", df_win["dow"].isin([5, 6])),
    ]
    for d_lbl, d_mask in dow_groups:
        sub_d = df_win[d_mask]
        a_sub = sub_d[sub_d["wo_aligned"]]
        c_sub = sub_d[sub_d["wo_counter"]]
        diff, tval, pval = _welch_diff(
            a_sub[r_col].to_numpy(dtype=np.float64),
            c_sub[r_col].to_numpy(dtype=np.float64),
        )
        delta_s = f"{diff:+.4f}R (t={tval:+.2f}, p={pval:.3g})" if np.isfinite(diff) else "n/a"
        lines.append(_fmt_stats_row(f"{d_lbl:<16s} | Algn", _st(a_sub), delta_s))
        lines.append(_fmt_stats_row(f"{d_lbl:<16s} | Cntr", _st(c_sub), ""))

    lines.append("")
    return lines


def main() -> None:
    df_raw, _ = build_dataset(cached=True)
    df_inst = filter_institutional_universe(df_raw)

    # Strict zero-leakage filter: NEVER touch >= 2026-01-01
    holdout_ts = pd.Timestamp(C.HOLDOUT_START_DATE)
    df_dev = df_inst[df_inst["date"] < holdout_ts].copy().reset_index(drop=True)
    assert df_dev["date"].max() < holdout_ts, "Leakage guard violated: 2026 data present!"

    # Derive exact Weekly Open position from strategy.py's direction-signed `aligned_weekly_dist`
    # strategy.py lines 699-700:
    #   aligned_weekly_dist = d * (level - wopen) / adr14
    #   with_weekly_open    = 1.0 if (d * (level - wopen) > 0.0) else 0.0
    # Since d in {-1.0, +1.0} and adr14 > 0:
    #   raw_weekly_dist = d * aligned_weekly_dist = (level - wopen) / adr14
    df_dev["raw_weekly_dist"] = df_dev["direction"] * df_dev["aligned_weekly_dist"]
    df_dev["abs_wo_dist"] = df_dev["aligned_weekly_dist"].abs()
    df_dev["above_wo"] = df_dev["raw_weekly_dist"] > 0.0
    df_dev["below_wo"] = df_dev["raw_weekly_dist"] < 0.0
    df_dev["at_wo"] = df_dev["raw_weekly_dist"] == 0.0

    df_dev["wo_aligned"] = ((df_dev["direction"] == 1) & df_dev["above_wo"]) | (
        (df_dev["direction"] == -1) & df_dev["below_wo"]
    )
    df_dev["wo_counter"] = ((df_dev["direction"] == 1) & df_dev["below_wo"]) | (
        (df_dev["direction"] == -1) & df_dev["above_wo"]
    )

    # Integrity verification against strategy.py's `with_weekly_open`
    mismatch_wwo = int((df_dev["wo_aligned"] != (df_dev["with_weekly_open"] == 1.0)).sum())
    assert mismatch_wwo == 0, f"wo_aligned mismatch vs with_weekly_open: {mismatch_wwo}"
    n_nan = int(df_dev["aligned_weekly_dist"].isna().sum())
    assert n_nan == 0, f"Unexpected NaNs in aligned_weekly_dist: {n_nan}"

    df_wf = df_dev[df_dev["date"] >= pd.Timestamp("2023-01-01")].copy().reset_index(drop=True)

    header_lines = [
        "=" * 116,
        "NEON HOAGIE v1.41 — RAW (UNFILTERED) WEEKLY OPEN BREAKOUT RESEARCH",
        "=" * 116,
        f"Dataset Cache    : {C.DATASET_CACHE}",
        f"Total Raw Cache  : {len(df_raw):,d} touches (all years)",
        f"Inst. Universe   : {len(df_inst):,d} touches (07:00-19:59, opp_touched==0, spread<=0.20, gap<=0.25)",
        f"Dev 2020-2025    : {len(df_dev):,d} trades ({df_dev['date'].min().date()} .. {df_dev['date'].max().date()})  [ZERO 2026 LEAKAGE]",
        f"WF  2023-2025    : {len(df_wf):,d} trades ({df_wf['date'].min().date()} .. {df_wf['date'].max().date()})  [ZERO 2026 LEAKAGE]",
        f"Symbols Active   : {df_dev['symbol'].nunique()} / {len(C.SYMBOLS_TO_TRAIN)}",
        f"Exact At-WO Ties : Dev={int(df_dev['at_wo'].sum())} | WF={int(df_wf['at_wo'].sum())} (level == wopen)",
        "",
        "Weekly Open Definition Audit (`strategy.py` lines 142-155, 699-700):",
        "  * `wopen` = Sunday-anchored 00:00 MT5 server time H1 open (exact 0.0 match to MT5 PERIOD_W1).",
        "  * `level` = Hoagie breakout trigger (`mother_high` for BUY, `mother_low` for SELL).",
        "  * `aligned_weekly_dist = direction * (level - wopen) / adr14`  [DIRECTION-SIGNED!]",
        "  * `with_weekly_open    = 1.0 if direction * (level - wopen) > 0.0 else 0.0`",
        "  * Recovered raw WO distance: `raw_weekly_dist = direction * aligned_weekly_dist = (level - wopen) / adr14`.",
        "  * `above_wo = (raw_weekly_dist > 0)` <=> `level > wopen`; `below_wo = (raw_weekly_dist < 0)` <=> `level < wopen`.",
        "  * Verified 0 mismatches between `wo_aligned` and `(with_weekly_open == 1.0)` across all rows.",
        "",
    ]

    all_lines = list(header_lines)
    windows = [
        ("DEV 2020-2025 (Full Pre-Holdout)", df_dev),
        ("WF  2023-2025 (Walk-Forward Window)", df_wf),
    ]
    for r_col, r_desc in TARGETS:
        for w_title, w_df in windows:
            all_lines.extend(_run_window_report(w_df, w_title, r_col, r_desc))

    report_text = "\n".join(all_lines)
    os.makedirs(C.REPORT_DIR, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as fh:
        fh.write(report_text)

    print(report_text)
    print(f"\n[Saved full report to {REPORT_PATH}]")


if __name__ == "__main__":
    main()
