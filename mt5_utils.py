"""
MetaTrader 5 connection, multi-broker symbol resolution, and clean H1 + M5 history downloader.
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timedelta
from typing import Dict, Optional, Tuple

import MetaTrader5 as mt5
import pandas as pd

import config as C

TF_MAP = {
    "M1": mt5.TIMEFRAME_M1,
    "M5": mt5.TIMEFRAME_M5,
    "M15": mt5.TIMEFRAME_M15,
    "M30": mt5.TIMEFRAME_M30,
    "H1": mt5.TIMEFRAME_H1,
    "D1": mt5.TIMEFRAME_D1,
    "W1": mt5.TIMEFRAME_W1,
}

ALIASES = {
    "XAUUSD": ["GOLD"],
    "XAGUSD": ["SILVER"],
    "GER40": ["DE40", "DAX40", "DEU40", "GERMANY40", "GER40CASH", "DE40CASH", "GER30", "DE30", "DAX"],
    "US30": ["DJ30", "WS30", "DOW30", "USA30", "DJI30", "US30CASH", "DJ30CASH", "WALLST30", "DJI"],
    "SPX500": ["US500", "SP500", "USA500", "US500CASH", "SPX500CASH", "ES500", "SPX"],
    "NAS100": ["USTEC", "US100", "NDX100", "USA100", "TECH100", "USTECH", "NASDAQ100", "NAS100CASH", "NDX"],
    "WTI": ["USOIL", "XTIUSD", "WTIUSD", "USOUSD", "USCRUDE", "CRUDEOIL", "USOILCASH", "WTICASH", "CL"],
    "BRENT": ["UKOIL", "XBRUSD", "BRENTUSD", "UKOUSD", "UKBRENT", "BRENTCRUDE", "UKOILCASH", "BRENTCASH", "BRN"],
    "BTCUSD": ["BTCUSDT", "BITCOIN"],
    "ETHUSD": ["ETHUSDT", "ETHEREUM"],
}


def connect():
    """Initialize MT5 terminal and authenticate using .env credentials."""
    if C.MT5_TERMINAL_PATH:
        ok = mt5.initialize(
            path=C.MT5_TERMINAL_PATH,
            login=C.MT5_LOGIN or None,
            password=C.MT5_PASSWORD or None,
            server=C.MT5_SERVER or None,
        )
    else:
        ok = mt5.initialize()
    if not ok:
        raise SystemExit(f"MT5 initialize failed: {mt5.last_error()}")
    acc = mt5.account_info()
    if C.MT5_LOGIN and (acc is None or acc.login != C.MT5_LOGIN):
        if not mt5.login(C.MT5_LOGIN, password=C.MT5_PASSWORD, server=C.MT5_SERVER):
            raise SystemExit(f"MT5 login failed: {mt5.last_error()}")
        acc = mt5.account_info()
    if acc is None:
        raise SystemExit("MT5 not logged in. Populate .env with MT5_LOGIN/MT5_PASSWORD/MT5_SERVER.")
    print(f"Connected MT5: {acc.login} @ {acc.server} | balance={acc.balance:,.2f} {acc.currency}")
    return acc


def _strip_sep(s: str) -> str:
    return "".join(ch for ch in s.upper() if ch.isalnum())


def resolve_symbol(base: str, all_syms=None, used=None) -> Optional[str]:
    used = used or set()
    if all_syms is None:
        all_syms = list(mt5.symbols_get() or [])
    all_names = [s.name for s in all_syms]
    trade_ok = {s.name: (s.trade_mode != mt5.SYMBOL_TRADE_MODE_DISABLED) for s in all_syms}
    avail = [n for n in all_names if n not in used]
    upper = {n.upper(): n for n in avail}
    clean_map: Dict[str, list] = {}
    for n in avail:
        clean_map.setdefault(_strip_sep(n), []).append(n)

    cands = [C.SYMBOL_OVERRIDES[base.upper()]] if base.upper() in C.SYMBOL_OVERRIDES else ([base] + ALIASES.get(base, []))
    for c in cands:
        cu = c.upper()
        if cu in upper and trade_ok.get(upper[cu], True):
            return upper[cu]
        cl = _strip_sep(cu)
        if cl in clean_map:
            hits = sorted(clean_map[cl], key=lambda x: (not trade_ok.get(x, True), len(x)))
            return hits[0]

    delims = set("._-+# ")
    best_sym, best_score = None, 0
    for idx, c in enumerate(cands):
        cu = c.upper()
        clen = len(cu)
        prio = max(0, 15 - idx)
        for n in avail:
            nu = n.upper().lstrip("#._-+ ")
            sc = 0
            if nu.startswith(cu) and len(nu) > clen:
                extra = len(nu) - clen
                if nu[clen] in delims and extra <= 8:
                    sc = 850 + prio - extra
                elif clen >= 4 and extra <= 4:
                    sc = 780 + prio - extra * 5
            if sc > 0:
                if "CASH" in nu or "SPOT" in nu:
                    sc += 30
                if not trade_ok.get(n, True):
                    sc -= 300
                if sc > best_score:
                    best_score, best_sym = sc, n
    return best_sym if best_score >= 200 else None


def resolve_all(bases) -> Dict[str, str]:
    all_syms = list(mt5.symbols_get() or [])
    out: Dict[str, str] = {}
    used = set()
    for b in bases:
        s = resolve_symbol(b, all_syms, used)
        if s is None:
            print(f"  [skip] {b}: not found on broker")
            continue
        if not mt5.symbol_select(s, True):
            print(f"  [skip] {b}: failed to select {s}")
            continue
        out[b] = s
        used.add(s)
        if s != b:
            print(f"  [map]  {b:8s} -> {s}")
    return out


def rates_to_df(rates) -> Optional[pd.DataFrame]:
    if rates is None or len(rates) == 0:
        return None
    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    df = df.set_index("time")[["open", "high", "low", "close", "tick_volume", "spread"]]
    return df[~df.index.duplicated()].sort_index()


def fetch_range(symbol: str, start: datetime, end: datetime, tf: str) -> Optional[pd.DataFrame]:
    r_full = mt5.copy_rates_range(symbol, TF_MAP[tf], start, end)
    if r_full is not None and len(r_full) > 0:
        df = rates_to_df(r_full)
        if df is not None and (df.index[0] - pd.Timestamp(start)).days <= 120:
            return df

    step_days = 180 if tf == "H1" else 90
    parts, cur = [], start
    while cur < end:
        nxt = min(cur + timedelta(days=step_days), end)
        r = None
        for _ in range(3):
            r = mt5.copy_rates_range(symbol, TF_MAP[tf], cur, nxt)
            if r is not None:
                break
            time.sleep(0.2)
        part = rates_to_df(r)
        if part is not None:
            parts.append(part)
        cur = nxt
    if not parts:
        return None
    df = pd.concat(parts)
    return df[~df.index.duplicated()].sort_index()


def download_all_history(refresh: bool = False) -> Tuple[Dict[str, str], Dict[str, dict]]:
    """
    Download and locally cache H1 + M5 history (2019-10 -> present) for all 37 symbols.
    Returns (sym_map, specs) where specs[sym] = {broker, point, digits, spread_now}.
    """
    t0 = time.time()
    connect()
    try:
        sym_map = resolve_all(C.SYMBOLS_TO_TRAIN)
        specs: Dict[str, dict] = {}
        if os.path.exists(C.POINTS_FILE):
            with open(C.POINTS_FILE, "r", encoding="utf-8") as fh:
                specs = json.load(fh)

        end = datetime.now() + timedelta(days=2)
        start_h1 = C.DATA_START_DATE
        start_m5 = datetime(2019, 12, 25)

        for idx, (base, broker) in enumerate(sym_map.items(), 1):
            info = mt5.symbol_info(broker)
            if info is None:
                print(f"  [WARN] [{idx:2d}/{len(sym_map)}] {base:7s} ({broker}): symbol_info() returned None, skipping", flush=True)
                continue
            specs[base] = {
                "broker": broker,
                "point": float(info.point),
                "digits": int(info.digits),
                "spread_now": int(info.spread),
                "tick_value": float(info.trade_tick_value),
                "tick_size": float(info.trade_tick_size),
                "vol_min": float(info.volume_min),
                "vol_step": float(info.volume_step),
            }

            h1_path = os.path.join(C.DATA_DIR, f"{base}_H1.pkl")
            m5_path = os.path.join(C.DATA_DIR, f"{base}_M5.pkl")

            need_h1 = refresh or not os.path.exists(h1_path)
            need_m5 = refresh or not os.path.exists(m5_path)

            if need_h1:
                df_h1 = fetch_range(broker, start_h1, end, "H1")
                if df_h1 is not None and len(df_h1) > 1000:
                    df_h1.to_pickle(h1_path)
                else:
                    print(f"  [WARN] {base}: H1 refresh returned insufficient bars ({0 if df_h1 is None else len(df_h1)})", flush=True)
                    if os.path.exists(h1_path):
                        df_h1 = pd.read_pickle(h1_path)
            else:
                df_h1 = pd.read_pickle(h1_path)

            if need_m5:
                df_m5 = fetch_range(broker, start_m5, end, "M5")
                if df_m5 is not None and len(df_m5) > 10000:
                    df_m5.to_pickle(m5_path)
                else:
                    print(f"  [WARN] {base}: M5 refresh returned insufficient bars ({0 if df_m5 is None else len(df_m5)})", flush=True)
                    if os.path.exists(m5_path):
                        df_m5 = pd.read_pickle(m5_path)
            else:
                df_m5 = pd.read_pickle(m5_path)

            h1_n = len(df_h1) if df_h1 is not None else 0
            m5_n = len(df_m5) if df_m5 is not None else 0
            h1_rng = f"{df_h1.index[0]:%Y-%m-%d}..{df_h1.index[-1]:%Y-%m-%d}" if h1_n else "NONE"
            m5_rng = f"{df_m5.index[0]:%Y-%m-%d}..{df_m5.index[-1]:%Y-%m-%d}" if m5_n else "NONE"
            print(f"  [{idx:2d}/{len(sym_map)}] {base:7s} | H1={h1_n:6,d} ({h1_rng}) | M5={m5_n:7,d} ({m5_rng})", flush=True)

        with open(C.POINTS_FILE, "w", encoding="utf-8") as fh:
            json.dump(specs, fh, indent=2)
        print(f"History cache ready in {time.time() - t0:.1f}s ({len(sym_map)} symbols).")
        return sym_map, specs
    finally:
        mt5.shutdown()


def get_mt5_files_dirs() -> Tuple[Optional[str], Optional[str]]:
    """Resolve MQL5\\Files\\<ONNX_FOLDER> and Common\\Files\\<ONNX_FOLDER>."""
    mql5_dir = None
    common_dir = None
    # Relative path from MQL5\Experts\<project> -> MQL5\Files
    rel_mql5 = os.path.abspath(os.path.join(C.BASE_DIR, "..", "..", "Files"))
    if os.path.isdir(rel_mql5):
        mql5_dir = os.path.join(rel_mql5, C.ONNX_FOLDER)
    appdata = os.environ.get("APPDATA", "")
    if appdata:
        rel_common = os.path.join(appdata, "MetaQuotes", "Terminal", "Common", "Files")
        if os.path.isdir(rel_common):
            common_dir = os.path.join(rel_common, C.ONNX_FOLDER)
    return mql5_dir, common_dir


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="Force re-download all H1 + M5 files from MT5")
    args = ap.parse_args()
    download_all_history(refresh=args.refresh)
