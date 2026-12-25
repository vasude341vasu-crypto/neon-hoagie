"""
Neon Hoagie Regression ML — Central Configuration (`config.py`).

Chief Pension Fund Multi-Asset Hoagie Breakout Regression Pipeline.
Credentials are loaded strictly from `.env` (never hardcoded).
"""
from __future__ import annotations

import os
from datetime import datetime
from typing import Dict, List

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
REPORT_DIR = os.path.join(BASE_DIR, "reports")
LOG_DIR = os.path.join(BASE_DIR, "logs")

for _d in (DATA_DIR, MODEL_DIR, REPORT_DIR, LOG_DIR):
    os.makedirs(_d, exist_ok=True)


def _load_dotenv(path: str) -> None:
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
                v = v[1:-1]
            if k and k not in os.environ:
                os.environ[k] = v


_load_dotenv(os.path.join(BASE_DIR, ".env"))

MT5_LOGIN: int = int(os.environ.get("MT5_LOGIN", "0") or 0)
MT5_PASSWORD: str = os.environ.get("MT5_PASSWORD", "")
MT5_SERVER: str = os.environ.get("MT5_SERVER", "")
MT5_TERMINAL_PATH: str = os.environ.get("MT5_TERMINAL_PATH", "")
TRAIN_END_DATE_ENV: str = os.environ.get("TRAIN_END_DATE", "").strip()

# Exact 37-symbol institutional multi-asset universe
SYMBOLS_TO_TRAIN: List[str] = [
    "XAUUSD", "EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", "NZDUSD", "USDCAD",
    "EURCHF", "GBPCHF", "NZDCHF", "AUDCHF", "AUDCAD", "EURCAD", "GBPCAD", "NZDCAD",
    "EURGBP", "EURAUD", "EURNZD", "GBPAUD", "GBPNZD", "CADCHF", "XAGUSD",
    "EURJPY", "GBPJPY", "AUDJPY", "NZDJPY", "CADJPY", "CHFJPY", "BTCUSD",
    "ETHUSD", "BRENT", "GER40", "US30", "SPX500", "NAS100", "WTI",
]

SYMBOL_OVERRIDES: Dict[str, str] = {}

ASSET_CLASS: Dict[str, str] = {
    # FX Majors
    "EURUSD": "fx_major", "GBPUSD": "fx_major", "USDJPY": "fx_major",
    "USDCHF": "fx_major", "AUDUSD": "fx_major", "NZDUSD": "fx_major", "USDCAD": "fx_major",
    # FX Crosses (non-JPY)
    "EURCHF": "fx_cross", "GBPCHF": "fx_cross", "NZDCHF": "fx_cross", "AUDCHF": "fx_cross",
    "AUDCAD": "fx_cross", "EURCAD": "fx_cross", "GBPCAD": "fx_cross", "NZDCAD": "fx_cross",
    "EURGBP": "fx_cross", "EURAUD": "fx_cross", "EURNZD": "fx_cross",
    "GBPAUD": "fx_cross", "GBPNZD": "fx_cross", "CADCHF": "fx_cross",
    # FX JPY Crosses
    "EURJPY": "fx_jpy", "GBPJPY": "fx_jpy", "AUDJPY": "fx_jpy",
    "NZDJPY": "fx_jpy", "CADJPY": "fx_jpy", "CHFJPY": "fx_jpy",
    # Precious Metals
    "XAUUSD": "metal", "XAGUSD": "metal",
    # Crypto
    "BTCUSD": "crypto", "ETHUSD": "crypto",
    # Energy
    "BRENT": "energy", "WTI": "energy",
    # Equity Indices
    "GER40": "index", "US30": "index", "SPX500": "index", "NAS100": "index",
}

ASSET_CODES: List[str] = [
    "fx_major", "fx_cross", "fx_jpy", "metal", "crypto", "energy", "index"
]

# Psychological round-number scale per asset (used for round-number obstacle distance)
PSY_SCALE: Dict[str, float] = {
    "US30": 500.0, "NAS100": 500.0, "SPX500": 100.0, "GER40": 100.0,
    "XAUUSD": 50.0, "XAGUSD": 1.0, "WTI": 1.0, "BRENT": 1.0,
    "BTCUSD": 1000.0, "ETHUSD": 100.0,
}

# Fallback spread in points ONLY when historical MT5 bar spread == 0
FALLBACK_SPREAD_PTS: Dict[str, float] = {
    "XAUUSD": 30.0, "XAGUSD": 40.0,
    "BTCUSD": 1800.0, "ETHUSD": 150.0,
    "BRENT": 30.0, "WTI": 30.0,
    "GER40": 200.0, "US30": 300.0, "SPX500": 40.0, "NAS100": 180.0,
}

# History window: Clean post-2020 M5 + H1 feed (avoids 2015-2018 ThinkMarkets 00:00 rollover corruption)
DATA_START_DATE = datetime(2019, 10, 1)  # 3-month warmup before 2020-01-01
SAMPLE_START_DATE = "2020-01-01"

# Hoagie pattern specification (matching Hoagie_Pattern.mq5 & hoagie.mq5)
PATTERN_TF = "H1"
EXEC_TF = "M5"
MIN_INSIDE_BARS = 2
MAX_LOOKBACK_BARS = 12
STRICT_INSIDE = True

# Execution & Pension-Fund Risk Parameters
CLOSE_HOUR_EOD = 23          # 23:00 MT5 Server Time EOD exit
MAX_SPREAD_TO_RISK = 0.20    # Skip if spread > 20% of initial stop distance
MAX_GAP_CHASE_RATIO = 0.25   # Skip if opening gap chases > 25% of mother range beyond trigger
BE_BUFFER_R = 0.02           # Breakeven stop lock buffer (+0.02R)

# Pension-Fund Portfolio Constraints
RISK_PER_TRADE_PCT = 0.50    # Conservative 0.5% equity risk per trade
MAX_OPEN_TRADES = 8          # Hard portfolio concurrency cap
MAX_PER_CURRENCY = 2         # Max simultaneous exposure to any single FX currency
MAX_PER_ASSET_CLASS = 3      # Max simultaneous exposure to any non-FX asset class
MAX_DAILY_LOSS_PCT = 2.50    # Daily equity circuit breaker

# ONNX Deployment Folder (under Common\Files\ and MQL5\Files\)
ONNX_FOLDER = "NeonHoagie"
META_FILE = os.path.join(MODEL_DIR, "model_meta.json")
POINTS_FILE = os.path.join(DATA_DIR, "symbol_specs.json")
DATASET_CACHE = os.path.join(DATA_DIR, "hoagie_setups_v1.pkl")

# Strict Temporal Split Boundaries (ZERO LEAKAGE)
# Stage 1: 4-Fold Purged Expanding Walk-Forward OOS spans 3 FULL YEARS (2023-01-01 .. 2025-12-31)
# Stage 2: Strictly Untouched Final Holdout spans ALL OF 2026 (2026-01-01 .. latest 2026-12-11)
HOLDOUT_START_DATE = "2026-01-01"
PURGE_DAYS = 2

WF_FOLDS = [
    # (name,          train_end,    val_start,    val_end,      oos_start,    oos_end)
    ("F1_2023_Q1Q3", "2022-06-28", "2022-07-01", "2022-12-29", "2023-01-01", "2023-09-30"),
    ("F2_23Q4_24Q2", "2023-03-29", "2023-04-01", "2023-09-28", "2023-10-01", "2024-06-30"),
    ("F3_24Q3_25Q1", "2023-12-29", "2024-01-01", "2024-06-28", "2024-07-01", "2025-03-31"),
    ("F4_2025_Q2Q4", "2024-09-28", "2024-10-01", "2025-03-29", "2025-04-01", "2025-12-31"),
]


def asset_class(symbol: str) -> str:
    return ASSET_CLASS.get(symbol, "fx_cross")


def is_fx(symbol: str) -> bool:
    return asset_class(symbol).startswith("fx_")


def currencies_of(symbol: str) -> List[str]:
    if is_fx(symbol) and len(symbol) == 6:
        return [symbol[:3], symbol[3:]]
    return []


def psy_scale_for(symbol: str, price: float) -> float:
    if symbol in PSY_SCALE:
        return PSY_SCALE[symbol]
    if price > 20.0:
        return 1.0    # JPY pairs (100 pips = 1.00)
    return 0.01       # Non-JPY FX pairs (100 pips = 0.0100)


def fallback_spread_pts(symbol: str) -> float:
    if symbol in FALLBACK_SPREAD_PTS:
        return FALLBACK_SPREAD_PTS[symbol]
    ac = asset_class(symbol)
    if ac == "fx_major":
        return 15.0
    if ac == "fx_jpy":
        return 25.0
    return 25.0
