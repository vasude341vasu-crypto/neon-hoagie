# Neon Hoagie Regression ML — Chief Pension Fund Multi-Asset Breakout System

**Neon Hoagie Regression ML (`v1.00`)** is an institutional end-to-end **Regression Machine Learning** research lab, purged walk-forward training pipeline, fused native ONNX exporter, and **Dynamic Hot-Reload Multi-Symbol MQL5 Expert Advisor** (`Neon_Hoagie_Regression.ex5` + `Neon_Hoagie_Regression_OOS_Backtest.ex5`) engineered to predict and trade **H1 Hoagie Breakouts** across all **37 multi-asset symbols** on `ThinkMarkets-Demo` (28 FX pairs, Gold & Silver, BTC & ETH, 4 Equity Indices, and Brent & WTI Crude).

---

## 1. Executive Summary & Chief Pension Fund Design

When price reaches the **High** or **Low** of a completed H1 Hoagie pattern (a Mother Candle followed by `2..12` consecutive strictly-inside H1 candles, matching `Hoagie_Pattern.mq5` and `hoagie.mq5`), naive trading loses severely (`-447.6R`, `PF 0.90`, `-91.3%` equity drawdown over 2023–2025).

Through three disciplined development research rounds strictly isolated to `< 2026-01-01` (keeping **all of 2026 strictly untouched** as a final holdout), we uncovered and engineered around four fundamental quantitative truths:

1. **Proper Mean-Targeting (`L2 / RMSE`) vs. Median-Targeting (`Huber`)**:
   - Because breakout payoffs are right-skewed (`-1.0R` stop vs. `+2.0R..+4.0R` trend runners), `Huber/MAE` regression shrinks toward the negative conditional *median* and systematically ranks dead late-day timeouts above real breakouts. Squared-error (`L2/RMSE`) regression is the strictly proper scoring rule for conditional expected value $\mathbb{E}[R \mid x]$ and outperformed `Huber` across every single ML family.
2. **Eliminating 23:00 EOD Truncation Distortion (`07:00–19:59` Institutional Liquidity Window)**:
   - Evaluating breakouts across midnight rollover (`00:00`, `-0.406R`) and dead late-NY hours (`20:00–22:59`, `PF 0.44–0.72`) caused models to predict time-to-EOD instead of breakout alpha. Focusing strictly on the `07:00–19:59` MT5 server liquidity window (4–16h clean EOD runway) restored 100% sign-consistent multi-year coil-and-release physics (`mother_range_adr`, `spread_risk`, `mother_vol_ratio`, `compression`, `m5_prior3_coil`, `last_inside_ratio`, `inside_bars`).
3. **4-Head Orthogonal Multi-Family Regression Ensemble (`Quad_XGB_LGB_CB_MFE`, 20 Boosters → 4 Fused ONNX Models)**:
   - Benchmarking 14 regression architectures (`Ridge`, `Huber Linear`, `LightGBM L2/Huber/Monotone`, `XGBoost L2/Huber/Monotone`, `CatBoost RMSE`, `ExtraTrees`, `MLP`, and multi-family ensembles) proved that fusing **4 genuinely orthogonal regression inductive biases** dominates every individual model on Sharpe, Calmar, and 4/4 fold consistency:
     1. **`hoagie_*_xgb_ev.onnx` (Weight `0.35`, 5-seed fused)**: Depth-wise **XGBoost Monotone L2** predicting Blended Net R (`0.50·clip(R_tp2_eod) + 0.50·clip(R_be1_lk2_eod)`).
     2. **`hoagie_*_lgb_ev.onnx` (Weight `0.25`, 5-seed fused)**: Leaf-wise **LightGBM Monotone L2** with native categorical smoothing predicting Blended Net R.
     3. **`hoagie_*_cb_ev.onnx` (Weight `0.25`, 5-seed fused)**: Symmetric Oblivious-Tree **CatBoost RMSE** predicting Blended Net R.
     4. **`hoagie_*_lgb_mfe.onnx` (Weight `0.15`, 5-seed fused)**: **LightGBM Huber MFE Regressor** predicting continuous Maximum Favorable Excursion ($\widehat{\text{MFE}}_R$; achieved **`+0.2563` Rank IC** on unseen 2026!).
   - Composite Regression Score:
     $$\text{Score}(x) = 0.35\,z(\widehat{\text{EV}}_{\text{XGB}}) + 0.25\,z(\widehat{\text{EV}}_{\text{LGB}}) + 0.25\,z(\widehat{\text{EV}}_{\text{CB}}) + 0.15\,z(\widehat{\text{MFE}}_{\text{LGB}})$$
   - **FX-Cross Spread Friction Hurdle (`+0.45` z-score)**: Wide-spread non-JPY FX crosses (`10.9%` average spread-to-range friction) must clear an extra `+0.45` hurdle while all 37 symbols remain active.
4. **Chief Pension Fund Risk & Exit Architecture**:
   - **Zero-Warmup-Drift `HOAGIE_60` Feature Engine**: 60 strictly causal, fixed-window H1/M5/D1/W1 features (`0.00e+00` warmup drift between 7-year Python and 750-bar MQL5; `0 / 37,035` ONNX decision flips = `100.0000%` exact parity!).
   - **2-Stage Asymmetric Profit Lock**: Initial SL at opposite side of Mother Candle (`1.0R`); **Stage 1 (`+1.0R`)** locks Breakeven (`+0.02R`); **Stage 2 (`+2.0R`)** locks **`+1.0R` guaranteed profit** while uncapped trend runners close at **`23:00` EOD**.
   - **Portfolio Risk Guardrails**: `0.50%` equity risk per trade, max `8` concurrent open positions, max `2` open positions per FX currency, max `3` open positions per non-FX asset class, and a `2.50%` daily drawdown circuit breaker.

---

## 2. Verified Zero-Leakage Out-of-Sample Performance (37 Symbols, Real M5 Bid/Ask Spreads)

All architecture, feature, target, session, exit, and threshold decisions were **locked strictly on `< 2026-01-01`** before unlocking **Full-Year 2026 (`2026-01-01 .. 2026-12-12`)** ONCE.

### Stage 1: 3-Year Purged Expanding Walk-Forward OOS (`2023-01-01 .. 2025-12-31`, 4/4 Positive Folds)
| Strategy (Pension Portfolio: `0.5%` risk, Max 8 open, Max 2/CCY) | Trades | Win % | Avg R | Total R | PF | Max DD (R) | Calmar | Ann. Sharpe | t-stat | Equity Ret | Max DD % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unfiltered Baseline (`BE1+Lock2+EOD`) | 9,396 | 46.6% | `-0.0476R` | `-447.6R` | `0.90` | `478.1R` | `-0.94` | `-1.47` | `-3.52` | `-91.3%` | `92.6%` |
| **Quad Reg `Top-5% Strict + FXBuf` (`BE1+Lock2+EOD`)** | 731 | **51.7%** | **`+0.1425R`** | `+104.2R` | **`1.31`** | `28.7R` | `3.63` | `+1.17` | `+2.39` | `+64.4%` | `13.6%` |
| **Quad Reg `Top-8% Champion + FXBuf` (`BE1+Lock2+EOD`, Default)** | **1,153** | **51.1%** | **`+0.1189R`** | **`+137.1R`** | **`1.26`** | **`24.4R`** | **`5.62`** | **`+1.26`** | **`+2.53`** | **`+91.4%`** | **`11.7%`** |
| **Quad Reg `Top-10% Active + FXBuf` (`BE1+Lock2+EOD`)** | 1,417 | 49.8% | `+0.1032R` | `+146.2R` | `1.22` | `31.5R` | `4.65` | `+1.14` | `+2.41` | `+98.5%` | `14.7%` |
| **Quad Reg `Top-8% Champion + FXBuf` (`BE1+2.5R TP+EOD`)** | 1,153 | 51.1% | `+0.1094R` | `+126.1R` | `1.24` | `30.6R` | `4.12` | **`+1.45`** | **`+2.83`** | `+83.3%` | `14.4%` |

Fold-by-fold (`Top-8% Champion + FXBuf`, `BE1+Lock2+EOD`):
- `F1 (2023-01 .. 2023-09)`: `236 trades`, `+6.0R`, `PF 1.06`
- `F2 (2023-10 .. 2024-06)`: `318 trades`, `+45.9R`, `PF 1.29`, `Sharpe +1.35`
- `F3 (2024-07 .. 2025-03)`: `332 trades`, `+70.8R`, `PF 1.49`, `Sharpe +2.41`
- `F4 (2025-04 .. 2025-12)`: `267 trades`, `+14.3R`, `PF 1.12`, `Sharpe +0.65`

### Stage 2: Strictly Untouched Final Full-Year 2026 Holdout (`2026-01-01 .. 2026-12-12`)
| Strategy (Trained Strictly `< 2026-01-01`) | Trades | Win % | Avg R | Total R | PF | Max DD (R) | Calmar | Ann. Sharpe | Equity Ret | Max DD % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unfiltered Baseline (`BE1+Lock2+EOD`) | 2,981 | 49.1% | `+0.0224R` | `+66.7R` | `1.05` | `44.5R` | `1.50` | `+0.51` | `+30.7%` | `21.7%` |
| **Quad Reg `Top-5% Strict + FXBuf` (`BE1+Lock2+EOD`)** | 219 | **52.0%** | `+0.0639R` | `+14.0R` | **`1.15`** | `16.4R` | `0.85` | `+0.62` | `+6.7%` | **`7.9%`** |
| **Quad Reg `Top-8% Champion + FXBuf` (`BE1+Lock2+EOD`, Default)** | **348** | **49.1%** | **`+0.0713R`** | **`+24.8R`** | **`1.15`** | **`16.0R`** | **`1.55`** | `+0.57` | **`+12.1%`** | **`7.7%`** |
| **Quad Reg `Top-10% Active + FXBuf` (`BE1+Lock2+EOD`)** | 437 | 49.7% | `+0.0586R` | `+25.6R` | `1.13` | `16.9R` | `1.51` | `+0.49` | `+12.4%` | `8.1%` |
| **Quad Reg `Top-8% Champion + FXBuf` (`BE1+Lock2+3R TP`)** | 348 | 49.1% | `+0.0680R` | `+23.6R` | `1.15` | `16.4R` | `1.44` | **`+0.74`** | `+11.7%` | `8.4%` |

- **2026 Monthly Consistency**: **`8 / 12` positive months (`66.7%`)**; **Max Equity Drawdown cut nearly 3×** (`21.7%` → **`7.7%`**) with **3.2× higher expectancy per trade** (`+0.0224R` → **`+0.0713R`**).
- **Combined 4-Year Strictly OOS (`2023-01 .. 2026-12`)**: **`1,501` trades**, **`+161.9R` (`+0.1079R/trade`)**, **`+114.6%` compounded return**, **`11.7%` Max DD**, **5/5 positive consecutive OOS periods**.

---

## 3. Quick Start — MetaTrader 5 Live Trading & Zero-Leakage 2026 Backtesting

### Live / Demo Forward Trading (All 37 Symbols from ONE Chart)
1. Open MetaTrader 5 (`ThinkMarkets-Demo`), press `Ctrl+N` (**Navigator**) → right-click **Expert Advisors** → **Refresh**.
2. Expand **`neon hoagie`** and drag **`Neon_Hoagie_Regression`** onto **any single M5 or H1 chart** (e.g., `EURUSD` H1).
3. Tick **Allow Algo Trading** and ensure the toolbar **Algo Trading** button is green.
4. Check the **Experts** tab for confirmation of all 4 fused ONNX heads:
   `[ONNX Self-Test PASS] Build=LIVE_PRODUCTION | Source=COMMON\NeonHoagie\neon_hoagie_meta.csv | Syms=37 | Score=... (diff=0.00e+00)`

### Strictly Unseen 2026 Out-of-Sample Strategy Tester Backtest (`2026.01.01 .. Present`)
1. Press `Ctrl+R` (**Strategy Tester**) → **Single**.
2. Expert: **`neon hoagie\Neon_Hoagie_Regression_OOS_Backtest.ex5`** (locked to `Common\Files\NeonHoagie\oos\`, trained strictly `< 2026-01-01`).
3. Symbol: `EURUSD` (or `BTCUSD` for weekend ticks), Timeframe: `M5`, Dates: **`2026.01.01`** to **`2026.12.12`**, Modeling: `1 minute OHLC` or `Every tick based on real ticks`.
4. Keep `InpSymbolScope = SCOPE_ALL_SYMBOLS` and click **Start**.

### Zero-Recompilation Retraining (Live Hot-Reload)
Simply double-click **`1_train.bat`** (or run `python run_pipeline.py`). Running EAs detect the updated `trained_at` timestamp in `Common\Files\NeonHoagie\neon_hoagie_meta.csv` within 60 seconds, pass `[ONNX Self-Test PASS]` in staging, and hot-swap all 4 ONNX models with zero downtime and zero `.mq5` recompilation.

---

## 4. Project File Map
- `.env` / `.env.example` / `.gitignore` — Secure MT5 credentials & terminal path (gitignored).
- `config.py` — 37 symbols, asset-class & currency maps, psychological scales, risk parameters, purged split dates.
- `mt5_utils.py` — MT5 connection, multi-broker symbol resolver, 7-year H1 + M5 history downloader.
- `strategy.py` — Exact H1 Hoagie detector (`Hoagie_Pattern.mq5` / `hoagie.mq5`), `HOAGIE_60` fixed-window causal features, conservative Bid/Ask M5 multi-exit simulator, and Pension-Fund portfolio simulator.
- `research_benchmark.py`, `research_round2.py`, `research_round3.py` — Reproducible `< 2026-01-01` development research scripts (`reports/research_*_report.txt`).
- `train.py` — Stage 1 (3-yr WF OOS), Stage 2 (unseen 2026 OOS build `models/oos_*`), Stage 3 (full-history live build `models/prod_*`).
- `to_onnx.py` — Fuses 20 boosters into 4 single-node `TreeEnsembleRegressor` ONNX models per bundle (`0 / 37,035` flips = `100.0000%` parity), atomically deploys to `Common\Files\NeonHoagie\` & `MQL5\Files\NeonHoagie\`.
- `Neon_Hoagie_Regression.mq5` / `.ex5` — Standalone Dynamic Hot-Reload 37-Symbol Live EA (`v1.00`).
- `Neon_Hoagie_Regression_OOS_Backtest.mq5` / `.ex5` — Strict 2026 OOS Strategy Tester EA (`v1.00`).
- `neon_hoagie_meta.mqh` — Lightweight path constants header.
- `compare_parity.py` — Zero-warmup-drift window parity & live MQL5 dump parity auditor.
- `run_pipeline.py`, `1_train.bat`, `2_convert_to_onnx.bat`, `requirements.txt` — One-command CLI and Windows launchers.
