//+------------------------------------------------------------------+
//| Neon_Hoagie_Regression_OOS_Backtest.mq5                          |
//| Strict Unseen 2026 Out-of-Sample Strategy Tester Wrapper         |
//|                                                                  |
//| Locked to `Common\Files\NeonHoagie\oos\neon_hoagie_oos_meta.csv` |
//| (trained STRICTLY < 2026-01-01) with cutoff enforcement ON so    |
//| Strategy Tester backtests across 2026.01.01 .. Present are 100%  |
//| zero-leakage out-of-sample!                                      |
//+------------------------------------------------------------------+
#define NH_OOS_BACKTEST_BUILD
#include "Neon_Hoagie_Regression.mq5"
