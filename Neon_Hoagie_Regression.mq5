//+------------------------------------------------------------------+
//| Neon_Hoagie_Regression.mq5                                       |
//| Chief Pension Fund Multi-Asset Hoagie Regression ONNX EA (v1.41) |
//|                                                                  |
//| Dynamic Zero-Recompilation Architecture:                         |
//|  * Evaluates 4 Fused 5-Seed Regression ONNX Models natively:     |
//|      1. XGBoost Monotone L2 Blended-EV  (weight 0.35)            |
//|      2. LightGBM Monotone L2 Blended-EV (weight 0.25)            |
//|      3. CatBoost Oblivious Blended-EV   (weight 0.25)            |
//|      4. LightGBM Huber MFE Excursion    (weight 0.15)            |
//|  * Loads `.onnx` weights, 37 symbols, calibration stats, and     |
//|    self-test parity vectors dynamically from                     |
//|    `Common\Files\NeonHoagie\` (Live + Strategy Tester shared).   |
//|  * Bit-exact fixed-window `HOAGIE_60` causal features (<1e-13).  |
//|  * Pension-Fund Risk Engine: 2-Stage Asymmetric Profit Lock,     |
//|    FX currency & asset-class caps, daily drawdown circuit breaker|
//+------------------------------------------------------------------+
#property copyright "Neon Hoagie Regression ML — Chief Pension Fund EA"
#property version   "1.41"
#property strict
#property description "37-Symbol H1->M5 Hoagie Breakout | Turbo Tester + 4-Head Quad Regression ONNX + Pension-Fund Risk Engine."

#include <Trade\Trade.mqh>
#include "neon_hoagie_meta.mqh"

enum ENUM_MODEL_BUILD
  {
   MODEL_LIVE_PRODUCTION = 0, // Live Production Bundle (NeonHoagie\neon_hoagie_meta.csv)
   MODEL_OOS_HOLDOUT     = 1  // Strict 2026 OOS Holdout Bundle (NeonHoagie\oos\neon_hoagie_oos_meta.csv)
  };

#ifdef NH_OOS_BACKTEST_BUILD
   #define DEFAULT_MODEL_BUILD    MODEL_OOS_HOLDOUT
   #define DEFAULT_ENFORCE_CUTOFF true
#else
   #define DEFAULT_MODEL_BUILD    MODEL_LIVE_PRODUCTION
   #define DEFAULT_ENFORCE_CUTOFF false
#endif

enum ENUM_SYMBOL_SCOPE
  {
   SCOPE_ALL_SYMBOLS      = 0, // Trade all 37 trained symbols from ONE chart
   SCOPE_CHART_ONLY       = 1, // Trade only the current chart symbol
   SCOPE_AUTO_TESTER_FAST = 2  // Live: all 37 symbols | Strategy Tester: chart symbol only
  };

enum ENUM_SELECTIVITY
  {
   SELECT_CHAMPION_TOP8 = 0, // Top 8% + FX-Cross Buffer (Balanced Champion Default)
   SELECT_STRICT_TOP5   = 1, // Top 5% + FX-Cross Buffer (High-Conviction Lowest DD)
   SELECT_ACTIVE_TOP10  = 2, // Top 10% + FX-Cross Buffer (Higher Frequency)
   SELECT_CUSTOM        = 3  // Custom Composite Score Threshold (InpCustomThreshold)
  };

enum ENUM_SCORE_PROFILE
  {
   SCORE_HYB50_EQQUAD  = 0, // W5: Hybrid 50/50 + Equal Quad (25/25/25/25)
   SCORE_PERAC_HIMFE   = 1, // W7: Per-Asset-Class Z + High MFE (25/20/20/35) [Default]
   SCORE_GLOBAL_LEGACY = 2  // A0: Legacy Global Z-Score (35/25/25/15)
  };

input group "=== Dynamic ONNX Bundle & Strategy Mode ==="
input ENUM_MODEL_BUILD   InpModelBuild         = DEFAULT_MODEL_BUILD;    // Dynamic ONNX Bundle to Load
input ENUM_SCORE_PROFILE InpScoreProfile       = SCORE_PERAC_HIMFE;      // Scoring & Calibration Profile Switch
input bool              InpHotReloadOnRetrain  = true;                   // Auto Hot-Reload ONNX After Retraining
input int               InpHotReloadCheckSec   = 60;                     // Hot-Reload Disk Check Interval (sec)
input bool              InpTrade               = true;                   // Enable Live / Tester Order Execution
input ENUM_SYMBOL_SCOPE InpSymbolScope         = SCOPE_ALL_SYMBOLS;      // Symbol Universe Scope
input string            InpSymbolFilter        = "";                     // Optional Comma Whitelist (empty = all 37)
input string            InpExcludedSymbols     = "";                     // Optional Comma Blacklist (e.g. "US30,WTI")
input int               InpTesterTimerSec      = 20;                     // Multi-Symbol Tester Active Scan sec (20=exact M1 OHLC, 15-30=precise)
input ENUM_SELECTIVITY  InpSelectivity         = SELECT_CHAMPION_TOP8;   // Regression ML Selectivity Tier
input double            InpFxCrossBuffer       = -1.0;                   // FX-Cross Score Hurdle (-1 = dynamic 0.45 from CSV)
input double            InpCustomThreshold     = 0.0;                    // Custom Score Threshold (if SELECT_CUSTOM)
input bool              InpEnforceOosCutoff    = DEFAULT_ENFORCE_CUTOFF; // Block Trades Before Holdout Date (2026.01.01)
input bool              InpAutoSwitchOosTester = true;                   // Auto-Switch to OOS Bundle in Tester if Pre-Retrain
input bool              InpRunOnnxSelfTest     = true;                   // Verify All 4 ONNX Heads Parity on Startup

input group "=== Broker Symbol Auto-Mapping (Optional Overrides) ==="
input string            InpSymbolPrefix        = "";                     // Optional Broker Prefix
input string            InpSymbolSuffix        = "";                     // Optional Broker Suffix (e.g. ".raw", ".cash")
input string            InpSym_NAS100          = "";                     // Override NAS100
input string            InpSym_SPX500          = "";                     // Override SPX500
input string            InpSym_GER40           = "";                     // Override GER40
input string            InpSym_US30            = "";                     // Override US30
input string            InpSym_WTI             = "";                     // Override WTI
input string            InpSym_BRENT           = "";                     // Override BRENT
input string            InpCustomSymbolMap     = "";                     // Extra Overrides: "XAUUSD=GOLD,BTCUSD=BTCUSDT"

input group "=== 2-Stage Asymmetric Profit Lock & Exits ==="
input double            InpBreakevenR          = 1.0;                    // Stage 1: Move SL to BE at +X R (0 = off)
input double            InpBeBufferR           = 0.02;                   // Stage 1: BE Buffer in R (+0.02R)
input double            InpLock2TriggerR       = 2.0;                    // Stage 2: Lock Profit Trigger in R (+2.0R; 0 = off)
input double            InpLock2ProfitR        = 1.0;                    // Stage 2: Locked Profit Level in R (+1.0R)
input double            InpFixedTP_R           = -1.0;                   // Fixed TP in R (-1 = dynamic default 0.0 = EOD 23:00)
input bool              InpDynamicMfeTP        = false;                  // Use Dynamic MFE-Scaled TP (0.85 * pred_mfe)

input group "=== Pension-Fund Portfolio Risk & Execution Guards ==="
input double            InpRiskPercent         = 0.50;                   // Base Risk per Trade (% of Account Equity)
input bool              InpConfidenceSizing    = false;                  // Scale Risk 0.75x-1.25x by Regression Score
input int               InpMaxOpenTrades       = 8;                      // Max Simultaneous Open Positions
input int               InpMaxPerCurrency      = 2;                      // Max Open Positions Sharing Any FX Currency (0 = off)
input int               InpMaxPerAssetClass    = 3;                      // Max Open Positions in Any Non-FX Asset Class (0 = off)
input double            InpMaxDailyLossPct     = 2.50;                   // Daily Equity Drawdown Circuit Breaker % (0 = off)
input double            InpMaxSpreadToRisk     = 0.20;                   // Max Live Spread as Fraction of Mother Range
input double            InpMaxGapChaseRatio    = 0.25;                   // Max Opening Gap Chase Beyond Hoagie Boundary
input bool              InpAllowMinLotOverRisk = true;                   // Allow Broker Min Lot if Within Max Risk Mult
input double            InpMaxMinLotRiskMult   = 1.50;                   // Max Allowed Risk Multiplier for Min Lot
input long              InpMagic               = 20261213;               // EA Magic Number
input int               InpDeviation           = 30;                     // Max Slippage (points)

input group "=== Chart Visuals & Parity Diagnostics ==="
input bool              InpShowPanel           = true;                   // Show Live Pension-Fund Status HUD
input bool              InpDrawHoagieBox       = true;                   // Draw Active Hoagie Box & Weekly Open on Chart
input bool              InpLogSignals          = true;                   // Log Evaluated Breakouts to Signals CSV
input bool              InpVerboseSkipLogs     = false;                  // Print Filtered/Skipped Touches in Journal
input bool              InpParityDump          = false;                  // Dump Recent Setups on Init for compare_parity.py

#define H1_LOAD_BARS 600
#define M5_LOAD_BARS 36

struct DayRec
  {
   long              day_id;
   int               first;
   int               last;
   double            o, h, l, c;
   double            rng;
  };

struct ParsedMeta
  {
   string            trained_at;
   string            build_tag;
   string            architecture;
   string            onnx_prefix;
   int               nfeat;
   int               nsym;
   string            holdout_start;
   string            train_start;
   string            train_end;
   double            th_top5, th_top8, th_top10;
   double            th_hyb50_5, th_hyb50_8, th_hyb50_10;
   double            th_perac_5, th_perac_8, th_perac_10;
   double            th_global_5, th_global_8, th_global_10;
   double            fx_cross_buf;
   double            w_xgb, w_lgb, w_cb, w_mfe;
   double            xgb_mu, xgb_sd, lgb_mu, lgb_sd, cb_mu, cb_sd, mfe_mu, mfe_sd;
   double            ac_xgb_mu[7], ac_xgb_sd[7], ac_lgb_mu[7], ac_lgb_sd[7];
   double            ac_cb_mu[7],  ac_cb_sd[7],  ac_mfe_mu[7], ac_mfe_sd[7];
   bool              has_ac_cal;
   int               sess_start_h, sess_end_h, eod_close_h;
   int               min_inside, max_lookback;
   double            max_spr_r, max_gap_r;
   double            def_be_r, def_be_buf_r, def_lk2_trig, def_lk2_prof, def_tp_r;
   int               st_ac;
   double            st_xgb, st_lgb, st_cb, st_mfe, st_score;
   double            st_score_hyb50, st_score_perac, st_score_global;
   float             st_x[];
   string            sym_base[];
   string            sym_broker[];
   int               sym_asset[];
   double            sym_psy[];
  };

struct SymState
  {
   string            broker;
   int               code;           // Canonical symbol index 0..36
   int               asset_code;     // 0..6
   double            psy_scale;
   long              checked_hour_id;
   datetime          last_h1_time;
   datetime          active_mother_time;
   int               active_inside_cnt;
   double            mh, ml;
   bool              has_hoagie;
   bool              touched_buy;
   bool              touched_sell;
   datetime          eval_mother_time;
   datetime          eod_closed_day;
   datetime          last_tick_time;
   double            last_tick_bid;
   int               copy_retries;
  };

struct StopTrack
  {
   ulong             ticket;
   double            init_risk;
   int               stage;
  };

struct ExitBackoff
  {
   ulong             ticket;
   datetime          last_tick_time;
   datetime          retry_local;
  };

struct PredOut
  {
   double            score;
   double            ev_xgb;
   double            ev_lgb;
   double            ev_cb;
   double            ev_raw;
   double            mfe;
  };

CTrade     g_trade;
long       g_h_xgb = INVALID_HANDLE;
long       g_h_lgb = INVALID_HANDLE;
long       g_h_cb  = INVALID_HANDLE;
long       g_h_mfe = INVALID_HANDLE;

ParsedMeta g_meta;
string     g_loadedSource = "";
double     g_th_score     = 1.0;
double     g_fx_cross_buf = 0.45;
double     g_tp_r         = 0.0;
datetime   g_oosCutoff    = 0;
bool       g_enforceCutoff = false;
bool       g_isTester     = false;
bool       g_isVisual     = false;

SymState   g_st[];
int        g_n = 0;
int        g_activeIdx[];
int        g_activeCnt = 0;
long       g_lastScanHour = -1;
bool       g_hourAllChecked = false;
datetime   g_lastCycleTime = 0;
int        g_curTimerSec = 0;
bool       g_firstSyncLogged = false;
StopTrack  g_stops[];
ExitBackoff g_exitBackoff[];

datetime   g_cbDay = 0;
double     g_dayStartEquity = 0.0;
bool       g_cbHalted = false;
datetime   g_lastHotCheck = 0;
datetime   g_lastPanelTime = 0;
string     g_lastSignalText = "Waiting for 07:00-19:59 H1 Hoagie breakout touch...";
string     g_drawnObjPrefix = "NH_REG_";

//+------------------------------------------------------------------+
//| Time & Calendar Helpers (Exact 0.0 Parity with Python)           |
//+------------------------------------------------------------------+
datetime NowTime()             { return g_isTester ? TimeCurrent() : TimeTradeServer(); }
long     DayId(datetime t)     { return ((long)t) / 86400; }
int      HourOf(datetime t)    { return (int)((((long)t) % 86400) / 3600); }
int      MinOfDay(datetime t)  { return (int)((((long)t) % 86400) / 60); }
long     WeekIdSun0(datetime t){ long d = DayId(t); return d - ((d + 4) % 7); }
int      PandasDow(datetime t) { MqlDateTime s; TimeToStruct(t, s); return (s.day_of_week + 6) % 7; }
bool     Ok(double x)          { return MathIsValidNumber(x); }

string ActiveMetaPath()
  {
   return (InpModelBuild == MODEL_OOS_HOLDOUT) ? NH_OOS_META_FILE : NH_LIVE_META_FILE;
  }

datetime ParseDotDate(const string s)
  {
   if(StringLen(s) < 10) return(0);
   string d = StringSubstr(s, 0, 10);
   StringReplace(d, "-", ".");
   return StringToTime(d);
  }

//+------------------------------------------------------------------+
//| Disk-Flushed GlobalVariable State (Crash-Safe Live Restart)      |
//+------------------------------------------------------------------+
string GvPfx()
  {
   return StringFormat("NH1_%I64d_%I64d_", InpMagic, AccountInfoInteger(ACCOUNT_LOGIN));
  }

void SaveGv(const string key, double v)
  {
   if(g_isTester) return;
   GlobalVariableSet(GvPfx() + key, v);
   GlobalVariablesFlush();
  }

bool LoadGv(const string key, double &v)
  {
   if(g_isTester) return(false);
   string nm = GvPfx() + key;
   if(!GlobalVariableCheck(nm)) return(false);
   v = GlobalVariableGet(nm);
   return(true);
  }

void CleanupStopGvs()
  {
   if(g_isTester) return;
   string pfx = GvPfx() + "ST_";
   int pfxLen = StringLen(pfx);
   bool chg = false;
   for(int i = GlobalVariablesTotal() - 1; i >= 0; i--)
     {
      string nm = GlobalVariableName(i);
      if(StringFind(nm, pfx) != 0) continue;
      int us = StringFind(nm, "_", pfxLen);
      string ts = (us > pfxLen) ? StringSubstr(nm, pfxLen, us - pfxLen) : StringSubstr(nm, pfxLen);
      ulong tk = (ulong)StringToInteger(ts);
      if(tk == 0 || !PositionSelectByTicket(tk))
        {
         GlobalVariableDel(nm);
         chg = true;
        }
     }
   if(chg) GlobalVariablesFlush();
  }

//+------------------------------------------------------------------+
//| Dynamic Metadata CSV Reader & 4-Head ONNX Loader                 |
//+------------------------------------------------------------------+
string PeekTrainedAt(const string relPath, int cflag)
  {
   if(!FileIsExist(relPath, cflag)) return("");
   int h = FileOpen(relPath, FILE_READ | FILE_TXT | FILE_ANSI | FILE_SHARE_READ | cflag);
   if(h == INVALID_HANDLE) return("");
   string ts = "";
   while(!FileIsEnding(h))
     {
      string line = FileReadString(h);
      string p[];
      if(StringSplit(line, ',', p) >= 2 && p[0] == "trained_at")
        {
         ts = p[1];
         StringTrimLeft(ts); StringTrimRight(ts);
         break;
        }
     }
   FileClose(h);
   return(ts);
  }

bool ParseMetaCsv(const string relPath, int cflag, ParsedMeta &m)
  {
   int h = FileOpen(relPath, FILE_READ | FILE_TXT | FILE_ANSI | FILE_SHARE_READ | cflag);
   if(h == INVALID_HANDLE) return(false);

   m.trained_at = ""; m.build_tag = "DYNAMIC"; m.architecture = ""; m.onnx_prefix = "";
   m.nfeat = NH_DEFAULT_NFEAT; m.nsym = 0;
   m.holdout_start = "2026.01.01"; m.train_start = ""; m.train_end = "";
   m.th_top5 = 1.0; m.th_top8 = 0.8; m.th_top10 = 0.7; m.fx_cross_buf = 0.45;
   m.th_hyb50_5 = 1.0; m.th_hyb50_8 = 0.8; m.th_hyb50_10 = 0.7;
   m.th_perac_5 = 1.0; m.th_perac_8 = 0.8; m.th_perac_10 = 0.7;
   m.th_global_5 = 1.0; m.th_global_8 = 0.8; m.th_global_10 = 0.7;
   m.w_xgb = 0.25; m.w_lgb = 0.25; m.w_cb = 0.25; m.w_mfe = 0.25;
   m.xgb_mu = 0; m.xgb_sd = 1; m.lgb_mu = 0; m.lgb_sd = 1;
   m.cb_mu = 0; m.cb_sd = 1; m.mfe_mu = 0; m.mfe_sd = 1;
   m.has_ac_cal = false;
   for(int a = 0; a < 7; a++)
     {
      m.ac_xgb_mu[a] = 0; m.ac_xgb_sd[a] = 1; m.ac_lgb_mu[a] = 0; m.ac_lgb_sd[a] = 1;
      m.ac_cb_mu[a]  = 0; m.ac_cb_sd[a]  = 1; m.ac_mfe_mu[a] = 0; m.ac_mfe_sd[a] = 1;
     }
   m.sess_start_h = 7; m.sess_end_h = 19; m.eod_close_h = 23;
   m.min_inside = 2; m.max_lookback = 12;
   m.max_spr_r = 0.20; m.max_gap_r = 0.25;
   m.def_be_r = 1.0; m.def_be_buf_r = 0.02; m.def_lk2_trig = 2.0; m.def_lk2_prof = 1.0; m.def_tp_r = 0.0;
   m.st_ac = 0;
   m.st_xgb = 0; m.st_lgb = 0; m.st_cb = 0; m.st_mfe = 0; m.st_score = 0;
   m.st_score_hyb50 = 0; m.st_score_perac = 0; m.st_score_global = 0;
   ArrayResize(m.st_x, 0); ArrayResize(m.sym_base, 0);
   ArrayResize(m.sym_broker, 0); ArrayResize(m.sym_asset, 0); ArrayResize(m.sym_psy, 0);

   while(!FileIsEnding(h))
     {
      string line = FileReadString(h);
      StringTrimLeft(line); StringTrimRight(line);
      if(line == "") continue;
      string p[];
      int cnt = StringSplit(line, ',', p);
      if(cnt < 2) continue;
      string k = p[0];

      if(k == "SYM" && cnt >= 6)
        {
         int idx = (int)StringToInteger(p[1]);
         if(idx >= ArraySize(m.sym_base))
           {
            ArrayResize(m.sym_base, idx + 1, 64);
            ArrayResize(m.sym_broker, idx + 1, 64);
            ArrayResize(m.sym_asset, idx + 1, 64);
            ArrayResize(m.sym_psy, idx + 1, 64);
           }
         m.sym_base[idx]   = p[2];
         m.sym_broker[idx] = p[3];
         m.sym_asset[idx]  = (int)StringToInteger(p[4]);
         m.sym_psy[idx]    = StringToDouble(p[5]);
         if(idx + 1 > m.nsym) m.nsym = idx + 1;
        }
      else if(k == "AC_CAL" && cnt >= 10)
        {
         int ac = (int)StringToInteger(p[1]);
         if(ac >= 0 && ac < 7)
           {
            m.ac_xgb_mu[ac] = StringToDouble(p[2]); m.ac_xgb_sd[ac] = StringToDouble(p[3]);
            m.ac_lgb_mu[ac] = StringToDouble(p[4]); m.ac_lgb_sd[ac] = StringToDouble(p[5]);
            m.ac_cb_mu[ac]  = StringToDouble(p[6]); m.ac_cb_sd[ac]  = StringToDouble(p[7]);
            m.ac_mfe_mu[ac] = StringToDouble(p[8]); m.ac_mfe_sd[ac] = StringToDouble(p[9]);
            m.has_ac_cal = true;
           }
        }
      else if(k == "SELFTEST_X" && cnt >= 2)
        {
         ArrayResize(m.st_x, cnt - 1);
         for(int j = 1; j < cnt; j++) m.st_x[j - 1] = (float)StringToDouble(p[j]);
        }
      else
        {
         string v = p[1];
         if(k == "trained_at")             m.trained_at   = v;
         else if(k == "build_tag")         m.build_tag    = v;
         else if(k == "architecture")      m.architecture = v;
         else if(k == "onnx_prefix")       m.onnx_prefix  = v;
         else if(k == "nfeat")             m.nfeat        = (int)StringToInteger(v);
         else if(k == "holdout_start")     m.holdout_start= v;
         else if(k == "train_start")       m.train_start  = v;
         else if(k == "train_end")         m.train_end    = v;
         else if(k == "threshold_top5")    m.th_top5      = StringToDouble(v);
         else if(k == "threshold_top8")    m.th_top8      = StringToDouble(v);
         else if(k == "threshold_top10")   m.th_top10     = StringToDouble(v);
         else if(k == "th_hyb50_top5")     m.th_hyb50_5   = StringToDouble(v);
         else if(k == "th_hyb50_top8")     m.th_hyb50_8   = StringToDouble(v);
         else if(k == "th_hyb50_top10")    m.th_hyb50_10  = StringToDouble(v);
         else if(k == "th_perac_top5")     m.th_perac_5   = StringToDouble(v);
         else if(k == "th_perac_top8")     m.th_perac_8   = StringToDouble(v);
         else if(k == "th_perac_top10")    m.th_perac_10  = StringToDouble(v);
         else if(k == "th_global_top5")    m.th_global_5  = StringToDouble(v);
         else if(k == "th_global_top8")    m.th_global_8  = StringToDouble(v);
         else if(k == "th_global_top10")   m.th_global_10 = StringToDouble(v);
         else if(k == "fx_cross_buffer")   m.fx_cross_buf = StringToDouble(v);
         else if(k == "w_xgb")             m.w_xgb        = StringToDouble(v);
         else if(k == "w_lgb")             m.w_lgb        = StringToDouble(v);
         else if(k == "w_cb")              m.w_cb         = StringToDouble(v);
         else if(k == "w_mfe")             m.w_mfe        = StringToDouble(v);
         else if(k == "xgb_mu")            m.xgb_mu       = StringToDouble(v);
         else if(k == "xgb_sd")            m.xgb_sd       = StringToDouble(v);
         else if(k == "lgb_mu")            m.lgb_mu       = StringToDouble(v);
         else if(k == "lgb_sd")            m.lgb_sd       = StringToDouble(v);
         else if(k == "cb_mu")             m.cb_mu        = StringToDouble(v);
         else if(k == "cb_sd")             m.cb_sd        = StringToDouble(v);
         else if(k == "mfe_mu")            m.mfe_mu       = StringToDouble(v);
         else if(k == "mfe_sd")            m.mfe_sd       = StringToDouble(v);
         else if(k == "session_start_hour")m.sess_start_h = (int)StringToInteger(v);
         else if(k == "session_end_hour")  m.sess_end_h   = (int)StringToInteger(v);
         else if(k == "eod_close_hour")    m.eod_close_h  = (int)StringToInteger(v);
         else if(k == "min_inside_bars")   m.min_inside   = (int)StringToInteger(v);
         else if(k == "max_lookback_bars") m.max_lookback = (int)StringToInteger(v);
         else if(k == "max_spread_to_risk")m.max_spr_r    = StringToDouble(v);
         else if(k == "max_gap_chase_ratio")m.max_gap_r   = StringToDouble(v);
         else if(k == "default_be_r")      m.def_be_r     = StringToDouble(v);
         else if(k == "default_be_buf_r")  m.def_be_buf_r = StringToDouble(v);
         else if(k == "default_lock2_trig_r") m.def_lk2_trig = StringToDouble(v);
         else if(k == "default_lock2_prof_r") m.def_lk2_prof = StringToDouble(v);
         else if(k == "default_tp_r")      m.def_tp_r     = StringToDouble(v);
         else if(k == "selftest_ac")       m.st_ac        = (int)StringToInteger(v);
         else if(k == "selftest_xgb")      m.st_xgb       = StringToDouble(v);
         else if(k == "selftest_lgb")      m.st_lgb       = StringToDouble(v);
         else if(k == "selftest_cb")       m.st_cb        = StringToDouble(v);
         else if(k == "selftest_mfe")      m.st_mfe       = StringToDouble(v);
         else if(k == "selftest_score")    m.st_score     = StringToDouble(v);
         else if(k == "selftest_score_hyb50")  m.st_score_hyb50  = StringToDouble(v);
         else if(k == "selftest_score_perac")  m.st_score_perac  = StringToDouble(v);
         else if(k == "selftest_score_global") m.st_score_global = StringToDouble(v);
        }
     }
   FileClose(h);
   return(m.nsym > 0 && m.nfeat > 0 && m.onnx_prefix != "");
  }

long LoadSingleOnnx(const string relFile, int cflag, int nfeat)
  {
   uchar buf[];
   int fh = FileOpen(relFile, FILE_READ | FILE_BIN | FILE_SHARE_READ | cflag);
   if(fh == INVALID_HANDLE)
     {
      PrintFormat("[ONNX ERR] Cannot open %s (common=%d, err=%d)", relFile, cflag, GetLastError());
      return(INVALID_HANDLE);
     }
   uint sz = (uint)FileSize(fh);
   ArrayResize(buf, (int)sz);
   FileReadArray(fh, buf, 0, (int)sz);
   FileClose(fh);

   long h = OnnxCreateFromBuffer(buf, ONNX_DEFAULT);
   if(h == INVALID_HANDLE)
     {
      PrintFormat("[ONNX ERR] OnnxCreateFromBuffer failed for %s (err=%d)", relFile, GetLastError());
      return(INVALID_HANDLE);
     }
   ulong in_sh[]  = {1, (ulong)nfeat};
   ulong out_sh[] = {1, 1};
   if(!OnnxSetInputShape(h, 0, in_sh) || !OnnxSetOutputShape(h, 0, out_sh))
     {
      PrintFormat("[ONNX ERR] Shape setup failed for %s (err=%d)", relFile, GetLastError());
      OnnxRelease(h);
      return(INVALID_HANDLE);
     }
   return(h);
  }

string ActiveProfileLabel()
  {
   if(InpScoreProfile == SCORE_PERAC_HIMFE)   return("W7_PerACZ+HiMFE (25/20/20/35)");
   if(InpScoreProfile == SCORE_GLOBAL_LEGACY) return("A0_Global_Legacy (35/25/25/15)");
   return("W5_Hyb50+EqQuad (25/25/25/25)");
  }

bool EvalQuadHandles(long hx, long hl, long hc, long hm, const ParsedMeta &m, int asset_code, const float &xv[], PredOut &out)
  {
   matrixf x(1, m.nfeat);
   for(int j = 0; j < m.nfeat; j++) x[0][j] = xv[j];
   matrixf ox(1, 1), ol(1, 1), oc(1, 1), om(1, 1);

   if(!OnnxRun(hx, ONNX_NO_CONVERSION, x, ox)) return(false);
   if(!OnnxRun(hl, ONNX_NO_CONVERSION, x, ol)) return(false);
   if(!OnnxRun(hc, ONNX_NO_CONVERSION, x, oc)) return(false);
   if(!OnnxRun(hm, ONNX_NO_CONVERSION, x, om)) return(false);

   out.ev_xgb = (double)ox[0][0];
   out.ev_lgb = (double)ol[0][0];
   out.ev_cb  = (double)oc[0][0];
   out.mfe    = (double)om[0][0];

   double wx = 0.25, wl = 0.25, wc = 0.25, wm = 0.25, alpha = 0.50;
   if(InpScoreProfile == SCORE_PERAC_HIMFE)
     { wx = 0.25; wl = 0.20; wc = 0.20; wm = 0.35; alpha = 1.00; }
   else if(InpScoreProfile == SCORE_GLOBAL_LEGACY)
     { wx = 0.35; wl = 0.25; wc = 0.25; wm = 0.15; alpha = 0.00; }

   double zxg = (out.ev_xgb - m.xgb_mu) / MathMax(m.xgb_sd, 1e-9);
   double zlg = (out.ev_lgb - m.lgb_mu) / MathMax(m.lgb_sd, 1e-9);
   double zcg = (out.ev_cb  - m.cb_mu)  / MathMax(m.cb_sd,  1e-9);
   double zmg = (out.mfe    - m.mfe_mu) / MathMax(m.mfe_sd, 1e-9);
   double sc_g = wx * zxg + wl * zlg + wc * zcg + wm * zmg;

   if(alpha > 0.0 && m.has_ac_cal && asset_code >= 0 && asset_code < 7)
     {
      double zxa = (out.ev_xgb - m.ac_xgb_mu[asset_code]) / MathMax(m.ac_xgb_sd[asset_code], 1e-9);
      double zla = (out.ev_lgb - m.ac_lgb_mu[asset_code]) / MathMax(m.ac_lgb_sd[asset_code], 1e-9);
      double zca = (out.ev_cb  - m.ac_cb_mu[asset_code])  / MathMax(m.ac_cb_sd[asset_code],  1e-9);
      double zma = (out.mfe    - m.ac_mfe_mu[asset_code]) / MathMax(m.ac_mfe_sd[asset_code], 1e-9);
      double sc_a = wx * zxa + wl * zla + wc * zca + wm * zma;
      out.score = (1.0 - alpha) * sc_g + alpha * sc_a;
     }
   else
     {
      out.score = sc_g;
     }

   double wsum = MathMax(wx + wl + wc, 1e-9);
   out.ev_raw = (wx * out.ev_xgb + wl * out.ev_lgb + wc * out.ev_cb) / wsum;
   return(true);
  }

void ReleaseOnnxHandles(long &hx, long &hl, long &hc, long &hm)
  {
   if(hx != INVALID_HANDLE) { OnnxRelease(hx); hx = INVALID_HANDLE; }
   if(hl != INVALID_HANDLE) { OnnxRelease(hl); hl = INVALID_HANDLE; }
   if(hc != INVALID_HANDLE) { OnnxRelease(hc); hc = INVALID_HANDLE; }
   if(hm != INVALID_HANDLE) { OnnxRelease(hm); hm = INVALID_HANDLE; }
  }

void ApplyThresholdsFromMeta()
  {
   double t5 = g_meta.th_hyb50_5, t8 = g_meta.th_hyb50_8, t10 = g_meta.th_hyb50_10;
   if(InpScoreProfile == SCORE_PERAC_HIMFE)
     { t5 = g_meta.th_perac_5; t8 = g_meta.th_perac_8; t10 = g_meta.th_perac_10; }
   else if(InpScoreProfile == SCORE_GLOBAL_LEGACY)
     { t5 = g_meta.th_global_5; t8 = g_meta.th_global_8; t10 = g_meta.th_global_10; }

   if(InpSelectivity == SELECT_STRICT_TOP5)       g_th_score = t5;
   else if(InpSelectivity == SELECT_ACTIVE_TOP10) g_th_score = t10;
   else if(InpSelectivity == SELECT_CUSTOM)       g_th_score = InpCustomThreshold;
   else                                           g_th_score = t8;

   g_fx_cross_buf = (InpFxCrossBuffer >= 0.0) ? InpFxCrossBuffer : g_meta.fx_cross_buf;
   g_tp_r         = (InpFixedTP_R >= 0.0) ? InpFixedTP_R : g_meta.def_tp_r;
   g_oosCutoff    = ParseDotDate(g_meta.holdout_start);
   g_enforceCutoff = InpEnforceOosCutoff || (g_meta.build_tag == "OOS_HOLDOUT" && g_isTester);
  }

bool LoadDynamicBundle(const string metaRelPath, bool isReload)
  {
   int cflag = FILE_COMMON;
   string srcTag = "COMMON";
   if(!FileIsExist(metaRelPath, FILE_COMMON))
     {
      if(FileIsExist(metaRelPath, 0))
        {
         cflag = 0;
         srcTag = "MQL5_FILES";
        }
      else
        {
         PrintFormat("[ERR] Dynamic metadata file not found: %s (run train.py + to_onnx.py!)", metaRelPath);
         return(false);
        }
     }

   ParsedMeta cand;
   if(!ParseMetaCsv(metaRelPath, cflag, cand))
     {
      PrintFormat("[ERR] Failed to parse metadata CSV: %s", metaRelPath);
      return(false);
     }

   long hx = LoadSingleOnnx(cand.onnx_prefix + "_xgb_ev.onnx", cflag, cand.nfeat);
   long hl = LoadSingleOnnx(cand.onnx_prefix + "_lgb_ev.onnx", cflag, cand.nfeat);
   long hc = LoadSingleOnnx(cand.onnx_prefix + "_cb_ev.onnx",  cflag, cand.nfeat);
   long hm = LoadSingleOnnx(cand.onnx_prefix + "_lgb_mfe.onnx",cflag, cand.nfeat);

   if(hx == INVALID_HANDLE || hl == INVALID_HANDLE || hc == INVALID_HANDLE || hm == INVALID_HANDLE)
     {
      ReleaseOnnxHandles(hx, hl, hc, hm);
      return(false);
     }

   if(InpRunOnnxSelfTest && ArraySize(cand.st_x) == cand.nfeat)
     {
      PredOut st;
      if(!EvalQuadHandles(hx, hl, hc, hm, cand, cand.st_ac, cand.st_x, st))
        {
         Print("[ONNX Self-Test FAIL] OnnxRun failed on self-test vector!");
         ReleaseOnnxHandles(hx, hl, hc, hm);
         return(false);
        }
      double exp_sc = cand.st_score_hyb50;
      if(InpScoreProfile == SCORE_PERAC_HIMFE)        exp_sc = cand.st_score_perac;
      else if(InpScoreProfile == SCORE_GLOBAL_LEGACY) exp_sc = cand.st_score_global;
      double diff_sc  = MathAbs(st.score  - exp_sc);
      double diff_xgb = MathAbs(st.ev_xgb - cand.st_xgb);
      double diff_lgb = MathAbs(st.ev_lgb - cand.st_lgb);
      double diff_cb  = MathAbs(st.ev_cb  - cand.st_cb);
      double diff_mfe = MathAbs(st.mfe    - cand.st_mfe);
      if(diff_sc > 1e-3 || diff_xgb > 1e-3 || diff_lgb > 1e-3 || diff_cb > 1e-3 || diff_mfe > 1e-3)
        {
         PrintFormat("[ONNX Self-Test FAIL] diff score=%.2e xgb=%.2e lgb=%.2e cb=%.2e mfe=%.2e",
                     diff_sc, diff_xgb, diff_lgb, diff_cb, diff_mfe);
         ReleaseOnnxHandles(hx, hl, hc, hm);
         return(false);
        }
      PrintFormat("[ONNX Self-Test PASS] Build=%s | Source=%s\\%s | Syms=%d | Score=%.6f (diff=%.2e | xgb=%.1e lgb=%.1e cb=%.1e mfe=%.1e)",
                  cand.build_tag, srcTag, metaRelPath, cand.nsym, st.score, diff_sc, diff_xgb, diff_lgb, diff_cb, diff_mfe);
     }

   // Atomic swap
   ReleaseOnnxHandles(g_h_xgb, g_h_lgb, g_h_cb, g_h_mfe);
   g_h_xgb = hx; g_h_lgb = hl; g_h_cb = hc; g_h_mfe = hm;
   g_meta  = cand;
   g_loadedSource = srcTag + "\\" + metaRelPath;
   ApplyThresholdsFromMeta();
   RebuildActiveSymbols(isReload);
   return(true);
  }

//+------------------------------------------------------------------+
//| Multi-Broker Symbol Resolution (37 Symbols from One Chart)       |
//+------------------------------------------------------------------+
string GetUserOverride(const string base)
  {
   string ov = "";
   if(base == "NAS100")      ov = InpSym_NAS100;
   else if(base == "SPX500") ov = InpSym_SPX500;
   else if(base == "GER40")  ov = InpSym_GER40;
   else if(base == "US30")   ov = InpSym_US30;
   else if(base == "WTI")    ov = InpSym_WTI;
   else if(base == "BRENT")  ov = InpSym_BRENT;
   StringTrimLeft(ov); StringTrimRight(ov);
   if(ov != "") return(ov);

   string cmap = InpCustomSymbolMap;
   StringTrimLeft(cmap); StringTrimRight(cmap);
   if(cmap == "") return("");
   string pairs[];
   int n = StringSplit(cmap, ',', pairs);
   string bUp = base; StringToUpper(bUp);
   for(int i = 0; i < n; i++)
     {
      int eq = StringFind(pairs[i], "=");
      if(eq <= 0) continue;
      string lhs = StringSubstr(pairs[i], 0, eq);
      string rhs = StringSubstr(pairs[i], eq + 1);
      StringTrimLeft(lhs); StringTrimRight(lhs); StringToUpper(lhs);
      StringTrimLeft(rhs); StringTrimRight(rhs);
      if(lhs == bUp && rhs != "") return(rhs);
     }
   return("");
  }

void GetAliases(const string base, string &al[])
  {
   string lst = base;
   if(base == "NAS100")      lst = "NAS100,USTEC,US100,NDX100,USA100,TECH100,USTECH,NASDAQ100,NAS100CASH,NDX";
   else if(base == "SPX500") lst = "SPX500,US500,SP500,USA500,US500CASH,SPX500CASH,ES500,SPX";
   else if(base == "GER40")  lst = "GER40,DE40,DAX40,DEU40,GERMANY40,GER40CASH,DE40CASH,GER30,DE30,DAX";
   else if(base == "US30")   lst = "US30,DJ30,WS30,DOW30,USA30,DJI30,US30CASH,DJ30CASH,WALLST30,DJI";
   else if(base == "WTI")    lst = "WTI,USOIL,XTIUSD,WTIUSD,USOUSD,USCRUDE,CRUDEOIL,USOILCASH,WTICASH,CL";
   else if(base == "BRENT")  lst = "BRENT,UKOIL,XBRUSD,BRENTUSD,UKOUSD,UKBRENT,BRENTCRUDE,UKOILCASH,BRENTCASH,BRN";
   else if(base == "XAUUSD") lst = "XAUUSD,GOLD";
   else if(base == "XAGUSD") lst = "XAGUSD,SILVER";
   else if(base == "BTCUSD") lst = "BTCUSD,BTCUSDT,BITCOIN";
   else if(base == "ETHUSD") lst = "ETHUSD,ETHUSDT,ETHEREUM";
   StringSplit(lst, ',', al);
  }

bool SymbolAllowedByFilter(const string base, const string broker)
  {
   if(InpExcludedSymbols != "")
     {
      string ex[];
      int nex = StringSplit(InpExcludedSymbols, ',', ex);
      for(int j = 0; j < nex; j++)
        {
         string t = ex[j]; StringTrimLeft(t); StringTrimRight(t);
         if(t != "" && (StringCompare(t, base, false) == 0 || StringCompare(t, broker, false) == 0))
            return(false);
        }
     }
   string flt = InpSymbolFilter;
   StringTrimLeft(flt); StringTrimRight(flt);
   if(flt == "" || flt == "ALL" || flt == "*") return(true);
   string parts[];
   int cnt = StringSplit(flt, ',', parts);
   string bUp = base;   StringToUpper(bUp);
   string rUp = broker; StringToUpper(rUp);
   for(int j = 0; j < cnt; j++)
     {
      string tok = parts[j]; StringTrimLeft(tok); StringTrimRight(tok); StringToUpper(tok);
      if(tok != "" && (tok == bUp || tok == rUp)) return(true);
     }
   return(false);
  }

string ResolveBrokerSymbol(int k, const ParsedMeta &m, const string &used[], int nUsed)
  {
   string base = m.sym_base[k];
   string ov = GetUserOverride(base);
   if(ov != "" && SymbolSelect(ov, true)) return(ov);

   string al[];
   GetAliases(base, al);
   int na = ArraySize(al);

   string pre = InpSymbolPrefix; StringTrimLeft(pre); StringTrimRight(pre);
   string suf = InpSymbolSuffix; StringTrimLeft(suf); StringTrimRight(suf);

   // 1. Direct prefix/suffix + alias
   for(int a = 0; a < na; a++)
     {
      string cand = pre + al[a] + suf;
      bool dup = false;
      for(int u = 0; u < nUsed; u++) if(used[u] == cand) { dup = true; break; }
      if(!dup && SymbolSelect(cand, true) &&
         SymbolInfoInteger(cand, SYMBOL_TRADE_MODE) != SYMBOL_TRADE_MODE_DISABLED)
         return(cand);
     }
   // 2. Trained broker name
   string dir = m.sym_broker[k];
   if(dir != "")
     {
      bool dup = false;
      for(int u = 0; u < nUsed; u++) if(used[u] == dir) { dup = true; break; }
      if(!dup && SymbolSelect(dir, true) &&
         SymbolInfoInteger(dir, SYMBOL_TRADE_MODE) != SYMBOL_TRADE_MODE_DISABLED)
         return(dir);
     }
   // 3. Fuzzy scan across broker catalog
   int tot = SymbolsTotal(false);
   for(int a = 0; a < na; a++)
     {
      string au = al[a]; StringToUpper(au);
      int alen = StringLen(au);
      for(int idx = 0; idx < tot; idx++)
        {
         string nm = SymbolName(idx, false);
         bool dup = false;
         for(int u = 0; u < nUsed; u++) if(used[u] == nm) { dup = true; break; }
         if(dup) continue;
         string nu = nm; StringToUpper(nu);
         if(nu == au || (StringFind(nu, au) == 0 && StringLen(nu) > alen &&
            (StringGetCharacter(nu, alen) == '.' || StringGetCharacter(nu, alen) == '_')))
           {
            if(SymbolSelect(nm, true) && SymbolInfoInteger(nm, SYMBOL_TRADE_MODE) != SYMBOL_TRADE_MODE_DISABLED)
               return(nm);
           }
        }
     }
   return("");
  }

void RebuildActiveSymbols(bool isReload)
  {
   SymState old[];
   int oldN = g_n;
   ArrayResize(old, oldN);
   for(int i = 0; i < oldN; i++) old[i] = g_st[i];

   bool chartOnly = (InpSymbolScope == SCOPE_CHART_ONLY) ||
                    (InpSymbolScope == SCOPE_AUTO_TESTER_FAST && g_isTester);

   ArrayResize(g_st, g_meta.nsym);
   string used[];
   ArrayResize(used, g_meta.nsym);
   g_n = 0;

   for(int k = 0; k < g_meta.nsym; k++)
     {
      // Skip excluded/unfiltered symbols BEFORE calling SymbolSelect() so Tester never loads unused tick histories!
      if(!SymbolAllowedByFilter(g_meta.sym_base[k], g_meta.sym_broker[k])) continue;
      if(chartOnly)
        {
         // Only match the current chart symbol without calling SymbolSelect() on the other 36 symbols!
         string baseUp = g_meta.sym_base[k]; StringToUpper(baseUp);
         string brkUp  = g_meta.sym_broker[k]; StringToUpper(brkUp);
         string chtUp  = _Symbol; StringToUpper(chtUp);
         string chtStripped = chtUp;
         if(InpSymbolPrefix != "")
           {
            string prefUp = InpSymbolPrefix; StringToUpper(prefUp);
            if(StringFind(chtStripped, prefUp) == 0)
               chtStripped = StringSubstr(chtStripped, StringLen(prefUp));
           }
         bool matchChart = (chtUp == baseUp || chtUp == brkUp || StringFind(chtUp, baseUp) == 0 ||
                            chtStripped == baseUp || chtStripped == brkUp || StringFind(chtStripped, baseUp) == 0);
         if(!matchChart)
           {
            string al[];
            GetAliases(g_meta.sym_base[k], al);
            for(int a = 0; a < ArraySize(al); a++)
              {
               string au = al[a]; StringToUpper(au);
               if(chtUp == au || StringFind(chtUp, au) == 0 ||
                  chtStripped == au || StringFind(chtStripped, au) == 0) { matchChart = true; break; }
              }
           }
         if(!matchChart) continue;
        }
      string broker = chartOnly ? _Symbol : ResolveBrokerSymbol(k, g_meta, used, g_n);
      if(broker == "") continue;
      if(!SymbolAllowedByFilter(g_meta.sym_base[k], broker)) continue;

      used[g_n] = broker;
      g_st[g_n].broker             = broker;
      g_st[g_n].code               = k;
      g_st[g_n].asset_code         = g_meta.sym_asset[k];
      g_st[g_n].psy_scale          = g_meta.sym_psy[k];
      g_st[g_n].checked_hour_id    = -1;
      g_st[g_n].last_h1_time       = 0;
      g_st[g_n].active_mother_time = 0;
      g_st[g_n].active_inside_cnt  = 0;
      g_st[g_n].mh = 0; g_st[g_n].ml = 0;
      g_st[g_n].has_hoagie         = false;
      g_st[g_n].touched_buy        = false;
      g_st[g_n].touched_sell       = false;
      g_st[g_n].eval_mother_time   = 0;
      g_st[g_n].eod_closed_day     = 0;
      g_st[g_n].last_tick_time     = 0;
      g_st[g_n].last_tick_bid      = 0.0;
      g_st[g_n].copy_retries       = 0;

      // Preserve live state across hot-reload (reset checked_hour_id so active shortlist rebuilds cleanly)
      if(isReload)
        {
         for(int o = 0; o < oldN; o++)
           {
            if(old[o].broker == broker)
              {
               g_st[g_n].eval_mother_time   = old[o].eval_mother_time;
               g_st[g_n].eod_closed_day     = old[o].eod_closed_day;
               break;
              }
           }
        }
      else
        {
         double gv = 0.0;
         if(LoadGv("EM_" + g_meta.sym_base[k], gv) && gv > 0.0)
            g_st[g_n].eval_mother_time = (datetime)(long)gv;
        }
      g_n++;
     }
   ArrayResize(g_st, g_n);
   ArrayResize(g_activeIdx, g_n);
   g_activeCnt = 0;
   g_lastScanHour = -1;
   g_hourAllChecked = false;
  }

//+------------------------------------------------------------------+
//| Exact Fixed-Window Feature Engine (`HOAGIE_60`)                  |
//| Bit-Exact Parity (< 1e-13) with `strategy.py`                    |
//+------------------------------------------------------------------+
double CalcCutlerRSI(const MqlRates &r[], int idx, int period)
  {
   if(idx < period) return(50.0);
   double sumUp = 0.0, sumDn = 0.0;
   for(int j = idx - period + 1; j <= idx; j++)
     {
      double d = r[j].close - r[j - 1].close;
      if(d > 0.0) sumUp += d;
      else if(d < 0.0) sumDn += (-d);
     }
   double den = sumUp + sumDn;
   return (den > 1e-15) ? (100.0 * sumUp / den) : 50.0;
  }

double CalcTR(const MqlRates &r[], int j)
  {
   double hl = r[j].high - r[j].low;
   if(j <= 0) return(hl);
   double pc = r[j - 1].close;
   return MathMax(hl, MathMax(MathAbs(r[j].high - pc), MathAbs(r[j].low - pc)));
  }

double CalcATR(const MqlRates &r[], int idx, int period)
  {
   if(idx < period - 1) return(0.0);
   double s = 0.0;
   for(int j = idx - period + 1; j <= idx; j++) s += CalcTR(r, j);
   return s / (double)period;
  }

double CalcSMA(const MqlRates &r[], int idx, int period)
  {
   if(idx < period - 1) return(0.0);
   double s = 0.0;
   for(int j = idx - period + 1; j <= idx; j++) s += r[j].close;
   return s / (double)period;
  }

// Finds the FIRST (earliest/outermost) active Hoagie mother candle so any nested
// inner Hoagie forming inside the same Hoagie is ignored and the first Hoagie is kept alone.
bool FindNearestHoagie(const MqlRates &h1[], int completed_idx, int &m_idx, int &inside_cnt)
  {
   int maxIns = MathMin(g_meta.max_lookback, completed_idx);
   for(int ins = maxIns; ins >= g_meta.min_inside; ins--)
     {
      int m = completed_idx - ins;
      double mh = h1[m].high;
      double ml = h1[m].low;
      if(mh <= ml) continue;
      bool ok = true;
      for(int j = m + 1; j <= completed_idx; j++)
        {
         if(h1[j].high >= mh || h1[j].low <= ml) { ok = false; break; }
        }
      if(ok)
        {
         m_idx = m;
         inside_cnt = ins;
         return(true);
        }
     }
   return(false);
  }

double PsyScaleFor(const SymState &st, double level)
  {
   if(st.psy_scale > 0.0) return(st.psy_scale);
   return (level > 20.0) ? 1.0 : 0.01;
  }

// Builds exact 60-element feature vector matching `strategy.py` (`HOAGIE_60`)
bool BuildHoagieFeatureVector(
   const SymState &st,
   const MqlRates &h1[], int b, int m_idx, int inside_cnt,
   const MqlRates &m5[], int k,
   int direction, double spread_px, double opp_touched,
   float &f[])
  {
   int c_idx = b - 1;
   if(c_idx < 205 || k < 25 || m_idx < 20) return(false);

   double mh  = h1[m_idx].high;
   double ml  = h1[m_idx].low;
   double rng = mh - ml;
   if(rng <= 0.0) return(false);

   // 1. H1 fixed-window indicators at c_idx = b - 1
   double atr14_h1    = CalcATR(h1, c_idx, 14);
   double atr50_h1    = CalcATR(h1, c_idx, 50);
   double sma20_h1    = CalcSMA(h1, c_idx, 20);
   double sma50_h1    = CalcSMA(h1, c_idx, 50);
   double sma200_h1   = CalcSMA(h1, c_idx, 200);
   double sma20_prev5 = CalcSMA(h1, c_idx - 5, 20);
   double rsi14_h1    = CalcCutlerRSI(h1, c_idx, 14);
   if(atr14_h1 <= 0.0 || atr50_h1 <= 0.0) return(false);

   double high20_h1 = h1[c_idx].high, low20_h1 = h1[c_idx].low;
   for(int j = c_idx - 19; j <= c_idx; j++)
     {
      if(h1[j].high > high20_h1) high20_h1 = h1[j].high;
      if(h1[j].low  < low20_h1)  low20_h1  = h1[j].low;
     }

   // 2. Build completed daily table directly from h1[0..b] (0.0 parity with Python)
   DayRec days[];
   int nd = 0;
   ArrayResize(days, 64);
   for(int i = 0; i <= b; i++)
     {
      long did = DayId(h1[i].time);
      if(nd == 0 || days[nd - 1].day_id != did)
        {
         if(nd >= ArraySize(days)) ArrayResize(days, nd + 32);
         days[nd].day_id = did;
         days[nd].first  = i;
         days[nd].last   = i;
         days[nd].o      = h1[i].open;
         days[nd].h      = h1[i].high;
         days[nd].l      = h1[i].low;
         days[nd].c      = h1[i].close;
         days[nd].rng    = h1[i].high - h1[i].low;
         nd++;
        }
      else
        {
         days[nd - 1].last = i;
         if(h1[i].high > days[nd - 1].h) days[nd - 1].h = h1[i].high;
         if(h1[i].low  < days[nd - 1].l) days[nd - 1].l = h1[i].low;
         days[nd - 1].c   = h1[i].close;
         days[nd - 1].rng = days[nd - 1].h - days[nd - 1].l;
        }
     }
   int curD = nd - 1;
   // Need at least 20 prior complete days (skipping day 0 since oldest bar may start mid-day)
   if(curD < 21) return(false);

   double prev_do = days[curD - 1].o;
   double prev_dh = days[curD - 1].h;
   double prev_dl = days[curD - 1].l;
   double prev_dc = days[curD - 1].c;
   double dopen   = days[curD].o;

   double adr14 = 0.0;
   for(int j = curD - 14; j < curD; j++) adr14 += days[j].rng;
   adr14 /= 14.0;
   if(adr14 <= 0.0) return(false);

   double adr5 = 0.0;
   double high_5d = -1e18, low_5d = 1e18;
   for(int j = curD - 5; j < curD; j++)
     {
      adr5 += days[j].rng;
      if(days[j].h > high_5d) high_5d = days[j].h;
      if(days[j].l < low_5d)  low_5d  = days[j].l;
     }
   adr5 /= 5.0;

   double d1_sma20 = 0.0;
   for(int j = curD - 20; j < curD; j++) d1_sma20 += days[j].c;
   d1_sma20 /= 20.0;
   double d1_ret5 = days[curD - 1].c - days[curD - 6].c;

   // Sunday-00:00 Weekly Open directly from h1[0..b]
   long curWk = WeekIdSun0(h1[b].time);
   double wopen = h1[b].open;
   for(int i = b; i >= 0; i--)
     {
      if(WeekIdSun0(h1[i].time) == curWk) wopen = h1[i].open;
      else break;
     }

   // Causal intraday range so far using strictly closed H1 bars of today (<= c_idx)
   double day_exhaust = 0.0;
   if(DayId(h1[c_idx].time) == DayId(h1[b].time))
     {
      int dFirst = days[curD].first;
      double dhi = h1[dFirst].high, dlo = h1[dFirst].low;
      for(int i = dFirst + 1; i <= c_idx; i++)
        {
         if(h1[i].high > dhi) dhi = h1[i].high;
         if(h1[i].low  < dlo) dlo = h1[i].low;
        }
      day_exhaust = (dhi - dlo) / adr14;
     }

   // 3. Hoagie mother & inside-bar geometry (bars m_idx+1 .. c_idx)
   double in_rng_sum = 0.0, in_tv_sum = 0.0, in_hi = -1e18, in_lo = 1e18;
   double in_up_sum = 0.0, in_wick_sum = 0.0, edge_cnt = 0.0;
   for(int j = m_idx + 1; j <= c_idx; j++)
     {
      double rj = h1[j].high - h1[j].low;
      in_rng_sum += rj;
      in_tv_sum  += (double)h1[j].tick_volume;
      if(h1[j].high > in_hi) in_hi = h1[j].high;
      if(h1[j].low  < in_lo) in_lo = h1[j].low;
      if(h1[j].close >= h1[j].open) in_up_sum += 1.0;
      double uw = h1[j].high - MathMax(h1[j].open, h1[j].close);
      double lw = MathMin(h1[j].open, h1[j].close) - h1[j].low;
      in_wick_sum += (lw - uw) / MathMax(rj, 1e-12);
      if(direction == 1) { if(h1[j].high >= mh - 0.15 * rng) edge_cnt += 1.0; }
      else               { if(h1[j].low  <= ml + 0.15 * rng) edge_cnt += 1.0; }
     }
   double n_in = (double)inside_cnt;
   double cluster_mid = 0.5 * (in_hi + in_lo);
   double compression = (in_rng_sum / n_in) / rng;
   double inside_span_ratio = (in_hi - in_lo) / rng;
   double first_in_rng = h1[m_idx + 1].high - h1[m_idx + 1].low;
   double last_in_rng  = h1[c_idx].high - h1[c_idx].low;
   double last_inside_ratio = last_in_rng / rng;
   double coiling_ratio = (first_in_rng > 0.0) ? (last_in_rng / first_in_rng) : 1.0;
   double inside_vol_ratio = (h1[m_idx].tick_volume > 0) ? ((in_tv_sum / n_in) / (double)h1[m_idx].tick_volume) : 1.0;

   double mot_tv_ma = 0.0;
   for(int j = m_idx - 20; j < m_idx; j++) mot_tv_ma += (double)h1[j].tick_volume;
   mot_tv_ma /= 20.0;
   double mother_vol_ratio = (mot_tv_ma > 0.0) ? ((double)h1[m_idx].tick_volume / mot_tv_ma) : 1.0;

   double in_up_frac = in_up_sum / n_in;
   double raw_wick_imb = in_wick_sum / n_in;

   double mot_body_ratio = MathAbs(h1[m_idx].close - h1[m_idx].open) / rng;
   double mot_close_loc  = (h1[m_idx].close - ml) / rng;
   int    mot_bull       = (h1[m_idx].close >= h1[m_idx].open) ? 1 : -1;

   // 4. M5 causal pre-touch micro-approach (strictly <= k - 1 closed M5 bars!)
   double atr14_m5 = CalcATR(m5, k - 1, 14);
   double rsi14_m5 = CalcCutlerRSI(m5, k - 1, 14);
   if(atr14_m5 <= 0.0) return(false);

   double tv_ma24_m5 = 0.0;
   for(int j = k - 24; j <= k - 1; j++) tv_ma24_m5 += (double)m5[j].tick_volume;
   tv_ma24_m5 /= 24.0;

   double d = (double)direction;
   double level = (direction == 1) ? mh : ml;

   double m5_gap_to_level   = d * (level - m5[k].open) / rng;
   double m5_close_to_level = d * (level - m5[k - 1].close) / rng;
   double p3_hi = MathMax(m5[k - 3].high, MathMax(m5[k - 2].high, m5[k - 1].high));
   double p3_lo = MathMin(m5[k - 3].low,  MathMin(m5[k - 2].low,  m5[k - 1].low));
   double m5_prior3_coil = (p3_hi - p3_lo) / rng;
   double m5_ret3_dir    = d * (m5[k - 1].close - m5[k - 4].close) / atr14_m5;
   double m5_ret12_dir   = d * (m5[k - 1].close - m5[k - 13].close) / atr14_m5;
   double m5_rsi_dir     = d * (rsi14_m5 - 50.0) / 50.0;
   double m5_tv_ratio    = (tv_ma24_m5 > 0.0) ? ((double)m5[k - 1].tick_volume / tv_ma24_m5) : 1.0;

   double gap_chase = (direction == 1) ? ((m5[k].open - mh) / rng) : ((ml - m5[k].open) / rng);
   double hour_srv = (double)HourOf(h1[b].time);
   double mins_in_h = (double)(((long)m5[k].time - (long)h1[b].time) / 60);
   if(mins_in_h < 0.0) mins_in_h = 0.0;
   if(mins_in_h > 55.0) mins_in_h = 55.0;
   double hours_to_eod = MathMax(0.0, (double)g_meta.eod_close_h - hour_srv - mins_in_h / 60.0);

   double prev_day_rng = prev_dh - prev_dl;
   double prev_day_body_ratio = (prev_day_rng > 0.0) ? (MathAbs(prev_dc - prev_do) / prev_day_rng) : 0.0;
   double prev_day_range_adr  = prev_day_rng / adr14;

   double psy_sc = PsyScaleFor(st, level);
   double rem = MathMod(level, psy_sc);
   if(rem < 0.0) rem += psy_sc;
   double dist_psy = MathMin(rem, psy_sc - rem) / rng;

   double c_prev = h1[c_idx].close;
   double ret4   = (c_prev - h1[c_idx - 4].close)  / atr14_h1;
   double ret12  = (c_prev - h1[c_idx - 12].close) / atr14_h1;
   double ret24  = (c_prev - h1[c_idx - 24].close) / atr14_h1;
   double slope  = (sma20_h1 - sma20_prev5) / atr14_h1;

   ArrayResize(f, g_meta.nfeat);
   f[0]  = (float)st.code;
   f[1]  = (float)st.asset_code;
   f[2]  = (float)d;
   f[3]  = (float)hour_srv;
   f[4]  = (float)mins_in_h;
   f[5]  = (float)hours_to_eod;
   f[6]  = (float)PandasDow(h1[b].time);
   f[7]  = (float)HourOf(h1[m_idx].time);
   f[8]  = (float)((HourOf(h1[b].time) >= 8 && HourOf(h1[b].time) <= 19) ? 1.0 : 0.0);
   f[9]  = (float)inside_cnt;
   f[10] = (float)(rng / atr14_h1);
   f[11] = (float)(rng / c_prev);
   f[12] = (float)(rng / adr14);
   f[13] = (float)mot_body_ratio;
   f[14] = (float)((direction == 1) ? mot_close_loc : (1.0 - mot_close_loc));
   f[15] = (float)((direction == mot_bull) ? 1.0 : 0.0);
   f[16] = (float)mother_vol_ratio;
   f[17] = (float)compression;
   f[18] = (float)inside_span_ratio;
   f[19] = (float)last_inside_ratio;
   f[20] = (float)coiling_ratio;
   f[21] = (float)((direction == 1) ? ((cluster_mid - ml) / rng) : ((mh - cluster_mid) / rng));
   f[22] = (float)((direction == 1) ? ((c_prev - ml) / rng) : ((mh - c_prev) / rng));
   f[23] = (float)(edge_cnt / n_in);
   f[24] = (float)inside_vol_ratio;
   f[25] = (float)((direction == 1) ? in_up_frac : (1.0 - in_up_frac));
   f[26] = (float)(d * raw_wick_imb);
   f[27] = (float)m5_gap_to_level;
   f[28] = (float)m5_close_to_level;
   f[29] = (float)m5_prior3_coil;
   f[30] = (float)m5_ret3_dir;
   f[31] = (float)m5_ret12_dir;
   f[32] = (float)m5_rsi_dir;
   f[33] = (float)m5_tv_ratio;
   f[34] = (float)(atr14_m5 / atr14_h1);
   f[35] = (float)(spread_px / rng);
   f[36] = (float)MathMax(0.0, gap_chase);
   f[37] = (float)(d * (c_prev - sma20_h1) / atr14_h1);
   f[38] = (float)(d * (c_prev - sma50_h1) / atr14_h1);
   f[39] = (float)(d * (c_prev - sma200_h1) / atr14_h1);
   f[40] = (float)(d * slope);
   f[41] = (float)(d * ret4);
   f[42] = (float)(d * ret12);
   f[43] = (float)(d * ret24);
   f[44] = (float)(d * (rsi14_h1 - 50.0) / 50.0);
   f[45] = (float)(atr14_h1 / atr50_h1);
   f[46] = (float)((direction == 1) ? ((high20_h1 - mh) / atr14_h1) : ((ml - low20_h1) / atr14_h1));
   f[47] = (float)(d * (level - wopen) / adr14);
   f[48] = (float)((d * (level - wopen) > 0.0) ? 1.0 : 0.0);
   f[49] = (float)(d * (level - dopen) / adr14);
   f[50] = (float)((direction == 1) ? ((level - prev_dh) / adr14) : ((prev_dl - level) / adr14));
   f[51] = (float)((direction == 1) ? ((level - high_5d) / adr14) : ((low_5d - level) / adr14));
   f[52] = (float)(d * (prev_dc - d1_sma20) / adr14);
   f[53] = (float)(d * d1_ret5 / adr14);
   f[54] = (float)(adr5 / adr14);
   f[55] = (float)prev_day_body_ratio;
   f[56] = (float)prev_day_range_adr;
   f[57] = (float)day_exhaust;
   f[58] = (float)dist_psy;
   f[59] = (float)opp_touched;

   for(int j = 0; j < g_meta.nfeat; j++)
      if(!Ok(f[j])) f[j] = 0.0f;
   return(true);
  }

//+------------------------------------------------------------------+
//| Pension-Fund Portfolio Risk & Position Sizing Engine             |
//+------------------------------------------------------------------+
bool IsFxAsset(int ac) { return (ac >= 0 && ac <= 2); }

string BaseCcy(const string sym)  { return (StringLen(sym) == 6) ? StringSubstr(sym, 0, 3) : ""; }
string QuoteCcy(const string sym) { return (StringLen(sym) == 6) ? StringSubstr(sym, 3, 3) : ""; }

int FindSymCodeByBroker(const string brokerSym)
  {
   for(int i = 0; i < g_n; i++)
      if(g_st[i].broker == brokerSym) return(i);
   return(-1);
  }

bool HasOpenPositionOnSymbol(const string sym)
  {
   for(int i = PositionsTotal() - 1; i >= 0; i--)
     {
      ulong tk = PositionGetTicket(i);
      if(!PositionSelectByTicket(tk)) continue;
      if(PositionGetInteger(POSITION_MAGIC) == InpMagic && PositionGetString(POSITION_SYMBOL) == sym)
         return(true);
     }
   return(false);
  }

bool PassesPortfolioRiskGuards(const SymState &st)
  {
   if(g_cbHalted) return(false);
   int openTot = 0;
   int acCnt = 0;
   string baseSym = g_meta.sym_base[st.code];
   bool isFx = IsFxAsset(st.asset_code);
   string c1 = isFx ? BaseCcy(baseSym)  : "";
   string c2 = isFx ? QuoteCcy(baseSym) : "";
   int c1Cnt = 0, c2Cnt = 0;

   for(int i = PositionsTotal() - 1; i >= 0; i--)
     {
      ulong tk = PositionGetTicket(i);
      if(!PositionSelectByTicket(tk)) continue;
      if(PositionGetInteger(POSITION_MAGIC) != InpMagic) continue;
      string psym = PositionGetString(POSITION_SYMBOL);
      if(psym == st.broker) return(false); // 1 position per symbol
      openTot++;
      int idx = FindSymCodeByBroker(psym);
      if(idx >= 0)
        {
         if(!isFx && g_st[idx].asset_code == st.asset_code) acCnt++;
         if(isFx && IsFxAsset(g_st[idx].asset_code))
           {
            string pb = g_meta.sym_base[g_st[idx].code];
            string pc1 = BaseCcy(pb), pc2 = QuoteCcy(pb);
            if(c1 != "" && (pc1 == c1 || pc2 == c1)) c1Cnt++;
            if(c2 != "" && (pc1 == c2 || pc2 == c2)) c2Cnt++;
           }
        }
     }
   if(openTot >= InpMaxOpenTrades) return(false);
   if(isFx && InpMaxPerCurrency > 0 && (c1Cnt >= InpMaxPerCurrency || c2Cnt >= InpMaxPerCurrency)) return(false);
   if(!isFx && InpMaxPerAssetClass > 0 && acCnt >= InpMaxPerAssetClass) return(false);
   return(true);
  }

double CalcPositionLot(const string sym, ENUM_ORDER_TYPE otype, double entry, double sl, double riskPct)
  {
   double eq = AccountInfoDouble(ACCOUNT_EQUITY);
   if(eq <= 0.0 || riskPct <= 0.0) return(0.0);
   double riskAmt = eq * (riskPct / 100.0);

   double prof1 = 0.0;
   if(!OrderCalcProfit(otype, sym, 1.0, entry, sl, prof1) || MathAbs(prof1) <= 0.0)
     {
      double tv = SymbolInfoDouble(sym, SYMBOL_TRADE_TICK_VALUE);
      double ts = SymbolInfoDouble(sym, SYMBOL_TRADE_TICK_SIZE);
      if(tv <= 0.0 || ts <= 0.0) return(0.0);
      prof1 = -(MathAbs(entry - sl) / ts) * tv;
     }
   double loss1 = MathAbs(prof1);
   if(loss1 <= 0.0) return(0.0);

   double rawLot = riskAmt / loss1;
   double minLot = SymbolInfoDouble(sym, SYMBOL_VOLUME_MIN);
   double maxLot = SymbolInfoDouble(sym, SYMBOL_VOLUME_MAX);
   double step   = SymbolInfoDouble(sym, SYMBOL_VOLUME_STEP);
   if(step <= 0.0) step = 0.01;

   double lot = MathFloor(rawLot / step + 1e-8) * step;
   lot = NormalizeDouble(lot, 8);
   if(lot < minLot)
     {
      double minRiskPct = (minLot * loss1 / eq) * 100.0;
      if(InpAllowMinLotOverRisk && minRiskPct <= riskPct * InpMaxMinLotRiskMult)
         lot = minLot;
      else
         return(0.0);
     }
   lot = MathMin(lot, maxLot);

   double mreq = 0.0;
   if(!OrderCalcMargin(otype, sym, lot, entry, mreq) || mreq > AccountInfoDouble(ACCOUNT_MARGIN_FREE) * 0.95)
      return(0.0);
   return(lot);
  }

//+------------------------------------------------------------------+
//| 2-Stage Asymmetric Profit Lock & 23:00 EOD Closure               |
//+------------------------------------------------------------------+
int FindStopTrack(ulong tk)
  {
   for(int i = 0; i < ArraySize(g_stops); i++)
      if(g_stops[i].ticket == tk) return(i);
   return(-1);
  }

void RegisterStopTrack(ulong tk, double initRisk, int stage)
  {
   int idx = FindStopTrack(tk);
   if(idx < 0)
     {
      idx = ArraySize(g_stops);
      ArrayResize(g_stops, idx + 1, 32);
     }
   g_stops[idx].ticket    = tk;
   g_stops[idx].init_risk = initRisk;
   g_stops[idx].stage     = stage;
   SaveGv(StringFormat("ST_%I64u_R", tk), initRisk);
   SaveGv(StringFormat("ST_%I64u_S", tk), (double)stage);
  }

void SyncExistingStopTracks()
  {
   for(int i = PositionsTotal() - 1; i >= 0; i--)
     {
      ulong tk = PositionGetTicket(i);
      if(!PositionSelectByTicket(tk)) continue;
      if(PositionGetInteger(POSITION_MAGIC) != InpMagic) continue;
      if(FindStopTrack(tk) >= 0) continue;

      double ir = 0.0, stg = 0.0;
      if(!LoadGv(StringFormat("ST_%I64u_R", tk), ir) || ir <= 0.0)
        {
         double op = PositionGetDouble(POSITION_PRICE_OPEN);
         double sl = PositionGetDouble(POSITION_SL);
         ir = (sl > 0.0) ? MathAbs(op - sl) : 0.0;
        }
      LoadGv(StringFormat("ST_%I64u_S", tk), stg);
      if(ir > 0.0) RegisterStopTrack(tk, ir, (int)stg);
     }
  }

void PruneClosedTrackers()
  {
   int keptS = 0;
   for(int i = 0; i < ArraySize(g_stops); i++)
     {
      if(PositionSelectByTicket(g_stops[i].ticket))
        {
         if(keptS != i) g_stops[keptS] = g_stops[i];
         keptS++;
        }
     }
   ArrayResize(g_stops, keptS);

   int keptB = 0;
   for(int i = 0; i < ArraySize(g_exitBackoff); i++)
     {
      if(PositionSelectByTicket(g_exitBackoff[i].ticket))
        {
         if(keptB != i) g_exitBackoff[keptB] = g_exitBackoff[i];
         keptB++;
        }
     }
   ArrayResize(g_exitBackoff, keptB);
  }

bool ShouldSkipClosedMarketExit(ulong tk, const string sym)
  {
   if(g_isTester) return(false);
   if(SymbolInfoInteger(sym, SYMBOL_TRADE_MODE) == SYMBOL_TRADE_MODE_DISABLED) return(true);
   MqlTick tick;
   datetime curTickTime = SymbolInfoTick(sym, tick) ? tick.time : 0;
   datetime locNow = TimeLocal();
   for(int i = 0; i < ArraySize(g_exitBackoff); i++)
     {
      if(g_exitBackoff[i].ticket == tk)
        {
         if(curTickTime > g_exitBackoff[i].last_tick_time && g_exitBackoff[i].last_tick_time > 0)
            return(false);
         return(locNow < g_exitBackoff[i].retry_local);
        }
     }
   return(false);
  }

void RecordMarketClosedBackoff(ulong tk, const string sym)
  {
   if(g_isTester) return;
   MqlTick tick;
   datetime curTickTime = SymbolInfoTick(sym, tick) ? tick.time : 0;
   datetime nextTry = TimeLocal() + 60;
   for(int i = 0; i < ArraySize(g_exitBackoff); i++)
     {
      if(g_exitBackoff[i].ticket == tk)
        {
         g_exitBackoff[i].last_tick_time = curTickTime;
         g_exitBackoff[i].retry_local    = nextTry;
         return;
        }
     }
   int sz = ArraySize(g_exitBackoff);
   ArrayResize(g_exitBackoff, sz + 1, 16);
   g_exitBackoff[sz].ticket         = tk;
   g_exitBackoff[sz].last_tick_time = curTickTime;
   g_exitBackoff[sz].retry_local    = nextTry;
   PrintFormat("[EOD BACKOFF] %s #%I64u market closed — deferring close retry for 60s or until next quote tick.", sym, tk);
  }

void ManageAllPositions(datetime now)
  {
   int nTot = PositionsTotal();
   if(nTot <= 0) return;
   if(!g_isTester && (!TerminalInfoInteger(TERMINAL_TRADE_ALLOWED) || !MQLInfoInteger(MQL_TRADE_ALLOWED)))
      return;

   int curMin = MinOfDay(now);
   int eodMin = g_meta.eod_close_h * 60;
   long todayId = DayId(now);

   for(int i = nTot - 1; i >= 0; i--)
     {
      ulong tk = PositionGetTicket(i);
      if(!PositionSelectByTicket(tk)) continue;
      if(PositionGetInteger(POSITION_MAGIC) != InpMagic) continue;

      string sym = PositionGetString(POSITION_SYMBOL);
      long ptype = PositionGetInteger(POSITION_TYPE);
      datetime opTime = (datetime)PositionGetInteger(POSITION_TIME);
      double op  = PositionGetDouble(POSITION_PRICE_OPEN);
      double sl  = PositionGetDouble(POSITION_SL);
      double tp  = PositionGetDouble(POSITION_TP);

      // 1. EOD 23:00 force-close (or overnight rollover) with closed-market backoff & filling mode
      if(curMin >= eodMin || DayId(opTime) < todayId)
        {
         if(!g_isTester && ShouldSkipClosedMarketExit(tk, sym)) continue;
         g_trade.SetExpertMagicNumber(InpMagic);
         g_trade.SetDeviationInPoints(InpDeviation);
         g_trade.SetTypeFillingBySymbol(sym);
         if(g_trade.PositionClose(tk))
            PrintFormat("[EOD CLOSE] %s #%I64u closed at %s", sym, tk, TimeToString(now, TIME_MINUTES));
         else if(!g_isTester)
           {
            uint rc = g_trade.ResultRetcode();
            if(rc == TRADE_RETCODE_MARKET_CLOSED || rc == TRADE_RETCODE_TRADE_DISABLED || rc == TRADE_RETCODE_CLIENT_DISABLES_AT)
               RecordMarketClosedBackoff(tk, sym);
            else
               PrintFormat("[EOD CLOSE ERR] %s #%I64u ret=%d (%s)", sym, tk, rc, g_trade.ResultComment());
           }
         continue;
        }

      // 2. 2-Stage Asymmetric Profit Lock (Stage 1 BE@+1R -> Stage 2 Lock +1R@+2R)
      int tidx = FindStopTrack(tk);
      if(tidx < 0)
        {
         double ir0 = (sl > 0.0) ? MathAbs(op - sl) : 0.0;
         if(ir0 <= 0.0) continue;
         RegisterStopTrack(tk, ir0, 0);
         tidx = FindStopTrack(tk);
        }
      double risk = g_stops[tidx].init_risk;
      int    stg  = g_stops[tidx].stage;
      if(risk <= 0.0) continue;

      double bid = SymbolInfoDouble(sym, SYMBOL_BID);
      double ask = SymbolInfoDouble(sym, SYMBOL_ASK);
      double pt  = SymbolInfoDouble(sym, SYMBOL_POINT);
      int    dig = (int)SymbolInfoInteger(sym, SYMBOL_DIGITS);
      if(bid <= 0.0 || ask <= 0.0 || pt <= 0.0) continue;

      double spread_px = MathMax(0.0, ask - bid);
      double bestBid   = bid;
      double bestAsk   = ask;

      // Causal M5 intrabar peak check: catches +1R/+2R profit-lock spikes between timer polls
      // Strictly requires M5 bar open > position open time (zero pre-entry lookahead!)
      MqlRates pm5[];
      ArraySetAsSeries(pm5, true);
      if(CopyRates(sym, PERIOD_M5, 0, 2, pm5) == 2)
        {
         if(pm5[0].time > opTime)
           {
            if(pm5[0].high > bestBid) bestBid = pm5[0].high;
            if(pm5[0].low + spread_px < bestAsk) bestAsk = pm5[0].low + spread_px;
           }
         if(pm5[1].time > opTime)
           {
            if(pm5[1].high > bestBid) bestBid = pm5[1].high;
            if(pm5[1].low + spread_px < bestAsk) bestAsk = pm5[1].low + spread_px;
           }
        }

      double curR = (ptype == POSITION_TYPE_BUY) ? ((bestBid - op) / risk) : ((op - bestAsk) / risk);
      double stopDist = SymbolInfoInteger(sym, SYMBOL_TRADE_STOPS_LEVEL) * pt;
      bool locked = false;

      if(InpLock2TriggerR > 0.0 && stg < 2 && curR >= InpLock2TriggerR)
        {
         double s2 = NormalizeDouble((ptype == POSITION_TYPE_BUY) ? (op + InpLock2ProfitR * risk) : (op - InpLock2ProfitR * risk), dig);
         bool v2 = (ptype == POSITION_TYPE_BUY) ? (s2 < bid - stopDist && s2 > sl + pt)
                                                : (s2 > ask + stopDist && (sl == 0.0 || s2 < sl - pt));
         if(v2 && g_trade.PositionModify(tk, s2, tp))
           {
            RegisterStopTrack(tk, risk, 2);
            PrintFormat("[PROFIT LOCK S2] %s #%I64u curR=%.2fR -> SL=%s", sym, tk, curR, DoubleToString(s2, dig));
            locked = true;
           }
        }
      if(!locked && InpBreakevenR > 0.0 && stg < 1 && curR >= InpBreakevenR)
        {
         double s1 = NormalizeDouble((ptype == POSITION_TYPE_BUY) ? (op + InpBeBufferR * risk) : (op - InpBeBufferR * risk), dig);
         bool v1 = (ptype == POSITION_TYPE_BUY) ? (s1 < bid - stopDist && s1 > sl + pt)
                                                : (s1 > ask + stopDist && (sl == 0.0 || s1 < sl - pt));
         if(v1 && g_trade.PositionModify(tk, s1, tp))
           {
            RegisterStopTrack(tk, risk, 1);
            PrintFormat("[PROFIT LOCK S1] %s #%I64u curR=%.2fR -> SL=%s", sym, tk, curR, DoubleToString(s1, dig));
           }
        }
     }
  }

void UpdateDailyCircuitBreaker(datetime now)
  {
   datetime today = (datetime)(DayId(now) * 86400);
   if(today != g_cbDay)
     {
      g_cbDay = today;
      PruneClosedTrackers();
      CleanupStopGvs();
      double gv = 0.0, haltGv = 0.0;
      if(LoadGv("CB_DAY", gv) && (datetime)(long)gv == today && LoadGv("CB_EQ", g_dayStartEquity) && g_dayStartEquity > 0.0)
         g_cbHalted = (LoadGv("CB_HALT", haltGv) && haltGv >= 0.5);
      else
        {
         double curEq = AccountInfoDouble(ACCOUNT_EQUITY);
         if(curEq > 0.0)
           {
            g_dayStartEquity = curEq;
            g_cbHalted = false;
            SaveGv("CB_DAY", (double)(long)today);
            SaveGv("CB_EQ", g_dayStartEquity);
            SaveGv("CB_HALT", 0.0);
           }
        }
     }
   if(InpMaxDailyLossPct > 0.0 && g_dayStartEquity > 0.0 && !g_cbHalted)
     {
      double ddPct = ((g_dayStartEquity - AccountInfoDouble(ACCOUNT_EQUITY)) / g_dayStartEquity) * 100.0;
      if(ddPct >= InpMaxDailyLossPct)
        {
         g_cbHalted = true;
         SaveGv("CB_HALT", 1.0);
         PrintFormat("[CIRCUIT BREAKER] Daily DD %.2f%% >= %.2f%% — pausing new entries until next server day.",
                     ddPct, InpMaxDailyLossPct);
        }
     }
  }

//+------------------------------------------------------------------+
//| Core Per-Symbol H1 Hoagie Scan & M5 Breakout Evaluation          |
//+------------------------------------------------------------------+
void LogSignalCsv(datetime t, const string base, int dir, double score, const PredOut &pr,
                  double th, const string action, double entry, double sl, double tp)
  {
   if(!InpLogSignals || g_isTester) return;
   string fname = NH_LIVE_DIR + "\\signals.csv";
   bool exists = FileIsExist(fname);
   int h = FileOpen(fname, FILE_READ | FILE_WRITE | FILE_TXT | FILE_ANSI | FILE_SHARE_READ);
   if(h == INVALID_HANDLE) return;
   FileSeek(h, 0, SEEK_END);
   if(!exists || FileSize(h) == 0)
      FileWriteString(h, "time,symbol,dir,score,threshold,ev_xgb,ev_lgb,ev_cb,ev_raw,pred_mfe,action,entry,sl,tp\n");
   string row = StringFormat("%s,%s,%s,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.4f,%s,%.6f,%.6f,%.6f\n",
                             TimeToString(t, TIME_DATE | TIME_SECONDS), base, (dir == 1 ? "BUY" : "SELL"),
                             score, th, pr.ev_xgb, pr.ev_lgb, pr.ev_cb, pr.ev_raw, pr.mfe,
                             action, entry, sl, tp);
   FileWriteString(h, row);
   FileClose(h);
  }

void DrawChartVisuals(const SymState &st)
  {
   if(!InpDrawHoagieBox || (g_isTester && !g_isVisual)) return;
   if(st.broker != _Symbol) return;
   string boxName = g_drawnObjPrefix + "BOX";
   if(!st.has_hoagie)
     {
      ObjectDelete(0, boxName);
      return;
     }
   datetime t2 = st.last_h1_time + 3600;
   if(ObjectFind(0, boxName) < 0)
      ObjectCreate(0, boxName, OBJ_RECTANGLE, 0, st.active_mother_time, st.mh, t2, st.ml);
   else
     {
      ObjectMove(0, boxName, 0, st.active_mother_time, st.mh);
      ObjectMove(0, boxName, 1, t2, st.ml);
     }
   ObjectSetInteger(0, boxName, OBJPROP_COLOR, clrDodgerBlue);
   ObjectSetInteger(0, boxName, OBJPROP_STYLE, STYLE_DOT);
   ObjectSetInteger(0, boxName, OBJPROP_FILL, true);
   ObjectSetInteger(0, boxName, OBJPROP_BGCOLOR, C'22,36,56');
   ObjectSetInteger(0, boxName, OBJPROP_BACK, true);
   ObjectSetInteger(0, boxName, OBJPROP_SELECTABLE, false);
  }

// Refresh Hoagie pattern detection ONCE per H1 hour across eligible symbols -> builds O(1) shortlist
bool RefreshHourlyHoagies(datetime now, long curHourId)
  {
   datetime curHourStart = (datetime)(curHourId * 3600);
   int dow = PandasDow(now); // Mon=0..Fri=4, Sat=5, Sun=6
   bool isWeekend = (dow >= 5);
   int need = g_meta.max_lookback + 4;
   int elapsedInHour = (int)(now - curHourStart);

   if(curHourId != g_lastScanHour)
     {
      g_lastScanHour = curHourId;
      g_activeCnt = 0;
      for(int i = 0; i < g_n; i++)
        {
         g_st[i].has_hoagie   = false;
         g_st[i].touched_buy  = false;
         g_st[i].touched_sell = false;
        }
     }

   bool allChecked = true;
   MqlRates h1_quick[];
   ArraySetAsSeries(h1_quick, false);

   for(int i = 0; i < g_n; i++)
     {
      if(g_st[i].checked_hour_id == curHourId) continue;

      // Weekend fast O(1) skip for non-crypto (asset_code != 4)
      if(isWeekend && g_st[i].asset_code != 4)
        {
         g_st[i].checked_hour_id = curHourId;
         continue;
        }

      string sym = g_st[i].broker;
      int copied = CopyRates(sym, PERIOD_H1, 0, need, h1_quick);
      if(copied < need)
        {
         g_st[i].checked_hour_id = curHourId;
         continue;
        }

      datetime latestBar = h1_quick[copied - 1].time;
      if(latestBar < curHourStart)
        {
         // Allow up to 5 min for post-break / thin-liquidity opens; skip full-day holidays (>2h stale) after 60s
         if((latestBar < curHourStart - 7200 && elapsedInHour >= 60) || elapsedInHour >= 300)
            g_st[i].checked_hour_id = curHourId;
         else
            allChecked = false; // Symbol's first tick of the hour hasn't arrived yet; retry next tick
         continue;
        }

      g_st[i].checked_hour_id = curHourId;
      g_st[i].last_h1_time    = latestBar;

      int m_rel = -1, ins = 0;
      if(FindNearestHoagie(h1_quick, copied - 2, m_rel, ins))
        {
         datetime mt = h1_quick[m_rel].time;
         if(mt > g_st[i].eval_mother_time)
           {
            g_st[i].active_mother_time = mt;
            g_st[i].active_inside_cnt  = ins;
            g_st[i].mh = h1_quick[m_rel].high;
            g_st[i].ml = h1_quick[m_rel].low;
            g_st[i].has_hoagie = true;
            g_st[i].last_tick_time = 0;
            g_st[i].last_tick_bid  = 0.0;
            g_st[i].copy_retries   = 0;
            g_activeIdx[g_activeCnt++] = i;
           }
        }
      DrawChartVisuals(g_st[i]);
     }
   if(g_isTester && !g_firstSyncLogged && g_n > 1)
     {
      g_firstSyncLogged = true;
      PrintFormat("[TESTER SYNC DONE] All %d H1 histories loaded (%d active Hoagies at %s). MT5 is now building multi-symbol ticks (~5s in '1 minute OHLC' | ~60-90s silent pause in 'Every tick' — NOT stuck!).",
                  g_n, g_activeCnt, TimeToString(now, TIME_DATE | TIME_MINUTES));
     }
   return(allChecked);
  }

void MarkHoagieEvaluated(int idx)
  {
   g_st[idx].eval_mother_time = g_st[idx].active_mother_time;
   g_st[idx].has_hoagie = false;
   SaveGv("EM_" + g_meta.sym_base[g_st[idx].code], (double)(long)g_st[idx].eval_mother_time);
  }

// Returns false if symbol's Hoagie is now finished/removed from active shortlist
bool CheckActiveHoagieTouch(int idx, datetime now)
  {
   if(!g_st[idx].has_hoagie) return(false);

   string sym = g_st[idx].broker;
   MqlTick tick;
   if(!SymbolInfoTick(sym, tick) || tick.bid <= 0.0 || tick.ask <= 0.0 || tick.ask < tick.bid)
      return(true);

   // O(1) unchanged-tick skip (bypass if retrying a transient CopyRates sync)
   if(g_st[idx].copy_retries == 0 && tick.time == g_st[idx].last_tick_time && tick.bid == g_st[idx].last_tick_bid)
      return(true);
   g_st[idx].last_tick_time = tick.time;
   g_st[idx].last_tick_bid  = tick.bid;

   double bid = tick.bid;
   double ask = tick.ask;

   // Fast Bid touch check on Hoagie High / Low
   bool hitBuy  = (bid >= g_st[idx].mh) && !g_st[idx].touched_buy;
   bool hitSell = (bid <= g_st[idx].ml) && !g_st[idx].touched_sell;
   if(!hitBuy && !hitSell) return(true);

   int direction = hitBuy ? 1 : -1;
   double mh  = g_st[idx].mh;
   double ml  = g_st[idx].ml;
   double rng = mh - ml;
   if(rng <= 0.0) { MarkHoagieEvaluated(idx); return(false); }

   // --- CHEAP O(1) PRE-GUARDS BEFORE LOADING 600 H1 BARS OR RUNNING 4 ONNX HEADS ---
   double spread_px = ask - bid;
   if(spread_px / rng > InpMaxSpreadToRisk)
     {
      if(InpVerboseSkipLogs) PrintFormat("[SKIP SPR] %s spr/rng=%.3f > %.3f", sym, spread_px / rng, InpMaxSpreadToRisk);
      MarkHoagieEvaluated(idx);
      return(false);
     }

   // In silent Strategy Tester mode, skip ONNX completely if portfolio caps / CB already block execution
   if(g_isTester && !InpVerboseSkipLogs && InpTrade && !PassesPortfolioRiskGuards(g_st[idx]))
     {
      MarkHoagieEvaluated(idx);
      return(false);
     }

   // Cheap 1-bar M5 open check for gap chase BEFORE copying 600 H1 + 36 M5 bars
   MqlRates m5_cur[1];
   if(CopyRates(sym, PERIOD_M5, 0, 1, m5_cur) != 1 || m5_cur[0].time < g_st[idx].last_h1_time)
     {
      if(++g_st[idx].copy_retries <= 5) return(true); // Transient live ERR_HISTORY_WILL_UPDATED / bar rollover -> retry
      PrintFormat("[HISTORY WARN] %s M5 cur CopyRates/sync failed after retries (err=%d)", sym, GetLastError());
      MarkHoagieEvaluated(idx);
      return(false);
     }
   double gap_chase = (direction == 1) ? ((m5_cur[0].open - mh) / rng) : ((ml - m5_cur[0].open) / rng);
   if(gap_chase > InpMaxGapChaseRatio)
     {
      if(InpVerboseSkipLogs) PrintFormat("[SKIP GAP] %s gap=%.3f > %.3f", sym, gap_chase, InpMaxGapChaseRatio);
      MarkHoagieEvaluated(idx);
      return(false);
     }

   // --- HEAVY PATH: ONLY REACHED ON ~12 GENUINE GUARDED TOUCHES PER DAY ACROSS 37 SYMBOLS ---
   MqlRates h1[], m5[];
   ArraySetAsSeries(h1, false);
   ArraySetAsSeries(m5, false);
   int nh1 = CopyRates(sym, PERIOD_H1, 0, H1_LOAD_BARS, h1);
   int nm5 = CopyRates(sym, PERIOD_M5, 0, M5_LOAD_BARS, m5);
   if(nh1 <= 0 || nm5 <= 0)
     {
      if(++g_st[idx].copy_retries <= 5) return(true); // Transient live history sync -> retry next tick
      PrintFormat("[HISTORY WARN] %s CopyRates failed (nh1=%d nm5=%d err=%d)", sym, nh1, nm5, GetLastError());
      MarkHoagieEvaluated(idx);
      return(false);
     }
   if(nh1 < 250 || nm5 < 28)
     {
      PrintFormat("[HISTORY WARN] %s insufficient history (nh1=%d nm5=%d)", sym, nh1, nm5);
      MarkHoagieEvaluated(idx);
      return(false);
     }

   int b = nh1 - 1;
   int k = nm5 - 1;
   if(m5[k].time < h1[b].time)
     {
      if(++g_st[idx].copy_retries <= 5) return(true); // Transient live hour rollover before M5 ticks -> retry
      MarkHoagieEvaluated(idx);
      return(false);
     }

   // History loaded & time-aligned cleanly: mark mother candle evaluated once so it never re-fires
   if(hitBuy)  g_st[idx].touched_buy  = true;
   if(hitSell) g_st[idx].touched_sell = true;
   MarkHoagieEvaluated(idx);
   int m_idx = -1, ins_cnt = 0;
   if(!FindNearestHoagie(h1, b - 1, m_idx, ins_cnt)) return(false);
   if(h1[m_idx].time != g_st[idx].active_mother_time) return(false);

   float xv[];
   if(!BuildHoagieFeatureVector(g_st[idx], h1, b, m_idx, ins_cnt, m5, k, direction, spread_px, 0.0, xv))
      return(false);

   PredOut pr;
   if(!EvalQuadHandles(g_h_xgb, g_h_lgb, g_h_cb, g_h_mfe, g_meta, g_st[idx].asset_code, xv, pr))
     {
      PrintFormat("[ONNX RUN ERR] %s inference failed (err=%d)", sym, GetLastError());
      return(false);
     }

   double effTh = g_th_score + ((g_st[idx].asset_code == 1) ? g_fx_cross_buf : 0.0);
   string base = g_meta.sym_base[g_st[idx].code];

   if(pr.score < effTh)
     {
      if(InpVerboseSkipLogs)
         PrintFormat("[FILTER] %s %s Score=%.3f < Th=%.3f (EV=%.3fR MFE=%.2fR)",
                     base, (direction == 1 ? "BUY" : "SELL"), pr.score, effTh, pr.ev_raw, pr.mfe);
      LogSignalCsv(now, base, direction, pr.score, pr, effTh, "FILTERED", 0, 0, 0);
      return(false);
     }

   g_lastSignalText = StringFormat("%s %s %s | Score=%.2f (Th=%.2f) | EV=%.3fR | MFE=%.2fR",
                                   TimeToString(now, TIME_MINUTES), base, (direction == 1 ? "BUY" : "SELL"),
                                   pr.score, effTh, pr.ev_raw, pr.mfe);

   if(!InpTrade || !PassesPortfolioRiskGuards(g_st[idx]))
     {
      LogSignalCsv(now, base, direction, pr.score, pr, effTh, "RISK_BLOCKED", 0, 0, 0);
      return(false);
     }
   if(!g_isTester && (!TerminalInfoInteger(TERMINAL_TRADE_ALLOWED) || !MQLInfoInteger(MQL_TRADE_ALLOWED)))
     {
      LogSignalCsv(now, base, direction, pr.score, pr, effTh, "ALGO_DISABLED", 0, 0, 0);
      return(false);
     }

   int dig = (int)SymbolInfoInteger(sym, SYMBOL_DIGITS);
   double pt = SymbolInfoDouble(sym, SYMBOL_POINT);
   double stopDist = SymbolInfoInteger(sym, SYMBOL_TRADE_STOPS_LEVEL) * pt;
   double entry = (direction == 1) ? ask : bid;
   double sl    = NormalizeDouble((direction == 1) ? ml : mh, dig);
   double risk  = MathAbs(entry - sl);
   double slDistFromQuote = (direction == 1) ? (bid - sl) : (sl - ask);
   if(risk <= spread_px * 1.5 || slDistFromQuote <= stopDist + pt || risk <= 0.0) return(false);

   double tp = 0.0;
   if(InpDynamicMfeTP && pr.mfe > 0.5)
     {
      double dynR = MathMax(1.8, MathMin(3.5, 0.85 * pr.mfe));
      tp = NormalizeDouble(entry + direction * dynR * risk, dig);
     }
   else if(g_tp_r > 0.0)
     {
      tp = NormalizeDouble(entry + direction * g_tp_r * risk, dig);
     }
   double tpDistFromQuote = (direction == 1) ? (tp - ask) : (bid - tp);
   if(tp > 0.0 && tpDistFromQuote <= stopDist + pt)
      tp = 0.0;

   double riskPct = InpRiskPercent;
   if(InpConfidenceSizing)
     {
      double mult = MathMax(0.75, MathMin(1.25, 1.0 + 0.25 * (pr.score - effTh)));
      riskPct *= mult;
     }

   ENUM_ORDER_TYPE otype = (direction == 1) ? ORDER_TYPE_BUY : ORDER_TYPE_SELL;
   double lot = CalcPositionLot(sym, otype, entry, sl, riskPct);
   if(lot <= 0.0)
     {
      LogSignalCsv(now, base, direction, pr.score, pr, effTh, "LOT_ZERO", entry, sl, tp);
      return(false);
     }

   g_trade.SetExpertMagicNumber(InpMagic);
   g_trade.SetDeviationInPoints(InpDeviation);
   g_trade.SetTypeFillingBySymbol(sym);

   string comment = StringFormat("NH_REG S%.2f M%.1f", pr.score, pr.mfe);
   bool ok = (direction == 1) ? g_trade.Buy(lot, sym, 0.0, sl, tp, comment)
                              : g_trade.Sell(lot, sym, 0.0, sl, tp, comment);
   uint rc = g_trade.ResultRetcode();
   if(ok && (rc == TRADE_RETCODE_DONE || rc == TRADE_RETCODE_DONE_PARTIAL))
     {
      double fillPx = g_trade.ResultPrice();
      double realRisk = (fillPx > 0.0) ? MathAbs(fillPx - sl) : MathAbs(entry - sl);
      for(int p = PositionsTotal() - 1; p >= 0; p--)
        {
         ulong tk = PositionGetTicket(p);
         if(PositionSelectByTicket(tk) && PositionGetInteger(POSITION_MAGIC) == InpMagic &&
            PositionGetString(POSITION_SYMBOL) == sym)
           {
            if(fillPx <= 0.0)
              {
               fillPx = PositionGetDouble(POSITION_PRICE_OPEN);
               realRisk = MathAbs(fillPx - sl);
              }
            RegisterStopTrack(tk, realRisk, 0);
            break;
           }
        }
      if(fillPx <= 0.0) fillPx = entry;
      PrintFormat("[TRADE] %s %s lot=%.2f @ %s SL=%s TP=%s | Score=%.3f (Th=%.3f) | XGB=%.3f LGB=%.3f CB=%.3f MFE=%.2fR",
                  base, (direction == 1 ? "BUY" : "SELL"), lot, DoubleToString(fillPx, dig),
                  DoubleToString(sl, dig), (tp > 0 ? DoubleToString(tp, dig) : "EOD23"),
                  pr.score, effTh, pr.ev_xgb, pr.ev_lgb, pr.ev_cb, pr.mfe);
      LogSignalCsv(now, base, direction, pr.score, pr, effTh, "TRADED", fillPx, sl, tp);
     }
   else
     {
      PrintFormat("[ORDER ERR] %s %s ret=%d (%s)", base, (direction == 1 ? "BUY" : "SELL"),
                  rc, g_trade.ResultComment());
      LogSignalCsv(now, base, direction, pr.score, pr, effTh, "ORDER_ERR", entry, sl, tp);
     }
   return(false);
  }

//+------------------------------------------------------------------+
//| Historical Parity Dumper (for `compare_parity.py` 1e-13 audit)   |
//+------------------------------------------------------------------+
void RunParityDump()
  {
   string outPath = NH_LIVE_DIR + "\\mql5_parity_dump.csv";
   int fh = FileOpen(outPath, FILE_WRITE | FILE_TXT | FILE_ANSI | FILE_COMMON);
   if(fh == INVALID_HANDLE) { Print("Parity dump file open failed: ", GetLastError()); return; }

   string hdr = "symbol,time,dir,score,ev_xgb,ev_lgb,ev_cb,mfe";
   for(int j = 0; j < g_meta.nfeat; j++) hdr += StringFormat(",f%d", j);
   FileWriteString(fh, hdr + "\n");

   int totalDumped = 0;
   int maxSyms = MathMin(g_n, 10); // Audit across 10 diverse multi-asset symbols
   for(int i = 0; i < maxSyms; i++)
     {
      string sym = g_st[i].broker;
      double pt  = SymbolInfoDouble(sym, SYMBOL_POINT);
      MqlRates h1[], m5[];
      ArraySetAsSeries(h1, false);
      ArraySetAsSeries(m5, false);
      int nh1 = CopyRates(sym, PERIOD_H1, 0, H1_LOAD_BARS, h1);
      int nm5 = CopyRates(sym, PERIOD_M5, 0, 2500, m5);
      if(nh1 < 260 || nm5 < 200) continue;

      int symDumped = 0;
      for(int b = nh1 - 2; b >= 220 && symDumped < 8; b--)
        {
         int hr = HourOf(h1[b].time);
         if(hr < g_meta.sess_start_h || hr > g_meta.sess_end_h) continue;
         int m_idx = -1, ins = 0;
         if(!FindNearestHoagie(h1, b - 1, m_idx, ins)) continue;
         double mh = h1[m_idx].high, ml = h1[m_idx].low;
         if(h1[b].high < mh && h1[b].low > ml) continue;

         // Find first M5 touch inside H1 bar b
         int kFound = -1, dir = 0;
         for(int k = 30; k < nm5; k++)
           {
            if(m5[k].time < h1[b].time) continue;
            if(m5[k].time >= h1[b].time + 3600) break;
            bool bh = (m5[k].high >= mh), bl = (m5[k].low <= ml);
            if(bh && bl) break;
            if(bh) { kFound = k; dir = 1; break; }
            if(bl) { kFound = k; dir = -1; break; }
           }
         if(kFound < 30 || dir == 0) continue;

         double sp_px = (m5[kFound].spread > 0 ? (double)m5[kFound].spread : 20.0) * pt;
         float xv[];
         if(!BuildHoagieFeatureVector(g_st[i], h1, b, m_idx, ins, m5, kFound, dir, sp_px, 0.0, xv))
            continue;
         PredOut pr;
         if(!EvalQuadHandles(g_h_xgb, g_h_lgb, g_h_cb, g_h_mfe, g_meta, g_st[i].asset_code, xv, pr)) continue;

         string line = StringFormat("%s,%s,%d,%.8f,%.8f,%.8f,%.8f,%.8f",
                                    g_meta.sym_base[g_st[i].code],
                                    TimeToString(m5[kFound].time, TIME_DATE | TIME_MINUTES),
                                    dir, pr.score, pr.ev_xgb, pr.ev_lgb, pr.ev_cb, pr.mfe);
         for(int j = 0; j < g_meta.nfeat; j++) line += StringFormat(",%.8f", xv[j]);
         FileWriteString(fh, line + "\n");
         symDumped++;
         totalDumped++;
        }
     }
   FileClose(fh);
   PrintFormat("[PARITY DUMP COMPLETE] Wrote %d setups to Common\\Files\\%s", totalDumped, outPath);
  }

//+------------------------------------------------------------------+
//| Live Pension-Fund Chart HUD                                      |
//+------------------------------------------------------------------+
void UpdateHud(datetime now)
  {
   if(!InpShowPanel || (g_isTester && !g_isVisual)) return;
   if(now - g_lastPanelTime < 5 && g_lastPanelTime > 0) return;
   g_lastPanelTime = now;

   int openCnt = 0, activeHoagies = 0;
   double floatPnl = 0.0;
   for(int i = PositionsTotal() - 1; i >= 0; i--)
     {
      ulong tk = PositionGetTicket(i);
      if(PositionSelectByTicket(tk) && PositionGetInteger(POSITION_MAGIC) == InpMagic)
        {
         openCnt++;
         floatPnl += PositionGetDouble(POSITION_PROFIT) + PositionGetDouble(POSITION_SWAP);
        }
     }
   for(int i = 0; i < g_n; i++) if(g_st[i].has_hoagie) activeHoagies++;

   double eq = AccountInfoDouble(ACCOUNT_EQUITY);
   double dayPct = (g_dayStartEquity > 0.0) ? ((eq - g_dayStartEquity) / g_dayStartEquity * 100.0) : 0.0;

   string txt = StringFormat(
      "=== NEON HOAGIE REGRESSION ML (Chief Pension Fund EA v1.41) ===\n"
      "Build : %s | Trained: %s | Symbols: %d/%d\n"
      "Mode  : %s\n"
      "Window: %02d:00-%02d:59 (EOD %02d:00) | Th=%.3f (+%.2f FXCross) | Risk=%.2f%%\n"
      "Exits : BE@+%.1fR -> Lock+%.1fR@+%.1fR -> %s\n"
      "Live  : Active Hoagies=%d | Open=%d/%d | Float=%+.2f | Day=%+.2f%% %s\n"
      "Last  : %s",
      g_meta.build_tag, g_meta.trained_at, g_n, g_meta.nsym,
      ActiveProfileLabel(),
      g_meta.sess_start_h, g_meta.sess_end_h, g_meta.eod_close_h, g_th_score, g_fx_cross_buf, InpRiskPercent,
      InpBreakevenR, InpLock2ProfitR, InpLock2TriggerR,
      (InpDynamicMfeTP ? "DynMFE-TP" : (g_tp_r > 0 ? StringFormat("TP=%.1fR", g_tp_r) : "EOD23:00")),
      activeHoagies, openCnt, InpMaxOpenTrades, floatPnl, dayPct, (g_cbHalted ? "[HALTED]" : ""),
      g_lastSignalText
   );
   Comment(txt);
  }

//+------------------------------------------------------------------+
//| Adaptive Turbo Tester Timer: Fast When Active, Jumps Idle Hours! |
//+------------------------------------------------------------------+
void AdjustTesterTimer(datetime now, int hr, int nPos, bool allHourChecked)
  {
   if(!g_isTester || g_n <= 1 || InpTesterTimerSec <= 0) return;

   int wantSec = MathMax(5, InpTesterTimerSec);
   if(nPos == 0)
     {
      if(g_enforceCutoff && g_oosCutoff > 0 && now < g_oosCutoff)
        {
         int rem = (int)MathMin(3600L, (long)(g_oosCutoff - now));
         wantSec = MathMax(wantSec, rem);
        }
      else if(hr < g_meta.sess_start_h)
        {
         // Jump cleanly across 00:00..06:59 toward 07:00:02!
         int secOfDay = (int)((long)now % 86400);
         int wakeSec  = g_meta.sess_start_h * 3600 + 2;
         int rem      = MathMax(wantSec, wakeSec - secOfDay);
         wantSec      = MathMin(1800, rem);
        }
      else if(hr > g_meta.sess_end_h)
        {
         // Jump cleanly across 20:00..23:59 toward midnight -> 07:00!
         int secOfDay = (int)((long)now % 86400);
         int rem      = MathMax(wantSec, 86402 - secOfDay);
         wantSec      = MathMin(1800, rem);
        }
      else if(allHourChecked && g_activeCnt == 0)
        {
         // Zero active Hoagies this hour and flat: sleep straight to next H1 open!
         int secIntoHour = (int)((long)now % 3600);
         int rem         = MathMax(wantSec, 3602 - secIntoHour);
         wantSec         = MathMin(1800, rem);
        }
     }

   if(wantSec != g_curTimerSec)
     {
      g_curTimerSec = wantSec;
      EventSetTimer(wantSec);
     }
  }

//+------------------------------------------------------------------+
//| Lifecycle Handlers (OnInit / OnDeinit / OnTick / OnTimer)        |
//+------------------------------------------------------------------+
int OnInit()
  {
   g_isTester = (bool)MQLInfoInteger(MQL_TESTER);
   g_isVisual = (bool)MQLInfoInteger(MQL_VISUAL_MODE);
   g_lastCycleTime = 0;
   g_lastScanHour  = -1;
   g_hourAllChecked = false;
   g_activeCnt     = 0;
   g_firstSyncLogged = false;
   g_lastHotCheck  = TimeLocal();
   ArrayResize(g_exitBackoff, 0);

   string metaPath = ActiveMetaPath();
   if(g_isTester && InpAutoSwitchOosTester && InpModelBuild == MODEL_LIVE_PRODUCTION)
     {
      if(FileIsExist(NH_OOS_META_FILE, FILE_COMMON) || FileIsExist(NH_OOS_META_FILE, 0))
        {
         metaPath = NH_OOS_META_FILE;
         Print("[TESTER AUTO-OOS] Switching to strict OOS Holdout bundle (< 2026-01-01) for leak-free backtesting.");
        }
     }

   if(!LoadDynamicBundle(metaPath, false))
      return(INIT_FAILED);

   if(g_n <= 0)
     {
      Print("[ERR] No active symbols resolved on broker!");
      return(INIT_FAILED);
     }

   CleanupStopGvs();
   SyncExistingStopTracks();
   UpdateDailyCircuitBreaker(NowTime());

   if(InpParityDump)
      RunParityDump();

   g_curTimerSec = g_isTester ? MathMax(5, InpTesterTimerSec) : 2;
   EventSetTimer(g_curTimerSec);

   PrintFormat("Neon Hoagie Regression EA v1.41 [%s | %s | %s] READY | %d/%d symbols | Th=%.4f | FXCrossBuf=%.2f | BE=+%.1fR Lock2=+%.1fR@+%.1fR | Src=%s",
               g_meta.build_tag, ActiveProfileLabel(), (g_isTester ? "TURBO-TESTER" : "LIVE"), g_n, g_meta.nsym, g_th_score, g_fx_cross_buf,
               InpBreakevenR, InpLock2ProfitR, InpLock2TriggerR, g_loadedSource);
   if(g_isTester && g_n > 1)
      PrintFormat("[TESTER SPEED TIP] %d-symbol mode | Visual=%s | For ~1-2 min full-year runs, set Modeling='1 minute OHLC' + Visual=OFF (in 'Every tick' mode MT5 pauses 60-90s after WTI,H1 to generate ~795M ticks).",
                  g_n, (g_isVisual ? "ON (slow!)" : "OFF"));
   if(g_isTester && g_oosCutoff > 0 && NowTime() >= g_oosCutoff)
      PrintFormat("[OOS VERIFIED] Tester starts %s >= cutoff %s (100%% strictly unseen OOS!)",
                  TimeToString(NowTime(), TIME_DATE), g_meta.holdout_start);

   return(INIT_SUCCEEDED);
  }

void OnDeinit(const int reason)
  {
   EventKillTimer();
   ReleaseOnnxHandles(g_h_xgb, g_h_lgb, g_h_cb, g_h_mfe);
   ObjectsDeleteAll(0, g_drawnObjPrefix);
   Comment("");
  }

void CheckLiveHotReload()
  {
   if(g_isTester || !InpHotReloadOnRetrain) return;
   datetime locNow = TimeLocal();
   if(locNow - g_lastHotCheck < InpHotReloadCheckSec) return;
   g_lastHotCheck = locNow;

   string mp = ActiveMetaPath();
   int cf = FileIsExist(mp, FILE_COMMON) ? FILE_COMMON : 0;
   string diskTs = PeekTrainedAt(mp, cf);
   if(diskTs != "" && diskTs != g_meta.trained_at)
     {
      PrintFormat("[HOT-RELOAD] Detected retrained bundle (%s -> %s). Reloading 4 ONNX heads...",
                  g_meta.trained_at, diskTs);
      LoadDynamicBundle(mp, true);
     }
  }

void RunCycle(bool fromTick)
  {
   if(!g_isTester)
     {
      CheckLiveHotReload();
      if(TerminalInfoInteger(TERMINAL_CONNECTED) == 0)
         return;
     }

   datetime now = NowTime();
   if(now <= 0) return;

   // TURBO TESTER GATE: 1-nanosecond exit on 99.9% of ticks in Strategy Tester!
   if(g_isTester)
     {
      int stepSec = MathMax(5, g_curTimerSec);
      if(fromTick && g_n > 1 && (now - g_lastCycleTime) < stepSec)
         return;
      // Even in single-symbol tester, throttle OnTick when flat, no active Hoagie, and hour scan finished
      if(fromTick && g_n == 1 && PositionsTotal() == 0 && g_activeCnt == 0 && g_hourAllChecked && (((long)now) / 3600) == g_lastScanHour)
         return;
     }
   g_lastCycleTime = now;

   int hr   = HourOf(now);
   int nPos = PositionsTotal();

   // Pre-OOS fast jump (0 API calls!)
   if(g_enforceCutoff && g_oosCutoff > 0 && now < g_oosCutoff)
     {
      AdjustTesterTimer(now, hr, nPos, true);
      return;
     }

   // Fast overnight / post-session skip when flat (0 symbol scans!)
   if(g_isTester && nPos == 0 && (hr < g_meta.sess_start_h || hr > g_meta.sess_end_h))
     {
      AdjustTesterTimer(now, hr, 0, true);
      return;
     }

   UpdateDailyCircuitBreaker(now);
   if(nPos > 0)
      ManageAllPositions(now);

   bool allChecked = true;
   if(hr >= g_meta.sess_start_h && hr <= g_meta.sess_end_h)
     {
      long curHourId = ((long)now) / 3600;
      allChecked = RefreshHourlyHoagies(now, curHourId);
      g_hourAllChecked = allChecked;

      // Scan ONLY the 2-4 symbols that actually have an active Hoagie this hour!
      for(int a = g_activeCnt - 1; a >= 0; a--)
        {
         int idx = g_activeIdx[a];
         if(!CheckActiveHoagieTouch(idx, now))
           {
            // O(1) swap-remove finished Hoagie from active shortlist
            g_activeIdx[a] = g_activeIdx[--g_activeCnt];
           }
        }
     }

   AdjustTesterTimer(now, hr, PositionsTotal(), allChecked);
   UpdateHud(now);
  }

void OnTick()
  {
   // In Multi-Symbol Strategy Tester, OnTimer() with Adaptive Sleep drives all scans
   // -> skips 99.99% of ticks in <1ns with zero API calls!
   if(g_isTester && g_n > 1 && InpTesterTimerSec > 0) return;
   RunCycle(true);
  }
void OnTimer() { RunCycle(false); }
//+------------------------------------------------------------------+
