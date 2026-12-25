//+------------------------------------------------------------------+
//|                                                       Hoagie.mq5 |
//|                        Copyright 2025, MetaQuotes Software Corp. |
//|                                             https://www.mql5.com |
//+------------------------------------------------------------------+
#property copyright "Copyright 2025, MetaQuotes Software Corp."
#property link      "https://www.mql5.com"
#property version   "1.17" // FEATURE: Add Pattern Time Window filter
#property description "Identifies Hoagie Pattern, draws Weekly Open Lines and Previous Day High/Low."

#property indicator_chart_window
#property indicator_buffers 1
#property indicator_plots   1

//--- Plot definition (Hidden)
#property indicator_label1  "HoagieSignalData"
#property indicator_type1   DRAW_NONE
#property indicator_color1  clrNONE
#property indicator_style1  STYLE_SOLID
#property indicator_width1  1

//--- Input parameters for Pattern Logic
input int    MinInsideBars      = 2;
input bool   StrictInside       = true;
input bool   UsePatternWindow   = true;     // Enable Pattern Time Window (true/false)
input string WindowStartTime    = "10:00";  // Window Start Time (HH:MM)
input string WindowEndTime      = "21:00";  // Window End Time (HH:MM)

//--- Input parameters for Visualization
input color VLineColor         = clrLightGray;
input ENUM_LINE_STYLE VLineStyle = STYLE_DOT;
input int   VLineWidth         = 1;
input color RectColor          = clrGray;
input ENUM_LINE_STYLE RectStyle  = STYLE_DOT;
input int   RectWidth          = 1;
input bool  RectFill           = true;
input color RectFillColor      = clrLavender;
input bool  DrawBehindChart    = true;

//--- Input parameters for Weekly Open Line
input bool  DrawWeeklyOpenLine = true;
input int   PastWeeksToDraw    = 10;      // Number of past weekly open lines to display
input color WeeklyOpenColor    = clrOrange;
input ENUM_LINE_STYLE WeeklyOpenStyle = STYLE_SOLID;
input int   WeeklyOpenWidth    = 1;

//--- Input parameters for Previous Day High/Low Line
input bool  DrawPrevDayHighLow = true;
input int   PastDaysToDraw     = 1;      // Number of past daily H/L lines to display
input color PdHighColor        = clrMediumSeaGreen;
input ENUM_LINE_STYLE PdHighStyle = STYLE_SOLID;
input int   PdHighWidth        = 1;
input color PdLowColor         = clrRed;
input ENUM_LINE_STYLE PdLowStyle  = STYLE_SOLID;
input int   PdLowWidth         = 1;

// --- DEBUGGING INPUT ---
input bool  EnableDebugPrints  = false; // Set to true to enable Print messages

//--- Indicator buffer (for data only)
double HoagieBuffer[];

//--- Object Name Prefix
string obj_prefix;

//+------------------------------------------------------------------+
//| Helper: Parse time string "HH:MM" or "HH:MM:SS" into seconds     |
//+------------------------------------------------------------------+
int ParseTimeToSeconds(const string time_str)
{
   string clean_str = time_str;
   StringTrimLeft(clean_str);
   StringTrimRight(clean_str);
   
   string parts[];
   int count = StringSplit(clean_str, ':', parts);
   int hours = 0;
   int minutes = 0;
   int seconds = 0;
   
   if(count > 0) hours   = (int)StringToInteger(parts[0]);
   if(count > 1) minutes = (int)StringToInteger(parts[1]);
   if(count > 2) seconds = (int)StringToInteger(parts[2]);
   
   hours   = MathMax(0, MathMin(23, hours));
   minutes = MathMax(0, MathMin(59, minutes));
   seconds = MathMax(0, MathMin(59, seconds));
   
   return(hours * 3600 + minutes * 60 + seconds);
}

//+------------------------------------------------------------------+
//| Helper: Check if bar time falls within the specified time window |
//+------------------------------------------------------------------+
bool IsTimeInWindow(const datetime bar_time, const string start_str, const string end_str)
{
   int start_sec = ParseTimeToSeconds(start_str);
   int end_sec   = ParseTimeToSeconds(end_str);
   
   MqlDateTime dt;
   TimeToStruct(bar_time, dt);
   int bar_sec = dt.hour * 3600 + dt.min * 60 + dt.sec;
   
   if(start_sec <= end_sec)
     {
      return (bar_sec >= start_sec && bar_sec <= end_sec);
     }
   else
     {
      // Overnight window (e.g. 21:00 to 04:00)
      return (bar_sec >= start_sec || bar_sec <= end_sec);
     }
}

//+------------------------------------------------------------------+
//| OnInit                                                           |
//+------------------------------------------------------------------+
int OnInit()
{
   if(MinInsideBars < 1) { Print("Error: MinInsideBars must be >= 1."); return(INIT_FAILED); }
   obj_prefix = MQLInfoString(MQL_PROGRAM_NAME) + "_" + IntegerToString(ChartID()) + "_";
   SetIndexBuffer(0, HoagieBuffer, INDICATOR_DATA);
   PlotIndexSetDouble(0, PLOT_EMPTY_VALUE, EMPTY_VALUE);
   PlotIndexSetString(0, PLOT_LABEL, "HoagieData");
   string shortName = StringFormat("HoagieObj(%d)", MinInsideBars);
   IndicatorSetString(INDICATOR_SHORTNAME, shortName);
   if(EnableDebugPrints) Print(MQLInfoString(MQL_PROGRAM_NAME), ": Indicator Initialized. Prefix: ", obj_prefix);
   return(INIT_SUCCEEDED);
}

//+------------------------------------------------------------------+
//| OnDeinit                                                         |
//+------------------------------------------------------------------+
void OnDeinit(const int reason)
{
   if(MQLInfoInteger(MQL_OPTIMIZATION) || MQLInfoInteger(MQL_TESTER)) return;

   if(EnableDebugPrints) Print(MQLInfoString(MQL_PROGRAM_NAME), ": Indicator Deinitializing. Reason: ", reason);
   ObjectsDeleteAll(ChartID(), obj_prefix);
   if(EnableDebugPrints) Print(MQLInfoString(MQL_PROGRAM_NAME), ": Objects Cleaned Up.");
}

//+------------------------------------------------------------------+
//| OnCalculate                                                      |
//+------------------------------------------------------------------+
int OnCalculate(const int rates_total,
                const int prev_calculated,
                const datetime &time[],
                const double &open[],
                const double &high[],
                const double &low[],
                const double &close[],
                const long &tick_volume[],
                const long &volume[],
                const int &spread[])
{
   if(MQLInfoInteger(MQL_OPTIMIZATION) || MQLInfoInteger(MQL_TESTER)) return(rates_total);

   if(rates_total < MinInsideBars + 2) return(0);

   //+------------------------------------------------------------------+
   //| Weekly Open Line Logic for Multiple Weeks                        |
   //+------------------------------------------------------------------+
   string weekly_line_prefix = obj_prefix + "WeeklyOpen_";

   if(!DrawWeeklyOpenLine)
     {
      ObjectsDeleteAll(ChartID(), weekly_line_prefix);
     }
   else
     {
      if(prev_calculated == 0) ObjectsDeleteAll(ChartID(), weekly_line_prefix);

      int weeks_to_get = PastWeeksToDraw <= 0 ? 0 : PastWeeksToDraw + 1;
      if(weeks_to_get > 0)
        {
         datetime weekly_times[];
         double weekly_opens[];

         ArraySetAsSeries(weekly_times, true);
         ArraySetAsSeries(weekly_opens, true);

         if(CopyTime(_Symbol, PERIOD_W1, 0, weeks_to_get, weekly_times) > 0 &&
            CopyOpen(_Symbol, PERIOD_W1, 0, weeks_to_get, weekly_opens) > 0)
           {
            int bars_loaded = MathMin(ArraySize(weekly_times), ArraySize(weekly_opens));

            for(int i = 0; i < bars_loaded && i < PastWeeksToDraw; i++)
              {
               datetime week_start_time = weekly_times[i];
               double   week_open_price = weekly_opens[i];
               datetime week_end_time = week_start_time + PeriodSeconds(PERIOD_W1);

               string date_str = TimeToString(week_start_time, TIME_DATE);
               StringReplace(date_str, ".", ""); // Clean format (e.g. 20251022)
               string weekly_line_name = weekly_line_prefix + date_str;

               if(ObjectFind(ChartID(), weekly_line_name) == -1)
                 {
                  if(ObjectCreate(ChartID(), weekly_line_name, OBJ_TREND, 0, week_start_time, week_open_price))
                    {
                     ObjectMove(ChartID(), weekly_line_name, 1, week_end_time, week_open_price);

                     ObjectSetInteger(ChartID(), weekly_line_name, OBJPROP_COLOR, WeeklyOpenColor);
                     ObjectSetInteger(ChartID(), weekly_line_name, OBJPROP_STYLE, WeeklyOpenStyle);
                     ObjectSetInteger(ChartID(), weekly_line_name, OBJPROP_WIDTH, WeeklyOpenWidth);
                     ObjectSetInteger(ChartID(), weekly_line_name, OBJPROP_BACK, DrawBehindChart);
                     ObjectSetInteger(ChartID(), weekly_line_name, OBJPROP_SELECTABLE, false);
                     ObjectSetInteger(ChartID(), weekly_line_name, OBJPROP_RAY_RIGHT, false);
                    }
                 }
              }
           }
        }
     }
   // --- End of Weekly Open Line Logic ---


   //+------------------------------------------------------------------+
   //| Previous Day High / Low Logic                                    |
   //+------------------------------------------------------------------+
   string daily_line_prefix = obj_prefix + "PDHL_";

   if(!DrawPrevDayHighLow)
     {
      ObjectsDeleteAll(ChartID(), daily_line_prefix);
     }
   else
     {
      if(prev_calculated == 0) ObjectsDeleteAll(ChartID(), daily_line_prefix);

      // We need PastDaysToDraw + 2 to get the "previous" day data for the oldest drawn day
      int days_to_get = PastDaysToDraw <= 0 ? 0 : PastDaysToDraw + 2; 
      if(days_to_get > 0)
        {
         datetime daily_times[];
         double daily_highs[];
         double daily_lows[];

         ArraySetAsSeries(daily_times, true);
         ArraySetAsSeries(daily_highs, true);
         ArraySetAsSeries(daily_lows, true);

         if(CopyTime(_Symbol, PERIOD_D1, 0, days_to_get, daily_times) > 0 &&
            CopyHigh(_Symbol, PERIOD_D1, 0, days_to_get, daily_highs) > 0 &&
            CopyLow(_Symbol, PERIOD_D1, 0, days_to_get, daily_lows) > 0)
           {
            int bars_loaded = MathMin(ArraySize(daily_times), MathMin(ArraySize(daily_highs), ArraySize(daily_lows)));

            // Loop through loaded days. index 0 is current day, previous day is index 1.
            for(int i = 0; i < bars_loaded - 1 && i < PastDaysToDraw; i++)
              {
               datetime day_start_time = daily_times[i];
               datetime day_end_time = day_start_time + PeriodSeconds(PERIOD_D1);
               
               // High and Low of the Previous Day
               double prev_high = daily_highs[i+1];
               double prev_low  = daily_lows[i+1];

               string date_str = TimeToString(day_start_time, TIME_DATE);
               StringReplace(date_str, ".", ""); 
               
               string pdh_name = daily_line_prefix + "PDH_" + date_str;
               string pdl_name = daily_line_prefix + "PDL_" + date_str;

               // --- Draw Previous Day High ---
               if(ObjectFind(ChartID(), pdh_name) == -1)
                 {
                  if(ObjectCreate(ChartID(), pdh_name, OBJ_TREND, 0, day_start_time, prev_high))
                    {
                     ObjectMove(ChartID(), pdh_name, 1, day_end_time, prev_high);
                     ObjectSetInteger(ChartID(), pdh_name, OBJPROP_COLOR, PdHighColor);
                     ObjectSetInteger(ChartID(), pdh_name, OBJPROP_STYLE, PdHighStyle);
                     ObjectSetInteger(ChartID(), pdh_name, OBJPROP_WIDTH, PdHighWidth);
                     ObjectSetInteger(ChartID(), pdh_name, OBJPROP_BACK, DrawBehindChart);
                     ObjectSetInteger(ChartID(), pdh_name, OBJPROP_SELECTABLE, false);
                     ObjectSetInteger(ChartID(), pdh_name, OBJPROP_RAY_RIGHT, false);
                    }
                 }
               else
                 {
                  // Update the span to correctly stretch horizontally over the current day
                  ObjectMove(ChartID(), pdh_name, 1, day_end_time, prev_high);
                 }

               // --- Draw Previous Day Low ---
               if(ObjectFind(ChartID(), pdl_name) == -1)
                 {
                  if(ObjectCreate(ChartID(), pdl_name, OBJ_TREND, 0, day_start_time, prev_low))
                    {
                     ObjectMove(ChartID(), pdl_name, 1, day_end_time, prev_low);
                     ObjectSetInteger(ChartID(), pdl_name, OBJPROP_COLOR, PdLowColor);
                     ObjectSetInteger(ChartID(), pdl_name, OBJPROP_STYLE, PdLowStyle);
                     ObjectSetInteger(ChartID(), pdl_name, OBJPROP_WIDTH, PdLowWidth);
                     ObjectSetInteger(ChartID(), pdl_name, OBJPROP_BACK, DrawBehindChart);
                     ObjectSetInteger(ChartID(), pdl_name, OBJPROP_SELECTABLE, false);
                     ObjectSetInteger(ChartID(), pdl_name, OBJPROP_RAY_RIGHT, false);
                    }
                 }
               else
                 {
                  ObjectMove(ChartID(), pdl_name, 1, day_end_time, prev_low);
                 }
              }
           }
        }
     }
   // --- End of Previous Day High / Low Logic ---


   // --- Calculation range determination ---
   int limit;
   if(prev_calculated > rates_total || prev_calculated <= 0)
     {
      limit = 0;
      if(EnableDebugPrints) Print(MQLInfoString(MQL_PROGRAM_NAME), ": Full Recalculation. Cleaning pattern objects.");
      ObjectsDeleteAll(ChartID(), obj_prefix + "VLine_");
      ObjectsDeleteAll(ChartID(), obj_prefix + "Rect_");
     }
   else
     {
      limit = prev_calculated - 1 - MinInsideBars;
      if(limit < 0) limit = 0;
     }

   int loop_start_index = rates_total - 1 - MinInsideBars - 1;

   if(loop_start_index < limit)
     {
      return(rates_total);
     }

   // --- Main Loop: Iterate backwards through potential MOTHER candles ('i') ---
   for(int i = loop_start_index; i >= limit; i--)
     {
      if(high[i] <= 0 || low[i] <= 0) continue;

      string vline_name = obj_prefix + "VLine_" + TimeToString(time[i], TIME_DATE | TIME_MINUTES);
      string rect_name = obj_prefix + "Rect_" + TimeToString(time[i], TIME_DATE | TIME_MINUTES);

      ObjectDelete(ChartID(), vline_name);
      ObjectDelete(ChartID(), rect_name);
      
      HoagieBuffer[i] = EMPTY_VALUE;

      // Filter by Time Window if enabled
      if(UsePatternWindow && !IsTimeInWindow(time[i], WindowStartTime, WindowEndTime))
         continue;

      double motherHigh = high[i];
      double motherLow = low[i];
      if(motherHigh == motherLow) continue;

      bool patternFound = true;
      int insideCount = 0;
      int lastCheckedInsideIndex = i;

      for(int j = 1; j <= MinInsideBars; j++)
        {
         int insideIndex = i + j;
         if(insideIndex >= rates_total) { patternFound = false; break; }
         double insideHigh = high[insideIndex];
         double insideLow = low[insideIndex];
         if(insideHigh <= 0 || insideLow <= 0 || insideHigh < insideLow) { patternFound = false; break; }
         bool isInside = StrictInside ? (insideHigh < motherHigh && insideLow > motherLow) : (insideHigh <= motherHigh && insideLow >= motherLow);
         if(isInside) { insideCount++; lastCheckedInsideIndex = insideIndex; }
         else { patternFound = false; break; }
        }

      bool minPatternMet = (patternFound && insideCount >= MinInsideBars);

      if(minPatternMet)
        {
         int k = MinInsideBars + 1;
         while(true)
           {
            int extraInsideIndex = i + k;
            if(extraInsideIndex >= rates_total - 1) break;
            double extraInsideHigh = high[extraInsideIndex];
            double extraInsideLow = low[extraInsideIndex];
            if(extraInsideHigh <= 0 || extraInsideLow <= 0 || extraInsideHigh < extraInsideLow) break;
            bool isExtraInside = StrictInside ? (extraInsideHigh < motherHigh && extraInsideLow > motherLow) : (extraInsideHigh <= motherHigh && extraInsideLow >= motherLow);
            if(isExtraInside) { insideCount++; lastCheckedInsideIndex = extraInsideIndex; k++; }
            else { break; }
           }
         
         bool isLastBarClosed = (lastCheckedInsideIndex < rates_total - 1);

         if(isLastBarClosed)
           {
            HoagieBuffer[i] = motherHigh;

            if(ObjectFind(ChartID(), vline_name) < 0)
              {
               if(ObjectCreate(ChartID(), vline_name, OBJ_VLINE, 0, time[i], 0))
                 {
                  ObjectSetInteger(ChartID(), vline_name, OBJPROP_COLOR, VLineColor);
                  ObjectSetInteger(ChartID(), vline_name, OBJPROP_STYLE, VLineStyle);
                  ObjectSetInteger(ChartID(), vline_name, OBJPROP_WIDTH, VLineWidth);
                  ObjectSetInteger(ChartID(), vline_name, OBJPROP_BACK, DrawBehindChart);
                  ObjectSetInteger(ChartID(), vline_name, OBJPROP_SELECTABLE, false);
                  ObjectSetInteger(ChartID(), vline_name, OBJPROP_RAY, false);
                 }
              }

            datetime time2 = (lastCheckedInsideIndex + 1 < rates_total) ? time[lastCheckedInsideIndex + 1] : time[lastCheckedInsideIndex] + PeriodSeconds(_Period);

            if(time2 != 0 && motherHigh > motherLow && ObjectFind(ChartID(), rect_name) < 0)
              {
               if(ObjectCreate(ChartID(), rect_name, OBJ_RECTANGLE, 0, time[i], motherHigh, time2, motherLow))
                 {
                  ObjectSetInteger(ChartID(), rect_name, OBJPROP_COLOR, RectColor);
                  ObjectSetInteger(ChartID(), rect_name, OBJPROP_STYLE, RectStyle);
                  ObjectSetInteger(ChartID(), rect_name, OBJPROP_WIDTH, RectWidth);
                  ObjectSetInteger(ChartID(), rect_name, OBJPROP_FILL, RectFill);
                  if(RectFill) ObjectSetInteger(ChartID(), rect_name, OBJPROP_BGCOLOR, RectFillColor);
                  ObjectSetInteger(ChartID(), rect_name, OBJPROP_BACK, DrawBehindChart);
                  ObjectSetInteger(ChartID(), rect_name, OBJPROP_SELECTABLE, false);
                 }
              }
           }
        }
     }

   return(rates_total);
}
//+------------------------------------------------------------------+