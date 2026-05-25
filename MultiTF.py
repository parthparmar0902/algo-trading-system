# ==============================================================
#   Parth's Analysis System v0.1 — MULTI-TIMEFRAME BACKTEST
#
#   BIAS    : Daily + 4H + 1H  (at least 2 of 3 must agree)
#   ENTRY   : 5min AND 15min — All 13 Japanese candlestick patterns
#   FILTER  : EMA50 + Ichimoku Cloud + RSI confirmation
#   EXIT    : Deploy 50% | SL = dollar loss 20% of deployed | TP 1:5
#             Trail SL → 1:2.5 when price hits 1:3
#   EXTENDED: If momentum high at 1:5 → let it run until reversal pattern
#             Trail SL = 1 ATR below highest point (LONG) / above lowest (SHORT)
#   CAPITAL : $100 | Max 5 trades/day | Exness 1000x leverage
# ==============================================================

import yfinance as yf
import pandas as pd
import numpy as np
import warnings
from datetime import datetime
warnings.filterwarnings("ignore")

B  = "\033[1m";  G  = "\033[92m";  R  = "\033[91m";  M  = "\033[95m"
C  = "\033[96m"; Y  = "\033[93m";  W  = "\033[97m"; RS = "\033[0m"

STARTING_CAPITAL   = 100.0
DEPLOY_PCT         = 0.50    # 50% of capital deployed per trade
SL_PCT             = 0.20    # SL = 20% of deployed (dollar loss limit)
TP_RR              = 5.0     # 1:5 risk reward
TRAIL_TRIGGER_RR   = 3.0     # move SL to 1:2.5 when 1:3 hit
TRAIL_SL_RR        = 2.5     # trail SL locks 1:2.5 profit
MAX_TRADES_PER_DAY = 5       # max 5 trades per day

# ── FETCH ─────────────────────────────────────────────────────
def fetch(ticker, period, interval):
    df = yf.download(ticker, period=period, interval=interval,
                     progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if df.index.tz is not None:
        df.index = df.index.tz_convert("UTC").tz_localize(None)
    df.dropna(inplace=True)
    return df

def resample_4h(df_1h):
    return df_1h.resample("4h", closed="left", label="left").agg(
        {"Open": "first", "High": "max", "Low": "min",
         "Close": "last", "Volume": "sum"}
    ).dropna()

# ── INDICATORS ────────────────────────────────────────────────
def add_indicators(df):
    c, h, l = df["Close"], df["High"], df["Low"]
    def ema(s, n): return s.ewm(span=n, adjust=False).mean()
    df["EMA20"]    = ema(c, 20)
    df["EMA50"]    = ema(c, 50)
    df["EMA200"]   = ema(c, 200)
    d  = c.diff()
    g  = d.clip(lower=0).rolling(14).mean()
    lo = (-d.clip(upper=0)).rolling(14).mean()
    df["RSI"]      = 100 - (100 / (1 + g / lo.replace(0, np.nan)))
    m              = ema(c, 12) - ema(c, 26)
    df["MACD"]     = m
    df["MACD_Sig"] = ema(m, 9)
    tr             = pd.concat([(h-l),(h-c.shift()).abs(),(l-c.shift()).abs()], axis=1).max(axis=1)
    df["ATR"]      = tr.rolling(14).mean()
    df["Tenkan"]   = (h.rolling(9).max()  + l.rolling(9).min())  / 2
    df["Kijun"]    = (h.rolling(26).max() + l.rolling(26).min()) / 2
    df["SenkouA"]  = ((df["Tenkan"] + df["Kijun"]) / 2).shift(26)
    df["SenkouB"]  = ((h.rolling(52).max() + l.rolling(52).min()) / 2).shift(26)
    df.dropna(inplace=True)
    return df

# ── HTF BIAS  (1=bull, -1=bear, 0=neutral) ───────────────────
def bias_series(df):
    c  = df["Close"]
    b  = ((c > df["EMA50"]).astype(int) +
          (c > df["EMA200"]).astype(int) +
          (df["MACD"] > df["MACD_Sig"]).astype(int) +
          (c > df[["SenkouA","SenkouB"]].max(axis=1)).astype(int))
    br = ((c < df["EMA50"]).astype(int) +
          (c < df["EMA200"]).astype(int) +
          (df["MACD"] < df["MACD_Sig"]).astype(int) +
          (c < df[["SenkouA","SenkouB"]].min(axis=1)).astype(int))
    s  = pd.Series(0, index=df.index)
    s[b  >= 3] =  1
    s[br >= 3] = -1
    return s

# ── ALIGN HTF BIAS TO ENTRY TF ────────────────────────────────
def align(entry_idx, htf_bias):
    htf    = htf_bias.reset_index()
    htf.columns = ["time", "bias"]
    entry  = pd.DataFrame({"time": entry_idx})
    merged = pd.merge_asof(entry, htf, on="time", direction="backward")
    merged.index = entry_idx
    return merged["bias"].fillna(0).astype(int)

# ── ALL 13 JAPANESE CANDLESTICK PATTERNS ──────────────────────
def is_bullish_pattern(df, i):
    if i < 2: return False
    o,  h,  l,  c  = (float(df["Open"].iloc[i]),   float(df["High"].iloc[i]),
                       float(df["Low"].iloc[i]),    float(df["Close"].iloc[i]))
    po, ph, pl, pc = (float(df["Open"].iloc[i-1]), float(df["High"].iloc[i-1]),
                      float(df["Low"].iloc[i-1]),  float(df["Close"].iloc[i-1]))
    ppo, ppc       =  float(df["Open"].iloc[i-2]), float(df["Close"].iloc[i-2])
    body = abs(c - o);  rng = (h - l) or 0.0001
    uw   = h - max(o, c);  lw = min(o, c) - l;  pb = abs(pc - po)
    if lw >= 2*body and uw <= body*0.5 and pc < po:                     return True  # Hammer
    if pc < po and c > o and o <= pc and c >= po:                        return True  # Bullish Engulfing
    if pc < po and c > o and o > pc and c < po and body < pb*0.6:        return True  # Bullish Harami
    if ppc < ppo and abs(pc-po) < pb*0.5 and c > o and c > (ppo+ppc)/2: return True  # Morning Star
    if body/rng > 0.92 and c > o:                                        return True  # Bullish Marubozu
    if uw >= 2*body and lw <= body*0.5 and pc < po:                      return True  # Inverted Hammer
    if body/rng < 0.1 and pc < po:                                       return True  # Doji at low
    return False

def is_bearish_pattern(df, i):
    if i < 2: return False
    o,  h,  l,  c  = (float(df["Open"].iloc[i]),   float(df["High"].iloc[i]),
                       float(df["Low"].iloc[i]),    float(df["Close"].iloc[i]))
    po, ph, pl, pc = (float(df["Open"].iloc[i-1]), float(df["High"].iloc[i-1]),
                      float(df["Low"].iloc[i-1]),  float(df["Close"].iloc[i-1]))
    ppo, ppc       =  float(df["Open"].iloc[i-2]), float(df["Close"].iloc[i-2])
    body = abs(c - o);  rng = (h - l) or 0.0001
    uw   = h - max(o, c);  lw = min(o, c) - l;  pb = abs(pc - po)
    if uw >= 2*body and lw <= body*0.5 and pc > po:                      return True  # Shooting Star
    if pc > po and c < o and o >= pc and c <= po:                        return True  # Bearish Engulfing
    if pc > po and c < o and o < pc and c > po and body < pb*0.6:        return True  # Bearish Harami
    if ppc > ppo and abs(pc-po) < pb*0.5 and c < o and c < (ppo+ppc)/2: return True  # Evening Star
    if body/rng > 0.92 and c < o:                                        return True  # Bearish Marubozu
    if lw >= 2*body and uw <= body*0.5 and pc > po:                      return True  # Hanging Man
    if body/rng < 0.1 and pc > po:                                       return True  # Doji at high
    return False

# ── CANDLE NAMER — identifies which reversal pattern threatens the trade ──────
def candle_name(df, i, direction):
    """Returns name of the reversal candle (opposite to direction) at bar i, or ''."""
    if i < 2: return ""
    o,  h,  l,  c  = (float(df["Open"].iloc[i]),   float(df["High"].iloc[i]),
                       float(df["Low"].iloc[i]),    float(df["Close"].iloc[i]))
    po, ph, pl, pc = (float(df["Open"].iloc[i-1]), float(df["High"].iloc[i-1]),
                      float(df["Low"].iloc[i-1]),  float(df["Close"].iloc[i-1]))
    ppo, ppc       =  float(df["Open"].iloc[i-2]), float(df["Close"].iloc[i-2])
    body = abs(c - o);  rng = (h - l) or 0.0001
    uw   = h - max(o, c);  lw = min(o, c) - l;  pb = abs(pc - po)

    if direction == "LONG":                               # watch for bearish reversal
        if pc > po and c < o and o >= pc and c <= po:          return "Bearish Engulfing"
        if body/rng > 0.92 and c < o:                          return "Bearish Marubozu"
        if ppc > ppo and abs(pc-po) < pb*0.5 and c < o and c < (ppo+ppc)/2: return "Evening Star"
        if uw >= 2*body and lw <= body*0.5 and pc > po:        return "Shooting Star"
        if pc > po and c < o and o < pc and c > po and body < pb*0.6: return "Bearish Harami"
        if lw >= 2*body and uw <= body*0.5 and pc > po:        return "Hanging Man"
        if body/rng < 0.1 and pc > po:                         return "Doji at High"
    else:                                                 # watch for bullish reversal
        if pc < po and c > o and o <= pc and c >= po:          return "Bullish Engulfing"
        if body/rng > 0.92 and c > o:                          return "Bullish Marubozu"
        if ppc < ppo and abs(pc-po) < pb*0.5 and c > o and c > (ppo+ppc)/2: return "Morning Star"
        if lw >= 2*body and uw <= body*0.5 and pc < po:        return "Hammer"
        if pc < po and c > o and o > pc and c < po and body < pb*0.6: return "Bullish Harami"
        if uw >= 2*body and lw <= body*0.5 and pc < po:        return "Inv. Hammer"
        if body/rng < 0.1 and pc < po:                         return "Doji at Low"
    return ""

# ── CHARTING CONFIRMATION ─────────────────────────────────────
def chart_confirms_long(df, i):
    row = df.iloc[i]
    c   = float(row["Close"])
    if float(row["RSI"]) >= 70:       return False  # overbought
    if c < float(row["EMA50"]):       return False  # below EMA50
    if c < min(float(row["SenkouA"]), float(row["SenkouB"])): return False  # below cloud
    return True

def chart_confirms_short(df, i):
    row = df.iloc[i]
    c   = float(row["Close"])
    if float(row["RSI"]) <= 30:       return False  # oversold
    if c > float(row["EMA50"]):       return False  # above EMA50
    if c > max(float(row["SenkouA"]), float(row["SenkouB"])): return False  # above cloud
    return True

# ── MOMENTUM CHECK (for extended hold past 1:5) ──────────────
def is_high_momentum(df, i, direction):
    if i < 20: return False
    row      = df.iloc[i]
    signals  = 0

    # Gate 1 — ATR above 20-bar average (elevated volatility)
    curr_atr = float(row["ATR"])
    avg_atr  = float(df["ATR"].iloc[i-20:i].mean())
    if curr_atr > avg_atr * 1.2:
        signals += 1

    # Gate 2 — RSI strongly trending in trade direction
    rsi = float(row["RSI"])
    if direction == "LONG"  and rsi > 60: signals += 1
    if direction == "SHORT" and rsi < 40: signals += 1

    # Gate 3 — MACD histogram expanding in trade direction
    curr_hist = float(row["MACD"]) - float(row["MACD_Sig"])
    prev_hist = float(df["MACD"].iloc[i-1]) - float(df["MACD_Sig"].iloc[i-1])
    if direction == "LONG"  and curr_hist > prev_hist and curr_hist > 0: signals += 1
    if direction == "SHORT" and curr_hist < prev_hist and curr_hist < 0: signals += 1

    return signals >= 2   # 2 of 3 gates = high momentum

# ── BACKTEST ENGINE ───────────────────────────────────────────
def backtest(asset, entry_df, d_bias, h4_bias, h1_bias, candle_threshold=1.0):
    capital         = STARTING_CAPITAL
    trades          = []
    in_trade        = False
    day_trade_count = {}

    # Trade state
    direction      = None
    entry_price    = sl = tp = trail_trigger = trail_sl_price = 0.0
    deploy = risk  = atv_entry = 0.0
    entry_time     = None
    trail_hit      = False
    is_extension   = False   # True for post-1:5 continuation trades

    db  = align(entry_df.index, d_bias)
    h4b = align(entry_df.index, h4_bias)
    h1b = align(entry_df.index, h1_bias)

    for i in range(2, len(entry_df)):
        row      = entry_df.iloc[i]
        bar_time = entry_df.index[i]
        bar_date = bar_time.date()
        hi       = float(row["High"])
        lo       = float(row["Low"])
        cl       = float(row["Close"])

        # ── EXITS ──────────────────────────────────────────
        if in_trade:
            if direction == "LONG":

                # 1. Trail SL trigger at 1:3 (from current entry, normal or extension)
                if not trail_hit and hi >= trail_trigger:
                    trail_hit  = True
                    sl         = trail_sl_price

                # 2. SL hit — always highest priority
                if lo <= sl:
                    if trail_hit:
                        pnl    = risk * TRAIL_SL_RR
                        result = "Extended Win: Trail (2.5R)" if is_extension else "Trail Win (1:2.5)"
                    else:
                        pnl    = -risk
                        result = "Extended Loss" if is_extension else "Loss"
                    capital += pnl
                    trades.append(dict(direction=direction, entry_time=entry_time,
                        entry=entry_price, exit_time=bar_time, exit=sl,
                        result=result, pnl=pnl, capital=capital))
                    in_trade = trail_hit = is_extension = False

                # 3. TP 1:5 hit — FIRST PRIORITY: always close and lock the profit
                elif not is_extension and hi >= tp:
                    pnl = risk * TP_RR
                    capital += pnl
                    trades.append(dict(direction=direction, entry_time=entry_time,
                        entry=entry_price, exit_time=bar_time, exit=tp,
                        result="Full Win (1:5)", pnl=pnl, capital=capital))
                    trail_hit = False

                    # After 1:5 secured, open continuation if momentum is high
                    if is_high_momentum(entry_df, i, "LONG"):
                        atv_new        = float(row["ATR"])
                        deploy         = capital * DEPLOY_PCT
                        risk           = deploy  * SL_PCT
                        entry_price    = cl
                        atv_entry      = atv_new
                        sl             = cl - atv_new
                        tp             = float('inf')            # close on reversal candle only
                        trail_trigger  = cl + atv_new * TRAIL_TRIGGER_RR
                        trail_sl_price = cl + atv_new * TRAIL_SL_RR
                        entry_time     = bar_time
                        in_trade       = True
                        is_extension   = True
                    else:
                        in_trade     = False
                        is_extension = False

                # 4. Candle monitoring — read every bar, exit on reversal when in profit
                else:
                    rev = candle_name(entry_df, i, "LONG")
                    if rev:
                        curr_r = (cl - entry_price) / atv_entry if atv_entry > 0 else 0
                        if trail_hit or curr_r >= candle_threshold:
                            actual_r = max(curr_r, TRAIL_SL_RR) if trail_hit else curr_r
                            pnl      = risk * actual_r
                            capital += pnl
                            label    = (f"Extended Win: {rev} ({actual_r:.1f}R)"
                                        if is_extension else
                                        f"Candle Exit: {rev} ({actual_r:.1f}R)")
                            trades.append(dict(direction=direction, entry_time=entry_time,
                                entry=entry_price, exit_time=bar_time, exit=cl,
                                result=label, pnl=pnl, capital=capital))
                            in_trade = trail_hit = is_extension = False

            else:  # SHORT

                # 1. Trail SL trigger at 1:3 (from current entry, normal or extension)
                if not trail_hit and lo <= trail_trigger:
                    trail_hit  = True
                    sl         = trail_sl_price

                # 2. SL hit — always highest priority
                if hi >= sl:
                    if trail_hit:
                        pnl    = risk * TRAIL_SL_RR
                        result = "Extended Win: Trail (2.5R)" if is_extension else "Trail Win (1:2.5)"
                    else:
                        pnl    = -risk
                        result = "Extended Loss" if is_extension else "Loss"
                    capital += pnl
                    trades.append(dict(direction=direction, entry_time=entry_time,
                        entry=entry_price, exit_time=bar_time, exit=sl,
                        result=result, pnl=pnl, capital=capital))
                    in_trade = trail_hit = is_extension = False

                # 3. TP 1:5 hit — FIRST PRIORITY: always close and lock the profit
                elif not is_extension and lo <= tp:
                    pnl = risk * TP_RR
                    capital += pnl
                    trades.append(dict(direction=direction, entry_time=entry_time,
                        entry=entry_price, exit_time=bar_time, exit=tp,
                        result="Full Win (1:5)", pnl=pnl, capital=capital))
                    trail_hit = False

                    # After 1:5 secured, open continuation if momentum is high
                    if is_high_momentum(entry_df, i, "SHORT"):
                        atv_new        = float(row["ATR"])
                        deploy         = capital * DEPLOY_PCT
                        risk           = deploy  * SL_PCT
                        entry_price    = cl
                        atv_entry      = atv_new
                        sl             = cl + atv_new
                        tp             = -float('inf')           # close on reversal candle only
                        trail_trigger  = cl - atv_new * TRAIL_TRIGGER_RR
                        trail_sl_price = cl - atv_new * TRAIL_SL_RR
                        entry_time     = bar_time
                        in_trade       = True
                        is_extension   = True
                    else:
                        in_trade     = False
                        is_extension = False

                # 4. Candle monitoring — read every bar, exit on reversal when in profit
                else:
                    rev = candle_name(entry_df, i, "SHORT")
                    if rev:
                        curr_r = (entry_price - cl) / atv_entry if atv_entry > 0 else 0
                        if trail_hit or curr_r >= candle_threshold:
                            actual_r = max(curr_r, TRAIL_SL_RR) if trail_hit else curr_r
                            pnl      = risk * actual_r
                            capital += pnl
                            label    = (f"Extended Win: {rev} ({actual_r:.1f}R)"
                                        if is_extension else
                                        f"Candle Exit: {rev} ({actual_r:.1f}R)")
                            trades.append(dict(direction=direction, entry_time=entry_time,
                                entry=entry_price, exit_time=bar_time, exit=cl,
                                result=label, pnl=pnl, capital=capital))
                            in_trade = trail_hit = is_extension = False

            continue

        # ── ENTRIES ────────────────────────────────────────
        if day_trade_count.get(bar_date, 0) >= MAX_TRADES_PER_DAY:
            continue

        bias_sum = int(db.iloc[i]) + int(h4b.iloc[i]) + int(h1b.iloc[i])
        overall  = 1 if bias_sum >= 2 else (-1 if bias_sum <= -2 else 0)
        if overall == 0:
            continue

        atv = float(row["ATR"])
        if atv <= 0:
            continue

        deploy = capital * DEPLOY_PCT
        risk   = deploy  * SL_PCT           # fixed dollar risk per trade

        if overall == 1 and is_bullish_pattern(entry_df, i) and chart_confirms_long(entry_df, i):
            direction      = "LONG"
            entry_price    = cl
            atv_entry      = atv
            sl             = cl - atv
            tp             = cl + atv * TP_RR
            trail_trigger  = cl + atv * TRAIL_TRIGGER_RR
            trail_sl_price = cl + atv * TRAIL_SL_RR

        elif overall == -1 and is_bearish_pattern(entry_df, i) and chart_confirms_short(entry_df, i):
            direction      = "SHORT"
            entry_price    = cl
            atv_entry      = atv
            sl             = cl + atv
            tp             = cl - atv * TP_RR
            trail_trigger  = cl - atv * TRAIL_TRIGGER_RR
            trail_sl_price = cl - atv * TRAIL_SL_RR

        else:
            continue

        entry_time   = bar_time
        in_trade     = True
        trail_hit    = False
        is_extension = False
        day_trade_count[bar_date] = day_trade_count.get(bar_date, 0) + 1

    # ── Close any open trade at last bar
    if in_trade:
        cpx = float(entry_df["Close"].iloc[-1])
        if atv_entry > 0:
            r_mult = ((cpx - entry_price) if direction == "LONG" else (entry_price - cpx)) / atv_entry
            pnl    = risk * r_mult
        else:
            pnl = 0.0
        if trail_hit:
            pnl = max(pnl, risk * TRAIL_SL_RR)
        capital += pnl
        trades.append(dict(direction=direction, entry_time=entry_time,
            entry=entry_price, exit_time=entry_df.index[-1], exit=cpx,
            result="Open", pnl=pnl, capital=capital))

    return trades, capital

# ── DISPLAY ───────────────────────────────────────────────────
def show_trades(trades, final_cap, asset, tf_label):
    full_wins    = sum(1 for t in trades if t["result"] == "Full Win (1:5)")
    ext_wins     = sum(1 for t in trades if "Extended Win" in t["result"])
    ext_losses   = sum(1 for t in trades if t["result"] == "Extended Loss")
    trail_wins   = sum(1 for t in trades if t["result"] == "Trail Win (1:2.5)")
    candle_wins  = sum(1 for t in trades if "Candle Exit" in t["result"])
    losses       = sum(1 for t in trades if t["result"] == "Loss")
    total_pnl    = sum(t["pnl"] for t in trades)
    ret          = (final_cap - STARTING_CAPITAL) / STARTING_CAPITAL * 100
    nc           = G if total_pnl >= 0 else R

    print(f"\n{Y}  {'─'*80}{RS}")
    print(f"{B}{Y}  {asset}  [{tf_label}]  —  {len(trades)} Trades  |  "
          f"1:5: {full_wins}  Ext: {ext_wins}  Trail: {trail_wins}  "
          f"Candle: {candle_wins}  Loss: {losses}  ExtLoss: {ext_losses}  |  "
          f"PnL: {nc}${total_pnl:+.2f}{RS}{B}{Y}  |  Capital: {nc}${final_cap:.2f}{RS}")
    print(f"{Y}  {'─'*80}{RS}")

    if not trades:
        print(f"  {Y}No trades triggered.{RS}")
        return

    hdr = (f"  {'#':<4} {'Dir':<7} {'Entry Date/Time':<18} {'Entry $':>11}"
           f"  {'Exit Date/Time':<18} {'Exit $':>11}  {'Result':<30} {'PnL':>10}  {'Balance':>10}")
    print(f"\n{B}{W}{hdr}{RS}")
    print(f"  {'─'*82}")

    for n, t in enumerate(trades, 1):
        et   = t["entry_time"].strftime("%d %b  %H:%M")
        xt   = t["exit_time"].strftime("%d %b  %H:%M")
        pnl  = t["pnl"]
        col  = G if pnl > 0 else R if pnl < 0 else Y
        dc   = G if t["direction"] == "LONG" else R
        res  = t["result"]
        if   "Extended Win" in res:    rcol = C
        elif "Candle Exit"  in res:       rcol = M
        elif res == "Full Win (1:5)":     rcol = G
        elif res == "Trail Win (1:2.5)":  rcol = Y
        elif res in ("Loss","Extended Loss"): rcol = R
        else:                             rcol = W

        print(f"  {n:<4} {dc}{t['direction']:<5}{RS}  {et:<18} {t['entry']:>11,.2f}"
              f"  {xt:<18} {t['exit']:>11,.2f}  "
              f"{rcol}{res:<30}{RS} {col}${pnl:>+.2f}{RS:>4}  ${t['capital']:>9.2f}")

    total_wins = full_wins + ext_wins + trail_wins + candle_wins
    wr = total_wins / max(len(trades), 1) * 100
    print(f"\n  {B}Win Rate: {wr:.1f}%  |  1:5: {full_wins}  Ext: {ext_wins}  "
          f"Trail: {trail_wins}  Candle: {candle_wins}  Loss: {losses}  ExtLoss: {ext_losses}  |  "
          f"PnL: {nc}${total_pnl:+.2f}  |  Return: {ret:+.1f}%  |  Final: ${final_cap:.2f}{RS}")

# ── MAIN ──────────────────────────────────────────────────────
def main():
    print(f"\n{C}{'═'*80}{RS}")
    print(f"{B}{C}  🤖  Parth's Analysis System v0.1 — MULTI-TIMEFRAME BACKTEST{RS}")
    print(f"{C}  📅  {datetime.now().strftime('%A, %d %B %Y  —  %H:%M')}{RS}")
    print(f"{C}  📊  HTF Bias    : Daily + 4H + 1H  (2 of 3 must agree){RS}")
    print(f"{C}  🎯  Entry TF    : 5min AND 15min  (all 13 candle patterns){RS}")
    print(f"{C}  🔍  Filter      : EMA50 + Ichimoku Cloud + RSI{RS}")
    print(f"{C}  💰  Risk        : Deploy 50% | SL = 20% of deployed | TP 1:5{RS}")
    print(f"{C}  🔒  Trail SL    : Locks 1:2.5 when price hits 1:3{RS}")
    print(f"{C}  🚀  Extended    : If momentum high at 1:5 → hold until reversal pattern{RS}")
    print(f"{C}  📋  Max Trades  : 5 per day  |  Platform: Exness 1000x leverage{RS}")
    print(f"{C}{'═'*80}{RS}")

    assets = {"XAUUSD": "GC=F", "BTC/USD": "BTC-USD"}

    for asset, ticker in assets.items():
        print(f"\n{C}{'═'*80}{RS}")
        print(f"{B}{C}  📡  LOADING {asset}  ({ticker}){RS}")
        print(f"{C}{'═'*80}{RS}")

        print(f"  {C}ℹ️   Fetching Daily data  (1 year)...{RS}")
        df_d = add_indicators(fetch(ticker, "1y", "1d"))

        print(f"  {C}ℹ️   Fetching 1H data  (3 months)...{RS}")
        df_1h_raw = fetch(ticker, "3mo", "1h")

        print(f"  {C}ℹ️   Resampling 4H...{RS}")
        df_4h = add_indicators(resample_4h(df_1h_raw.copy()))
        df_1h = add_indicators(df_1h_raw.copy())

        d_bias  = bias_series(df_d)
        h4_bias = bias_series(df_4h)
        h1_bias = bias_series(df_1h)

        print(f"  {C}ℹ️   Fetching 15min data...{RS}")
        df_15m = add_indicators(fetch(ticker, "1mo", "15m"))

        print(f"  {C}ℹ️   Fetching 5min data...{RS}")
        df_5m  = add_indicators(fetch(ticker, "1mo", "5m"))

        print(f"  {C}ℹ️   Running backtests...{RS}")

        # Gold trends → let candle exit fire only after 2R profit (don't cut trend early)
        # BTC chops  → candle exit fires at 1R profit (protect gains from reversals)
        ct = 2.0 if asset == "XAUUSD" else 1.0

        trades_15m, cap_15m = backtest(asset, df_15m, d_bias, h4_bias, h1_bias, candle_threshold=ct)
        trades_5m,  cap_5m  = backtest(asset, df_5m,  d_bias, h4_bias, h1_bias, candle_threshold=ct)

        show_trades(trades_15m, cap_15m, asset, "15min Entry")
        show_trades(trades_5m,  cap_5m,  asset, "5min Entry")

    print(f"\n{C}{'═'*80}{RS}")
    print(f"{B}{C}  📊  RESULT KEY{RS}")
    print(f"{C}{'═'*80}{RS}")
    print(f"  {G}Full Win (1:5)              {RS}= Closed at 1:5 — first priority, always banked")
    print(f"  {C}Extended Win: <Pattern>    {RS}= Post-1:5 continuation closed by reversal candle or trail")
    print(f"  {Y}Trail Win (1:2.5)          {RS}= SL locked at 1:2.5 after 1:3 hit, closed by SL")
    print(f"  {M}Candle Exit: <Pattern>     {RS}= Reversal candle mid-trade, exited at candle close")
    print(f"  {R}Loss                       {RS}= Stopped out by SL before any profit locked")
    print(f"  {R}Extended Loss              {RS}= Post-1:5 continuation stopped out (1:5 already banked)")
    print(f"{C}{'═'*80}{RS}\n")

if __name__ == "__main__":
    main()
