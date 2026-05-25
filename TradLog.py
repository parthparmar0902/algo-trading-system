# ==============================================================
#   Parth's Analysis System — TRADE LOG
#
#   Detailed per-trade journal — shows every entry and exit
#   with score, HTF bias breakdown, pattern, and PnL.
#
#   BIAS    : Daily + 4H + 1H  (at least 2 of 3 must agree)
#   FILTER  : EMA50 + Ichimoku Cloud + RSI confirmation
#   DATA    : Last 3 months | 1H entry candles
#
#   ── GOLD (XAUUSD) ─────────────────────────────────────────
#   ENTRY   : Score ≥ 95 + Bullish Engulfing  →  LONG
#             Score ≤ 25 + Bearish Engulfing  →  SHORT
#   SESSION : London + NY only  (07:00–17:00 UTC)
#   EXIT    : Deploy 50% | SL = 20% deployed | TP 1:3R
#             Trail SL → 1:1.5R when price hits 1:2R
#
#   ── BITCOIN (BTC/USD) ─────────────────────────────────────
#   ENTRY   : Score ≥ 90 + Bullish Engulfing  →  LONG
#             Score ≤ 40 + Bearish Engulfing  →  SHORT
#   SESSION : 24/7 (no filter)
#   EXIT    : Deploy 50% | SL = 20% deployed | TP 1:5R
#             Trail SL → 1:2.5R when price hits 1:3R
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
DEPLOY_PCT         = 0.50
SL_PCT             = 0.20
MAX_TRADES_PER_DAY = 5

ASSET_CONFIG = {
    "XAUUSD": {
        "LONG_SCORE_MIN":    95,
        "SHORT_SCORE_MAX":   25,
        "TP_RR":             3.0,
        "TRAIL_TRIGGER_RR":  2.0,
        "TRAIL_SL_RR":       1.5,
        "SESSION_FILTER":    True,
        "SESSION_START_UTC": 7,
        "SESSION_END_UTC":   17,
    },
    "BTC/USD": {
        "LONG_SCORE_MIN":    90,
        "SHORT_SCORE_MAX":   40,
        "TP_RR":             5.0,
        "TRAIL_TRIGGER_RR":  3.0,
        "TRAIL_SL_RR":       2.5,
        "SESSION_FILTER":    False,
        "SESSION_START_UTC": 0,
        "SESSION_END_UTC":   24,
    },
}

# ── FETCH & RESAMPLE ──────────────────────────────────────────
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
    bb_mid         = c.rolling(20).mean()
    bb_std         = c.rolling(20).std()
    df["BB_Mid"]   = bb_mid
    df["BB_Up"]    = bb_mid + 2 * bb_std
    df["Tenkan"]   = (h.rolling(9).max()  + l.rolling(9).min())  / 2
    df["Kijun"]    = (h.rolling(26).max() + l.rolling(26).min()) / 2
    df["SenkouA"]  = ((df["Tenkan"] + df["Kijun"]) / 2).shift(26)
    df["SenkouB"]  = ((h.rolling(52).max() + l.rolling(52).min()) / 2).shift(26)
    df.dropna(inplace=True)
    return df

# ── HTF BIAS (1=bull, -1=bear, 0=neutral) ────────────────────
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

def align(entry_idx, htf_bias):
    htf    = htf_bias.reset_index()
    htf.columns = ["time", "bias"]
    entry  = pd.DataFrame({"time": entry_idx})
    merged = pd.merge_asof(entry, htf, on="time", direction="backward")
    merged.index = entry_idx
    return merged["bias"].fillna(0).astype(int)

def bias_label(val):
    if val ==  1: return f"{G}BULL{RS}"
    if val == -1: return f"{R}BEAR{RS}"
    return f"{Y}NEUT{RS}"

# ── QUANT SCORE (0–130) ───────────────────────────────────────
def quant_score(row):
    c = float(row["Close"]); s = 0
    if c > float(row["EMA50"]):                        s += 20
    rv = float(row["RSI"])
    if   40 < rv < 65:                                 s += 20
    elif rv > 70 or rv < 30:                           s += 5
    else:                                              s += 10
    if float(row["MACD"]) > float(row["MACD_Sig"]):   s += 20
    if float(row["EMA20"]) > float(row["EMA50"]):      s += 15
    if c > float(row["BB_Mid"]):                       s += 15
    atr_pct = float(row["ATR"]) / c * 100
    if 0.2 < atr_pct < 2.5:                           s += 10
    sa, sb = float(row["SenkouA"]), float(row["SenkouB"])
    if c > max(sa, sb):                                s += 15
    if float(row["Tenkan"]) > float(row["Kijun"]):     s += 15
    return min(s, 130)

# ── ENTRY PATTERNS ────────────────────────────────────────────
def is_bullish_engulfing(df, i):
    if i < 1: return False
    po, pc = float(df["Open"].iloc[i-1]), float(df["Close"].iloc[i-1])
    o,  c  = float(df["Open"].iloc[i]),   float(df["Close"].iloc[i])
    return pc < po and c > o and o <= pc and c >= po

def is_bearish_engulfing(df, i):
    if i < 1: return False
    po, pc = float(df["Open"].iloc[i-1]), float(df["Close"].iloc[i-1])
    o,  c  = float(df["Open"].iloc[i]),   float(df["Close"].iloc[i])
    return pc > po and c < o and o >= pc and c <= po

# ── CHART CONFIRMATION ────────────────────────────────────────
def chart_confirms_long(df, i):
    row = df.iloc[i]; c = float(row["Close"])
    if float(row["RSI"]) >= 70:                                              return False
    if c < float(row["EMA50"]):                                              return False
    if c < min(float(row["SenkouA"]), float(row["SenkouB"])):                return False
    return True

def chart_confirms_short(df, i):
    row = df.iloc[i]; c = float(row["Close"])
    if float(row["RSI"]) <= 30:                                              return False
    if c > float(row["EMA50"]):                                              return False
    if c > max(float(row["SenkouA"]), float(row["SenkouB"])):                return False
    return True

# ── REVERSAL CANDLE DETECTOR ──────────────────────────────────
def exit_candle_name(df, i, direction):
    if i < 2: return ""
    o,  h,  l,  c  = (float(df["Open"].iloc[i]),   float(df["High"].iloc[i]),
                       float(df["Low"].iloc[i]),    float(df["Close"].iloc[i]))
    po, ph, pl, pc = (float(df["Open"].iloc[i-1]), float(df["High"].iloc[i-1]),
                      float(df["Low"].iloc[i-1]),  float(df["Close"].iloc[i-1]))
    ppo, ppc       =  float(df["Open"].iloc[i-2]), float(df["Close"].iloc[i-2])
    body = abs(c - o);  rng = (h - l) or 0.0001
    uw   = h - max(o, c);  lw = min(o, c) - l;  pb = abs(pc - po)

    if direction == "LONG":
        if pc > po and c < o and o >= pc and c <= po:                         return "Bearish Engulfing"
        if body/rng > 0.92 and c < o:                                         return "Bearish Marubozu"
        if ppc > ppo and abs(pc-po) < pb*0.5 and c < o and c < (ppo+ppc)/2: return "Evening Star"
        if uw >= 2*body and lw <= body*0.5 and pc > po:                       return "Shooting Star"
        if pc > po and c < o and o < pc and c > po and body < pb*0.6:         return "Bearish Harami"
        if lw >= 2*body and uw <= body*0.5 and pc > po:                       return "Hanging Man"
        if body/rng < 0.1 and pc > po:                                        return "Doji at High"
    else:
        if pc < po and c > o and o <= pc and c >= po:                         return "Bullish Engulfing"
        if body/rng > 0.92 and c > o:                                         return "Bullish Marubozu"
        if ppc < ppo and abs(pc-po) < pb*0.5 and c > o and c > (ppo+ppc)/2: return "Morning Star"
        if lw >= 2*body and uw <= body*0.5 and pc < po:                       return "Hammer"
        if pc < po and c > o and o > pc and c < po and body < pb*0.6:         return "Bullish Harami"
        if uw >= 2*body and lw <= body*0.5 and pc < po:                       return "Inv. Hammer"
        if body/rng < 0.1 and pc < po:                                        return "Doji at Low"
    return ""

# ── MOMENTUM CHECK ────────────────────────────────────────────
def is_high_momentum(df, i, direction):
    if i < 20: return False
    row = df.iloc[i]; signals = 0
    curr_atr = float(row["ATR"])
    avg_atr  = float(df["ATR"].iloc[i-20:i].mean())
    if curr_atr > avg_atr * 1.2:                                             signals += 1
    rsi = float(row["RSI"])
    if direction == "LONG"  and rsi > 60:                                    signals += 1
    if direction == "SHORT" and rsi < 40:                                    signals += 1
    curr_hist = float(row["MACD"]) - float(row["MACD_Sig"])
    prev_hist = float(df["MACD"].iloc[i-1]) - float(df["MACD_Sig"].iloc[i-1])
    if direction == "LONG"  and curr_hist > prev_hist and curr_hist > 0:     signals += 1
    if direction == "SHORT" and curr_hist < prev_hist and curr_hist < 0:     signals += 1
    return signals >= 2

# ── TRADE ENGINE ──────────────────────────────────────────────
def run_trades(asset, entry_df, d_bias, h4_bias, h1_bias, cfg):
    capital         = STARTING_CAPITAL
    trades          = []
    in_trade        = False
    day_trade_count = {}

    direction      = None
    entry_price    = sl = tp = trail_trigger = trail_sl_price = 0.0
    deploy = risk  = atv_entry = 0.0
    entry_time     = None
    trail_hit      = False
    is_extension   = False
    entry_score    = 0
    d_val = h4_val = h1_val = 0

    TP_RR         = cfg["TP_RR"]
    TRAIL_TRIGGER = cfg["TRAIL_TRIGGER_RR"]
    TRAIL_SL      = cfg["TRAIL_SL_RR"]
    LONG_MIN      = cfg["LONG_SCORE_MIN"]
    SHORT_MAX     = cfg["SHORT_SCORE_MAX"]
    SES_FILTER    = cfg["SESSION_FILTER"]
    SES_START     = cfg["SESSION_START_UTC"]
    SES_END       = cfg["SESSION_END_UTC"]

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
                if not trail_hit and hi >= trail_trigger:
                    trail_hit  = True
                    sl         = trail_sl_price

                if lo <= sl:
                    pnl    = risk * TRAIL_SL if trail_hit else -risk
                    result = (f"Extended Win: Trail {TRAIL_SL}R" if is_extension
                              else (f"Trail Win (1:{TRAIL_SL}R)" if trail_hit else "Loss"))
                    capital += pnl
                    trades.append(dict(
                        asset=asset, direction=direction,
                        d=d_val, h4=h4_val, h1=h1_val, score=entry_score,
                        entry_time=entry_time, entry=entry_price,
                        exit_time=bar_time, exit=sl,
                        result=result, pnl=pnl, capital=capital))
                    in_trade = trail_hit = is_extension = False

                elif not is_extension and hi >= tp:
                    pnl = risk * TP_RR
                    capital += pnl
                    trades.append(dict(
                        asset=asset, direction=direction,
                        d=d_val, h4=h4_val, h1=h1_val, score=entry_score,
                        entry_time=entry_time, entry=entry_price,
                        exit_time=bar_time, exit=tp,
                        result=f"Full Win (1:{TP_RR}R)", pnl=pnl, capital=capital))
                    trail_hit = False

                    if is_high_momentum(entry_df, i, "LONG"):
                        atv_new        = float(row["ATR"])
                        deploy         = capital * DEPLOY_PCT
                        risk           = deploy  * SL_PCT
                        entry_price    = cl;  atv_entry  = atv_new
                        sl             = cl - atv_new
                        tp             = float('inf')
                        trail_trigger  = cl + atv_new * TRAIL_TRIGGER
                        trail_sl_price = cl + atv_new * TRAIL_SL
                        entry_time     = bar_time
                        in_trade       = True;  is_extension = True
                    else:
                        in_trade = is_extension = False

                else:
                    rev = exit_candle_name(entry_df, i, "LONG")
                    if rev:
                        curr_r = (cl - entry_price) / atv_entry if atv_entry > 0 else 0
                        if trail_hit or curr_r >= 1.0:
                            actual_r = max(curr_r, TRAIL_SL) if trail_hit else curr_r
                            pnl      = risk * actual_r
                            capital += pnl
                            label    = (f"Extended Win: {rev} ({actual_r:.1f}R)"
                                        if is_extension else
                                        f"Candle Exit: {rev} ({actual_r:.1f}R)")
                            trades.append(dict(
                                asset=asset, direction=direction,
                                d=d_val, h4=h4_val, h1=h1_val, score=entry_score,
                                entry_time=entry_time, entry=entry_price,
                                exit_time=bar_time, exit=cl,
                                result=label, pnl=pnl, capital=capital))
                            in_trade = trail_hit = is_extension = False

            else:  # SHORT
                if not trail_hit and lo <= trail_trigger:
                    trail_hit  = True
                    sl         = trail_sl_price

                if hi >= sl:
                    pnl    = risk * TRAIL_SL if trail_hit else -risk
                    result = (f"Extended Win: Trail {TRAIL_SL}R" if is_extension
                              else (f"Trail Win (1:{TRAIL_SL}R)" if trail_hit else "Loss"))
                    capital += pnl
                    trades.append(dict(
                        asset=asset, direction=direction,
                        d=d_val, h4=h4_val, h1=h1_val, score=entry_score,
                        entry_time=entry_time, entry=entry_price,
                        exit_time=bar_time, exit=sl,
                        result=result, pnl=pnl, capital=capital))
                    in_trade = trail_hit = is_extension = False

                elif not is_extension and lo <= tp:
                    pnl = risk * TP_RR
                    capital += pnl
                    trades.append(dict(
                        asset=asset, direction=direction,
                        d=d_val, h4=h4_val, h1=h1_val, score=entry_score,
                        entry_time=entry_time, entry=entry_price,
                        exit_time=bar_time, exit=tp,
                        result=f"Full Win (1:{TP_RR}R)", pnl=pnl, capital=capital))
                    trail_hit = False

                    if is_high_momentum(entry_df, i, "SHORT"):
                        atv_new        = float(row["ATR"])
                        deploy         = capital * DEPLOY_PCT
                        risk           = deploy  * SL_PCT
                        entry_price    = cl;  atv_entry  = atv_new
                        sl             = cl + atv_new
                        tp             = -float('inf')
                        trail_trigger  = cl - atv_new * TRAIL_TRIGGER
                        trail_sl_price = cl - atv_new * TRAIL_SL
                        entry_time     = bar_time
                        in_trade       = True;  is_extension = True
                    else:
                        in_trade = is_extension = False

                else:
                    rev = exit_candle_name(entry_df, i, "SHORT")
                    if rev:
                        curr_r = (entry_price - cl) / atv_entry if atv_entry > 0 else 0
                        if trail_hit or curr_r >= 1.0:
                            actual_r = max(curr_r, TRAIL_SL) if trail_hit else curr_r
                            pnl      = risk * actual_r
                            capital += pnl
                            label    = (f"Extended Win: {rev} ({actual_r:.1f}R)"
                                        if is_extension else
                                        f"Candle Exit: {rev} ({actual_r:.1f}R)")
                            trades.append(dict(
                                asset=asset, direction=direction,
                                d=d_val, h4=h4_val, h1=h1_val, score=entry_score,
                                entry_time=entry_time, entry=entry_price,
                                exit_time=bar_time, exit=cl,
                                result=label, pnl=pnl, capital=capital))
                            in_trade = trail_hit = is_extension = False

            continue

        # ── ENTRIES ────────────────────────────────────────
        if day_trade_count.get(bar_date, 0) >= MAX_TRADES_PER_DAY:
            continue

        if SES_FILTER and not (SES_START <= bar_time.hour < SES_END):
            continue

        dv   = int(db.iloc[i])
        h4v  = int(h4b.iloc[i])
        h1v  = int(h1b.iloc[i])
        bias_sum = dv + h4v + h1v
        overall  = 1 if bias_sum >= 2 else (-1 if bias_sum <= -2 else 0)
        if overall == 0:
            continue

        sc  = quant_score(row)
        atv = float(row["ATR"])
        if atv <= 0:
            continue

        deploy = capital * DEPLOY_PCT
        risk   = deploy  * SL_PCT

        if (overall == 1 and sc >= LONG_MIN
                and is_bullish_engulfing(entry_df, i)
                and chart_confirms_long(entry_df, i)):
            direction      = "LONG"
            entry_price    = cl;  atv_entry      = atv
            sl             = cl - atv
            tp             = cl + atv * TP_RR
            trail_trigger  = cl + atv * TRAIL_TRIGGER
            trail_sl_price = cl + atv * TRAIL_SL
            entry_score    = sc
            d_val = dv;  h4_val = h4v;  h1_val = h1v

        elif (overall == -1 and sc <= SHORT_MAX
                and is_bearish_engulfing(entry_df, i)
                and chart_confirms_short(entry_df, i)):
            direction      = "SHORT"
            entry_price    = cl;  atv_entry      = atv
            sl             = cl + atv
            tp             = cl - atv * TP_RR
            trail_trigger  = cl - atv * TRAIL_TRIGGER
            trail_sl_price = cl - atv * TRAIL_SL
            entry_score    = sc
            d_val = dv;  h4_val = h4v;  h1_val = h1v

        else:
            continue

        entry_time   = bar_time
        in_trade     = True
        trail_hit    = False
        is_extension = False
        day_trade_count[bar_date] = day_trade_count.get(bar_date, 0) + 1

    if in_trade:
        cpx    = float(entry_df["Close"].iloc[-1])
        r_mult = ((cpx - entry_price) if direction == "LONG" else (entry_price - cpx)) / atv_entry if atv_entry > 0 else 0
        pnl    = risk * r_mult
        if trail_hit: pnl = max(pnl, risk * TRAIL_SL)
        capital += pnl
        trades.append(dict(
            asset=asset, direction=direction,
            d=d_val, h4=h4_val, h1=h1_val, score=entry_score,
            entry_time=entry_time, entry=entry_price,
            exit_time=entry_df.index[-1], exit=cpx,
            result="Open", pnl=pnl, capital=capital))

    return trades, capital

# ── DISPLAY ───────────────────────────────────────────────────
def show_log(asset, trades, final_cap):
    wins   = sum(1 for t in trades if "Win" in t["result"] or "Full" in t["result"])
    losses = sum(1 for t in trades if t["result"] == "Loss")
    total_pnl = sum(t["pnl"] for t in trades)
    ret    = (final_cap - STARTING_CAPITAL) / STARTING_CAPITAL * 100
    nc     = G if total_pnl >= 0 else R

    print(f"\n{C}{'═'*100}{RS}")
    print(f"{B}{C}  📋  {asset}  —  {len(trades)} Trades  |  "
          f"Wins: {wins}  Losses: {losses}  |  "
          f"PnL: {nc}${total_pnl:+.2f}{RS}{B}{C}  |  Return: {nc}{ret:+.1f}%{RS}{B}{C}  |  Final: {nc}${final_cap:.2f}{RS}")
    print(f"{C}{'═'*100}{RS}")

    if not trades:
        print(f"\n  {Y}⚠️  No trades triggered. Conditions: HTF bias 2/3 agree  +  Score ≥90 (LONG) or ≤40 (SHORT)  +  Engulfing pattern.{RS}\n")
        return

    print(f"\n  {B}{W}{'#':<4} {'Dir':<7} {'D':>5}  {'4H':>5}  {'1H':>5}  {'Score':>5}  "
          f"{'Entry Date/Time':<18} {'Entry $':>11}  {'Exit Date/Time':<18} {'Exit $':>11}  "
          f"{'Result':<30} {'PnL':>9}  {'Balance':>10}{RS}")
    print(f"  {'─'*100}")

    for n, t in enumerate(trades, 1):
        et    = t["entry_time"].strftime("%d %b  %H:%M")
        xt    = t["exit_time"].strftime("%d %b  %H:%M")
        pnl   = t["pnl"]
        col   = G if pnl > 0 else R if pnl < 0 else Y
        dc    = G if t["direction"] == "LONG" else R
        res   = t["result"]

        if   "Extended Win" in res:           rcol = C
        elif "Candle Exit"  in res:           rcol = M
        elif "Full Win"     in res:           rcol = G
        elif "Trail Win"    in res:           rcol = Y
        elif res in ("Loss", "Extended Loss"): rcol = R
        else:                                 rcol = W

        sc_col = G if t["score"] >= LONG_SCORE_MIN else (R if t["score"] <= SHORT_SCORE_MAX else W)

        print(f"  {n:<4} {dc}{t['direction']:<5}{RS}  "
              f"{bias_label(t['d']):>5}  {bias_label(t['h4']):>5}  {bias_label(t['h1']):>5}  "
              f"{sc_col}{t['score']:>4}{RS}  "
              f"{et:<18} {t['entry']:>11,.2f}  "
              f"{xt:<18} {t['exit']:>11,.2f}  "
              f"{rcol}{res:<30}{RS} {col}${pnl:>+8.2f}{RS}  ${t['capital']:>9.2f}")

    wr = wins / max(len(trades), 1) * 100
    print(f"\n  {'─'*100}")
    print(f"  {B}Trades: {len(trades)}  |  Wins: {G}{wins}{RS}{B}  |  Losses: {R}{losses}{RS}{B}  |  "
          f"Win Rate: {wr:.1f}%  |  PnL: {nc}${total_pnl:+.2f}{RS}{B}  |  "
          f"Return: {nc}{ret:+.1f}%{RS}{B}  |  Final Capital: {nc}${final_cap:.2f}{RS}")

def bias_label(val):
    if val ==  1: return f"{G}BULL{RS}"
    if val == -1: return f"{R}BEAR{RS}"
    return f"{Y}NEUT{RS}"

# ── MAIN ──────────────────────────────────────────────────────
def main():
    print(f"\n{C}{'═'*80}{RS}")
    print(f"{B}{C}  📋  Parth's Analysis System — TRADE LOG{RS}")
    print(f"{C}  📅  {datetime.now().strftime('%A, %d %B %Y  —  %H:%M')}{RS}")
    print(f"{C}  📊  HTF Bias : Daily + 4H + 1H  (2 of 3 must agree){RS}")
    print(f"{C}  🔍  Filter   : EMA50 + Ichimoku Cloud + RSI{RS}")
    print(f"{C}{'─'*80}{RS}")
    print(f"{Y}  🥇  GOLD  : Score ≥ 95 LONG / ≤ 25 SHORT  |  TP 1:3R  |  London+NY (07–17 UTC){RS}")
    print(f"{C}  ₿   BTC   : Score ≥ 90 LONG / ≤ 40 SHORT  |  TP 1:5R  |  24/7 no filter{RS}")
    print(f"{C}  💰  Risk   : Deploy 50%  |  SL = 20% deployed  |  Entry TF: 1H  |  Data: 3 months{RS}")
    print(f"{C}{'═'*80}{RS}")

    assets = {"XAUUSD": "GC=F", "BTC/USD": "BTC-USD"}
    all_trades = []

    for asset, ticker in assets.items():
        cfg = ASSET_CONFIG[asset]
        print(f"\n  {C}ℹ️   Loading {asset} — Daily (1 year), 1H + 4H (3 months)...{RS}")

        df_d      = add_indicators(fetch(ticker, "1y",  "1d"))
        df_1h_raw = fetch(ticker, "3mo", "1h")
        df_4h     = add_indicators(resample_4h(df_1h_raw.copy()))
        df_1h     = add_indicators(df_1h_raw.copy())

        d_bias  = bias_series(df_d)
        h4_bias = bias_series(df_4h)
        h1_bias = bias_series(df_1h)

        trades, final_cap = run_trades(asset, df_1h, d_bias, h4_bias, h1_bias, cfg)
        show_log(asset, trades, final_cap)
        all_trades.extend(trades)

    # ── COMBINED SUMMARY ───────────────────────────────────────
    if all_trades:
        total_pnl = sum(t["pnl"] for t in all_trades)
        wins      = sum(1 for t in all_trades if "Win"  in t["result"] or "Full" in t["result"])
        losses    = sum(1 for t in all_trades if t["result"] == "Loss")
        wr        = wins / max(len(all_trades), 1) * 100
        nc        = G if total_pnl >= 0 else R

        print(f"\n{C}{'═'*80}{RS}")
        print(f"{B}{C}  📊  COMBINED SUMMARY — XAUUSD + BTC/USD{RS}")
        print(f"{C}{'═'*80}{RS}")
        print(f"  {B}Total Trades  : {len(all_trades)}{RS}")
        print(f"  {B}Wins          : {G}{wins}{RS}")
        print(f"  {B}Losses        : {R}{losses}{RS}")
        print(f"  {B}Win Rate      : {wr:.1f}%{RS}")
        print(f"  {B}Combined PnL  : {nc}${total_pnl:+.2f}{RS}")
        print(f"{C}{'═'*80}{RS}\n")

    print(f"\n{C}  COLUMN GUIDE:{RS}")
    print(f"  {G}BULL{RS} = Timeframe bias is bullish  |  {R}BEAR{RS} = bearish  |  {Y}NEUT{RS} = neutral")
    print(f"  Score column: {G}green{RS} = ≥ 90 (LONG valid)  |  {R}red{RS} = ≤ 40 (SHORT valid)\n")

if __name__ == "__main__":
    main()
