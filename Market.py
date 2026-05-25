# ==============================================================
#   Parth's Analysis System v0.1
#   Assets  : XAUUSD | BTC/USD
#   Data    : Yahoo Finance (free, ~15 min delay)
#   Features: Ichimoku · Candlestick Patterns · HTF Bias Strategy
#             EMA · RSI · MACD · ATR · Bollinger · Backtest
#   See commands.txt for all terminal commands
# ==============================================================

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.dates as mdates
import requests
import os
import sys
import time as _time
import warnings
from datetime import datetime, timedelta
from dotenv import load_dotenv

load_dotenv()
warnings.filterwarnings('ignore')

# ── CONFIGURATION — loaded from .env (never hardcoded) ────────
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID   = os.getenv("TELEGRAM_CHAT_ID",   "")
GOLD_API_KEY       = os.getenv("GOLD_API_KEY",        "")
SAVE_DIR           = os.path.dirname(os.path.abspath(__file__))
GROQ_API_KEY       = os.getenv("GROQ_API_KEY", "")

ASSETS = {
    "XAUUSD"  : "GC=F",
    "BTC/USD" : "BTC-USD",
}

# Per-asset strategy config — Gold and BTC ALWAYS use separate rules
ASSET_CONFIG = {
    "XAUUSD": {
        "LONG_SCORE_MIN":    95,
        "SHORT_SCORE_MAX":   25,
        "SHORT_SCORE_MIN":   20,    # score floor — shorts blocked below this
        "DEPLOY_PCT":        0.50,
        "SESSION_FILTER":    True,
        "SESSION_START_UTC": 7,
        "SESSION_END_UTC":   17,
        "MAX_TRADES_DAY":    3,
        "DAILY_SHORT_BLOCK": False,  # Gold: shorts allowed regardless of daily bias
        "REQUIRE_H4_SHORT":  True,   # Gold shorts need 4H bias = -1
        "TRAIL_STAGES": [(1.5, 0.0), (2.5, 1.5), (4.0, 3.0)],
    },
    "BTC/USD": {
        "LONG_SCORE_MIN":    90,
        "SHORT_SCORE_MAX":   40,
        "SHORT_SCORE_MIN":   25,    # score floor — shorts blocked below this
        "DEPLOY_PCT":        0.50,
        "SESSION_FILTER":    True,   # BTC: no Asia session trades
        "SESSION_START_UTC": 7,
        "SESSION_END_UTC":   22,
        "MAX_TRADES_DAY":    2,
        "DAILY_SHORT_BLOCK": True,   # BTC: block shorts when daily bias = +1
        "REQUIRE_H4_SHORT":  False,  # BTC: no 4H short requirement
        "TRAIL_STAGES": [(2.0, 0.0), (3.0, 2.0), (4.5, 3.5)],
    },
}

MY_TRADES = [
    # Add your real trades after each session
    # {'asset':'XAUUSD','entry':2300,'exit':2380,'direction':'LONG','result':'WIN','rr':3.2},
]

DEMO_EQUITY    = 1000.0   # Match your MT5 account balance here
_trade_cooldown = {}      # Prevents re-firing same signal within 4 hours

# ── TERMINAL COLOURS ──────────────────────────────────────────
B  = "\033[1m"          # bold
G  = "\033[92m"         # green
R  = "\033[91m"         # red
C  = "\033[96m"         # cyan
Y  = "\033[93m"         # yellow
W  = "\033[97m"         # white
RS = "\033[0m"          # reset
D  = "═" * 60
S  = "─" * 60

def _h1(txt):  print(f"\n{C}{D}{RS}\n{B}{C}  {txt}{RS}\n{C}{D}{RS}")
def _h2(txt):  print(f"\n{Y}  {S}{RS}\n{B}{Y}  {txt}{RS}\n{Y}  {S}{RS}")
def _ok(t):    print(f"  {G}✅  {t}{RS}")
def _warn(t):  print(f"  {Y}⚠️   {t}{RS}")
def _bad(t):   print(f"  {R}❌  {t}{RS}")
def _info(t):  print(f"  {C}ℹ️   {t}{RS}")
def _row(label, val, colour=""):
    print(f"  {W}{label:<22}{RS}: {colour}{val}{RS}")

# ── DATA FETCH ────────────────────────────────────────────────
def fetch_data(ticker, period="3mo", interval="1h"):
    df = yf.download(ticker, period=period, interval=interval,
                     progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if df.index.tz is not None:
        df.index = df.index.tz_convert("UTC").tz_localize(None)
    df.dropna(inplace=True)
    return df

# ── GOLD API — real-time price (no delay) ─────────────────────
def fetch_gold_live():
    """Returns live XAUUSD quote from goldapi.io — real-time, no 15-min delay."""
    try:
        r = requests.get(
            "https://www.goldapi.io/api/XAU/USD",
            headers={"x-access-token": GOLD_API_KEY, "Content-Type": "application/json"},
            timeout=5
        )
        d = r.json()
        return {
            "price"      : d.get("price"),
            "ask"        : d.get("ask"),
            "bid"        : d.get("bid"),
            "change"     : d.get("ch"),
            "change_pct" : d.get("chp"),
            "high"       : d.get("high_price"),
            "low"        : d.get("low_price"),
            "prev_close" : d.get("prev_close_price"),
        }
    except Exception:
        return None

# ── INDICATORS ────────────────────────────────────────────────
def _ema(s, n):    return s.ewm(span=n, adjust=False).mean()

def _rsi(s, n=14):
    d = s.diff()
    g = d.clip(lower=0).rolling(n).mean()
    l = (-d.clip(upper=0)).rolling(n).mean()
    return 100 - (100 / (1 + g / l.replace(0, np.nan)))

def _macd(s, f=12, sl=26, sig=9):
    m = _ema(s, f) - _ema(s, sl)
    return m, _ema(m, sig), m - _ema(m, sig)

def _atr(h, l, c, n=14):
    tr = pd.concat([(h-l), (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()

def _bb(s, n=20, k=2):
    m = s.rolling(n).mean()
    sd = s.rolling(n).std()
    return m + k*sd, m, m - k*sd

def _ichimoku(df):
    df["Tenkan"]  = (df["High"].rolling(9).max()  + df["Low"].rolling(9).min())  / 2
    df["Kijun"]   = (df["High"].rolling(26).max() + df["Low"].rolling(26).min()) / 2
    df["SenkouA"] = ((df["Tenkan"] + df["Kijun"]) / 2).shift(26)
    df["SenkouB"] = ((df["High"].rolling(52).max() + df["Low"].rolling(52).min()) / 2).shift(26)
    df["Chikou"]  = df["Close"].shift(-26)
    return df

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

def chart_confirms_long(df, i):
    row = df.iloc[i]; c = float(row["Close"])
    if float(row["RSI"]) >= 70:                                    return False
    if c < float(row["EMA50"]):                                    return False
    if c < min(float(row["SenkouA"]), float(row["SenkouB"])):      return False
    return True

def chart_confirms_short(df, i):
    row = df.iloc[i]; c = float(row["Close"])
    if float(row["RSI"]) <= 30:                                    return False
    if c > float(row["EMA50"]):                                    return False
    if c > max(float(row["SenkouA"]), float(row["SenkouB"])):      return False
    return True

def build_indicators(df):
    c, h, l = df["Close"], df["High"], df["Low"]
    df["EMA20"],  df["EMA50"],  df["EMA200"]           = _ema(c,20), _ema(c,50), _ema(c,200)
    df["RSI"]                                           = _rsi(c)
    df["MACD"],   df["MACD_Sig"], df["MACD_Hist"]      = _macd(c)
    df["ATR"]                                           = _atr(h, l, c)
    df["BB_Up"],  df["BB_Mid"],   df["BB_Lo"]           = _bb(c)
    df = _ichimoku(df)
    df["ATR20"] = df["ATR"].rolling(20).mean()
    df["Vol20"] = df["Volume"].rolling(20).mean()
    df.dropna(inplace=True)
    return df

# ── REGIME & VOLUME FILTERS (live) ───────────────────────────
def regime_ok_live(row):
    """ATR must be 0.70–1.80× its 20-period average (blocks spikes + dead markets)."""
    try:
        atr20 = float(row["ATR20"])
    except (KeyError, TypeError, ValueError):
        return True
    if atr20 <= 0:
        return True
    return 0.70 <= float(row["ATR"]) / atr20 <= 1.80

def volume_ok_live(row):
    """Entry candle volume must exceed 1.30× the 20-period average."""
    try:
        vol20 = float(row["Vol20"])
    except (KeyError, TypeError, ValueError):
        return True
    if vol20 <= 0:
        return True
    return float(row["Volume"]) >= vol20 * 1.30

# ── MULTI-TIMEFRAME BIAS ──────────────────────────────────────
def resample_4h(df_1h):
    return df_1h.resample("4h", closed="left", label="left").agg(
        {"Open": "first", "High": "max", "Low": "min",
         "Close": "last", "Volume": "sum"}
    ).dropna()

def tf_bias(df):
    c    = df["Close"]
    bull = ((c > df["EMA50"]).astype(int) +
            (c > df["EMA200"]).astype(int) +
            (df["MACD"] > df["MACD_Sig"]).astype(int) +
            (c > df[["SenkouA", "SenkouB"]].max(axis=1)).astype(int))
    bear = ((c < df["EMA50"]).astype(int) +
            (c < df["EMA200"]).astype(int) +
            (df["MACD"] < df["MACD_Sig"]).astype(int) +
            (c < df[["SenkouA", "SenkouB"]].min(axis=1)).astype(int))
    s = pd.Series(0, index=df.index)
    s[bull >= 3] =  1
    s[bear >= 3] = -1
    return s

# ── CANDLESTICK PATTERNS ──────────────────────────────────────
def detect_patterns(df):
    out = []
    for i in range(2, len(df)):
        o,  h,  l,  c  = (float(df["Open"].iloc[i]),   float(df["High"].iloc[i]),
                           float(df["Low"].iloc[i]),    float(df["Close"].iloc[i]))
        po, ph, pl, pc = (float(df["Open"].iloc[i-1]), float(df["High"].iloc[i-1]),
                          float(df["Low"].iloc[i-1]),  float(df["Close"].iloc[i-1]))
        ppo, ppc       =  float(df["Open"].iloc[i-2]), float(df["Close"].iloc[i-2])

        body  = abs(c - o)
        rng   = (h - l) or 0.0001
        uw    = h - max(o, c)
        lw    = min(o, c) - l
        pb    = abs(pc - po)
        name  = None

        if   body/rng < 0.1:                                               name = "Doji ☯ (Indecision)"
        elif lw >= 2*body and uw <= body*0.5 and pc < po:                  name = "Hammer 🔨 (Bullish reversal)"
        elif uw >= 2*body and lw <= body*0.5 and pc > po:                  name = "Shooting Star ⭐ (Bearish reversal)"
        elif lw >= 2*body and uw <= body*0.5 and pc > po:                  name = "Hanging Man ⚠️ (Bearish warning)"
        elif uw >= 2*body and lw <= body*0.5 and pc < po:                  name = "Inverted Hammer (Watch for bounce)"
        elif pc < po and c > o and o <= pc and c >= po:                    name = "Bullish Engulfing 💚 (Strong bullish)"
        elif pc > po and c < o and o >= pc and c <= po:                    name = "Bearish Engulfing 🔴 (Strong bearish)"
        elif pc < po and c > o and o > pc and c < po and body < pb*0.6:    name = "Bullish Harami (Bearish slowdown)"
        elif pc > po and c < o and o < pc and c > po and body < pb*0.6:    name = "Bearish Harami (Bullish slowdown)"
        elif ppc < ppo and abs(pc-po) < pb*0.5 and c > o and c > (ppo+ppc)/2: name = "Morning Star 🌅 (Bullish reversal)"
        elif ppc > ppo and abs(pc-po) < pb*0.5 and c < o and c < (ppo+ppc)/2: name = "Evening Star 🌆 (Bearish reversal)"
        elif body/rng > 0.92 and c > o:                                    name = "Bullish Marubozu 💪 (Strong buyers)"
        elif body/rng > 0.92 and c < o:                                    name = "Bearish Marubozu 💪 (Strong sellers)"

        out.append((df.index[i], name))
    return out


# ── SESSION CLOCK ─────────────────────────────────────────────
def _is_dst():
    """April–October = summer DST active for UK + USA."""
    return 4 <= datetime.utcnow().month <= 10

def _ist_str(utc_h, utc_m):
    """Convert UTC hour:min to IST display string (e.g. '5:30 PM')."""
    t   = (utc_h * 60 + utc_m + 330) % 1440
    h, m = divmod(t, 60)
    return f"{h % 12 or 12}:{m:02d} {'AM' if h < 12 else 'PM'}"

def _dur(secs):
    """Format seconds into '2h 15m' or '45m'."""
    h, r = divmod(max(0, int(secs)), 3600)
    return f"{h}h {r//60:02d}m" if h else f"{r//60}m"

def show_session_clock():
    now   = datetime.utcnow()
    now_m = now.hour * 60 + now.minute
    now_s = now.second
    ist   = now + timedelta(hours=5, minutes=30)
    dst   = _is_dst()

    # (open_utc_mins, close_utc_mins, label)
    sess = [
        (0,                    9  * 60, "Asia (Tokyo)"),
        (7*60 if dst else 8*60, 16*60 if dst else 17*60, "London"),
        (12*60 if dst else 13*60, 21*60 if dst else 22*60, "New York"),
    ]

    _h1(f"🕐  SESSION CLOCK  —  {ist.strftime('%d %b %Y  %H:%M')} IST")
    print()

    stat = {}
    for op, cl, name in sess:
        if name == "Asia (Tokyo)":
            is_open = now_m < cl
            secs    = (cl - now_m) * 60 - now_s if is_open else (1440 - now_m) * 60 - now_s
        else:
            is_open = op <= now_m < cl
            if is_open:    secs = (cl - now_m) * 60 - now_s
            elif now_m < op: secs = (op - now_m) * 60 - now_s
            else:          secs = (op + 1440 - now_m) * 60 - now_s

        stat[name] = is_open
        op_s = _ist_str(op // 60, op % 60)
        cl_s = _ist_str((cl // 60) % 24, cl % 60)
        dot  = (f"{G}✅ OPEN  (closes in {_dur(secs)}){RS}" if is_open
                else f"{R}❌ CLOSED  (opens in {_dur(secs)}){RS}")
        print(f"  {B}{W}{name:<16}{RS}  {op_s:>9}  –  {cl_s:<9} IST   {dot}")

    print(f"\n  {'─'*56}")
    lon = stat.get("London", False)
    ny  = stat.get("New York", False)

    if lon and ny:
        prime_end = "9:30 PM" if dst else "10:30 PM"
        print(f"  {G}{B}🔥 PRIME WINDOW ACTIVE  —  London + New York OVERLAP{RS}")
        print(f"  {G}   PEAK VOLUME  ·  BEST SETUPS  ·  Until {prime_end} IST{RS}")
        print(f"  {G}   → This is YOUR moment. Run --watch and be ready.{RS}")
    elif lon:
        prime_start = "5:30 PM" if dst else "6:30 PM"
        print(f"  {Y}{B}⚡ LONDON SESSION  —  NY opens at {prime_start} IST{RS}")
        print(f"  {Y}   Setups forming · Prime window approaching · Stay alert{RS}")
    elif ny:
        print(f"  {Y}{B}⚡ NEW YORK ONLY  —  London already closed{RS}")
        print(f"  {Y}   Lower volume · Be selective with entries{RS}")
    else:
        print(f"  {R}{B}💤 LOW VOLATILITY  —  Asia session or market dead{RS}")
        print(f"  {R}   Avoid Gold trades · BTC only if very strong signal{RS}")

    trig_ist = _ist_str(12 if dst else 13, 15)
    print(f"\n  {C}⏰ NY Open Alert  :  {B}{trig_ist} IST{RS}{C}  (NY open + first 15min candle){RS}")
    print(f"  {C}   Run  {B}python3 Market.py --watch{RS}{C}  to auto-alert at this time{RS}")
    print(f"  {'─'*56}\n")

# ── NY OPEN ALERT ──────────────────────────────────────────────
def _ny_open_analysis():
    """Fast analysis fired at NY open + 15min candle close. Sends Telegram."""
    dst     = _is_dst()
    now_ist = datetime.utcnow() + timedelta(hours=5, minutes=30)

    print(f"\n{G}{'═'*60}{RS}")
    print(f"{B}{G}  🗽  NY SESSION OPEN  —  15min Candle Complete!{RS}")
    print(f"{G}  {now_ist.strftime('%d %b %Y  %H:%M')} IST  |  Running fast analysis...{RS}")
    print(f"{G}{'═'*60}{RS}\n")

    sections = []

    for name, ticker in ASSETS.items():
        try:
            _info(f"Fetching {name}...")
            df_1h_raw  = fetch_data(ticker, period="3mo", interval="1h")
            df_d_raw   = fetch_data(ticker, period="1y",  interval="1d")
            df_4h_raw  = resample_4h(df_1h_raw.copy())
            df_15m_raw = fetch_data(ticker, period="5d",  interval="15m")

            df_d   = build_indicators(df_d_raw.copy())
            df_4h  = build_indicators(df_4h_raw.copy())
            df_1h  = build_indicators(df_1h_raw.copy())
            df_15m = build_indicators(df_15m_raw.copy())

            d_b  = int(tf_bias(df_d).iloc[-1])
            h4_b = int(tf_bias(df_4h).iloc[-1])
            h1_b = int(tf_bias(df_1h).iloc[-1])
            bs   = d_b + h4_b + h1_b
            htf  = 1 if bs >= 2 else (-1 if bs <= -2 else 0)

            row  = df_1h.iloc[-1]
            price = float(row["Close"])
            atr   = float(row["ATR"])
            rsi   = float(row["RSI"])
            sa    = float(row["SenkouA"])
            sb    = float(row["SenkouB"])

            # Use live Gold price if available
            if name == "XAUUSD":
                live = fetch_gold_live()
                if live and live.get("price"):
                    price = live["price"]

            # Most recent 15-min candle pattern
            pats_15m = detect_patterns(df_15m)
            last_15m = next((p for _, p in reversed(pats_15m) if p), None)

            cfg_ny    = ASSET_CONFIG.get(name, ASSET_CONFIG["BTC/USD"])
            score_ny  = quant_score(row)
            in_ses_ny = True
            if cfg_ny["SESSION_FILTER"]:
                in_ses_ny = cfg_ny["SESSION_START_UTC"] <= datetime.utcnow().hour < cfg_ny["SESSION_END_UTC"]

            reg_ok = regime_ok_live(row)
            vol_ok = volume_ok_live(row)

            idx_1h = len(df_1h) - 1
            bull_e = is_bullish_engulfing(df_1h, idx_1h)
            bear_e = is_bearish_engulfing(df_1h, idx_1h)
            cfm_l  = chart_confirms_long(df_1h, idx_1h)
            cfm_s  = chart_confirms_short(df_1h, idx_1h)

            btc_short_ok_ny = not (cfg_ny["DAILY_SHORT_BLOCK"] and d_b == 1)
            gold_h4_ok_ny   = not cfg_ny["REQUIRE_H4_SHORT"] or h4_b == -1
            enter_long_ny   = (htf == 1 and score_ny >= cfg_ny["LONG_SCORE_MIN"] and bull_e
                               and cfm_l and in_ses_ny and reg_ok and vol_ok)
            enter_short_ny  = (htf == -1 and score_ny <= cfg_ny["SHORT_SCORE_MAX"]
                               and score_ny >= cfg_ny["SHORT_SCORE_MIN"] and bear_e
                               and cfm_s and in_ses_ny and btc_short_ok_ny
                               and gold_h4_ok_ny and reg_ok and vol_ok)
            regime_str = "TRENDING" if htf != 0 else "RANGING"
            rsi_v_ny   = float(row.get("RSI", 50)) if hasattr(row, "get") else 50
            if enter_long_ny:
                _execute_signal(name, "BUY", price, atr,
                                quant_score=score_ny, htf=htf,
                                d_bias=d_b, h4_bias=h4_b, h1_bias=h1_b,
                                rsi=rsi_v_ny, regime=regime_str)
            elif enter_short_ny:
                _execute_signal(name, "SELL", price, atr,
                                quant_score=score_ny, htf=htf,
                                d_bias=d_b, h4_bias=h4_b, h1_bias=h1_b,
                                rsi=rsi_v_ny, regime=regime_str)

            pat_clean = last_15m.split("(")[0].strip() if last_15m else "None"
            print(f"  {B}{W}{name}{RS}  ${price:,.2f}  |  {pat_clean}\n")

            sections.append(_build_asset_section(
                name, price, d_b, h4_b, h1_b, htf, last_15m, atr,
                score_ny, bull_e, bear_e, cfm_l, cfm_s, in_ses_ny,
                reg_ok, vol_ok))

        except Exception as e:
            _bad(f"{name}: {e}")
            sections.append(f"<b>{name}</b> — Error fetching data")

    time_str  = now_ist.strftime("%d %b %Y, %I:%M %p") + " IST"
    prime_end = "9:30 PM" if dst else "10:30 PM"
    msg = (f"🗽 <b>NY SESSION OPEN</b> — {time_str}\n"
           f"Prime Window active until {prime_end} IST\n"
           f"{'─'*32}\n\n" +
           f"\n\n{'─' * 32}\n\n".join(sections))

    send_telegram(msg)
    _ok("NY Open Telegram alert sent!")


def _execute_signal(name, action, price, atr,
                    quant_score=None, htf=None, d_bias=None, h4_bias=None,
                    h1_bias=None, rsi=None, regime=None):
    """Place a trade via MT5 bridge when all ENTER NOW conditions are met."""
    last = _trade_cooldown.get(name)
    if last and (datetime.utcnow() - last).total_seconds() < 14400:
        _warn(f"[EXEC] {name} cooldown active — skipping re-entry")
        return

    cfg  = ASSET_CONFIG.get(name, ASSET_CONFIG["BTC/USD"])
    sign = 1 if action == "BUY" else -1
    sl   = round(price - sign * atr, 2)
    tp   = round(price + sign * atr * cfg["TRAIL_STAGES"][-1][0], 2)

    risk_amt = DEMO_EQUITY * 0.05
    sl_dist  = abs(price - sl)
    pip_val  = 100.0 if name == "XAUUSD" else 1.0
    lots     = round(risk_amt / (sl_dist * pip_val), 2) if sl_dist > 0 else 0.01
    lots     = max(0.01, min(lots, 5.0))

    _warn(f"[EXEC] Signal: {action} {name}  lot={lots}  entry={price:.2f}  sl={sl:.2f}  tp={tp:.2f}")
    try:
        from oanda_exec import send_order
        result = send_order(action, name, volume=lots, sl=sl, tp=tp)
        if result["status"] == "OK":
            _ok(f"[EXEC] Trade placed! Ticket #{result['ticket']}")
            _trade_cooldown[name] = datetime.utcnow()
            try:
                from log_trade import log_entry
                log_entry(
                    "Market", name, action, price, sl, tp, lots, result["ticket"],
                    quant_score=quant_score, htf=htf,
                    d_bias=d_bias, h4_bias=h4_bias, h1_bias=h1_bias,
                    rsi=rsi, atr=atr, regime=regime,
                )
            except Exception as _le:
                _warn(f"[FWD] Log failed: {_le}")
            send_telegram(
                f"🤖 <b>TRADE EXECUTED — {name}</b>\n"
                f"{'📈 BUY (LONG)' if action == 'BUY' else '📉 SELL (SHORT)'}\n"
                f"Entry : {price:,.2f}\n"
                f"SL    : {sl:,.2f}  (−1R)\n"
                f"TP    : {tp:,.2f}  (1:{cfg['TRAIL_STAGES'][-1][0]}R)\n"
                f"Lots  : {lots}\n"
                f"Ticket: #{result['ticket']}"
            )
        else:
            _bad(f"[EXEC] Trade failed: {result['message']}")
            send_telegram(f"⚠️ <b>TRADE FAILED — {name}</b>\n{action}\nError: {result['message']}")
    except Exception as e:
        _bad(f"[EXEC] Exception during execution: {e}")


def _quick_analysis():
    """
    30-minute update — runs every :00 and :30.
    Sends a concise Telegram card for Gold + BTC with score, bias, signal.
    """
    dst     = _is_dst()
    now_ist = datetime.utcnow() + timedelta(hours=5, minutes=30)
    now_utc = datetime.utcnow()

    # Session label for the header
    lon_open = (7  if dst else 8)  * 60
    lon_clos = (16 if dst else 17) * 60
    ny_open  = (12 if dst else 13) * 60
    ny_clos  = (21 if dst else 22) * 60
    now_m    = now_utc.hour * 60 + now_utc.minute

    if lon_open <= now_m < lon_clos and ny_open <= now_m < ny_clos:
        ses_hdr = "🔥 London + NY Overlap — PRIME WINDOW"
    elif lon_open <= now_m < lon_clos:
        ses_hdr = "⚡ London Session"
    elif ny_open <= now_m < ny_clos:
        ses_hdr = "⚡ New York Session"
    else:
        ses_hdr = "💤 Off-Hours"

    sections = []

    for name, ticker in ASSETS.items():
        try:
            df_1h_raw = fetch_data(ticker, period="3mo", interval="1h")
            df_d_raw  = fetch_data(ticker, period="1y",  interval="1d")
            df_4h_raw = resample_4h(df_1h_raw.copy())

            df_d  = build_indicators(df_d_raw.copy())
            df_4h = build_indicators(df_4h_raw.copy())
            df    = build_indicators(df_1h_raw.copy())

            d_b  = int(tf_bias(df_d).iloc[-1])
            h4_b = int(tf_bias(df_4h).iloc[-1])
            h1_b = int(tf_bias(df).iloc[-1])
            htf  = 1 if (d_b + h4_b + h1_b) >= 2 else (-1 if (d_b + h4_b + h1_b) <= -2 else 0)

            row   = df.iloc[-1]
            price = float(row["Close"])
            atr   = float(row["ATR"])
            rsi   = float(row["RSI"])

            if name == "XAUUSD":
                live = fetch_gold_live()
                if live and live.get("price"):
                    price = live["price"]

            # Score + entry checks
            cfg   = ASSET_CONFIG[name]
            score = quant_score(row)

            in_session = True
            if cfg["SESSION_FILTER"]:
                in_session = cfg["SESSION_START_UTC"] <= now_utc.hour < cfg["SESSION_END_UTC"]

            reg_ok = regime_ok_live(row)
            vol_ok = volume_ok_live(row)

            idx         = len(df) - 1
            bull_engulf = is_bullish_engulfing(df, idx)
            bear_engulf = is_bearish_engulfing(df, idx)
            cfm_long    = chart_confirms_long(df, idx)
            cfm_short   = chart_confirms_short(df, idx)

            btc_short_ok = not (cfg["DAILY_SHORT_BLOCK"] and d_b == 1)
            gold_h4_ok   = not cfg["REQUIRE_H4_SHORT"] or h4_b == -1
            enter_long   = (htf == 1 and score >= cfg["LONG_SCORE_MIN"] and bull_engulf
                            and cfm_long and in_session and reg_ok and vol_ok)
            enter_short  = (htf == -1 and score <= cfg["SHORT_SCORE_MAX"]
                            and score >= cfg["SHORT_SCORE_MIN"] and bear_engulf
                            and cfm_short and in_session and btc_short_ok
                            and gold_h4_ok and reg_ok and vol_ok)
            regime_str = "TRENDING" if htf != 0 else "RANGING"
            if enter_long:
                _execute_signal(name, "BUY", price, atr,
                                quant_score=score, htf=htf,
                                d_bias=d_b, h4_bias=h4_b, h1_bias=h1_b,
                                rsi=rsi, regime=regime_str)
            elif enter_short:
                _execute_signal(name, "SELL", price, atr,
                                quant_score=score, htf=htf,
                                d_bias=d_b, h4_bias=h4_b, h1_bias=h1_b,
                                rsi=rsi, regime=regime_str)

            patterns_1h = detect_patterns(df)
            last_pat    = next((p for _, p in reversed(patterns_1h) if p), None)

            sections.append(_build_asset_section(
                name, price, d_b, h4_b, h1_b, htf, last_pat, atr,
                score, bull_engulf, bear_engulf, cfm_long, cfm_short, in_session,
                reg_ok, vol_ok))

            print(f"  {name}  ${price:,.2f}  {sig_txt_for(htf, last_pat)}")

        except Exception as e:
            sections.append(f"<b>{name}</b> — Error: {e}")

    time_str = now_ist.strftime("%d %b %Y, %I:%M %p") + " IST"
    msg = (f"📊 <b>MARKET UPDATE</b> — {time_str}\n"
           f"{'─' * 32}\n\n" +
           f"\n\n{'─' * 32}\n\n".join(sections))

    send_telegram(msg)
    _ok(f"30-min update sent — {time_str}")


def watch_live():
    """
    Runs every 30 minutes at exactly :00 and :30.
    Also fires the special NY open alert at 12:15 UTC daily.
    Ctrl+C to stop.
    """
    print(f"\n{C}{'═'*60}{RS}")
    print(f"{B}{C}  📡  LIVE WATCH MODE — 30-Min Updates{RS}")
    print(f"{C}  Updates fire at every :00 and :30  (e.g. 1:00, 1:30, 2:00...){RS}")
    print(f"{C}  PLUS special NY open alert at 12:15 UTC / 5:45 PM IST daily{RS}")
    print(f"{C}  Ctrl+C to stop{RS}")
    print(f"{C}{'═'*60}{RS}\n")

    ny_open_fired_date = None   # track so NY alert fires only once per day

    while True:
        now = datetime.utcnow()
        dst = _is_dst()

        # ── Next :00 or :30 ──────────────────────────────────
        if now.minute < 30:
            next_half = now.replace(minute=30, second=0, microsecond=0)
        else:
            next_half = (now + timedelta(hours=1)).replace(minute=0, second=0, microsecond=0)

        # ── NY open alert time (12:15 or 13:15 UTC) ──────────
        ny_hour = 12 if dst else 13
        ny_alert = now.replace(hour=ny_hour, minute=15, second=0, microsecond=0)
        if ny_alert <= now:
            ny_alert += timedelta(days=1)

        # Fire NY open alert if it comes before the next :00/:30
        if ny_alert < next_half and ny_open_fired_date != ny_alert.date():
            wait = (ny_alert - datetime.utcnow()).total_seconds()
            if wait > 0:
                ist_ny = ny_alert + timedelta(hours=5, minutes=30)
                print(f"  {C}Next: NY Open alert at {ist_ny.strftime('%H:%M')} IST  "
                      f"({_dur(wait)} away){RS}")
                _time.sleep(wait)
            print(f"\n{G}{'═'*60}{RS}")
            print(f"{B}{G}  🗽 NY SESSION OPEN ALERT firing...{RS}")
            print(f"{G}{'═'*60}{RS}")
            _ny_open_analysis()
            ny_open_fired_date = ny_alert.date()
            continue

        # ── Sleep until next :00 or :30 ──────────────────────
        wait = (next_half - datetime.utcnow()).total_seconds()
        ist_next = next_half + timedelta(hours=5, minutes=30)
        print(f"  {C}Next 30-min update at {ist_next.strftime('%I:%M %p')} IST  "
              f"({_dur(wait)} away){RS}")
        if wait > 0:
            _time.sleep(wait)

        # ── Fire 30-min analysis ──────────────────────────────
        print(f"\n{C}{'─'*60}{RS}")
        print(f"{B}{C}  ⏰  30-MIN UPDATE — {(datetime.utcnow()+timedelta(hours=5,minutes=30)).strftime('%I:%M %p')} IST{RS}")
        print(f"{C}{'─'*60}{RS}")
        _quick_analysis()


def watch_ny_open():
    """Waits for NY open + 15min candle, sends alert, repeats each day."""
    print(f"\n{C}{'═'*60}{RS}")
    print(f"{B}{C}  ⏰  NY OPEN WATCH MODE — Starting up...{RS}")
    print(f"{C}  Ctrl+C at any time to stop{RS}")
    print(f"{C}{'═'*60}{RS}")

    while True:
        dst  = _is_dst()
        now  = datetime.utcnow()
        trig = now.replace(hour=12 if dst else 13, minute=15,
                           second=0, microsecond=0)
        if trig <= now:
            trig += timedelta(days=1)

        ist_trig = trig + timedelta(hours=5, minutes=30)
        wait     = (trig - now).total_seconds()

        print(f"\n{C}  Next alert  :  {ist_trig.strftime('%d %b  %H:%M')} IST{RS}")
        print(f"{C}  Waiting     :  {_dur(wait)}{RS}\n")

        # Sleep in 60-second chunks so countdown updates every minute
        while True:
            remaining = (trig - datetime.utcnow()).total_seconds()
            if remaining <= 0:
                break
            if remaining > 300:
                _time.sleep(60)
                now_ist = datetime.utcnow() + timedelta(hours=5, minutes=30)
                print(f"  {C}[{now_ist.strftime('%H:%M')} IST]  Alert in {_dur(remaining)}{RS}")
            else:
                _time.sleep(remaining)
                break

        _ny_open_analysis()
        _time.sleep(120)   # 2-min buffer before loop restarts

# ── ASSET REPORT ──────────────────────────────────────────────
def asset_report(name, df, patterns, d_bias_val=0, h4_bias_val=0, h1_bias_val=0):
    r     = df.iloc[-1]
    price = float(r["Close"])
    atr_v = float(r["ATR"])
    rsi_v = float(r["RSI"])
    e20   = float(r["EMA20"])
    e50   = float(r["EMA50"])
    e200  = float(r["EMA200"])
    sa    = float(r["SenkouA"])
    sb    = float(r["SenkouB"])
    tk    = float(r["Tenkan"])
    kj    = float(r["Kijun"])

    # ── Fetch live price for XAUUSD early (reused in header + trade params)
    live_data = None
    if name == "XAUUSD":
        live_data = fetch_gold_live()

    # ── Trend
    if   price > e20 > e50 > e200: trend, tc = "STRONG BULLISH", G
    elif price > e50 > e200:       trend, tc = "BULLISH",         G
    elif price < e20 < e50 < e200: trend, tc = "STRONG BEARISH",  R
    elif price < e50 < e200:       trend, tc = "BEARISH",         R
    else:                          trend, tc = "RANGING / MIXED",  Y

    # ── RSI label
    if   rsi_v > 70: rsi_lbl, rc = "OVERBOUGHT ⚠️",  R
    elif rsi_v < 30: rsi_lbl, rc = "OVERSOLD ⚠️",    G
    elif rsi_v > 55: rsi_lbl, rc = "Bullish zone 📈", G
    elif rsi_v < 45: rsi_lbl, rc = "Bearish zone 📉", R
    else:            rsi_lbl, rc = "Neutral",          Y

    # ── Ichimoku cloud
    ctop, cbot = max(sa, sb), min(sa, sb)
    if   price > ctop: cloud_lbl, cloud_c = "ABOVE CLOUD ✅",  G
    elif price < cbot: cloud_lbl, cloud_c = "BELOW CLOUD ❌",  R
    else:              cloud_lbl, cloud_c = "INSIDE CLOUD ⚠️", Y

    tk_lbl, tkc = (("Tenkan > Kijun ✅", G) if tk > kj else ("Tenkan < Kijun ❌", R))

    # ── Key levels
    tail50 = df.tail(50)
    sup  = round(float(tail50["Low"].min()),  2)
    res  = round(float(tail50["High"].max()), 2)
    r10  = df.tail(10)
    rl   = round(float(r10["Low"].min()),   2)
    rh   = round(float(r10["High"].max()),  2)

    # ── HTF alignment
    bias_sum    = d_bias_val + h4_bias_val + h1_bias_val
    overall_htf = 1 if bias_sum >= 2 else (-1 if bias_sum <= -2 else 0)

    def _bstr(v):
        return (f"{G}BULL 📈{RS}" if v ==  1 else
                f"{R}BEAR 📉{RS}" if v == -1 else
                f"{Y}NEUTRAL ⚡{RS}")

    # ── Quant Score + Per-Asset Signal Logic ──────────────────
    cfg          = ASSET_CONFIG.get(name, ASSET_CONFIG["BTC/USD"])
    score        = quant_score(df.iloc[-1])
    LONG_MIN     = cfg["LONG_SCORE_MIN"]
    SHORT_MAX    = cfg["SHORT_SCORE_MAX"]
    SHORT_MIN    = cfg["SHORT_SCORE_MIN"]
    TRAIL_STAGES = cfg["TRAIL_STAGES"]
    DSB          = cfg["DAILY_SHORT_BLOCK"]
    RH4S         = cfg["REQUIRE_H4_SHORT"]

    # Session check
    now_utc    = datetime.utcnow()
    in_session = True
    if cfg["SESSION_FILTER"]:
        in_session = cfg["SESSION_START_UTC"] <= now_utc.hour < cfg["SESSION_END_UTC"]
    ses_label  = ("✅ London+NY active" if in_session else
                  "❌ Outside session") if cfg["SESSION_FILTER"] else "24/7 open"

    reg_ok = regime_ok_live(r)
    vol_ok = volume_ok_live(r)

    # SHORT guards
    btc_short_ok   = not (DSB and d_bias_val == 1)
    gold_h4_ok     = not RH4S or h4_bias_val == -1
    short_score_ok = score >= SHORT_MIN

    # Entry patterns on latest 1H bar
    idx         = len(df) - 1
    bull_engulf = is_bullish_engulfing(df, idx)
    bear_engulf = is_bearish_engulfing(df, idx)
    cfm_long    = chart_confirms_long(df, idx)
    cfm_short   = chart_confirms_short(df, idx)

    # Recent pattern label (for display/Telegram)
    recent_1h = [(ts, p) for ts, p in patterns[-15:] if p]
    last_bull  = next((p for _, p in reversed(recent_1h)
                       if any(x in p for x in ["Bullish", "Hammer", "Morning Star"])), None)
    last_bear  = next((p for _, p in reversed(recent_1h)
                       if any(x in p for x in ["Bearish", "Shooting Star", "Evening Star", "Hanging Man"])), None)

    # Signal determination — all filters applied
    if overall_htf == 1:
        entry_dir = 1
        if score >= LONG_MIN and bull_engulf and cfm_long and in_session and reg_ok and vol_ok:
            sig_txt          = f"LONG — ENTER NOW  (Score {score}/{LONG_MIN})"
            sig_c, sig_emoji = G, "✅"
        elif score >= LONG_MIN and cfm_long and in_session:
            sig_txt          = f"LONG — Score {score} ✅ · Waiting for Bullish Engulfing"
            sig_c, sig_emoji = Y, "⚡"
        else:
            reasons = []
            if score < LONG_MIN: reasons.append(f"Score {score} < {LONG_MIN}")
            if not cfm_long:     reasons.append("Chart filter")
            if not in_session:   reasons.append("Outside session")
            if not reg_ok:       reasons.append("Regime filter")
            if not vol_ok:       reasons.append("Low volume")
            sig_txt          = f"LONG BIAS · Not ready  ({' · '.join(reasons)})"
            sig_c, sig_emoji = Y, "⚡"
    elif overall_htf == -1:
        entry_dir = -1
        if (score <= SHORT_MAX and short_score_ok and bear_engulf and cfm_short
                and in_session and btc_short_ok and gold_h4_ok and reg_ok and vol_ok):
            sig_txt          = f"SHORT — ENTER NOW  (Score {score}/{SHORT_MAX})"
            sig_c, sig_emoji = G, "✅"
        elif (score <= SHORT_MAX and short_score_ok and cfm_short and in_session
              and btc_short_ok and gold_h4_ok):
            sig_txt          = f"SHORT — Score {score} ✅ · Waiting for Bearish Engulfing"
            sig_c, sig_emoji = Y, "⚡"
        else:
            reasons = []
            if score > SHORT_MAX:   reasons.append(f"Score {score} > {SHORT_MAX}")
            if not short_score_ok:  reasons.append(f"Score floor ({SHORT_MIN})")
            if not cfm_short:       reasons.append("Chart filter")
            if not in_session:      reasons.append("Outside session")
            if not btc_short_ok:    reasons.append("Daily bias bullish")
            if not gold_h4_ok:      reasons.append("4H not bearish")
            if not reg_ok:          reasons.append("Regime filter")
            if not vol_ok:          reasons.append("Low volume")
            sig_txt          = f"SHORT BIAS · Not ready  ({' · '.join(reasons)})"
            sig_c, sig_emoji = Y, "⚡"
    else:
        entry_dir = 0
        sig_txt, sig_c, sig_emoji = "WAIT — No clear HTF direction", R, "❌"

    # ── Trade price (live for XAUUSD, yfinance close otherwise)
    trade_price = price
    if live_data and live_data.get("price"):
        trade_price = live_data["price"]

    # ── Header
    if live_data and live_data.get("price"):
        lp   = live_data["price"]
        ch   = live_data.get("change") or 0
        chp  = live_data.get("change_pct") or 0
        pcc  = G if ch >= 0 else R
        ask  = live_data.get("ask") or lp
        bid  = live_data.get("bid") or lp
        _h1(f"📋  {name}  |  LIVE ${lp:,.2f}  ({pcc}{ch:+.2f}  {chp:+.2f}%{RS})  Ask {ask:,.2f}  Bid {bid:,.2f}")
    else:
        delay = "  (yfinance — 15min delay)" if name == "XAUUSD" else ""
        _h1(f"📋  {name}  |  ${price:,.2f}{delay}")

    # ── Market Structure
    print(f"\n  {B}{'─'*56}{RS}")
    print(f"  {B}{W}  MARKET STRUCTURE{RS}")
    print(f"  {B}{'─'*56}{RS}")
    _row("Trend",               f"{tc}{B}{trend}{RS}")
    _row("EMA 20/50/200",       f"${e20:,.2f}  /  ${e50:,.2f}  /  ${e200:,.2f}")
    _row("RSI (14)",            f"{rc}{rsi_v:.1f}  —  {rsi_lbl}{RS}")
    _row("ATR",                 f"{atr_v:.2f}")
    _row("Support (50-bar)",    f"${sup:,.2f}")
    _row("Resistance (50-bar)", f"${res:,.2f}")
    _row("Swing Low (10-bar)",  f"${rl:,.2f}")
    _row("Swing High (10-bar)", f"${rh:,.2f}")

    # ── Ichimoku Cloud
    print(f"\n  {B}{'─'*56}{RS}")
    print(f"  {B}{W}  ICHIMOKU CLOUD{RS}")
    print(f"  {B}{'─'*56}{RS}")
    _row("Cloud Position",  f"{cloud_c}{cloud_lbl}{RS}")
    _row("TK Cross",        f"{tkc}{tk_lbl}{RS}")
    _row("Tenkan / Kijun",  f"${tk:,.2f}  /  ${kj:,.2f}")
    _row("Cloud Top / Bot", f"${ctop:,.2f}  /  ${cbot:,.2f}")

    # ── HTF Timeframe Bias
    print(f"\n  {B}{'─'*56}{RS}")
    print(f"  {B}{W}  HTF TIMEFRAME BIAS  (Daily + 4H + 1H  |  2 of 3){RS}")
    print(f"  {B}{'─'*56}{RS}")
    _row("Daily  Bias",  _bstr(d_bias_val))
    _row("4H     Bias",  _bstr(h4_bias_val))
    _row("1H     Bias",  _bstr(h1_bias_val))
    if   overall_htf ==  1: ov_str, ovc = "LONG  — Look for BUY entries on 5min",   G
    elif overall_htf == -1: ov_str, ovc = "SHORT — Look for SELL entries on 5min",  R
    else:                   ov_str, ovc = "WAIT  — No clear direction",               Y
    print(f"  {'─'*36}")
    _row("Overall Direction", f"{ovc}{B}{ov_str}{RS}")

    # ── Trade Setup — Score + Engulfing + Per-Asset Levels
    print(f"\n  {B}{'─'*56}{RS}")
    print(f"  {B}{W}  TRADE SETUP  (Score + Engulfing + HTF){RS}")
    print(f"  {B}{'─'*56}{RS}")
    ba = {1: "↑", -1: "↓", 0: "—"}
    bias_display = f"Daily {ba[d_bias_val]}  ·  4H {ba[h4_bias_val]}  ·  1H {ba[h1_bias_val]}"

    sc_col = G if (entry_dir == 1 and score >= LONG_MIN) or (entry_dir == -1 and score <= SHORT_MAX) else Y
    thresh = f"≥{LONG_MIN}" if entry_dir >= 0 else f"≤{SHORT_MAX}"
    print(f"  📊  Score     : {sc_col}{B}{score}/130{RS}  {sc_col}(threshold {thresh}){RS}")
    print(f"  🕐  Session   : {ses_label}")
    print(f"  {sig_emoji}  Signal    : {sig_c}{B}{sig_txt}{RS}")
    print(f"  {W}  HTF Bias  : {bias_display}{RS}")

    if entry_dir != 0:
        ep     = trade_price
        sign   = 1 if entry_dir == 1 else -1
        sl_lvl = ep - sign * atr_v
        sl_dir = "−" if entry_dir == 1 else "+"

        print(f"\n  {B}{'─'*46}{RS}")
        print(f"  {B}{W}  LEVELS — {name}  (Multi-Stage Trailing Stop){RS}")
        print(f"  {B}{'─'*46}{RS}")
        _row("Entry",          f"${ep:,.2f}")
        _row("SL  (1 ATR)",    f"${sl_lvl:,.2f}  ({sl_dir}{atr_v:.2f} pts)", R)
        for i, (trig_r, lock_r) in enumerate(TRAIL_STAGES):
            lvl   = ep + sign * atr_v * trig_r
            label = "← TARGET 🎯" if i == len(TRAIL_STAGES) - 1 else f"→ trail locks {lock_r}R"
            _row(f"Stage {i+1}  (1:{trig_r}R)", f"${lvl:,.2f}  {label}", G if i == len(TRAIL_STAGES)-1 else C)

        pat_active = last_bull if entry_dir == 1 else last_bear
        engulf_now = bull_engulf if entry_dir == 1 else bear_engulf
        print(f"\n  {B}{'─'*46}{RS}")
        if engulf_now:
            pat_word = "Bullish Engulfing" if entry_dir == 1 else "Bearish Engulfing"
            print(f"  {G}{B}  ✅ {pat_word} on current bar{RS}")
        elif pat_active:
            clean = pat_active.split("(")[0].strip()
            print(f"  {Y}{B}  ⚡ Recent pattern : {clean}  (not current bar){RS}")
        else:
            print(f"  {Y}{B}  ⚡ No Engulfing yet — wait for the candle{RS}")
    else:
        print(f"\n  {R}{B}  ❌ NO TRADE — Wait for 2-of-3 HTF alignment{RS}")

    # ── Candlestick patterns
    print(f"\n  {B}{'─'*56}{RS}")
    print(f"  {B}{W}  CANDLESTICK PATTERNS  (last 30 bars){RS}")
    print(f"  {B}{'─'*56}{RS}")
    recent = [(ts, p) for ts, p in patterns[-30:] if p]
    if recent:
        for ts, p in recent[-6:]:
            ts_s = ts.strftime("%d %b  %H:%M") if hasattr(ts, "strftime") else str(ts)
            print(f"    🕯  {ts_s}  →  {p}")
    else:
        print("    No significant patterns in last 30 bars.")

    return (price, atr_v, trend, rsi_v, cloud_lbl, recent, overall_htf,
            score, bull_engulf, bear_engulf, cfm_long, cfm_short, in_session,
            reg_ok, vol_ok)

# ── BACKTEST ──────────────────────────────────────────────────
def backtest(df, name):
    _h2(f"🔄  BACKTEST — {name}  (EMA20/50 crossover, last 3 months)")
    d = df.copy()
    d["sig"] = np.where(d["EMA20"] > d["EMA50"], 1, -1)
    d["ret"] = d["Close"].pct_change()
    d["sr"]  = d["sig"].shift(1) * d["ret"]

    tot  = (1 + d["sr"].dropna()).prod() - 1
    wins = d[d["sr"] > 0]["sr"]
    loss = d[d["sr"] < 0]["sr"]
    n    = len(wins) + len(loss)
    wr   = len(wins) / n * 100 if n else 0
    aw   = wins.mean() * 100 if len(wins) else 0
    al   = abs(loss.mean() * 100) if len(loss) else 0
    rr   = aw / al if al else 0

    tc = G if tot > 0 else R
    print(f"\n  {'Total Return':<28}: {tc}{tot*100:.2f}%{RS}")
    print(f"  {'Win Rate':<28}: {wr:.1f}%")
    print(f"  {'Avg Win / Avg Loss':<28}: {aw:.4f}%  /  {al:.4f}%")
    print(f"  {'R:R Ratio':<28}: {rr:.2f}")
    print(f"  {'Candles Analysed':<28}: {len(d):,}")

    if   wr >= 50 and rr >= 1.5: _ok("Edge confirmed — positive expectancy")
    elif wr >= 40 and rr >= 2.5: _ok("Edge exists — low win rate, strong R:R")
    else:                        _warn("Weak edge — add confluence filters before live trading")

# ── POST-TRADE REVIEW ─────────────────────────────────────────
def post_trade(trades):
    _h1("📊  POST-TRADE PERFORMANCE REVIEW")
    if not trades:
        _warn("No trades logged yet — add your trades in MY_TRADES at the top of this file.")
        return
    d   = pd.DataFrame(trades)
    tot = len(d)
    w   = len(d[d["result"] == "WIN"])
    wr  = w / tot * 100
    arr = d["rr"].mean()
    exp = (wr/100 * arr) - ((1 - wr/100) * 1)
    print(f"\n  {'Total Trades':<28}: {tot}")
    print(f"  {'Wins / Losses':<28}: {G}{w} 🟢{RS}  /  {R}{tot-w} 🔴{RS}")
    print(f"  {'Win Rate':<28}: {wr:.1f}%")
    print(f"  {'Average R:R':<28}: {arr:.2f}")
    print(f"  {'Best / Worst':<28}: {d['rr'].max():.2f}  /  {d['rr'].min():.2f}")
    print(f"  {'System Expectancy':<28}: {exp:.3f}  (>0 = edge)")
    if   exp > 0.3: _ok("Strong edge — keep executing with discipline.")
    elif exp > 0:   _warn("Marginal edge — only take A+ setups.")
    else:           _bad("Negative expectancy — pause and review your entries.")
    print(f"\n  {B}By Asset:{RS}")
    for a in d["asset"].unique():
        sub = d[d["asset"] == a]
        ww  = len(sub[sub["result"] == "WIN"])
        print(f"    {a:<12}  {ww}/{len(sub)} wins  |  avg R:R: {sub['rr'].mean():.2f}")

# ── CHART ─────────────────────────────────────────────────────
def make_chart(name, df, save_dir):
    tail = df.tail(120).copy()
    tail.index = pd.to_datetime(tail.index)

    BG    = "#0a0a0f";  PANEL = "#0f0f1a";  GRID  = "#1e1e2e"
    PC    = "#00e5a0";  E20C  = "#ffd700";  E50C  = "#ff8c00"
    E200C = "#ff3355";  RSI_C = "#aa88ff";  MCDС  = "#00aaff"
    SIGC  = "#ff4488";  TKC   = "#ffe066";  KJC   = "#ff6688"

    fig = plt.figure(figsize=(18, 12), facecolor=BG)
    gs  = gridspec.GridSpec(4, 1, height_ratios=[4, 1.2, 1.2, 0.7],
                            hspace=0.05, figure=fig)
    ax_p = fig.add_subplot(gs[0])
    ax_r = fig.add_subplot(gs[1], sharex=ax_p)
    ax_m = fig.add_subplot(gs[2], sharex=ax_p)
    ax_i = fig.add_subplot(gs[3])

    def _style(ax):
        ax.set_facecolor(PANEL)
        ax.tick_params(colors="#8888aa", labelsize=8)
        ax.grid(color=GRID, lw=0.5, alpha=0.7)
        for sp in ax.spines.values(): sp.set_color(GRID)

    # Price
    _style(ax_p)
    ax_p.fill_between(tail.index, tail["SenkouA"], tail["SenkouB"],
                      where=tail["SenkouA"] >= tail["SenkouB"],
                      color="#00e5a0", alpha=0.13, label="Kumo Bull")
    ax_p.fill_between(tail.index, tail["SenkouA"], tail["SenkouB"],
                      where=tail["SenkouA"] <  tail["SenkouB"],
                      color="#ff3355", alpha=0.13, label="Kumo Bear")
    ax_p.plot(tail.index, tail["Close"],   color=PC,   lw=1.7, label="Price",  zorder=5)
    ax_p.plot(tail.index, tail["EMA20"],   color=E20C, lw=1.0, label="EMA20",  alpha=0.85)
    ax_p.plot(tail.index, tail["EMA50"],   color=E50C, lw=1.0, label="EMA50",  alpha=0.85)
    ax_p.plot(tail.index, tail["EMA200"],  color=E200C,lw=1.0, label="EMA200", alpha=0.85)
    ax_p.plot(tail.index, tail["Tenkan"],  color=TKC,  lw=0.9, label="Tenkan", alpha=0.9, ls="--")
    ax_p.plot(tail.index, tail["Kijun"],   color=KJC,  lw=0.9, label="Kijun",  alpha=0.9, ls="--")
    ax_p.fill_between(tail.index, tail["BB_Up"], tail["BB_Lo"],
                      color="#00aaff", alpha=0.04, label="Bollinger")
    ax_p.set_title(f"  {name}  —  Institutional Analysis  |  "
                   f"{datetime.now().strftime('%Y-%m-%d  %H:%M')}",
                   color="white", fontsize=13, fontweight="bold", loc="left", pad=10)
    ax_p.legend(loc="upper left", facecolor="#111122", labelcolor="#ccccdd",
                fontsize=7, framealpha=0.8, edgecolor=GRID, ncol=2)
    ax_p.tick_params(labelbottom=False)

    # RSI
    _style(ax_r)
    ax_r.plot(tail.index, tail["RSI"], color=RSI_C, lw=1.2)
    for lvl, col in [(70, "#ff3355"), (30, "#00e5a0"), (50, "#555577")]:
        ax_r.axhline(lvl, color=col, ls="--", lw=0.8, alpha=0.6)
    ax_r.fill_between(tail.index, tail["RSI"], 70, where=tail["RSI"] >= 70,
                      color="#ff3355", alpha=0.15)
    ax_r.fill_between(tail.index, tail["RSI"], 30, where=tail["RSI"] <= 30,
                      color="#00e5a0", alpha=0.15)
    ax_r.set_ylim(0, 100)
    ax_r.set_ylabel("RSI", color="#8888aa", fontsize=8)
    ax_r.tick_params(labelbottom=False)

    # MACD
    _style(ax_m)
    ax_m.plot(tail.index, tail["MACD"],    color=MCDС, lw=1.0, label="MACD")
    ax_m.plot(tail.index, tail["MACD_Sig"],color=SIGC, lw=1.0, label="Signal")
    hcols = ["#00e5a0" if v >= 0 else "#ff3355" for v in tail["MACD_Hist"]]
    ax_m.bar(tail.index, tail["MACD_Hist"], color=hcols, alpha=0.55, width=1/24)
    ax_m.axhline(0, color="#555577", lw=0.6)
    ax_m.set_ylabel("MACD", color="#8888aa", fontsize=8)
    ax_m.legend(loc="upper left", facecolor="#111122", labelcolor="#ccccdd",
                fontsize=7, framealpha=0.8, edgecolor=GRID)
    ax_m.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax_m.tick_params(axis="x", rotation=25, labelsize=7, colors="#8888aa")

    # Info strip
    ax_i.set_facecolor(BG); ax_i.axis("off")
    last  = df.iloc[-1]
    sa, sb = float(last["SenkouA"]), float(last["SenkouB"])
    cl = ("Above Cloud ✅" if float(last["Close"]) > max(sa, sb) else
          "Below Cloud ❌" if float(last["Close"]) < min(sa, sb) else "Inside Cloud ⚠️")
    txt = (f"  Price: {float(last['Close']):,.2f}   |   RSI: {float(last['RSI']):.1f}"
           f"   |   ATR: {float(last['ATR']):.2f}"
           f"   |   Ichimoku: {cl}")
    ax_i.text(0.01, 0.5, txt, transform=ax_i.transAxes, color="#aaaacc",
              fontsize=9, va="center",
              bbox=dict(facecolor="#111122", edgecolor=GRID,
                        boxstyle="round,pad=0.4", alpha=0.8))

    safe = name.replace("/", "_")
    path = os.path.join(save_dir, f"{safe}_analysis.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    _ok(f"Chart saved  →  {safe}_analysis.png")
    return path

# ── TELEGRAM ──────────────────────────────────────────────────
def send_telegram(msg):
    if TELEGRAM_BOT_TOKEN == "YOUR_BOT_TOKEN_HERE":
        _warn("Telegram not configured — skipping.")
        return
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
            json={"chat_id": TELEGRAM_CHAT_ID, "text": msg, "parse_mode": "HTML"},
            timeout=10)
        _ok("Telegram alert sent ✈️") if r.status_code == 200 else _warn(f"Telegram error: {r.text[:80]}")
    except Exception as e:
        _bad(f"Telegram failed: {e}")

def get_session_name():
    hour = datetime.utcnow().hour
    if 7 <= hour < 13:
        return "London"
    elif 13 <= hour < 22:
        return "New York"
    elif 0 <= hour < 7:
        return "Asia"
    else:
        return "Off Hours"

def _build_asset_section(name, price, d_b, h4_b, h1_b, htf, pattern, atr,
                          score, bull_engulf, bear_engulf, cfm_long, cfm_short, in_session,
                          reg_ok=True, vol_ok=True):
    cfg          = ASSET_CONFIG.get(name, ASSET_CONFIG["BTC/USD"])
    LONG_MIN     = cfg["LONG_SCORE_MIN"]
    SHORT_MAX    = cfg["SHORT_SCORE_MAX"]
    SHORT_MIN    = cfg["SHORT_SCORE_MIN"]
    TRAIL_STAGES = cfg["TRAIL_STAGES"]
    DSB          = cfg["DAILY_SHORT_BLOCK"]
    RH4S         = cfg["REQUIRE_H4_SHORT"]
    ba           = {1: "↑", -1: "↓", 0: "—"}
    sign         = 1 if htf == 1 else -1 if htf == -1 else 0
    session      = get_session_name()
    pat_clean    = pattern.split("(")[0].strip() if pattern else "None"

    # SHORT-specific guards
    btc_short_ok   = not (DSB and d_b == 1)   # BTC: block when daily is bullish
    gold_h4_ok     = not RH4S or h4_b == -1   # Gold: require 4H bearish
    short_score_ok = score >= SHORT_MIN        # score floor for all shorts

    if htf == 1:
        if score >= LONG_MIN and bull_engulf and cfm_long and in_session and reg_ok and vol_ok:
            sig = "✅ <b>LONG — ENTER NOW</b>"
        elif score >= LONG_MIN and cfm_long and in_session:
            sig = "⚡ LONG — Waiting for Engulfing"
        else:
            reasons = []
            if score < LONG_MIN: reasons.append("Score low")
            if not cfm_long:     reasons.append("Chart blocked")
            if not in_session:   reasons.append("Off session")
            if not reg_ok:       reasons.append("Regime filter")
            if not vol_ok:       reasons.append("Low volume")
            sig = f"⚡ LONG BIAS — Not ready ({' · '.join(reasons)})"
    elif htf == -1:
        if (score <= SHORT_MAX and short_score_ok and bear_engulf and cfm_short
                and in_session and btc_short_ok and gold_h4_ok and reg_ok and vol_ok):
            sig = "✅ <b>SHORT — ENTER NOW</b>"
        elif (score <= SHORT_MAX and short_score_ok and cfm_short and in_session
              and btc_short_ok and gold_h4_ok):
            sig = "⚡ SHORT — Waiting for Engulfing"
        else:
            reasons = []
            if score > SHORT_MAX:   reasons.append("Score high")
            if not short_score_ok:  reasons.append("Score floor")
            if not cfm_short:       reasons.append("Chart blocked")
            if not in_session:      reasons.append("Off session")
            if not btc_short_ok:    reasons.append("Daily bias bullish")
            if not gold_h4_ok:      reasons.append("4H not bearish")
            if not reg_ok:          reasons.append("Regime filter")
            if not vol_ok:          reasons.append("Low volume")
            sig = f"⚡ SHORT BIAS — Not ready ({' · '.join(reasons)})"
    else:
        sig = "❌ NO TRADE — HTF not aligned"

    enter_long  = (htf == 1  and score >= LONG_MIN and short_score_ok is True
                   and bull_engulf and cfm_long and in_session and reg_ok and vol_ok)
    enter_short = (htf == -1 and score <= SHORT_MAX and short_score_ok and bear_engulf
                   and cfm_short and in_session and btc_short_ok and gold_h4_ok
                   and reg_ok and vol_ok)
    # correct enter_long — it doesn't need short_score_ok
    enter_long  = (htf == 1 and score >= LONG_MIN and bull_engulf and cfm_long
                   and in_session and reg_ok and vol_ok)

    lvl_txt = ""
    if sign != 0 and (enter_long or enter_short):
        sl   = price - sign * atr
        tp1  = price + sign * atr * TRAIL_STAGES[0][0]
        tpf  = price + sign * atr * TRAIL_STAGES[-1][0]
        lvl_txt = (f"\nEntry  : {price:,.2f}\n"
                   f"SL     : {sl:,.2f}\n"
                   f"TP1    : {tp1:,.2f} (1:{TRAIL_STAGES[0][0]}R — trail start)\n"
                   f"Target : {tpf:,.2f} (1:{TRAIL_STAGES[-1][0]}R)")

    display = "XAUUSD (Gold)" if name == "XAUUSD" else "BTC/USD"
    return (f"<b>{display}  |  {price:,.2f}</b>\n"
            f"Bias    : Daily {ba[d_b]}  4H {ba[h4_b]}  1H {ba[h1_b]}\n"
            f"Pattern : {pat_clean}\n"
            f"Session : {session}\n\n"
            f"{sig}"
            f"{lvl_txt}")

def telegram_msg(name, price, trend, rsi, atr, cloud, pattern, htf_align=0,
                 d_bias=0, h4_bias=0, h1_bias=0, score=0,
                 bull_engulf=False, bear_engulf=False,
                 cfm_long=False, cfm_short=False, in_session=True):
    cfg       = ASSET_CONFIG.get(name, ASSET_CONFIG["BTC/USD"])
    LONG_MIN  = cfg["LONG_SCORE_MIN"]
    SHORT_MAX = cfg["SHORT_SCORE_MAX"]
    TP_RR     = cfg["TP_RR"]
    TRAIL_T   = cfg["TRAIL_TRIGGER_RR"]
    TRAIL_SL  = cfg["TRAIL_SL_RR"]

    ba    = {1: "↑", -1: "↓", 0: "—"}
    sign  = 1 if htf_align == 1 else -1 if htf_align == -1 else 0

    # Score bar  ░░▓▓▓█████ style
    filled  = int(score / 130 * 10)
    bar_str = "█" * filled + "░" * (10 - filled)

    # Session line
    ses_txt = ""
    if cfg["SESSION_FILTER"]:
        ses_txt = f"\n🕐 Session  : {'✅ London+NY active' if in_session else '❌ Outside session (07–17 UTC)'}"

    # Entry signal text
    if htf_align == 1:
        engulf_ok = bull_engulf and cfm_long
        if score >= LONG_MIN and engulf_ok and in_session:
            sig_line = "✅ <b>LONG — ENTER NOW</b>"
        elif score >= LONG_MIN and cfm_long and in_session:
            sig_line = "⚡ <b>LONG — Score met · Waiting for Bullish Engulfing</b>"
        else:
            reasons = []
            if score < LONG_MIN:  reasons.append(f"Score {score}&lt;{LONG_MIN}")
            if not cfm_long:      reasons.append("Chart filter blocked")
            if not in_session:    reasons.append("Outside session")
            sig_line = f"⚡ LONG BIAS · Not ready  ({' · '.join(reasons)})"
    elif htf_align == -1:
        engulf_ok = bear_engulf and cfm_short
        if score <= SHORT_MAX and engulf_ok and in_session:
            sig_line = "✅ <b>SHORT — ENTER NOW</b>"
        elif score <= SHORT_MAX and cfm_short and in_session:
            sig_line = "⚡ <b>SHORT — Score met · Waiting for Bearish Engulfing</b>"
        else:
            reasons = []
            if score > SHORT_MAX: reasons.append(f"Score {score}&gt;{SHORT_MAX}")
            if not cfm_short:     reasons.append("Chart filter blocked")
            if not in_session:    reasons.append("Outside session")
            sig_line = f"⚡ SHORT BIAS · Not ready  ({' · '.join(reasons)})"
    else:
        sig_line = "❌ NO TRADE — HTF not aligned"

    # Levels
    lvl_txt = ""
    if sign != 0:
        sl       = price - sign * atr
        tp       = price + sign * atr * TP_RR
        trail_t  = price + sign * atr * TRAIL_T
        trail_sl = price + sign * atr * TRAIL_SL
        thresh   = f"≥{LONG_MIN}" if sign == 1 else f"≤{SHORT_MAX}"
        lvl_txt  = (f"\n\n📐 <b>Levels  (TP 1:{TP_RR}R · Trail at 1:{TRAIL_T}R):</b>\n"
                    f"  Entry          : {price:,.2f}\n"
                    f"  SL    (1R)     : {sl:,.2f}\n"
                    f"  TP   (1:{TP_RR}R)   : {tp:,.2f}  🎯\n"
                    f"  Trail trigger  : {trail_t:,.2f}  (locks 1:{TRAIL_SL}R)\n"
                    f"\n📊 Score threshold : {thresh}  |  Deploy 50%  |  SL = 20% deployed")

    pat_line = f"\n🕯 Pattern  : <b>{pattern.split('(')[0].strip()}</b>" if pattern else ""

    return (f"🔔 <b>{name}</b>  |  📅 {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n"
            f"💰 Price    : <b>{price:,.2f}</b>\n"
            f"📊 Score    : <b>{score}/130</b>  [{bar_str}]\n"
            f"🎯 RSI      : <b>{rsi:.1f}</b>  |  ATR: <b>{atr:.2f}</b>\n"
            f"☁️ Ichimoku : <b>{cloud}</b>\n"
            f"📈 Trend    : <b>{trend}</b>\n\n"
            f"🧭 HTF Bias : Daily {ba[d_bias]}  ·  4H {ba[h4_bias]}  ·  1H {ba[h1_bias]}"
            f"{ses_txt}"
            f"{pat_line}"
            f"{lvl_txt}\n\n"
            f"🚦 {sig_line}")

# ── SIGNAL SUMMARY TEXT ───────────────────────────────────────
def sig_txt_for(htf, pattern=None):
    if htf == 1:
        bull = pattern and any(x in pattern for x in ["Bullish", "Hammer", "Morning Star", "Strong buyers"])
        return "✅ SETUP FORMING — Wait for 5min candle" if bull else "⚡ LONG BIAS — No pattern yet"
    elif htf == -1:
        bear = pattern and any(x in pattern for x in ["Bearish", "Shooting Star", "Evening Star", "Strong sellers"])
        return "✅ SETUP FORMING — Wait for 5min candle" if bear else "⚡ SHORT BIAS — No pattern yet"
    return "❌ NO TRADE — HTF not aligned"

# ── SUMMARY TABLE ─────────────────────────────────────────────
def print_summary(results):
    _h1("📊  QUICK SUMMARY")
    print(f"\n  {'Asset':<10} {'Price':>12}  {'HTF Bias':<8}  {'Signal':<40}  {'Ichimoku'}")
    print(f"  {'─'*8} {'─'*12}  {'─'*8}  {'─'*40}  {'─'*20}")
    for name, price, trend, cloud, htf, sig_txt in results:
        htf_lbl = "📈 LONG" if htf == 1 else "📉 SHORT" if htf == -1 else "⚡ WAIT"
        print(f"  {name:<10} {price:>12,.2f}  {htf_lbl:<8}  {sig_txt:<40}  {cloud}")
    print()

# ── MAIN ──────────────────────────────────────────────────────
def main():
    # ── Live mode: python3 Market.py --live  (30-min updates + NY open alert)
    if len(sys.argv) > 1 and sys.argv[1] == "--live":
        watch_live()
        return

    # ── Watch mode: python3 Market.py --watch  (NY open alert only, daily)
    if len(sys.argv) > 1 and sys.argv[1] == "--watch":
        watch_ny_open()
        return

    # ── Now mode: python3 Market.py --now  (used by cron — fires immediately)
    if len(sys.argv) > 1 and sys.argv[1] == "--now":
        _ny_open_analysis()
        return

    # ── Fast mode: python3 Market.py --fast  (Quant + Structure, ~10s)
    if "--fast" in sys.argv:
        run_fast_scan()
        return

    # ── Vision mode: python3 Market.py --vision  (full 7-layer, ~30-50s)
    if "--vision" in sys.argv:
        run_vision_scan()
        return

    # ── Auto mode: python3 Market.py --auto  (fast scan; escalate to vision if high-conf)
    if "--auto" in sys.argv:
        results = run_fast_scan()
        high_conf = [r for r in results if r[6] >= 0.65 and r[7] != "WAIT"]
        if high_conf:
            _info(f"Auto mode: {len(high_conf)} high-confidence setup(s) found — escalating to vision scan...")
            run_vision_scan()
        else:
            _info("Auto mode: no high-confidence setups — fast scan sufficient.")
        return

    print(f"\n{C}{D}{RS}")
    print(f"{B}{C}  🤖  Parth's Analysis System  v0.1{RS}")
    print(f"{C}  📅  {datetime.now().strftime('%A, %d %B %Y  —  %H:%M:%S')}{RS}")
    print(f"{C}  ⚡  XAUUSD  |  BTC/USD{RS}")
    print(f"{C}{D}{RS}\n")

    show_session_clock()

    summary      = []
    tg_sections  = []

    for name, ticker in ASSETS.items():
        _h1(f"📡  LOADING  {name}  ({ticker})")

        try:
            # ── Fetch all timeframes
            _info("Fetching 1H data  (3 months)...")
            df_1h_raw = fetch_data(ticker, period="3mo", interval="1h")
            if df_1h_raw is None or df_1h_raw.empty:
                _bad(f"No data for {name} — skipping.")
                continue

            _info("Fetching Daily data  (1 year for Ichimoku warmup)...")
            df_d_raw = fetch_data(ticker, period="1y", interval="1d")

            _info("Resampling to 4H...")
            df_4h_raw = resample_4h(df_1h_raw.copy())

            # ── Build indicators on each timeframe
            df_d  = build_indicators(df_d_raw.copy())
            df_4h = build_indicators(df_4h_raw.copy())
            df    = build_indicators(df_1h_raw.copy())   # 1H is the main analysis TF

            _info(f"{len(df):,} × 1H candles loaded  "
                  f"({df.index[0].date()} → {df.index[-1].date()})")

            # ── Current HTF bias  (-1 bear / 0 neutral / +1 bull)
            d_bias_val  = int(tf_bias(df_d).iloc[-1])
            h4_bias_val = int(tf_bias(df_4h).iloc[-1])
            h1_bias_val = int(tf_bias(df).iloc[-1])

            patterns = detect_patterns(df)

            (price, atr_v, trend, rsi_v, cloud, recent, overall_htf,
             score, bull_engulf, bear_engulf, cfm_long, cfm_short, in_session,
             reg_ok, vol_ok) = \
                asset_report(name, df, patterns, d_bias_val, h4_bias_val, h1_bias_val)

            backtest(df, name)

            _h2(f"📊  GENERATING CHART — {name}")
            make_chart(name, df, SAVE_DIR)

            last_pat = recent[-1][1] if recent else None
            tg_sections.append(_build_asset_section(
                name, price, d_bias_val, h4_bias_val, h1_bias_val,
                overall_htf, last_pat, atr_v, score,
                bull_engulf, bear_engulf, cfm_long, cfm_short, in_session,
                reg_ok, vol_ok))

            sig_sum = (sig_txt_for(overall_htf, last_pat))
            summary.append((name, price, trend, cloud, overall_htf, sig_sum))

        except Exception as e:
            _bad(f"Error on {name}: {e}")
            import traceback; traceback.print_exc()

    post_trade(MY_TRADES)

    _h1("✈️  TELEGRAM ALERTS")
    if tg_sections:
        now_ist  = datetime.utcnow() + timedelta(hours=5, minutes=30)
        time_str = now_ist.strftime("%d %b %Y, %I:%M %p") + " IST"
        merged   = (f"📊 <b>MARKET UPDATE</b> — {time_str}\n"
                    f"{'─' * 32}\n\n" +
                    f"\n\n{'─' * 32}\n\n".join(tg_sections))
        send_telegram(merged)

    print_summary(summary)

    print(f"{G}{D}{RS}")
    print(f"{B}{G}  ✅  DONE — Charts saved to your Trading folder.{RS}")
    print(f"{G}{D}{RS}\n")


# ═══════════════════════════════════════════════════════════════
#  HYBRID INTELLIGENCE ENGINE  —  Layers 2 – 7
#  Layer 2 : Structure  ·  Layer 3 : Vision Chart
#  Layer 4 : AI Vision  ·  Layer 5 : Signal Fusion
#  Layer 6 : Risk       ·  Layer 7 : Execution Output
# ═══════════════════════════════════════════════════════════════

VISION_PROMPT = """You are an institutional market structure analyst and price-action specialist.

Analyze the provided trading chart using smart money concepts and institutional logic:
- BOS (Break of Structure)
- CHoCH (Change of Character)
- Fair Value Gaps (FVG)
- Liquidity sweeps
- Candlestick geometry (impulse, rejection, exhaustion, absorption)
- Pattern recognition (flags, wedges, double tops/bottoms, accumulation, distribution)

You must think like: discretionary prop trader, institutional order-flow analyst, market microstructure specialist.

Respond in EXACTLY this format — no extra text before or after:

STRUCTURE: [bullish / bearish / ranging / expanding / compressing]
PATTERN: [bull flag / bear flag / wedge / triangle / double top / double bottom / sweep / accumulation / distribution / breakout / none]
CANDLE_BEHAVIOR: [impulse / rejection / exhaustion / indecision / compression]
STRUCTURAL_RISK: [fake breakout / exhaustion / trapped longs / trapped shorts / weakening trend / none]
TRADE_QUALITY: [high / medium / weak / invalid]
DIRECTION: [BUY / SELL / WAIT]
CONFIDENCE: [0-100]
ANALYSIS: [2-3 sentences — be specific about what you see on this chart, key levels, and why]

Critical rules:
- Do NOT hallucinate patterns. If structure is genuinely unclear → WAIT with confidence below 50.
- You are SECONDARY CONFIRMATION to a quant system. Be conservative, not aggressive.
- Only output BUY or SELL when structure clearly and unambiguously supports it."""


# ── Layer 2: Structure Engine ──────────────────────────────────
def detect_structure(df, lookback=40):
    """
    Programmatically detects: swing H/L, BOS, CHoCH, FVG,
    liquidity sweeps, equal H/L (BSL/SSL).
    Returns dict with structural bias (-1/0/+1) and confidence (0-1).
    """
    h = df["High"].values
    l = df["Low"].values
    c = df["Close"].values
    n = len(df)
    if n < 10:
        return {"bias": 0, "confidence": 0.30, "summary": "Insufficient data",
                "bos_bull": False, "bos_bear": False, "choch_bull": False,
                "choch_bear": False, "fvg_bull": 0, "fvg_bear": 0,
                "liq_bull": False, "liq_bear": False,
                "last_swing_high": None, "last_swing_low": None}

    # 3-bar pivot swing highs/lows
    sh_idx, sl_idx = [], []
    for i in range(2, n - 2):
        if h[i] > h[i-1] and h[i] > h[i-2] and h[i] > h[i+1] and h[i] > h[i+2]:
            sh_idx.append(i)
        if l[i] < l[i-1] and l[i] < l[i-2] and l[i] < l[i+1] and l[i] < l[i+2]:
            sl_idx.append(i)

    recent_sh = [(i, h[i]) for i in sh_idx if i >= n - lookback]
    recent_sl = [(i, l[i]) for i in sl_idx if i >= n - lookback]

    last_sh = recent_sh[-1] if recent_sh else None
    last_sl = recent_sl[-1] if recent_sl else None
    cur     = c[-1]

    # BOS — price closes beyond last swing H/L
    bos_bull = bool(last_sh and cur > last_sh[1])
    bos_bear = bool(last_sl and cur < last_sl[1])

    # CHoCH — structure flip: lower-high broken up / higher-low broken down
    choch_bull, choch_bear = False, False
    if len(recent_sh) >= 2:
        vals = [v for _, v in recent_sh]
        if vals[-1] < vals[-2] and cur > vals[-1]:
            choch_bull = True
    if len(recent_sl) >= 2:
        vals = [v for _, v in recent_sl]
        if vals[-1] > vals[-2] and cur < vals[-1]:
            choch_bear = True

    # FVG (last 30 candles)
    fvg_bull = fvg_bear = 0
    for i in range(2, min(n, 30)):
        idx = n - 1 - i
        if idx + 2 < n:
            if l[idx + 2] > h[idx]: fvg_bull += 1
            if h[idx + 2] < l[idx]: fvg_bear += 1

    # Liquidity sweep — wick takes out swing level then closes back inside
    liq_bull = bool(last_sl and float(df["Low"].iloc[-1]) < last_sl[1]
                    and c[-1] > last_sl[1])
    liq_bear = bool(last_sh and float(df["High"].iloc[-1]) > last_sh[1]
                    and c[-1] < last_sh[1])

    # Equal H/L (within 0.1% — BSL/SSL clusters)
    eq_h = sum(1 for i in range(len(recent_sh)-1)
               if recent_sh[i][1] and
               abs(recent_sh[i][1] - recent_sh[i+1][1]) / recent_sh[i][1] < 0.001)
    eq_l = sum(1 for i in range(len(recent_sl)-1)
               if recent_sl[i][1] and
               abs(recent_sl[i][1] - recent_sl[i+1][1]) / recent_sl[i][1] < 0.001)

    bull_pts = sum([bos_bull, choch_bull, fvg_bull > 0, liq_bull])
    bear_pts = sum([bos_bear, choch_bear, fvg_bear > 0, liq_bear])

    if   bull_pts > bear_pts: bias, conf = 1,  min(0.90, 0.45 + bull_pts * 0.12)
    elif bear_pts > bull_pts: bias, conf = -1, min(0.90, 0.45 + bear_pts * 0.12)
    else:                     bias, conf = 0,  0.30

    parts = []
    if bos_bull:    parts.append("BOS↑")
    if bos_bear:    parts.append("BOS↓")
    if choch_bull:  parts.append("CHoCH↑")
    if choch_bear:  parts.append("CHoCH↓")
    if fvg_bull:    parts.append(f"FVG↑×{fvg_bull}")
    if fvg_bear:    parts.append(f"FVG↓×{fvg_bear}")
    if liq_bull:    parts.append("LiqSweep↑")
    if liq_bear:    parts.append("LiqSweep↓")
    if eq_h:        parts.append(f"EQH×{eq_h}")
    if eq_l:        parts.append(f"EQL×{eq_l}")

    return {
        "bias":            bias,
        "confidence":      round(conf, 2),
        "bos_bull":        bos_bull,
        "bos_bear":        bos_bear,
        "choch_bull":      choch_bull,
        "choch_bear":      choch_bear,
        "fvg_bull":        fvg_bull,
        "fvg_bear":        fvg_bear,
        "liq_bull":        liq_bull,
        "liq_bear":        liq_bear,
        "eq_highs":        eq_h,
        "eq_lows":         eq_l,
        "last_swing_high": last_sh[1] if last_sh else None,
        "last_swing_low":  last_sl[1] if last_sl else None,
        "summary":         " · ".join(parts) if parts else "No clear structure",
    }


# ── Layer 3: Vision Chart Renderer ────────────────────────────
def make_vision_chart(name, df, save_dir, struct_data=None, candles=120):
    """
    Compact CANDLESTICK chart optimised for AI vision.
    120 candles · EMA20/50 · Support/Resistance · BOS/CHoCH/sweep annotations.
    NO Ichimoku cloud · NO RSI panel · NO MACD — clean price action only.
    """
    tail = df.tail(candles).copy()
    n    = len(tail)
    xi   = list(range(n))

    BG    = "#0a0a0f"
    PANEL = "#0f0f1a"
    GRID  = "#1e1e2e"

    fig, (ax, ax_vol) = plt.subplots(
        2, 1, figsize=(14, 8), facecolor=BG,
        gridspec_kw={"height_ratios": [5, 1], "hspace": 0.04}
    )
    for a in [ax, ax_vol]:
        a.set_facecolor(PANEL)
        a.tick_params(colors="#8888aa", labelsize=7)
        a.grid(color=GRID, lw=0.35, alpha=0.55)
        for sp in a.spines.values(): sp.set_color(GRID)

    opens  = tail["Open"].values.astype(float)
    closes = tail["Close"].values.astype(float)
    highs  = tail["High"].values.astype(float)
    lows   = tail["Low"].values.astype(float)

    # Candlestick bodies + wicks
    for i in range(n):
        bull = closes[i] >= opens[i]
        col  = "#00e5a0" if bull else "#ff3355"
        body = max(abs(closes[i] - opens[i]), abs(highs[i] - lows[i]) * 0.008)
        ax.bar(i, body, bottom=min(opens[i], closes[i]),
               color=col, width=0.65, alpha=0.92, zorder=3)
        ax.plot([i, i], [lows[i], highs[i]], color=col, lw=0.85, alpha=0.75, zorder=2)

    # EMA overlays
    ax.plot(xi, tail["EMA20"].values, color="#ffd700", lw=1.4, label="EMA20", zorder=4)
    ax.plot(xi, tail["EMA50"].values, color="#ff8c00", lw=1.4, label="EMA50", zorder=4)

    # Support / Resistance (full visible range)
    sup = float(tail["Low"].min())
    res = float(tail["High"].max())
    ax.axhline(sup, color="#00aaff", lw=0.9, ls="--", alpha=0.7,
               label=f"S {sup:,.0f}", zorder=2)
    ax.axhline(res, color="#ff4488", lw=0.9, ls="--", alpha=0.7,
               label=f"R {res:,.0f}", zorder=2)

    # Structure annotations
    if struct_data:
        xr = n - 1
        yc = closes[-1]
        pr = yc * 0.0012  # price padding

        def _label(x, y, txt, col):
            ax.text(x, y, txt, color=col, fontsize=8, fontweight="bold", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="#0a0a14",
                              edgecolor=col, alpha=0.85))

        if struct_data.get("bos_bull"):  _label(xr - 12, yc + pr,  "BOS ▲", "#00ff88")
        if struct_data.get("bos_bear"):  _label(xr - 12, yc - pr,  "BOS ▼", "#ff3355")
        if struct_data.get("choch_bull"): _label(4, float(tail["Low"].min())  + pr * 3, "CHoCH ↑", "#00e5a0")
        if struct_data.get("choch_bear"): _label(4, float(tail["High"].max()) - pr * 3, "CHoCH ↓", "#ff3355")
        if struct_data.get("liq_bull"):  _label(xr - 20, float(lows[-3])  - pr * 2, "🧹 LiqSweep ↑", "#00aaff")
        if struct_data.get("liq_bear"):  _label(xr - 20, float(highs[-3]) + pr * 2, "🧹 LiqSweep ↓", "#ff8800")

    # x-axis time labels
    step = max(1, n // 8)
    ticks = list(range(0, n, step))
    ax.set_xticks(ticks); ax_vol.set_xticks(ticks)
    try:
        lbls = [tail.index[i].strftime("%m/%d %H:%M") for i in ticks]
    except Exception:
        lbls = [""] * len(ticks)
    ax_vol.set_xticklabels(lbls, rotation=25, fontsize=6, color="#8888aa")
    ax.tick_params(labelbottom=False)

    # Volume bars
    if "Volume" in tail.columns:
        vcols = ["#00e5a0" if closes[i] >= opens[i] else "#ff3355" for i in range(n)]
        ax_vol.bar(xi, tail["Volume"].values, color=vcols, alpha=0.5, width=0.7)
        ax_vol.set_ylabel("Vol", color="#8888aa", fontsize=7)

    ax.set_title(
        f"  {name}  |  ${closes[-1]:,.2f}  |  {candles}×1H  |  "
        f"{datetime.now().strftime('%d %b %Y  %H:%M')}",
        color="white", fontsize=11, fontweight="bold", loc="left", pad=8
    )
    ax.legend(loc="upper left", facecolor="#111122", labelcolor="#ccccdd",
              fontsize=7, framealpha=0.8, edgecolor=GRID, ncol=4)

    safe = name.replace("/", "_")
    path = os.path.join(save_dir, f"{safe}_vision.png")
    plt.savefig(path, dpi=110, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    _ok(f"Vision chart saved → {safe}_vision.png")
    return path


# ── Layer 4: AI Vision Engine ──────────────────────────────────
_VISION_MODELS = [
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "llama-3.2-90b-vision-preview",
    "llama-3.2-11b-vision-preview",
]

def vision_analysis(chart_path, name, quant_summary):
    """
    Sends vision chart to Groq vision model.
    Returns (direction, confidence_0_to_1, full_text).
    Falls back through model list if one fails.
    """
    if not GROQ_API_KEY:
        _warn("No GROQ_API_KEY — vision analysis skipped")
        return "WAIT", 0.0, "No GROQ_API_KEY"

    import base64
    from groq import Groq

    with open(chart_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")

    client   = Groq(api_key=GROQ_API_KEY)
    user_msg = (f"Analyze this {name} 1H candlestick chart.\n\n"
                f"Quant context:\n{quant_summary}\n\n"
                f"Provide your full market structure and price-action assessment.")

    for model in _VISION_MODELS:
        try:
            resp = client.chat.completions.create(
                model=model,
                max_tokens=700,
                messages=[
                    {"role": "system", "content": VISION_PROMPT},
                    {"role": "user",   "content": [
                        {"type": "image_url",
                         "image_url": {"url": f"data:image/png;base64,{b64}"}},
                        {"type": "text", "text": user_msg},
                    ]},
                ]
            )
            text = resp.choices[0].message.content
            _ok(f"Vision analysis complete ({model})")

            direction  = "WAIT"
            confidence = 0.50
            for line in text.splitlines():
                lu = line.upper().strip()
                if lu.startswith("DIRECTION:"):
                    if "BUY"  in lu: direction = "BUY"
                    elif "SELL" in lu: direction = "SELL"
                if lu.startswith("CONFIDENCE:"):
                    try:
                        nums = "".join(ch for ch in lu.split(":", 1)[1]
                                       if ch.isdigit() or ch == ".")
                        if nums: confidence = min(1.0, float(nums) / 100.0)
                    except Exception:
                        pass

            return direction, confidence, text

        except Exception as e:
            _warn(f"Vision model {model} failed: {e}")
            continue

    return "WAIT", 0.0, "All vision models failed"


# ── Layer 5: Signal Fusion Engine ─────────────────────────────
def fuse_signals(name, htf_dir, quant_raw, vision_dir, vision_conf,
                  struct_bias, struct_conf):
    """
    Weighted fusion: Quant×0.65 + Vision×0.25 + Structure×0.10
    Returns (conviction_label, final_score_0_to_1, final_direction, colour).
    """
    cfg       = ASSET_CONFIG.get(name, ASSET_CONFIG["BTC/USD"])
    LONG_MIN  = cfg["LONG_SCORE_MIN"]
    SHORT_MAX = cfg["SHORT_SCORE_MAX"]

    # Quant → 0-1 normalised
    if   htf_dir == 1:  q_norm = min(1.0, quant_raw / max(LONG_MIN, 1))
    elif htf_dir == -1: q_norm = min(1.0, max(0.0, (SHORT_MAX - quant_raw + 30) / 50))
    else:               q_norm = 0.0

    q_sign = htf_dir
    v_sign = 1 if vision_dir == "BUY" else (-1 if vision_dir == "SELL" else 0)
    s_sign = struct_bias

    base = q_norm * 0.65 + vision_conf * 0.25 + struct_conf * 0.10

    all3     = (q_sign == v_sign == s_sign) and q_sign != 0
    conflict = (q_sign != 0 and v_sign != 0 and q_sign != v_sign)

    if   all3:    final = min(0.97, base * 1.15)   # 3-way alignment bonus
    elif conflict: final = base * 0.72              # direction conflict penalty
    else:          final = base

    if q_sign == 0: final = min(final, 0.48)        # cap when quant says WAIT

    # Direction — quant has priority, vision confirms
    if   q_sign == 1  and v_sign >= 0: final_dir = "BUY"
    elif q_sign == -1 and v_sign <= 0: final_dir = "SELL"
    elif q_sign != 0  and v_sign == 0: final_dir = "BUY" if q_sign == 1 else "SELL"
    else:                              final_dir = "WAIT"

    # Conviction thresholds
    if   final >= 0.80: conv, col = "HIGH CONVICTION  🔥", G
    elif final >= 0.70: conv, col = "MODERATE CONVICTION  ⚡", Y
    elif final >= 0.55: conv, col = "WEAK EDGE  ⚠️", Y
    else:
        conv, col  = "NO TRADE  ❌", R
        final_dir  = "WAIT"

    return conv, round(final, 3), final_dir, col


# ── Fast Mode (Layer 1 + 2 only — no charts, no vision) ───────
def run_fast_scan():
    """
    --fast mode: Quant + Structure only. No charts. No AI vision.
    Target: under 10 seconds.
    """
    t0      = _time.time()
    now_ist = datetime.utcnow() + timedelta(hours=5, minutes=30)

    print(f"\n{C}{'═'*60}{RS}")
    print(f"{B}{C}  ⚡  FAST SCAN  —  {now_ist.strftime('%d %b %Y  %H:%M')} IST{RS}")
    print(f"{C}  Quant + Structure only  ·  No charts  ·  No AI vision{RS}")
    print(f"{C}{'═'*60}{RS}\n")

    results = []

    for name, ticker in ASSETS.items():
        try:
            df_1h = fetch_data(ticker, period="3mo", interval="1h")
            df_d  = fetch_data(ticker, period="1y",  interval="1d")
            df_4h = resample_4h(df_1h.copy())

            df    = build_indicators(df_1h.copy())
            df_d_ = build_indicators(df_d.copy())
            df_4h_ = build_indicators(df_4h.copy())

            d_b  = int(tf_bias(df_d_).iloc[-1])
            h4_b = int(tf_bias(df_4h_).iloc[-1])
            h1_b = int(tf_bias(df).iloc[-1])
            htf  = 1 if (d_b+h4_b+h1_b) >= 2 else (-1 if (d_b+h4_b+h1_b) <= -2 else 0)

            row   = df.iloc[-1]
            price = float(row["Close"])
            score = quant_score(row)
            atr_v = float(row["ATR"])
            rsi_v = float(row["RSI"])

            if name == "XAUUSD":
                live = fetch_gold_live()
                if live and live.get("price"): price = live["price"]

            struct = detect_structure(df)
            conv, fscore, fdir, fcol = fuse_signals(
                name, htf, score, "WAIT", 0.50, struct["bias"], struct["confidence"]
            )

            ba  = {1: "📈 LONG", -1: "📉 SHORT", 0: "⚡ WAIT"}
            bac = {1: G, -1: R, 0: Y}
            print(f"\n  {B}{W}{name}{RS}  ${price:>12,.2f}")
            print(f"  HTF      : {bac[htf]}{ba[htf]}{RS}  "
                  f"(Daily {d_b:+d} · 4H {h4_b:+d} · 1H {h1_b:+d})")
            print(f"  Score    : {score}/130  ·  RSI {rsi_v:.1f}  ·  ATR {atr_v:.2f}")
            print(f"  Struct   : {struct['summary']}")
            print(f"  Fusion   : {fcol}{B}{conv}{RS}  ({fscore:.3f})"
                  f"  →  {fcol}{B}{fdir}{RS}")

            results.append((name, price, htf, score, struct, conv, fscore, fdir))

        except Exception as e:
            _bad(f"{name}: {e}")

    elapsed = _time.time() - t0
    print(f"\n{G}{'─'*60}{RS}")
    print(f"{G}  ✅  Fast scan complete in {elapsed:.1f}s{RS}\n")
    return results


# ── Vision Mode (Layers 1–7) ───────────────────────────────────
def run_vision_scan():
    """
    --vision mode: Quant + Structure + AI Vision chart + Fusion output.
    Target: 20–50 seconds.
    """
    t0      = _time.time()
    now_ist = datetime.utcnow() + timedelta(hours=5, minutes=30)

    print(f"\n{C}{'═'*60}{RS}")
    print(f"{B}{C}  🧠  VISION SCAN  —  {now_ist.strftime('%d %b %Y  %H:%M')} IST{RS}")
    print(f"{C}  Quant + Structure + AI Vision Chart + Signal Fusion{RS}")
    print(f"{C}{'═'*60}{RS}\n")

    tg_sections = []

    for name, ticker in ASSETS.items():
        try:
            _info(f"[{name}] Fetching data...")
            df_1h = fetch_data(ticker, period="3mo", interval="1h")
            df_d  = fetch_data(ticker, period="1y",  interval="1d")
            df_4h = resample_4h(df_1h.copy())

            df     = build_indicators(df_1h.copy())
            df_d_  = build_indicators(df_d.copy())
            df_4h_ = build_indicators(df_4h.copy())

            d_b  = int(tf_bias(df_d_).iloc[-1])
            h4_b = int(tf_bias(df_4h_).iloc[-1])
            h1_b = int(tf_bias(df).iloc[-1])
            htf  = 1 if (d_b+h4_b+h1_b) >= 2 else (-1 if (d_b+h4_b+h1_b) <= -2 else 0)

            row   = df.iloc[-1]
            price = float(row["Close"])
            score = quant_score(row)
            atr_v = float(row["ATR"])
            rsi_v = float(row["RSI"])

            if name == "XAUUSD":
                live = fetch_gold_live()
                if live and live.get("price"): price = live["price"]

            # Layer 2: Structure
            _info(f"[{name}] Structure engine...")
            struct = detect_structure(df)

            # Layer 3: Vision chart (120 candles, clean candlestick)
            _info(f"[{name}] Rendering vision chart (120 candles)...")
            chart_path = make_vision_chart(name, df, SAVE_DIR,
                                            struct_data=struct, candles=120)

            # Layer 4: AI Vision
            _info(f"[{name}] AI vision analysis...")
            ba_lbl = {1: "LONG (bullish HTF)", -1: "SHORT (bearish HTF)", 0: "NEUTRAL"}
            quant_ctx = (f"Asset: {name}  |  Price: ${price:,.2f}\n"
                         f"RSI: {rsi_v:.1f}  |  ATR: {atr_v:.2f}  |  Score: {score}/130\n"
                         f"HTF Bias: {ba_lbl[htf]}\n"
                         f"Structure: {struct['summary']}")
            v_dir, v_conf, v_text = vision_analysis(chart_path, name, quant_ctx)

            # Layer 5: Fusion
            conv, fscore, fdir, fcol = fuse_signals(
                name, htf, score, v_dir, v_conf,
                struct["bias"], struct["confidence"]
            )

            # ── Terminal output ───────────────────────────────
            print(f"\n{C}{'─'*60}{RS}")
            print(f"{B}{W}  {name}  |  ${price:,.2f}{RS}")
            print(f"{C}{'─'*60}{RS}")

            ba = {1: "↑", -1: "↓", 0: "—"}
            print(f"  HTF Bias   : Daily {ba[d_b]} · 4H {ba[h4_b]} · 1H {ba[h1_b]}")
            print(f"  Score      : {score}/130  ·  RSI {rsi_v:.1f}  ·  ATR {atr_v:.2f}")
            print(f"\n  {B}LAYER 2 — STRUCTURE:{RS}")
            print(f"  {struct['summary'] or 'No clear structure'}")
            print(f"  Bias: {struct['bias']:+d}  ·  Confidence: {struct['confidence']:.0%}")

            print(f"\n  {B}LAYER 4 — AI VISION  ({v_dir}  {v_conf:.0%}):{RS}")
            for line in v_text.splitlines():
                if line.strip():
                    print(f"  {line}")

            print(f"\n  {B}{'─'*50}{RS}")
            print(f"  {B}LAYER 5 — SIGNAL FUSION{RS}")
            print(f"  Quant×0.65 + Vision×0.25 + Structure×0.10")
            print(f"  Final Score  : {fscore:.3f}")
            print(f"  Conviction   : {fcol}{B}{conv}{RS}")
            print(f"  Direction    : {fcol}{B}{fdir}{RS}")
            print(f"  {B}{'─'*50}{RS}")

            # Telegram card
            v_short = "\n".join(l for l in v_text.splitlines() if l.strip())[:500]
            tg_sections.append(
                f"<b>{name}  |  ${price:,.2f}</b>\n"
                f"HTF: Daily{ba[d_b]} · 4H{ba[h4_b]} · 1H{ba[h1_b]}\n"
                f"Score: {score}/130  |  RSI: {rsi_v:.1f}\n\n"
                f"📐 Structure: {struct['summary']}\n\n"
                f"🤖 Vision ({v_dir} · {v_conf:.0%}):\n{v_short}\n\n"
                f"🎯 <b>FUSION: {conv}</b>\n"
                f"Direction: <b>{fdir}</b>  (score {fscore:.3f})"
            )

        except Exception as e:
            _bad(f"{name}: {e}")
            import traceback; traceback.print_exc()

    if tg_sections:
        ist_str = now_ist.strftime("%d %b %Y, %I:%M %p") + " IST"
        send_telegram(
            f"🧠 <b>VISION SCAN</b> — {ist_str}\n{'─'*32}\n\n" +
            f"\n\n{'─'*32}\n\n".join(tg_sections)
        )

    elapsed = _time.time() - t0
    print(f"\n{G}{'═'*60}{RS}")
    print(f"{B}{G}  ✅  Vision scan complete in {elapsed:.1f}s{RS}")
    print(f"{G}{'═'*60}{RS}\n")


if __name__ == "__main__":
    main()
