# ==============================================================
#   Parth's Analysis System — OPTIMIZED BACKTEST ENGINE
#
#   BIAS      : Daily + 4H + 1H  (2 of 3 must agree)
#   REGIME    : ATR ratio 0.7–1.8  (blocks spikes & dead markets)
#   VOLUME    : Entry candle > 1.3× avg-20 volume
#   LEVERAGE  : 1000:1  (OANDA)
#   SIZING    : Margin = 50% equity → Notional = margin × 1000
#   RISK      : SL ≤ 10% of entry price | Max loss capped at 5% equity
#               Drawdown-adaptive cap: 5% / 4% / 3% of equity
#
#   ── GOLD (XAUUSD) ──────────────────────────────────────────
#   ENTRY     : Score ≥ 95 + Bullish Engulfing         → LONG
#               Score 12–25 + Bearish Engulfing          → SHORT
#               SHORT requires 4H bias to be bearish
#   SESSION   : London + NY only  (07:00–17:00 UTC)
#   MAX/DAY   : 3 trades
#   TRAIL     : Stage 1 → break-even  at 1.5R
#               Stage 2 → lock 1.5R   at 2.5R
#               Stage 3 → lock 3.0R   at 4.0R
#               Stage 3+ → trail 1 ATR behind price
#   TIME STOP : Exit if no break-even after 8 hours
#
#   ── BITCOIN (BTC/USD) ──────────────────────────────────────
#   ENTRY     : Score ≥ 90 + Bullish Engulfing         → LONG
#               Score 12–40 + Bearish Engulfing          → SHORT
#               SHORT blocked when Daily bias is bullish
#   SESSION   : 07:00–22:00 UTC  (no Asia session)
#   MAX/DAY   : 2 trades
#   TRAIL     : Stage 1 → break-even  at 2.0R
#               Stage 2 → lock 2.0R   at 3.0R
#               Stage 3 → lock 3.5R   at 4.5R
#               Stage 3+ → trail 1 ATR behind price
#   TIME STOP : Exit if no break-even after 12 hours
#
#   ── CIRCUIT BREAKERS ───────────────────────────────────────
#   3 consecutive losses       → 4-hour halt
#   Daily loss ≥ 8% equity     → halt rest of day
#   Drawdown ≥ 20% from peak   → risk reduced to 3%
#   Drawdown ≥ 30% from peak   → halt all trading
# ==============================================================

import sys
import yfinance as yf
import pandas as pd
import numpy as np
import warnings
from datetime import datetime, timedelta, date as _date
warnings.filterwarnings("ignore")

B   = "\033[1m";  G  = "\033[92m";  R  = "\033[91m";  M  = "\033[95m"
C   = "\033[96m"; Y  = "\033[93m";  W  = "\033[97m"; RS = "\033[0m"
DIM = "\033[2m"

STARTING_CAPITAL  = 100.0
LEVERAGE          = 1000   # broker leverage (1000:1 — OANDA)
BASE_RISK_PCT     = 0.05   # drawdown-adaptive cap (5% / 4% / 3%)
SL_MAX_PCT        = 0.10   # SL cannot exceed 10% of entry price
ATR_RATIO_MIN     = 0.70   # regime filter — lower bound
ATR_RATIO_MAX     = 1.80   # regime filter — upper bound
VOLUME_RATIO_MIN  = 1.30   # volume confirmation threshold
CONSEC_LOSS_HALT  = 3      # consecutive losses before 4-hour halt
DAILY_LOSS_CAP    = 0.08   # 8% daily loss limit
DD_REDUCE_THRESH  = 0.15   # reduce risk cap to 4% at 15% drawdown
DD_REDUCE2_THRESH = 0.20   # reduce risk cap to 3% at 20% drawdown
DD_HALT_THRESH    = 0.30   # full halt at 30% drawdown

ASSET_CONFIG = {
    "XAUUSD": {
        "LONG_SCORE_MIN":    95,
        "SHORT_SCORE_MAX":   25,
        "SHORT_SCORE_MIN":   12,    # score floor for shorts
        "DEPLOY_PCT":        0.50,
        "SESSION_FILTER":    True,
        "SESSION_START_UTC": 7,
        "SESSION_END_UTC":   17,
        "MAX_TRADES_DAY":    3,
        "TIME_STOP_HOURS":   8,
        "DAILY_SHORT_BLOCK": False,
        "REQUIRE_H4_SHORT":  True,  # 4H must be bearish for Gold shorts
        # (trigger_R, lock_R) — price must move trigger_R to lock at lock_R
        "TRAIL_STAGES":      [(1.5, 0.0), (2.5, 1.5), (4.0, 3.0)],
    },
    "BTC/USD": {
        "LONG_SCORE_MIN":    90,
        "SHORT_SCORE_MAX":   40,
        "SHORT_SCORE_MIN":   12,
        "DEPLOY_PCT":        0.50,
        "SESSION_FILTER":    True,  # now enabled — no more Asia session
        "SESSION_START_UTC": 7,
        "SESSION_END_UTC":   22,    # covers London + NY + US evening
        "MAX_TRADES_DAY":    2,     # hard cap — no chasing
        "TIME_STOP_HOURS":   12,
        "DAILY_SHORT_BLOCK": True,  # block shorts when daily bias is bullish
        "REQUIRE_H4_SHORT":  False,
        "TRAIL_STAGES":      [(2.0, 0.0), (3.0, 2.0), (4.5, 3.5)],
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

def _dl(ticker, start, end, interval):
    """Date-range yfinance download with MultiIndex fix and UTC normalisation."""
    df = yf.download(ticker, start=str(start), end=str(end),
                     interval=interval, progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if df.index.tz is not None:
        df.index = df.index.tz_convert("UTC").tz_localize(None)
    df.dropna(inplace=True)
    return df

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
    tr             = pd.concat([(h-l), (h-c.shift()).abs(),
                                (l-c.shift()).abs()], axis=1).max(axis=1)
    df["ATR"]      = tr.rolling(14).mean()
    df["ATR20"]    = df["ATR"].rolling(20).mean()   # regime filter
    bb_mid         = c.rolling(20).mean()
    bb_std         = c.rolling(20).std()
    df["BB_Mid"]   = bb_mid
    df["BB_Up"]    = bb_mid + 2 * bb_std
    df["Tenkan"]   = (h.rolling(9).max()  + l.rolling(9).min())  / 2
    df["Kijun"]    = (h.rolling(26).max() + l.rolling(26).min()) / 2
    df["SenkouA"]  = ((df["Tenkan"] + df["Kijun"]) / 2).shift(26)
    df["SenkouB"]  = ((h.rolling(52).max() + l.rolling(52).min()) / 2).shift(26)
    df["Vol20"]    = df["Volume"].rolling(20).mean()  # volume filter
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

# ── REVERSAL CANDLE DETECTOR ──────────────────────────────────
def candle_name(df, i, direction):
    if i < 2: return ""
    o,  h,  l,  c  = (float(df["Open"].iloc[i]),   float(df["High"].iloc[i]),
                       float(df["Low"].iloc[i]),    float(df["Close"].iloc[i]))
    po, ph, pl, pc = (float(df["Open"].iloc[i-1]), float(df["High"].iloc[i-1]),
                      float(df["Low"].iloc[i-1]),  float(df["Close"].iloc[i-1]))
    ppo, ppc       =  float(df["Open"].iloc[i-2]), float(df["Close"].iloc[i-2])
    body = abs(c - o);  rng = (h - l) or 0.0001
    uw   = h - max(o, c);  lw = min(o, c) - l;  pb = abs(pc - po)

    if direction == "LONG":
        if pc > po and c < o and o >= pc and c <= po:                          return "Bearish Engulfing"
        if body/rng > 0.92 and c < o:                                          return "Bearish Marubozu"
        if ppc > ppo and abs(pc-po) < pb*0.5 and c < o and c < (ppo+ppc)/2:  return "Evening Star"
        if uw >= 2*body and lw <= body*0.5 and pc > po:                        return "Shooting Star"
        if body/rng < 0.1 and pc > po:                                         return "Doji at High"
    else:
        if pc < po and c > o and o <= pc and c >= po:                          return "Bullish Engulfing"
        if body/rng > 0.92 and c > o:                                          return "Bullish Marubozu"
        if ppc < ppo and abs(pc-po) < pb*0.5 and c > o and c > (ppo+ppc)/2:  return "Morning Star"
        if lw >= 2*body and uw <= body*0.5 and pc < po:                        return "Hammer"
        if body/rng < 0.1 and pc < po:                                         return "Doji at Low"
    return ""

# ── REGIME FILTER ─────────────────────────────────────────────
def regime_ok(row):
    atr20 = float(row.get("ATR20", 0))
    if atr20 <= 0: return True
    ratio = float(row["ATR"]) / atr20
    return ATR_RATIO_MIN <= ratio <= ATR_RATIO_MAX

# ── VOLUME FILTER ─────────────────────────────────────────────
def volume_ok(row):
    vol20 = float(row.get("Vol20", 0))
    if vol20 <= 0: return True
    return float(row["Volume"]) >= vol20 * VOLUME_RATIO_MIN

# ── DRAWDOWN-ADAPTIVE RISK SIZING ─────────────────────────────
def get_risk(capital, peak_capital):
    dd = (peak_capital - capital) / peak_capital if peak_capital > 0 else 0
    if dd >= DD_REDUCE2_THRESH:
        return capital * 0.03
    elif dd >= DD_REDUCE_THRESH:
        return capital * 0.04
    return capital * BASE_RISK_PCT

# ── OPTIMIZED BACKTEST ENGINE ──────────────────────────────────
def backtest(asset, entry_df, d_bias, h4_bias, h1_bias, cfg):
    capital      = STARTING_CAPITAL
    peak_capital = STARTING_CAPITAL
    trades       = []
    stats        = {
        "regime_blocked":  0,
        "volume_blocked":  0,
        "session_blocked": 0,
        "short_blocked":   0,
        "circuit_blocked": 0,
        "consec_halts":    0,
    }

    in_trade           = False
    direction          = None
    entry_price        = 0.0
    sl                 = 0.0
    atv_entry          = 0.0
    entry_risk         = 0.0
    entry_deploy       = 0.0
    entry_pos          = 0.0
    entry_time         = None
    entry_score        = 0
    trail_stage        = 0
    last_exit_bar      = -3

    consecutive_losses = 0
    halt_until         = None

    MAX_DAY      = cfg["MAX_TRADES_DAY"]
    SES_FILTER   = cfg["SESSION_FILTER"]
    SES_START    = cfg["SESSION_START_UTC"]
    SES_END      = cfg["SESSION_END_UTC"]
    LONG_MIN     = cfg["LONG_SCORE_MIN"]
    SHORT_MAX    = cfg["SHORT_SCORE_MAX"]
    SHORT_MIN    = cfg["SHORT_SCORE_MIN"]
    DEPLOY_PCT   = cfg["DEPLOY_PCT"]
    TIME_STOP_H  = cfg["TIME_STOP_HOURS"]
    DAILY_BLOCK  = cfg["DAILY_SHORT_BLOCK"]
    H4_SHORT_REQ = cfg["REQUIRE_H4_SHORT"]
    TRAIL_STAGES = cfg["TRAIL_STAGES"]

    db  = align(entry_df.index, d_bias)
    h4b = align(entry_df.index, h4_bias)
    h1b = align(entry_df.index, h1_bias)

    day_trade_count  = {}
    day_start_equity = {}

    for i in range(2, len(entry_df)):
        row      = entry_df.iloc[i]
        bar_time = entry_df.index[i]
        bar_date = bar_time.date()
        hi       = float(row["High"])
        lo       = float(row["Low"])
        cl       = float(row["Close"])

        if bar_date not in day_start_equity:
            day_start_equity[bar_date] = capital

        # ── EXITS ──────────────────────────────────────────
        if in_trade:
            sign = 1 if direction == "LONG" else -1

            # Update multi-stage trail (handle gaps — check all stages)
            for stage_idx, (trigger_r, lock_r) in enumerate(TRAIL_STAGES):
                if trail_stage == stage_idx:
                    if direction == "LONG":
                        hit = hi >= entry_price + trigger_r * atv_entry
                    else:
                        hit = lo <= entry_price - trigger_r * atv_entry
                    if hit:
                        sl          = entry_price + lock_r * atv_entry * sign
                        trail_stage = stage_idx + 1

            # Dynamic trail after Stage 3 — 1 ATR behind price
            if trail_stage >= len(TRAIL_STAGES):
                if direction == "LONG":
                    sl = max(sl, hi - atv_entry)
                else:
                    sl = min(sl, lo + atv_entry)

            # Check SL hit
            sl_hit = (lo <= sl) if direction == "LONG" else (hi >= sl)
            if sl_hit:
                exit_price = sl
                r_mult     = sign * (exit_price - entry_price) / atv_entry
                pnl        = entry_risk * r_mult

                if   trail_stage == 0: result = "Loss"
                elif trail_stage == 1: result = "Break-even"
                elif trail_stage == 2: result = f"Win (1.5R)"
                else:                  result = f"Win ({r_mult:.1f}R)"

                capital     += pnl
                peak_capital = max(peak_capital, capital)

                if pnl < 0:
                    consecutive_losses += 1
                    if consecutive_losses >= CONSEC_LOSS_HALT:
                        halt_until = bar_time + timedelta(hours=4)
                        stats["consec_halts"] += 1
                else:
                    consecutive_losses = 0

                trades.append(dict(
                    direction=direction, score=entry_score,
                    entry_time=entry_time, entry=entry_price,
                    exit_time=bar_time,  exit=exit_price,
                    result=result, pnl=pnl, capital=capital,
                    r_mult=r_mult, trail_stage_reached=trail_stage,
                    deploy=entry_deploy, pos_units=entry_pos))
                in_trade      = False
                last_exit_bar = i
                continue

            # Time stop — exit if break-even stage not reached within limit
            hours_in = (bar_time - entry_time).total_seconds() / 3600
            if trail_stage == 0 and hours_in >= TIME_STOP_H:
                exit_price = cl
                r_mult     = sign * (exit_price - entry_price) / atv_entry
                pnl        = entry_risk * r_mult
                capital   += pnl
                peak_capital = max(peak_capital, capital)

                if pnl < 0:
                    consecutive_losses += 1
                    if consecutive_losses >= CONSEC_LOSS_HALT:
                        halt_until = bar_time + timedelta(hours=4)
                        stats["consec_halts"] += 1
                else:
                    consecutive_losses = 0

                trades.append(dict(
                    direction=direction, score=entry_score,
                    entry_time=entry_time, entry=entry_price,
                    exit_time=bar_time,  exit=exit_price,
                    result=f"Time Exit ({r_mult:.1f}R)",
                    pnl=pnl, capital=capital,
                    r_mult=r_mult, trail_stage_reached=trail_stage,
                    deploy=entry_deploy, pos_units=entry_pos))
                in_trade      = False
                last_exit_bar = i
                continue

            # Reversal candle exit — only after break-even is secured (Stage 1+)
            if trail_stage >= 1:
                rev = candle_name(entry_df, i, direction)
                if rev:
                    exit_price = cl
                    r_mult     = sign * (exit_price - entry_price) / atv_entry
                    pnl        = entry_risk * r_mult
                    capital   += pnl
                    peak_capital = max(peak_capital, capital)

                    if pnl < 0:
                        consecutive_losses += 1
                    else:
                        consecutive_losses = 0

                    trades.append(dict(
                        direction=direction, score=entry_score,
                        entry_time=entry_time, entry=entry_price,
                        exit_time=bar_time,  exit=exit_price,
                        result=f"Candle Exit: {rev} ({r_mult:.1f}R)",
                        deploy=entry_deploy, pos_units=entry_pos,
                        pnl=pnl, capital=capital,
                        r_mult=r_mult, trail_stage_reached=trail_stage))
                    in_trade      = False
                    last_exit_bar = i

            continue  # always skip entries while in a trade

        # ── ENTRIES ────────────────────────────────────────

        # Consecutive loss halt
        if halt_until and bar_time < halt_until:
            stats["circuit_blocked"] += 1
            continue

        # 30% drawdown halt
        dd_pct = (peak_capital - capital) / peak_capital if peak_capital > 0 else 0
        if dd_pct >= DD_HALT_THRESH:
            stats["circuit_blocked"] += 1
            continue

        # Daily 8% loss cap
        day_eq = day_start_equity.get(bar_date, capital)
        if day_eq > 0 and (day_eq - capital) / day_eq >= DAILY_LOSS_CAP:
            stats["circuit_blocked"] += 1
            continue

        # Max trades per day
        if day_trade_count.get(bar_date, 0) >= MAX_DAY:
            continue

        # 2-candle wait after any exit
        if i <= last_exit_bar + 2:
            continue

        # Session filter
        if SES_FILTER and not (SES_START <= bar_time.hour < SES_END):
            stats["session_blocked"] += 1
            continue

        # Regime filter
        if not regime_ok(row):
            stats["regime_blocked"] += 1
            continue

        # Volume filter
        if not volume_ok(row):
            stats["volume_blocked"] += 1
            continue

        # HTF bias
        bias_sum = int(db.iloc[i]) + int(h4b.iloc[i]) + int(h1b.iloc[i])
        overall  = 1 if bias_sum >= 2 else (-1 if bias_sum <= -2 else 0)
        if overall == 0:
            continue

        atv = float(row["ATR"])
        if atv <= 0:
            continue

        sc = quant_score(row)

        # ── LONG entry ─────────────────────────────────────
        if (overall == 1
                and sc >= LONG_MIN
                and is_bullish_engulfing(entry_df, i)
                and chart_confirms_long(entry_df, i)):

            _margin     = capital * DEPLOY_PCT         # margin committed ($50)
            _notional   = _margin * LEVERAGE           # notional controlled ($50,000)
            _pos_raw    = _notional / cl               # max position in units
            _sl_dist    = min(atv, cl * SL_MAX_PCT)   # SL ≤ 10% of price
            _raw_risk   = _pos_raw * _sl_dist          # uncapped dollar risk
            _risk_cap   = get_risk(capital, peak_capital)
            _risk       = min(_raw_risk, _risk_cap)   # cap at 5%/4%/3% of equity
            _pos        = _risk / _sl_dist             # final position size
            _margin_used = _pos * cl / LEVERAGE        # actual margin committed

            direction      = "LONG"
            entry_price    = cl
            atv_entry      = _sl_dist
            sl             = cl - _sl_dist
            trail_stage    = 0
            entry_score    = sc
            entry_time     = bar_time
            entry_risk     = _risk
            entry_deploy   = _margin_used
            entry_pos      = _pos
            in_trade       = True
            day_trade_count[bar_date] = day_trade_count.get(bar_date, 0) + 1

        # ── SHORT entry ────────────────────────────────────
        elif (overall == -1
                and SHORT_MIN <= sc <= SHORT_MAX
                and is_bearish_engulfing(entry_df, i)
                and chart_confirms_short(entry_df, i)):

            # BTC: block shorts when daily bias is bullish
            if DAILY_BLOCK and int(db.iloc[i]) == 1:
                stats["short_blocked"] += 1
                continue

            # Gold: require 4H to be bearish for shorts
            if H4_SHORT_REQ and int(h4b.iloc[i]) != -1:
                stats["short_blocked"] += 1
                continue

            _margin     = capital * DEPLOY_PCT
            _notional   = _margin * LEVERAGE
            _pos_raw    = _notional / cl
            _sl_dist    = min(atv, cl * SL_MAX_PCT)
            _raw_risk   = _pos_raw * _sl_dist
            _risk_cap   = get_risk(capital, peak_capital)
            _risk       = min(_raw_risk, _risk_cap)
            _pos        = _risk / _sl_dist
            _margin_used = _pos * cl / LEVERAGE

            direction      = "SHORT"
            entry_price    = cl
            atv_entry      = _sl_dist
            sl             = cl + _sl_dist
            trail_stage    = 0
            entry_score    = sc
            entry_time     = bar_time
            entry_risk     = _risk
            entry_deploy   = _margin_used
            entry_pos      = _pos
            in_trade       = True
            day_trade_count[bar_date] = day_trade_count.get(bar_date, 0) + 1

    # Close any open trade at end of data
    if in_trade:
        sign   = 1 if direction == "LONG" else -1
        cpx    = float(entry_df["Close"].iloc[-1])
        r_mult = sign * (cpx - entry_price) / atv_entry if atv_entry > 0 else 0
        pnl    = entry_risk * r_mult
        capital += pnl
        trades.append(dict(
            direction=direction, score=entry_score,
            entry_time=entry_time, entry=entry_price,
            exit_time=entry_df.index[-1], exit=cpx,
            result="Open", pnl=pnl, capital=capital,
            r_mult=r_mult, trail_stage_reached=trail_stage,
            deploy=entry_deploy, pos_units=entry_pos))

    return trades, capital, stats

# ── DISPLAY ───────────────────────────────────────────────────
def show_trades(trades, final_cap, asset, stats):
    wins       = [t for t in trades if t["pnl"] > 0.001]
    losses     = [t for t in trades if t["pnl"] < -0.001]
    breakevens = [t for t in trades if abs(t["pnl"]) <= 0.001]
    total_pnl  = sum(t["pnl"] for t in trades)
    gross_win  = sum(t["pnl"] for t in wins)
    gross_loss = abs(sum(t["pnl"] for t in losses))
    pf         = gross_win / gross_loss if gross_loss > 0 else float('inf')
    wr         = len(wins) / max(len(trades), 1) * 100
    ret        = (final_cap - STARTING_CAPITAL) / STARTING_CAPITAL * 100
    nc         = G if total_pnl >= 0 else R
    avg_r      = sum(t["r_mult"] for t in trades) / max(len(trades), 1)

    print(f"\n{Y}  {'─'*105}{RS}")
    print(f"{B}{Y}  {asset}  —  {len(trades)} Trades  |  "
          f"Win: {len(wins)}  Loss: {len(losses)}  B/E: {len(breakevens)}  |  "
          f"WR: {wr:.1f}%  |  PF: {pf:.2f}  |  Avg R: {avg_r:+.2f}  |  "
          f"PnL: {nc}${total_pnl:+.2f}{RS}{B}{Y}  |  Final: {nc}${final_cap:.2f}  ({ret:+.1f}%){RS}")
    print(f"{DIM}  Filtered → Regime: {stats['regime_blocked']}  "
          f"Volume: {stats['volume_blocked']}  "
          f"Session: {stats['session_blocked']}  "
          f"Short Block: {stats['short_blocked']}  "
          f"Circuit Breaker: {stats['circuit_blocked']}  "
          f"Consec Halts: {stats['consec_halts']}{RS}")
    print(f"{Y}  {'─'*105}{RS}")

    if not trades:
        print(f"  {Y}No trades triggered.{RS}")
        return

    hdr = (f"  {'#':<4} {'Dir':<7} {'Sc':>4}  {'Entry Date/Time':<18} {'Entry $':>11}"
           f"  {'Exit Date/Time':<18} {'Exit $':>11}  {'Result':<35} {'R':>6}"
           f"  {'Margin $':>9}  {'PnL':>9}  {'Balance':>10}")
    print(f"\n{B}{W}{hdr}{RS}")
    print(f"  {'─'*128}")

    for n, t in enumerate(trades, 1):
        et   = t["entry_time"].strftime("%d %b  %H:%M")
        xt   = t["exit_time"].strftime("%d %b  %H:%M")
        pnl  = t["pnl"]
        r    = t["r_mult"]
        res  = t["result"]
        dep  = t.get("deploy", 0.0)
        col  = G if pnl > 0.001 else (W if abs(pnl) <= 0.001 else R)
        dc   = G if t["direction"] == "LONG" else R

        if   "Win"         in res: rcol = G
        elif "Break-even"  in res: rcol = W
        elif "Candle Exit" in res: rcol = C
        elif "Time Exit"   in res: rcol = M if pnl < 0 else Y
        elif res == "Loss":        rcol = R
        elif res == "Open":        rcol = C
        else:                      rcol = W

        print(f"  {n:<4} {dc}{t['direction']:<5}{RS}  {t['score']:>4}  "
              f"{et:<18} {t['entry']:>11,.2f}"
              f"  {xt:<18} {t['exit']:>11,.2f}  "
              f"{rcol}{res:<35}{RS} {col}{r:>+6.1f}R"
              f"  ${dep:>8.2f}  {col}${pnl:>+8.4f}{RS}  ${t['capital']:>9.4f}")

    avg_margin = sum(t.get("deploy", 0) for t in trades) / max(len(trades), 1)
    print(f"\n  {B}Avg Win ${gross_win/max(len(wins),1):.2f}  |  "
          f"Avg Loss ${gross_loss/max(len(losses),1):.2f}  |  "
          f"Profit Factor {pf:.2f}  |  "
          f"Avg Margin ${avg_margin:.2f}  |  "
          f"Return {ret:+.1f}%  |  Final ${final_cap:.2f}{RS}")

# ── NEWS EVENTS (approx UTC, Jan–May 2026) ───────────────────
# US DST starts Mar 8 2026: 8:30 EST = 13:30 UTC → 12:30 UTC after DST
_NEWS_SCHED = [
    ("2026-01-09","13:30","Non-Farm Payrolls",          "A"),
    ("2026-01-14","13:30","CPI m/m",                    "A"),
    ("2026-01-29","13:30","Advance GDP q/q",             "A"),
    ("2026-01-29","19:00","FOMC Statement",              "A"),
    ("2026-01-30","13:30","Core PCE Price Index m/m",   "A"),
    ("2026-02-06","13:30","Non-Farm Payrolls",          "A"),
    ("2026-02-11","13:30","CPI m/m",                    "A"),
    ("2026-02-26","13:30","Prelim GDP q/q",              "B"),
    ("2026-02-27","13:30","Core PCE Price Index m/m",   "A"),
    ("2026-03-06","13:30","Non-Farm Payrolls",          "A"),
    ("2026-03-12","12:30","CPI m/m",                    "A"),
    ("2026-03-19","18:00","FOMC Statement",              "A"),
    ("2026-03-27","12:30","Core PCE Price Index m/m",   "A"),
    ("2026-04-03","12:30","Non-Farm Payrolls",          "A"),
    ("2026-04-09","12:30","CPI m/m",                    "A"),
    ("2026-04-29","12:30","Core PCE Price Index m/m",   "A"),
    ("2026-04-30","12:30","Advance GDP q/q",             "A"),
    ("2026-05-01","12:30","Non-Farm Payrolls",          "A"),
    ("2026-05-07","18:00","FOMC Statement",              "A"),
    ("2026-05-13","12:30","CPI m/m",                    "A"),
]

def _parse_news(start_dt, end_dt):
    out = []
    for d_s, t_s, title, cat in _NEWS_SCHED:
        ev_d = _date.fromisoformat(d_s)
        if not (start_dt <= ev_d <= end_dt):
            continue
        h, m = int(t_s[:2]), int(t_s[3:])
        out.append({"dt": datetime(ev_d.year, ev_d.month, ev_d.day, h, m),
                    "title": title, "cat": cat})
    return out


def _sim_news_event(ev, ticker, offset, spread_buf, vol_buf, tp_mult=1.8):
    """
    Simulate one straddle event on a single asset.
    Returns result dict, or None if data unavailable.
    """
    ev_dt = ev["dt"]
    try:
        # yfinance needs date strings; end must be > start (next day)
        dl_start = (ev_dt - timedelta(days=1)).strftime("%Y-%m-%d")
        dl_end   = (ev_dt + timedelta(days=2)).strftime("%Y-%m-%d")
        df15 = _dl(ticker, dl_start, dl_end, "15m")
    except Exception:
        return None
    if len(df15) < 6:
        return None

    ev_ts = pd.Timestamp(ev_dt)
    pre   = df15[df15.index < ev_ts]
    post  = df15[df15.index >= ev_ts]
    if len(pre) < 3 or len(post) < 2:
        return None

    price = float(pre["Close"].iloc[-1])

    # 14-period ATR on pre-event bars
    hi = pre["High"]; lo = pre["Low"]; cl = pre["Close"]
    tr  = pd.concat([(hi - lo), (hi - cl.shift()).abs(),
                     (lo - cl.shift()).abs()], axis=1).max(axis=1)
    atr = float(tr.rolling(min(14, len(pre))).mean().iloc[-1])
    if atr <= 0:
        return None

    buy_e  = round(price + offset, 2)
    sell_e = round(price - offset, 2)

    # Structure SL: last 3-candle H/L + buffers
    r_lo  = float(pre["Low"].iloc[-3:].min())
    r_hi  = float(pre["High"].iloc[-3:].max())
    buy_sl  = round(r_lo - spread_buf - vol_buf, 2)
    sell_sl = round(r_hi + spread_buf + vol_buf, 2)

    buy_tp  = round(buy_e  + atr * tp_mult, 2)
    sell_tp = round(sell_e - atr * tp_mult, 2)

    buy_rr  = round(abs(buy_tp  - buy_e)  / max(abs(buy_e  - buy_sl),  0.001), 1)
    sell_rr = round(abs(sell_tp - sell_e) / max(abs(sell_e - sell_sl), 0.001), 1)

    # Walk forward — find first stop triggered
    triggered = None; trigger_ts = None
    for ts, bar in post.iterrows():
        h_ = float(bar["High"]); l_ = float(bar["Low"])
        b_hit = h_ >= buy_e; s_hit = l_ <= sell_e
        if b_hit and s_hit:
            triggered = "BUY" if float(bar["Close"]) >= price else "SELL"
            trigger_ts = ts; break
        elif b_hit:
            triggered = "BUY";  trigger_ts = ts; break
        elif s_hit:
            triggered = "SELL"; trigger_ts = ts; break

    if triggered is None:
        return {"event": ev["title"], "cat": ev["cat"], "price": price,
                "triggered": "—", "entry": 0, "sl": 0, "tp": 0,
                "atr": atr, "rr": 0, "outcome": "NO_TRIGGER", "r": 0.0}

    if triggered == "BUY":
        entry, sl_l, tp_l, rr = buy_e,  buy_sl,  buy_tp,  buy_rr;  sign =  1
    else:
        entry, sl_l, tp_l, rr = sell_e, sell_sl, sell_tp, sell_rr; sign = -1

    outcome = "OPEN"; r_val = 0.0
    for ts2, b2 in post[post.index > trigger_ts].iterrows():
        h2 = float(b2["High"]); l2 = float(b2["Low"])
        if sign == 1:
            if l2 <= sl_l: outcome = "LOSS"; r_val = -1.0; break
            if h2 >= tp_l: outcome = "WIN";  r_val =  1.8; break
        else:
            if h2 >= sl_l: outcome = "LOSS"; r_val = -1.0; break
            if l2 <= tp_l: outcome = "WIN";  r_val =  1.8; break

    return {"event": ev["title"], "cat": ev["cat"], "price": price,
            "triggered": triggered, "entry": entry, "sl": sl_l, "tp": tp_l,
            "atr": atr, "rr": rr, "outcome": outcome, "r": r_val}


def run_news_bt(start_dt, end_dt):
    events = _parse_news(start_dt, end_dt)
    if not events:
        print(f"\n  {Y}No news events in date range.{RS}")
        return

    print(f"\n{C}{'═'*80}{RS}")
    print(f"{B}{C}  NEWS TRADER BACKTEST — {start_dt}  →  {end_dt}{RS}")
    print(f"{C}  Strategy: BUY_STOP +25 / SELL_STOP −25 (Gold)  |  TP = ATR×1.8{RS}")
    print(f"{C}  Note: Event dates approximate (±1 day). Straddle only — no AI direction.{RS}")
    print(f"{C}  Note: yfinance 15m limited to last 60 days — earlier events skipped.{RS}")
    print(f"{C}{'═'*80}{RS}")

    # 60-day 15m limit
    cutoff = datetime.utcnow() - timedelta(days=58)

    NEWS_ASSETS = [
        ("XAUUSD", "GC=F",     25,  0.5,  2.0),
        ("BTCUSD", "BTC-USD",  200, 50.0, 200.0),
    ]

    for asset_name, ticker, offset, spread_buf, vol_buf in NEWS_ASSETS:
        print(f"\n{Y}  {'─'*78}{RS}")
        print(f"{B}{Y}  {asset_name}{RS}")
        print(f"{Y}  {'─'*78}{RS}")

        results = []; skipped = 0
        for ev in events:
            if ev["dt"] < cutoff:
                skipped += 1; continue
            res = _sim_news_event(ev, ticker, offset, spread_buf, vol_buf)
            if res is None:
                skipped += 1; continue
            res["date"] = ev["dt"].date().isoformat()
            results.append(res)

        if skipped:
            print(f"  {DIM}{skipped} event(s) before 60-day yfinance window — skipped.{RS}")
        if not results:
            print(f"  {Y}No events within yfinance 15m window.{RS}"); continue

        hdr = (f"  {'Date':<12} {'Event':<30} {'Cat'} {'Dir':<5} {'Entry':>10}"
               f" {'SL':>10} {'TP':>10} {'RR':>5} {'Outcome':<12} {'R':>7}")
        print(f"\n{B}{W}{hdr}{RS}")
        print(f"  {'─'*103}")

        wins = losses = nts = 0; total_r = 0.0
        for r in results:
            col = G if r["outcome"] == "WIN" else (R if r["outcome"] == "LOSS" else Y)
            print(f"  {r['date']:<12} {r['event'][:29]:<30} {r['cat']}  "
                  f"{r['triggered']:<5} {r['entry']:>10,.2f}"
                  f" {r['sl']:>10,.2f} {r['tp']:>10,.2f} {r['rr']:>5.1f}"
                  f" {col}{r['outcome']:<12}{RS} {col}{r['r']:>+7.2f}R{RS}")
            total_r += r["r"]
            if r["outcome"] == "WIN":  wins += 1
            elif r["outcome"] == "LOSS": losses += 1
            else: nts += 1

        n = wins + losses
        wr = wins / max(n, 1) * 100
        rc = G if total_r >= 0 else R
        print(f"\n  {B}Traded: {n}  Win: {G}{wins}{RS}{B}  Loss: {R}{losses}{RS}{B}"
              f"  NT/Open: {nts}  |  WR: {wr:.0f}%"
              f"  |  Total R: {rc}{total_r:+.1f}R{RS}{B}"
              f"  |  Avg R: {rc}{total_r/max(n,1):+.2f}R{RS}")

    print(f"\n{C}{'═'*80}{RS}")


# ── MAIN ──────────────────────────────────────────────────────
def main():
    # ── CLI args ─────────────────────────────────────────────────
    args       = sys.argv[1:]
    start_date = _date(2026, 1, 1)
    end_date   = _date(2026, 5, 25)
    run_news   = "--news"   in args
    run_mkt    = "--market" in args or not run_news  # default = market

    for i, a in enumerate(args):
        if a == "--start" and i + 1 < len(args):
            try: start_date = _date.fromisoformat(args[i + 1])
            except ValueError: pass
        if a == "--end" and i + 1 < len(args):
            try: end_date = _date.fromisoformat(args[i + 1])
            except ValueError: pass

    print(f"\n{C}{'═'*80}{RS}")
    print(f"{B}{C}  Parth's Analysis System — OPTIMIZED BACKTEST ENGINE{RS}")
    print(f"{C}  {datetime.now().strftime('%A, %d %B %Y  —  %H:%M')}{RS}")
    print(f"{C}  Range : {start_date}  →  {end_date}{RS}")
    print(f"{C}{'─'*80}{RS}")
    print(f"{Y}  GOLD : Score ≥95 LONG / 12–25 SHORT | London+NY | Max 3/day | Break-even at 1.5R{RS}")
    print(f"{C}  BTC  : Score ≥90 LONG / 12–40 SHORT | 07–22 UTC | Max 2/day | Break-even at 2.0R{RS}")
    print(f"{C}  Size : Margin 50% equity × 1000 leverage | SL ≤ 10% of price{RS}")
    print(f"{C}  Risk : Max loss 5% equity/trade | DD-adaptive 5%/4%/3% | ATR 0.7–1.8× | Vol >1.3×{RS}")
    print(f"{C}  Safe : 3 losses→4h halt | 8% daily cap | 30% DD→halt{RS}")
    print(f"{C}  Entry: 1H candles (matches live system){RS}")
    print(f"{C}{'═'*80}{RS}")

    if run_mkt:
        assets = {"XAUUSD": "GC=F", "BTC/USD": "BTC-USD"}
        for asset, ticker in assets.items():
            cfg = ASSET_CONFIG[asset]
            print(f"\n{C}{'═'*80}{RS}")
            print(f"{B}{C}  LOADING {asset}  ({ticker}){RS}")
            print(f"{C}{'═'*80}{RS}")

            # Warmup: 400-day daily (Ichimoku), 180-day 1H (EMA200 + 4H resample)
            warmup_d  = start_date - timedelta(days=400)
            warmup_1h = start_date - timedelta(days=180)

            print(f"  {C}Fetching Daily  ({warmup_d} → {end_date})...{RS}")
            df_d = add_indicators(_dl(ticker, warmup_d, end_date, "1d"))

            print(f"  {C}Fetching 1H     ({warmup_1h} → {end_date})...{RS}")
            df_1h_raw = _dl(ticker, warmup_1h, end_date, "1h")

            print(f"  {C}Resampling 4H...{RS}")
            df_4h = add_indicators(resample_4h(df_1h_raw.copy()))
            df_1h = add_indicators(df_1h_raw.copy())

            d_bias  = bias_series(df_d)
            h4_bias = bias_series(df_4h)
            h1_bias = bias_series(df_1h)

            # Entry df: 1H bars from start_date (indicators already computed with warmup)
            df_entry = df_1h[df_1h.index >= pd.Timestamp(start_date)].copy()

            print(f"  {C}Running backtest on {len(df_entry):,} × 1H bars  "
                  f"({df_entry.index[0].date()} → {df_entry.index[-1].date()})...{RS}")

            trades, final_cap, stats = backtest(
                asset, df_entry, d_bias, h4_bias, h1_bias, cfg)
            show_trades(trades, final_cap, asset, stats)

    if run_news:
        run_news_bt(start_date, end_date)

    print(f"\n{C}{'═'*80}{RS}")
    print(f"{B}{C}  RESULT KEY{RS}")
    print(f"{C}{'═'*80}{RS}")
    print(f"  {G}Win (1.5R / 3.0R / x.xR){RS} = Multi-stage trail locked, SL hit at that level")
    print(f"  {W}Break-even               {RS} = SL moved to entry, exited at zero loss")
    print(f"  {C}Candle Exit: Pattern     {RS} = Reversal candle after break-even secured")
    print(f"  {M}Time Exit (x.xR)        {RS} = No break-even after time limit — closed")
    print(f"  {R}Loss                    {RS} = Stopped before break-even stage")
    print(f"  {C}Open                    {RS} = Trade still open at end of backtest period")
    print(f"{C}{'═'*80}{RS}\n")

if __name__ == "__main__":
    main()
