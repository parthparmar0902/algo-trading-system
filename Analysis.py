import yfinance as yf
import pandas as pd
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")


def fetch_data(ticker="BTC-USD", period="3mo", interval="1h"):
    df = yf.download(ticker, period=period, interval=interval, auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [c.lower() for c in df.columns]
    df.dropna(inplace=True)
    return df


def add_ichimoku(df):
    df["tenkan"] = (df["high"].rolling(9).max() + df["low"].rolling(9).min()) / 2
    df["kijun"] = (df["high"].rolling(26).max() + df["low"].rolling(26).min()) / 2
    df["senkou_a"] = ((df["tenkan"] + df["kijun"]) / 2).shift(26)
    df["senkou_b"] = ((df["high"].rolling(52).max() + df["low"].rolling(52).min()) / 2).shift(26)
    df["chikou"] = df["close"].shift(-26)
    return df


def add_indicators(df):
    df["ema20"]  = df["close"].ewm(span=20, adjust=False).mean()
    df["ema50"]  = df["close"].ewm(span=50, adjust=False).mean()
    df["ema200"] = df["close"].ewm(span=200, adjust=False).mean()

    delta = df["close"].diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi"] = 100 - (100 / (1 + gain / loss))

    ema12 = df["close"].ewm(span=12, adjust=False).mean()
    ema26 = df["close"].ewm(span=26, adjust=False).mean()
    df["macd"]        = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"]   = df["macd"] - df["macd_signal"]

    return df


def detect_patterns(df):
    labels = []
    for i in range(2, len(df)):
        o,  h,  l,  c  = df["open"].iloc[i],   df["high"].iloc[i],   df["low"].iloc[i],   df["close"].iloc[i]
        po, ph, pl, pc = df["open"].iloc[i-1],  df["high"].iloc[i-1], df["low"].iloc[i-1], df["close"].iloc[i-1]
        ppo, ppc       = df["open"].iloc[i-2],  df["close"].iloc[i-2]

        body        = abs(c - o)
        total_range = h - l if h != l else 0.0001
        upper_wick  = h - max(o, c)
        lower_wick  = min(o, c) - l
        prev_body   = abs(pc - po)

        name = None

        # Doji
        if body / total_range < 0.1:
            name = "Doji  ☯  (Indecision — watch for reversal)"

        # Hammer  (bullish — needs prior downtrend context)
        elif lower_wick >= 2 * body and upper_wick <= body * 0.5 and pc < po:
            name = "Hammer  🔨  (Bullish reversal signal)"

        # Inverted Hammer / Shooting Star
        elif upper_wick >= 2 * body and lower_wick <= body * 0.5 and pc < po:
            name = "Inverted Hammer  (Potential bullish reversal)"
        elif upper_wick >= 2 * body and lower_wick <= body * 0.5 and pc > po:
            name = "Shooting Star  ⭐  (Bearish reversal signal)"

        # Hanging Man (looks like Hammer but in uptrend)
        elif lower_wick >= 2 * body and upper_wick <= body * 0.5 and pc > po:
            name = "Hanging Man  ⚠️  (Bearish warning in uptrend)"

        # Bullish Engulfing
        elif pc < po and c > o and o <= pc and c >= po:
            name = "Bullish Engulfing  💚  (Strong bullish signal)"

        # Bearish Engulfing
        elif pc > po and c < o and o >= pc and c <= po:
            name = "Bearish Engulfing  🔴  (Strong bearish signal)"

        # Bullish Harami
        elif pc < po and c > o and o > pc and c < po and body < prev_body * 0.6:
            name = "Bullish Harami  (Slowing bearish momentum)"

        # Bearish Harami
        elif pc > po and c < o and o < pc and c > po and body < prev_body * 0.6:
            name = "Bearish Harami  (Slowing bullish momentum)"

        # Morning Star (3-candle bullish reversal)
        elif (ppc < ppo                          # first: bearish
              and abs(pc - po) < prev_body * 0.5  # second: small body (star)
              and c > o                            # third: bullish
              and c > (ppo + ppc) / 2):            # closes into first candle
            name = "Morning Star  🌅  (Strong bullish reversal — 3-candle)"

        # Evening Star (3-candle bearish reversal)
        elif (ppc > ppo                           # first: bullish
              and abs(pc - po) < prev_body * 0.5   # second: small body (star)
              and c < o                             # third: bearish
              and c < (ppo + ppc) / 2):             # closes into first candle
            name = "Evening Star  🌆  (Strong bearish reversal — 3-candle)"

        # Marubozu
        elif body / total_range > 0.92 and c > o:
            name = "Bullish Marubozu  💪  (Very strong buyers, no wicks)"
        elif body / total_range > 0.92 and c < o:
            name = "Bearish Marubozu  💪  (Very strong sellers, no wicks)"

        labels.append((df.index[i], name))

    return labels


def print_summary(df, patterns):
    latest = df.iloc[-1]
    price  = float(latest["close"])

    print("\n" + "=" * 62)
    print(f"   📊  BTC/USD (Bitcoin) — Japanese Candle & Technical Analysis")
    print(f"   🕐  {datetime.now().strftime('%Y-%m-%d  %H:%M')}   |   Price: ${price:,.2f}")
    print("=" * 62)

    # ---------- EMA Trend ----------
    e20, e50, e200 = float(latest["ema20"]), float(latest["ema50"]), float(latest["ema200"])
    if price > e20 > e50 > e200:
        trend_label, trend_score = "STRONG BULLISH  ✅  (Price > EMA20 > EMA50 > EMA200)", 2
    elif price > e50 and price > e200:
        trend_label, trend_score = "BULLISH  (Above EMA50 & EMA200)", 1
    elif price < e20 < e50 < e200:
        trend_label, trend_score = "STRONG BEARISH  ❌  (Price < EMA20 < EMA50 < EMA200)", -2
    elif price < e50 and price < e200:
        trend_label, trend_score = "BEARISH  (Below EMA50 & EMA200)", -1
    else:
        trend_label, trend_score = "RANGING / MIXED  (conflicting EMAs)", 0

    print(f"\n  EMA Trend:    {trend_label}")
    print(f"               EMA20=${e20:,.2f}  EMA50=${e50:,.2f}  EMA200=${e200:,.2f}")

    # ---------- Ichimoku ----------
    sa, sb = float(latest["senkou_a"]), float(latest["senkou_b"])
    cloud_top, cloud_bot = max(sa, sb), min(sa, sb)
    tk = float(latest["tenkan"])
    kj = float(latest["kijun"])

    if price > cloud_top:
        cloud_label, cloud_score = "ABOVE CLOUD  ☁✅  (Bullish)", 1
    elif price < cloud_bot:
        cloud_label, cloud_score = "BELOW CLOUD  ☁❌  (Bearish)", -1
    else:
        cloud_label, cloud_score = "INSIDE CLOUD  (Uncertain — wait for breakout)", 0

    tk_label, tk_score = ("Tenkan > Kijun  ✅ (Bullish momentum)", 1) if tk > kj else ("Tenkan < Kijun  ❌ (Bearish momentum)", -1)

    print(f"\n  Ichimoku:     {cloud_label}")
    print(f"               {tk_label}")
    print(f"               Tenkan=${tk:,.2f}  Kijun=${kj:,.2f}")
    print(f"               Cloud Top=${cloud_top:,.2f}  Cloud Bot=${cloud_bot:,.2f}")

    # ---------- RSI ----------
    rsi = float(latest["rsi"])
    if rsi > 70:
        rsi_label, rsi_score = f"OVERBOUGHT ({rsi:.1f})  ⚠️  — avoid new longs", -1
    elif rsi < 30:
        rsi_label, rsi_score = f"OVERSOLD ({rsi:.1f})  ⚠️  — watch for bounce", 1
    elif rsi > 55:
        rsi_label, rsi_score = f"Bullish zone ({rsi:.1f})  ✅", 1
    elif rsi < 45:
        rsi_label, rsi_score = f"Bearish zone ({rsi:.1f})  ❌", -1
    else:
        rsi_label, rsi_score = f"Neutral ({rsi:.1f})", 0

    print(f"\n  RSI (14):     {rsi_label}")

    # ---------- MACD ----------
    macd, sig, hist = float(latest["macd"]), float(latest["macd_signal"]), float(latest["macd_hist"])
    if macd > sig and hist > 0:
        macd_label, macd_score = "BULLISH crossover  ✅  (momentum rising)", 1
    elif macd < sig and hist < 0:
        macd_label, macd_score = "BEARISH crossover  ❌  (momentum falling)", -1
    else:
        macd_label, macd_score = "Neutral / transitioning", 0

    print(f"  MACD:         {macd_label}")
    print(f"               MACD={macd:.2f}  Signal={sig:.2f}  Hist={hist:.2f}")

    # ---------- Candlestick Patterns ----------
    recent = [(ts, p) for ts, p in patterns[-30:] if p is not None]
    print(f"\n  {'─'*56}")
    print(f"  CANDLESTICK PATTERNS  (last 30 bars)")
    print(f"  {'─'*56}")
    if recent:
        for ts, p in recent[-5:]:
            ts_str = ts.strftime("%b %d  %H:%M") if hasattr(ts, "strftime") else str(ts)
            print(f"    {ts_str}  →  {p}")
    else:
        print("    No significant patterns detected in last 30 bars.")

    # ---------- Overall Bias ----------
    total_score = trend_score + cloud_score + tk_score + rsi_score + macd_score
    max_score   = 6  # theoretical maximum

    print(f"\n  {'─'*56}")
    print(f"  OVERALL BIAS  (score {total_score:+d} out of max ±{max_score})")
    print(f"  {'─'*56}")
    if total_score >= 4:
        bias = "STRONGLY BULLISH  🟢🟢  — multiple systems aligned long"
    elif total_score >= 2:
        bias = "BULLISH  🟢  — lean long, confirm entry with candle signal"
    elif total_score == 1:
        bias = "SLIGHTLY BULLISH  🟡  — wait for stronger confirmation"
    elif total_score == 0:
        bias = "NEUTRAL  ⚪  — no clear edge, stay out"
    elif total_score == -1:
        bias = "SLIGHTLY BEARISH  🟡  — wait for stronger confirmation"
    elif total_score >= -3:
        bias = "BEARISH  🔴  — lean short, confirm entry with candle signal"
    else:
        bias = "STRONGLY BEARISH  🔴🔴  — multiple systems aligned short"

    print(f"  {bias}")
    print("\n" + "=" * 62 + "\n")


if __name__ == "__main__":
    print("Fetching BTC/USD data from Yahoo Finance (free, ~15 min delay)...")

    df = fetch_data("BTC-USD", period="3mo", interval="1h")

    if df.empty:
        print("ERROR: No data received. Check your internet connection.")
        exit(1)

    print(f"  Loaded {len(df)} hourly candles  ({df.index[0].date()} → {df.index[-1].date()})")

    df = add_ichimoku(df)
    df = add_indicators(df)
    patterns = detect_patterns(df)

    print_summary(df, patterns)
