"""
data_feed.py — Live Market Data Fetcher
Fetches OHLCV + volume for XAUUSD (Gold), BTC, ETH, SOL
No API key required.

Sources:
  - Gold  : Yahoo Finance via yfinance (symbol: GC=F)
  - Crypto: Binance public API (no key needed)
"""

import yfinance as yf
import requests
import pandas as pd
from datetime import datetime


# ─────────────────────────────────────────────
#  GOLD (XAUUSD) — via Yahoo Finance
# ─────────────────────────────────────────────

def get_gold_data(interval="1h", period="5d"):
    """
    Fetch Gold (XAU/USD) OHLCV candles.

    interval options : 1m, 5m, 15m, 30m, 1h, 4h, 1d
    period   options : 1d, 5d, 1mo, 3mo, 6mo, 1y
    """
    ticker = yf.Ticker("GC=F")
    df = ticker.history(interval=interval, period=period)

    if df.empty:
        print("⚠️  No Gold data returned. Market may be closed.")
        return None

    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.index = pd.to_datetime(df.index)
    df.index.name = "Time"
    df.columns = ["open", "high", "low", "close", "volume"]
    print(f"✅ Gold ({interval}) — {len(df)} candles fetched")
    return df


# ─────────────────────────────────────────────
#  CRYPTO (BTC, ETH, SOL) — via Binance Public API
# ─────────────────────────────────────────────

BINANCE_URL = "https://api.binance.com/api/v3/klines"

BINANCE_INTERVALS = {
    "1m": "1m", "5m": "5m", "15m": "15m", "30m": "30m",
    "1h": "1h", "4h": "4h", "1d": "1d"
}

SYMBOLS = {
    "BTC":  "BTCUSDT",
    "ETH":  "ETHUSDT",
    "SOL":  "SOLUSDT",
}


def get_crypto_data(coin="BTC", interval="1h", limit=100):
    """
    Fetch crypto OHLCV candles from Binance.

    coin     : "BTC", "ETH", or "SOL"
    interval : "1m", "5m", "15m", "30m", "1h", "4h", "1d"
    limit    : number of candles (max 1000)
    """
    symbol = SYMBOLS.get(coin.upper())
    if not symbol:
        print(f"⚠️  Unknown coin: {coin}. Choose from: BTC, ETH, SOL")
        return None

    params = {
        "symbol":   symbol,
        "interval": BINANCE_INTERVALS.get(interval, "1h"),
        "limit":    limit
    }

    response = requests.get(BINANCE_URL, params=params, timeout=10)

    if response.status_code != 200:
        print(f"⚠️  Binance API error: {response.status_code}")
        return None

    raw = response.json()

    df = pd.DataFrame(raw, columns=[
        "time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "trades",
        "taker_buy_base", "taker_buy_quote", "ignore"
    ])

    df = df[["time", "open", "high", "low", "close", "volume"]].copy()
    df["time"] = pd.to_datetime(df["time"], unit="ms")
    df.set_index("time", inplace=True)
    df = df.astype(float)

    print(f"✅ {coin}/USD ({interval}) — {len(df)} candles fetched")
    return df


# ─────────────────────────────────────────────
#  QUICK SNAPSHOT — Latest price + volume
# ─────────────────────────────────────────────

def snapshot():
    """Print latest price and volume for all instruments."""
    print("\n" + "="*45)
    print(f"  MARKET SNAPSHOT — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*45)

    # Gold
    gold = get_gold_data(interval="1h", period="1d")
    if gold is not None:
        last = gold.iloc[-1]
        print(f"  GOLD  (XAU/USD) | Close: ${last['close']:,.2f} | Vol: {last['volume']:,.0f}")

    # Crypto
    for coin in ["BTC", "ETH", "SOL"]:
        df = get_crypto_data(coin=coin, interval="1h", limit=2)
        if df is not None:
            last = df.iloc[-1]
            print(f"  {coin:<5} (USD)    | Close: ${last['close']:,.2f} | Vol: {last['volume']:,.2f}")

    print("="*45 + "\n")


# ─────────────────────────────────────────────
#  RUN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    snapshot()

    print("\n--- Gold 1H candles (last 5) ---")
    gold_df = get_gold_data(interval="1h", period="5d")
    if gold_df is not None:
        print(gold_df.tail())

    print("\n--- BTC 1H candles (last 5) ---")
    btc_df = get_crypto_data(coin="BTC", interval="1h", limit=5)
    if btc_df is not None:
        print(btc_df)
