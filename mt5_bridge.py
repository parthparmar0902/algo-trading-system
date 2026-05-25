"""
MT5 → Python Live Data Bridge (Read-Only)
==========================================
Uses ZeroMQ to receive live market data from MT5 running on Windows/Wine.
NO trade execution — data feed only.

SETUP REQUIRED (one-time):
  1. In MT5 → File → Open Data Folder → MQL5 → Experts
  2. Copy DWX_ZeroMQ_Connector_v2_0_1_RCx.ex5 into that Experts folder
  3. In MT5 → Navigator → Expert Advisors → drag EA onto any chart
  4. Allow DLL imports + Auto Trading must be ON
  5. EA connects on ports 32768 / 32769 / 32770

DATA AVAILABLE ONCE CONNECTED:
  - Live bid/ask tick data for Gold (XAUUSD) and BTC (BTCUSD)
  - OHLCV bars on any timeframe you request
  - Real broker spread and volume
"""

import zmq
import json
import threading
import time
from datetime import datetime, timezone

# ─── CONFIG ──────────────────────────────────────────────────────────────────

MT5_HOST     = "localhost"   # change to Wine VM IP if MT5 is in a VM
PUSH_PORT    = 32768         # Python  → MT5  (send commands)
PULL_PORT    = 32769         # MT5     → Python (receive responses)
SUB_PORT     = 32770         # MT5 broadcast of live ticks (subscribe)

SYMBOLS = ["XAUUSD", "BTCUSD"]   # symbols as they appear in your MT5 broker

TIMEFRAME_MAP = {
    "M1": 1, "M5": 5, "M15": 15, "M30": 30,
    "H1": 60, "H4": 240, "D1": 1440,
}

# ─── LIVE DATA STORE (updated by listener thread) ────────────────────────────

live_data = {
    sym: {
        "bid": None, "ask": None, "spread": None,
        "last_update": None,
        "bars": {}        # keyed by timeframe e.g. "H1" → list of OHLCV dicts
    }
    for sym in SYMBOLS
}

_connected = False
_context   = None
_push_sock = None
_pull_sock = None
_sub_sock  = None

# ─── CONNECTION ──────────────────────────────────────────────────────────────

def connect(timeout_sec=10):
    """Open ZeroMQ sockets to MT5. Returns True if successful."""
    global _connected, _context, _push_sock, _pull_sock, _sub_sock

    try:
        _context   = zmq.Context()

        # PUSH — send commands to MT5
        _push_sock = _context.socket(zmq.PUSH)
        _push_sock.setsockopt(zmq.SNDHWM, 1)
        _push_sock.connect(f"tcp://{MT5_HOST}:{PUSH_PORT}")

        # PULL — receive command responses from MT5
        _pull_sock = _context.socket(zmq.PULL)
        _pull_sock.RCVTIMEO = timeout_sec * 1000
        _pull_sock.connect(f"tcp://{MT5_HOST}:{PULL_PORT}")

        # SUB — subscribe to live tick broadcast
        _sub_sock  = _context.socket(zmq.SUB)
        _sub_sock.connect(f"tcp://{MT5_HOST}:{SUB_PORT}")
        for sym in SYMBOLS:
            _sub_sock.setsockopt_string(zmq.SUBSCRIBE, sym)

        _connected = True

        # start listener thread
        t = threading.Thread(target=_tick_listener, daemon=True)
        t.start()

        print(f"[MT5 Bridge] Connected to MT5 on {MT5_HOST}")
        print(f"[MT5 Bridge] Subscribed to: {', '.join(SYMBOLS)}")
        return True

    except Exception as e:
        print(f"[MT5 Bridge] Connection failed: {e}")
        _connected = False
        return False


def disconnect():
    global _connected
    _connected = False
    for sock in [_push_sock, _pull_sock, _sub_sock]:
        if sock:
            sock.close()
    if _context:
        _context.term()
    print("[MT5 Bridge] Disconnected.")

# ─── INTERNAL LISTENER ───────────────────────────────────────────────────────

def _tick_listener():
    """Background thread — listens to SUB socket for live ticks."""
    while _connected:
        try:
            msg = _sub_sock.recv_string(flags=zmq.NOBLOCK)
            # Format: "SYMBOL BID ASK VOLUME TIME"
            parts = msg.split()
            if len(parts) >= 3:
                sym  = parts[0]
                bid  = float(parts[1])
                ask  = float(parts[2])
                if sym in live_data:
                    live_data[sym]["bid"]         = bid
                    live_data[sym]["ask"]         = ask
                    live_data[sym]["spread"]      = round(ask - bid, 5)
                    live_data[sym]["last_update"] = datetime.now(timezone.utc)
        except zmq.Again:
            pass   # no message right now — fine
        except Exception as e:
            if _connected:
                print(f"[MT5 Bridge] Tick listener error: {e}")
        time.sleep(0.01)


def _send_command(cmd: dict) -> dict | None:
    """Send a JSON command to MT5 and wait for response."""
    if not _connected:
        print("[MT5 Bridge] Not connected.")
        return None
    try:
        _push_sock.send_json(cmd)
        response = _pull_sock.recv_json()
        return response
    except zmq.Again:
        print("[MT5 Bridge] No response from MT5 (timeout).")
        return None
    except Exception as e:
        print(f"[MT5 Bridge] Command error: {e}")
        return None

# ─── PUBLIC API ──────────────────────────────────────────────────────────────

def get_live_price(symbol: str) -> dict | None:
    """
    Return latest bid/ask/spread for a symbol from live tick stream.

    Example return:
        {"bid": 3320.45, "ask": 3320.65, "spread": 0.20, "last_update": datetime}
    Returns None if no tick received yet.
    """
    sym = symbol.upper()
    if sym not in live_data or live_data[sym]["bid"] is None:
        return None
    d = live_data[sym]
    return {
        "bid":         d["bid"],
        "ask":         d["ask"],
        "spread":      d["spread"],
        "last_update": d["last_update"],
    }


def get_bars(symbol: str, timeframe: str = "H1", count: int = 100) -> list[dict] | None:
    """
    Request OHLCV bars from MT5.

    Args:
        symbol    — e.g. "XAUUSD"
        timeframe — "M1","M5","M15","M30","H1","H4","D1"
        count     — number of bars (max ~5000)

    Returns list of dicts: [{"time":..,"open":..,"high":..,"low":..,"close":..,"volume":..}, ...]
    Returns None if request fails.
    """
    tf_code = TIMEFRAME_MAP.get(timeframe.upper())
    if tf_code is None:
        print(f"[MT5 Bridge] Unknown timeframe: {timeframe}")
        return None

    cmd = {
        "action":    "GET_HISTORICAL_DATA",
        "symbol":    symbol.upper(),
        "timeframe": tf_code,
        "count":     count,
    }
    resp = _send_command(cmd)
    if resp and "data" in resp:
        bars = resp["data"]
        # cache locally
        live_data[symbol.upper()]["bars"][timeframe.upper()] = bars
        return bars
    return None


def get_account_info() -> dict | None:
    """
    Request basic account info from MT5 (balance, equity, currency).
    Read-only — does not place or modify trades.
    """
    resp = _send_command({"action": "GET_ACCOUNT_INFO"})
    return resp


def subscribe_symbol(symbol: str):
    """Add a new symbol to the live tick subscription."""
    sym = symbol.upper()
    if sym not in live_data:
        live_data[sym] = {"bid": None, "ask": None, "spread": None,
                           "last_update": None, "bars": {}}
    _sub_sock.setsockopt_string(zmq.SUBSCRIBE, sym)
    print(f"[MT5 Bridge] Subscribed to {sym}")

# ─── STATUS / DIAGNOSTICS ────────────────────────────────────────────────────

def status() -> dict:
    """Return connection status and latest prices for all symbols."""
    return {
        "connected": _connected,
        "host":      MT5_HOST,
        "symbols": {
            sym: {
                "bid":         live_data[sym]["bid"],
                "ask":         live_data[sym]["ask"],
                "spread":      live_data[sym]["spread"],
                "last_update": str(live_data[sym]["last_update"]) if live_data[sym]["last_update"] else None,
            }
            for sym in SYMBOLS
        }
    }


def wait_for_tick(symbol: str, timeout_sec: int = 30) -> bool:
    """Block until at least one tick arrives for the symbol (or timeout)."""
    sym   = symbol.upper()
    start = time.time()
    while time.time() - start < timeout_sec:
        if live_data.get(sym, {}).get("bid") is not None:
            return True
        time.sleep(0.1)
    return False

# ─── DEMO / TEST ─────────────────────────────────────────────────────────────

def _demo_mode():
    """
    Run without real MT5 to confirm the bridge script is working.
    Simulates live prices so you can test the rest of your system.
    """
    import random
    print("\n[MT5 Bridge] *** DEMO MODE — no real MT5 connection ***")
    print("[MT5 Bridge] Simulating live prices for XAUUSD and BTCUSD\n")

    base = {"XAUUSD": 3320.0, "BTCUSD": 107500.0}

    for _ in range(10):
        for sym, price in base.items():
            spread = 0.25 if sym == "XAUUSD" else 5.0
            bid = round(price + random.uniform(-2, 2), 2)
            ask = round(bid + spread, 2)
            live_data[sym]["bid"]         = bid
            live_data[sym]["ask"]         = ask
            live_data[sym]["spread"]      = spread
            live_data[sym]["last_update"] = datetime.now(timezone.utc)

        for sym in SYMBOLS:
            p = live_data[sym]
            print(f"  {sym:<10}  Bid: {p['bid']:>10.2f}  Ask: {p['ask']:>10.2f}  "
                  f"Spread: {p['spread']:.2f}  @ {p['last_update'].strftime('%H:%M:%S')} UTC")
        print()
        time.sleep(1)


# ─── MAIN ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    demo = "--demo" in sys.argv

    if demo:
        _demo_mode()
        sys.exit(0)

    print("=" * 60)
    print("  MT5 → Python Live Data Bridge")
    print("  Instruments: XAUUSD (Gold)  |  BTCUSD (Bitcoin)")
    print("  Mode: Read-Only  (no trade execution)")
    print("=" * 60)

    ok = connect(timeout_sec=10)
    if not ok:
        print("\n[MT5 Bridge] Could not connect.")
        print("  → Make sure MT5 is open with the DWX Connect EA running.")
        print("  → Or run:  python3 mt5_bridge.py --demo   to test without MT5.")
        sys.exit(1)

    print("\nWaiting for first ticks...\n")
    for sym in SYMBOLS:
        got = wait_for_tick(sym, timeout_sec=15)
        if got:
            p = get_live_price(sym)
            print(f"  {sym:<10}  Bid: {p['bid']:>10.2f}  Ask: {p['ask']:>10.2f}  "
                  f"Spread: {p['spread']:.4f}")
        else:
            print(f"  {sym:<10}  No tick received (symbol may not be in MT5 Market Watch)")

    print("\n[MT5 Bridge] Requesting 100 H1 bars for XAUUSD...")
    bars = get_bars("XAUUSD", "H1", 100)
    if bars:
        latest = bars[-1]
        print(f"  Last H1 bar → O:{latest['open']}  H:{latest['high']}  "
              f"L:{latest['low']}  C:{latest['close']}  Vol:{latest['volume']}")
    else:
        print("  No bar data received.")

    print("\n[MT5 Bridge] Running live ticker (Ctrl+C to stop)...\n")
    try:
        while True:
            for sym in SYMBOLS:
                p = get_live_price(sym)
                if p:
                    print(f"  {sym:<10}  Bid: {p['bid']:>10.2f}  Ask: {p['ask']:>10.2f}  "
                          f"@ {p['last_update'].strftime('%H:%M:%S')} UTC", end="\r")
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n\n[MT5 Bridge] Stopped by user.")
        disconnect()
