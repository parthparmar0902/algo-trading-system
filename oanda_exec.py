"""
MT5 Trade Execution Bridge (file-based, no MetaApi)
Python writes signal → MT5 EA reads and executes → Python reads result
"""

import time
import os
from pathlib import Path

# Shared folder between Python and MT5
MT5_FILES = Path(
    os.path.expanduser("~/Library/Application Support/"
    "net.metaquotes.wine.metatrader5/drive_c/users/user/"
    "AppData/Roaming/MetaQuotes/Terminal/Common/Files")
)

SIGNAL_FILE = MT5_FILES / "parth_signal.txt"
RESULT_FILE = MT5_FILES / "parth_result.txt"

# XM Global symbol names (match exactly what's in your MT5 Market Watch)
SYMBOL_MAP = {
    "XAUUSD": "GOLD.#",
    "GC=F":   "GOLD.#",
    "BTC":    "BTCUSD#",
    "BTC-USD":"BTCUSD#",
}

def _mt5_symbol(symbol: str) -> str:
    return SYMBOL_MAP.get(symbol.upper(), symbol)

def send_order(action: str, symbol: str, volume: float,
               sl: float, tp: float, magic: int = 20260523) -> dict:
    """
    Place a trade in MT5 via file bridge.

    action  : "BUY" or "SELL"
    symbol  : "XAUUSD" or "BTC-USD" (auto-mapped to MT5 name)
    volume  : lot size (e.g. 0.01)
    sl      : stop-loss price
    tp      : take-profit price
    magic   : unique ID for this bot's orders

    Returns: {"status": "OK"/"ERROR", "ticket": int, "message": str}
    """
    mt5_sym = _mt5_symbol(symbol)

    # Remove stale result file if exists
    if RESULT_FILE.exists():
        RESULT_FILE.unlink()

    # Write signal
    signal = (
        f"ACTION={action.upper()}\n"
        f"SYMBOL={mt5_sym}\n"
        f"VOLUME={volume}\n"
        f"SL={sl}\n"
        f"TP={tp}\n"
        f"MAGIC={magic}\n"
    )
    SIGNAL_FILE.write_text(signal)
    print(f"[MT5] Signal sent: {action} {mt5_sym} vol={volume} sl={sl} tp={tp}")

    # Wait for EA to process (up to 10 seconds)
    for _ in range(100):
        time.sleep(0.1)
        if RESULT_FILE.exists():
            return _read_result()

    return {"status": "ERROR", "ticket": 0,
            "message": "Timeout — MT5 EA did not respond. Is ParthTradeBridge running?"}

def close_position(symbol: str, magic: int = 20260523) -> dict:
    """Close all open positions for a symbol."""
    mt5_sym = _mt5_symbol(symbol)
    if RESULT_FILE.exists():
        RESULT_FILE.unlink()

    signal = f"ACTION=CLOSE\nSYMBOL={mt5_sym}\nVOLUME=0\nSL=0\nTP=0\nMAGIC={magic}\n"
    SIGNAL_FILE.write_text(signal)
    print(f"[MT5] Close signal sent for {mt5_sym}")

    for _ in range(100):
        time.sleep(0.1)
        if RESULT_FILE.exists():
            return _read_result()

    return {"status": "ERROR", "ticket": 0, "message": "Timeout on close"}

def _read_result() -> dict:
    result = {"status": "ERROR", "ticket": 0, "message": ""}
    for line in RESULT_FILE.read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            if k == "STATUS":  result["status"]  = v
            if k == "TICKET":  result["ticket"]  = int(v) if v.isdigit() else 0
            if k == "MESSAGE": result["message"] = v
    return result


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("MT5 Files folder:", MT5_FILES)
    print("Folder exists:", MT5_FILES.exists())

    print("\nSending test BUY signal for GOLD (0.01 lot)...")
    result = send_order("BUY", "XAUUSD", volume=0.01, sl=4450.0, tp=4570.0)
    print(f"Result: {result}")
