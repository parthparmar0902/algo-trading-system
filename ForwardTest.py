"""
Forward Test Dashboard — 50 trades on XM Demo

python3 ForwardTest.py                              → show progress + trade table
python3 ForwardTest.py --sync                       → auto-detect SL/TP hits via yfinance
python3 ForwardTest.py --close 3 WIN 2380.50        → manually close trade #3
python3 ForwardTest.py --cancel 4                   → manually cancel pending trade #4
python3 ForwardTest.py --open 4                     → upgrade PENDING → OPEN (filled)
"""

import csv, sys
from pathlib import Path
from datetime import datetime, timezone, timedelta

LOG_FILE = Path(__file__).parent / "forward_test.csv"
TARGET   = 50
IST      = timedelta(hours=5, minutes=30)

B  = "\033[1m";  G  = "\033[92m";  R  = "\033[91m";  M  = "\033[95m"
C  = "\033[96m"; Y  = "\033[93m";  W  = "\033[97m"; RS = "\033[0m"

TICKER_MAP = {
    "XAUUSD": "GC=F",
    "GOLD.#": "GC=F",
    "BTC":    "BTC-USD",
    "BTCUSD": "BTC-USD",
    "BTCUSD#":"BTC-USD",
}

def _load():
    if not LOG_FILE.exists():
        return []
    with open(LOG_FILE, newline="") as f:
        return list(csv.DictReader(f))

def _stats(trades):
    closed  = [t for t in trades if t["status"] == "CLOSED"]
    open_   = [t for t in trades if t["status"] == "OPEN"]
    pending = [t for t in trades if t["status"] == "PENDING"]
    wins    = [t for t in closed if t["result"] == "WIN"]
    losses  = [t for t in closed if t["result"] == "LOSS"]
    r_list  = [float(t["r_realized"]) for t in closed if t["r_realized"]]
    avg_w   = sum(r for r in r_list if r > 0) / max(len([r for r in r_list if r > 0]), 1)
    avg_l   = sum(r for r in r_list if r < 0) / max(len([r for r in r_list if r < 0]), 1)
    wr      = len(wins) / max(len(closed), 1) * 100
    return closed, open_, pending, wins, losses, r_list, avg_w, avg_l, wr

def show_dashboard():
    trades = _load()
    if not trades:
        print(f"\n{C}{'═'*76}{RS}")
        print(f"{B}{C}  FORWARD TEST — XM Demo  (0 / {TARGET} trades){RS}")
        print(f"{C}{'═'*76}{RS}")
        print(f"\n  {Y}No trades logged yet. System is live — waiting for first signal.{RS}\n")
        print(f"  Commands:\n"
              f"  {Y}python3 ForwardTest.py --sync{RS}            auto-detect SL/TP hits\n"
              f"  {Y}python3 ForwardTest.py --close 1 WIN 2380{RS} manually close a trade\n")
        return

    closed, open_, pending, wins, losses, r_list, avg_w, avg_l, wr = _stats(trades)
    total = len(closed)
    pct   = total / TARGET * 100
    filled = int(pct / 2)
    bar   = f"[{'█' * filled}{'░' * (50 - filled)}]"

    print(f"\n{C}{'═'*80}{RS}")
    print(f"{B}{C}  FORWARD TEST DASHBOARD — XM Demo{RS}")
    print(f"{C}{'─'*80}{RS}")
    print(f"  Progress : {C}{bar}{RS}  {B}{total}/{TARGET}{RS}  ({pct:.0f}%)")
    print(f"  Closed   : {B}{total}{RS}   Open: {Y}{len(open_)}{RS}   Pending: {M}{len(pending)}{RS}")
    print(f"  Wins     : {G}{len(wins)}{RS}   Losses: {R}{len(losses)}{RS}   Win Rate: {B}{wr:.1f}%{RS}")
    if r_list:
        total_r = sum(r_list)
        col = G if total_r >= 0 else R
        print(f"  Avg Win  : {G}+{avg_w:.2f}R{RS}   Avg Loss: {R}{avg_l:.2f}R{RS}   "
              f"Total R: {col}{total_r:+.2f}R{RS}")
    print(f"{C}{'─'*80}{RS}")

    print(f"\n  {B}{'#':<4} {'Date':<11} {'Src':<7} {'Asset':<8} {'Dir':<5} "
          f"{'Entry':>10} {'SL':>10} {'TP':>10} {'RR':>5}  "
          f"{'Status':<10} {'Result':<8} {'R':>7}{RS}")
    print(f"  {'─'*96}")

    for t in trades:
        col  = (G if t["result"] == "WIN" else R if t["result"] == "LOSS"
                else Y if t["status"] == "OPEN" else M)
        dc   = G if t["direction"] == "BUY" else R
        sc   = (G if t["status"] == "CLOSED" else Y if t["status"] == "OPEN"
                else M if t["status"] == "PENDING" else W)
        r_str = f"{float(t['r_realized']):+.2f}R" if t["r_realized"] else "—"
        rc    = G if t["r_realized"] and float(t["r_realized"]) > 0 else R

        print(f"  {t['trade_no']:<4} {t['date_ist']:<11} {t['source']:<7} {t['asset']:<8} "
              f"{dc}{t['direction']:<4}{RS} "
              f"{float(t['entry']):>10,.2f} {float(t['sl']):>10,.2f} {float(t['tp']):>10,.2f} "
              f"{t['rr']:>5}  "
              f"{sc}{t['status']:<10}{RS} "
              f"{col}{t['result'] or '—':<8}{RS} "
              f"{rc}{r_str:>7}{RS}")

    print(f"\n{C}{'─'*80}{RS}")
    print(f"  {Y}python3 ForwardTest.py --sync{RS}                    auto-detect SL/TP hits")
    print(f"  {Y}python3 ForwardTest.py --close <no> WIN|LOSS <price>{RS}  manually close")
    print(f"  {Y}python3 ForwardTest.py --cancel <no>{RS}             cancel pending order")
    print(f"  {Y}python3 ForwardTest.py --open <no>{RS}               mark pending as filled/open")
    print(f"{C}{'═'*80}{RS}\n")

def cmd_sync():
    """
    For each OPEN or PENDING trade: fetch 5m candles from yfinance since entry.
    PENDING: check if price crossed the entry trigger → upgrade to OPEN.
    OPEN   : check if High/Low crossed TP/SL → auto-close.
    """
    trades = _load()
    active = [t for t in trades if t["status"] in ("OPEN", "PENDING")]

    if not active:
        print(f"\n{Y}  No open or pending trades to sync.{RS}\n")
        show_dashboard()
        return

    try:
        import yfinance as yf
        import pandas as pd
    except ImportError:
        print(f"{R}  yfinance not available — run: pip3 install yfinance{RS}")
        return

    from log_trade import close_trade, activate_pending, cancel_trade

    synced = 0
    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)

    for t in active:
        raw_asset = t["asset"].upper()
        ticker    = TICKER_MAP.get(raw_asset, "GC=F")
        trade_no  = int(t["trade_no"])
        ticket    = int(t.get("ticket", 0))

        try:
            df = yf.download(ticker, period="5d", interval="5m",
                             progress=False, auto_adjust=True)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            if df.index.tz is not None:
                df.index = df.index.tz_convert("UTC").tz_localize(None)

            # Candles since entry
            entry_dt_ist = datetime.strptime(
                f"{t['date_ist']} {t['time_ist']}", "%Y-%m-%d %H:%M")
            entry_dt_utc = entry_dt_ist - timedelta(hours=5, minutes=30)
            df = df[df.index > entry_dt_utc]

            if df.empty:
                print(f"  {Y}Trade #{trade_no}: no candles since entry yet.{RS}")
                continue

            entry = float(t["entry"])
            sl    = float(t["sl"])
            tp    = float(t["tp"])
            dirn  = t["direction"]

            # PENDING: check if trigger price was reached
            if t["status"] == "PENDING":
                triggered = False
                for _, row in df.iterrows():
                    hi = float(row["High"])
                    lo = float(row["Low"])
                    if dirn == "BUY"  and hi >= entry:
                        triggered = True; break
                    if dirn == "SELL" and lo <= entry:
                        triggered = True; break

                if triggered:
                    activate_pending(ticket)
                    print(f"  {G}Trade #{trade_no}: PENDING → OPEN (trigger hit @ {entry}){RS}")
                    synced += 1
                    # Re-check SL/TP on this now-open trade
                    t["status"] = "OPEN"
                else:
                    # If order was placed > 2 hours ago and never triggered → treat as unfilled
                    age_hrs = (now_utc - entry_dt_utc).total_seconds() / 3600
                    if age_hrs > 2:
                        cancel_trade(ticket)
                        print(f"  {M}Trade #{trade_no}: PENDING → CANCELLED (>2h, never triggered){RS}")
                        synced += 1
                    else:
                        print(f"  {Y}Trade #{trade_no}: still PENDING (trigger not reached yet){RS}")
                    continue

            # OPEN: check SL/TP
            for _, row in df.iterrows():
                hi = float(row["High"])
                lo = float(row["Low"])

                if dirn == "BUY":
                    if lo <= sl:
                        close_trade(trade_no, sl, "LOSS", "auto-sync: SL hit")
                        print(f"  {R}Trade #{trade_no}: LOSS — SL hit @ {sl}{RS}")
                        synced += 1; break
                    if hi >= tp:
                        close_trade(trade_no, tp, "WIN", "auto-sync: TP hit")
                        print(f"  {G}Trade #{trade_no}: WIN — TP hit @ {tp}{RS}")
                        synced += 1; break
                else:
                    if hi >= sl:
                        close_trade(trade_no, sl, "LOSS", "auto-sync: SL hit")
                        print(f"  {R}Trade #{trade_no}: LOSS — SL hit @ {sl}{RS}")
                        synced += 1; break
                    if lo <= tp:
                        close_trade(trade_no, tp, "WIN", "auto-sync: TP hit")
                        print(f"  {G}Trade #{trade_no}: WIN — TP hit @ {tp}{RS}")
                        synced += 1; break
            else:
                print(f"  {Y}Trade #{trade_no}: still OPEN — SL/TP not reached yet{RS}")

        except Exception as e:
            print(f"  {R}Trade #{trade_no} sync error: {e}{RS}")

    if synced:
        print(f"\n{G}  Synced {synced} trade(s).{RS}")
    else:
        print(f"\n{Y}  All trades checked — no changes.{RS}")

    show_dashboard()

def cmd_close(trade_no, result, exit_price):
    from log_trade import close_trade
    ok = close_trade(trade_no, exit_price, result.upper())
    if ok:
        print(f"{G}  Trade #{trade_no} → {result.upper()} @ {exit_price}{RS}")
    else:
        print(f"{R}  Trade #{trade_no} not found or already closed.{RS}")
    show_dashboard()

def cmd_cancel(trade_no):
    trades = _load()
    from log_trade import cancel_trade as _ct
    for t in trades:
        if int(t["trade_no"]) == trade_no:
            _ct(int(t.get("ticket", 0)))
            print(f"{M}  Trade #{trade_no} → CANCELLED{RS}")
            show_dashboard()
            return
    print(f"{R}  Trade #{trade_no} not found.{RS}")

def cmd_open(trade_no):
    from log_trade import activate_pending
    trades = _load()
    for t in trades:
        if int(t["trade_no"]) == trade_no:
            ok = activate_pending(int(t.get("ticket", 0)))
            if ok:
                print(f"{G}  Trade #{trade_no} → OPEN{RS}")
            else:
                print(f"{Y}  Trade #{trade_no} already OPEN or not PENDING.{RS}")
            show_dashboard()
            return
    print(f"{R}  Trade #{trade_no} not found.{RS}")

if __name__ == "__main__":
    args = sys.argv[1:]

    if not args:
        show_dashboard()
    elif args[0] == "--sync":
        cmd_sync()
    elif args[0] == "--close" and len(args) == 4:
        cmd_close(int(args[1]), args[2], float(args[3]))
    elif args[0] == "--cancel" and len(args) == 2:
        cmd_cancel(int(args[1]))
    elif args[0] == "--open" and len(args) == 2:
        cmd_open(int(args[1]))
    else:
        print("\nUsage:")
        print(f"  {Y}python3 ForwardTest.py{RS}                              show dashboard")
        print(f"  {Y}python3 ForwardTest.py --sync{RS}                        auto-detect closes")
        print(f"  {Y}python3 ForwardTest.py --close <no> WIN|LOSS <price>{RS}  manual close")
        print(f"  {Y}python3 ForwardTest.py --cancel <no>{RS}                 cancel pending")
        print(f"  {Y}python3 ForwardTest.py --open <no>{RS}                   mark filled/open\n")
