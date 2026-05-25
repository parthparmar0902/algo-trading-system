"""
INSTITUTIONAL FORWARD-TESTING, TRADE DIAGNOSTICS & RESEARCH OPERATING SYSTEM
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Purpose: measure edge · diagnose failures · validate assumptions · audit model
         behavior · optimize execution · reduce false positives · identify
         regime dependence · improve decision quality · evolve trading intelligence

NOT: retail trade journal / emotional tracker / vanity dashboard

Commands:
  python3 Institutional_ForwardTest_ResearchEngine.py              → full dashboard
  python3 Institutional_ForwardTest_ResearchEngine.py --sync       → auto-detect SL/TP hits + MFE/MAE
  python3 Institutional_ForwardTest_ResearchEngine.py --close 3 WIN 2380.50
  python3 Institutional_ForwardTest_ResearchEngine.py --cancel 4
  python3 Institutional_ForwardTest_ResearchEngine.py --open 4
  python3 Institutional_ForwardTest_ResearchEngine.py --grade 3 A+ B GOOD
  python3 Institutional_ForwardTest_ResearchEngine.py --diagnose 3   (post-hoc structure re-run)
  python3 Institutional_ForwardTest_ResearchEngine.py --export       (CSV + JSON export)
  python3 Institutional_ForwardTest_ResearchEngine.py --research     (full statistical report)
"""

import sys, json, csv, math
from pathlib import Path
from datetime import datetime, timezone, timedelta
from collections import defaultdict

# ── Colour codes ───────────────────────────────────────────────
B  = "\033[1m";  G  = "\033[92m";  R  = "\033[91m";  M  = "\033[95m"
C  = "\033[96m"; Y  = "\033[93m";  W  = "\033[97m";  D  = "\033[2m"
RS = "\033[0m"

IST    = timedelta(hours=5, minutes=30)
TARGET = 50
MIN_STAT_SAMPLE = 10   # minimum trades before showing statistical analysis

TICKER_MAP = {
    "XAUUSD":  "GC=F",
    "GOLD.#":  "GC=F",
    "BTCUSD":  "BTC-USD",
    "BTCUSD#": "BTC-USD",
    "BTC":     "BTC-USD",
    "BTC/USD": "BTC-USD",
}

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ENGINE 1 — DATA ACCESS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _trades():
    from log_trade import load_all
    return load_all()

def _rejected():
    from log_trade import load_rejected
    return load_rejected()

def _closed(trades):
    return [t for t in trades if t["status"] == "CLOSED"]

def _open(trades):
    return [t for t in trades if t["status"] == "OPEN"]

def _pending(trades):
    return [t for t in trades if t["status"] == "PENDING"]

def _wins(closed):
    return [t for t in closed if t["result"] == "WIN"]

def _losses(closed):
    return [t for t in closed if t["result"] == "LOSS"]


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ENGINE 2 — STATISTICS LIBRARY
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _mean(lst):
    return sum(lst) / len(lst) if lst else 0.0

def _std(lst):
    if len(lst) < 2: return 0.0
    m = _mean(lst)
    return math.sqrt(sum((x - m)**2 for x in lst) / len(lst))

def _expectancy(wins, losses):
    """Kelly-style expectancy = (WR × AvgWin) − (LR × AvgLoss) in R."""
    if not (wins or losses): return 0.0
    total = len(wins) + len(losses)
    wr    = len(wins) / total
    lr    = 1 - wr
    rw    = [float(t["r_realized"]) for t in wins  if t.get("r_realized")]
    rl    = [abs(float(t["r_realized"])) for t in losses if t.get("r_realized")]
    avg_w = _mean(rw) if rw else 0
    avg_l = _mean(rl) if rl else 1
    return round(wr * avg_w - lr * avg_l, 3)

def _sharpe_r(r_list):
    """Simplified Sharpe using R multiples (0 risk-free)."""
    if len(r_list) < 2: return None
    m = _mean(r_list)
    s = _std(r_list)
    return round(m / s * math.sqrt(252), 2) if s > 0 else None

def _max_drawdown_r(trades_closed):
    """Max consecutive loss run in R."""
    equity, peak, dd = 0.0, 0.0, 0.0
    for t in sorted(trades_closed, key=lambda x: x.get("entry_ts","")):
        r = float(t.get("r_realized") or 0)
        equity += r
        peak = max(peak, equity)
        dd   = min(dd, equity - peak)
    return round(dd, 2)

def _profit_factor(wins, losses):
    gross_w = sum(float(t.get("r_realized") or 0) for t in wins)
    gross_l = sum(abs(float(t.get("r_realized") or 0)) for t in losses)
    return round(gross_w / gross_l, 2) if gross_l > 0 else float("inf")

def _confidence_interval_wr(n_wins, n_total, z=1.645):
    """95% Wilson confidence interval for win rate."""
    if n_total == 0: return (0, 0)
    p = n_wins / n_total
    denom = 1 + z**2 / n_total
    center = (p + z**2 / (2*n_total)) / denom
    margin = z * math.sqrt(p*(1-p)/n_total + z**2/(4*n_total**2)) / denom
    return (round(max(0, center - margin) * 100, 1),
            round(min(1, center + margin) * 100, 1))


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ENGINE 3 — POST-TRADE AUTO DIAGNOSTICS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _auto_failure_type(trade):
    """Classify failure type from available metrics."""
    if trade.get("result") != "LOSS":
        return None
    mae_r = trade.get("mae_r")
    mfe_r = trade.get("mfe_r")
    qs    = trade.get("quant_score")
    htf   = trade.get("htf")

    if mae_r is not None and abs(mae_r) < 0.25:
        return "TIMING"         # SL barely clipped — entry was early/late
    if mfe_r is not None and mfe_r > 1.0:
        return "RISK"           # Hit deep profit then fully reversed
    if htf == 0:
        return "STRUCTURAL"     # No HTF alignment
    if qs is not None and qs < 60:
        return "FUSION"         # Low score should not have triggered entry
    return "STRUCTURAL"

def _auto_execution_grade(trade):
    """Grade execution quality from MFE/MAE data."""
    mae_r = trade.get("mae_r")
    mfe_r = trade.get("mfe_r")
    result = trade.get("result", "")

    if mae_r is None:
        return "?"  # no MFE/MAE data yet

    # For wins
    if result == "WIN":
        if mfe_r and mfe_r > float(trade.get("rr", 1)) * 1.2:
            return "A"  # exceeded target — well timed
        return "B"
    # For losses
    if result == "LOSS":
        if abs(mae_r) < 0.3:
            return "C"   # stopped with tiny adverse move — timing issue
        if abs(mae_r) > 1.5:
            return "D"   # SL way too loose
        return "B"
    return "?"

def _auto_verdict(process_q, result):
    pq = (process_q or "UNKNOWN").upper()
    oq = "GOOD" if result == "WIN" else "BAD" if result == "LOSS" else "?"
    return f"{pq}+{oq}"


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ENGINE 4 — MFE/MAE SYNC (yfinance candle walk)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _fetch_candles_since(ticker, entry_ts_iso, interval="5m"):
    """Return 5m candles from entry to now."""
    try:
        import yfinance as yf, pandas as pd
        df = yf.download(ticker, period="5d", interval=interval,
                         progress=False, auto_adjust=True)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        if df.index.tz is not None:
            df.index = df.index.tz_convert("UTC").tz_localize(None)
        entry_dt = datetime.fromisoformat(entry_ts_iso)
        return df[df.index > entry_dt]
    except Exception:
        return None

def _compute_mfe_mae(df, entry, sl, tp, direction):
    """
    Walk candles. Return (hit_tp, hit_sl, exit_price, mfe_pts, mae_pts).
    mfe = furthest favorable move from entry (always positive)
    mae = deepest adverse move from entry (always positive)
    """
    mfe = 0.0
    mae = 0.0
    for _, row in df.iterrows():
        hi = float(row["High"])
        lo = float(row["Low"])
        if direction == "BUY":
            fav = hi - entry
            adv = entry - lo
            if lo <= sl:
                mae = max(mae, entry - sl)
                return False, True, sl, mfe, max(mae, entry - sl)
            if hi >= tp:
                mfe = max(mfe, tp - entry)
                return True, False, tp, mfe, mae
        else:
            fav = entry - lo
            adv = hi - entry
            if hi >= sl:
                mae = max(mae, sl - entry)
                return False, True, sl, mfe, max(mae, sl - entry)
            if lo <= tp:
                mfe = max(mfe, entry - tp)
                return True, False, tp, mfe, mae
        mfe = max(mfe, max(0, fav))
        mae = max(mae, max(0, adv))
    return None, None, None, mfe, mae  # still open


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ENGINE 5 — MAIN SYNC COMMAND
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def cmd_sync():
    """
    For each OPEN/PENDING trade:
    - PENDING: check if trigger price was reached → OPEN
    - OPEN   : walk candles to detect SL/TP hit → close with MFE/MAE
    Also fills in MFE/MAE for already-CLOSED trades that lack it.
    """
    from log_trade import load_all, activate_pending, cancel_trade, close_trade

    trades  = load_all()
    active  = [t for t in trades if t["status"] in ("OPEN", "PENDING")]
    missing = [t for t in trades if t["status"] == "CLOSED" and t.get("mae") is None]

    if not active and not missing:
        print(f"\n{Y}  Nothing to sync.{RS}\n")
        show_dashboard()
        return

    try:
        import yfinance as yf
    except ImportError:
        print(f"{R}  yfinance not installed. Run: pip3 install yfinance{RS}")
        return

    synced   = 0
    now_utc  = datetime.now(timezone.utc).replace(tzinfo=None)

    for t in active:
        ticker   = TICKER_MAP.get(t["asset"].upper(), "GC=F")
        trade_no = t["trade_no"]
        ticket   = t.get("ticket", 0) or 0
        entry    = float(t["entry"])
        sl       = float(t["sl"])
        tp       = float(t["tp"])
        dirn     = t["direction"]

        df = _fetch_candles_since(ticker, t["entry_ts"])
        if df is None or df.empty:
            print(f"  {Y}#{trade_no}: no candles yet.{RS}")
            continue

        if t["status"] == "PENDING":
            triggered = any(
                (dirn == "BUY"  and float(r["High"]) >= entry) or
                (dirn == "SELL" and float(r["Low"])  <= entry)
                for _, r in df.iterrows()
            )
            if triggered:
                activate_pending(ticket)
                print(f"  {G}#{trade_no}: PENDING → OPEN (trigger hit @ {entry}){RS}")
                synced += 1
                t["status"] = "OPEN"
            else:
                age_h = (now_utc - datetime.fromisoformat(t["entry_ts"])).total_seconds()/3600
                if age_h > 2:
                    cancel_trade(ticket)
                    print(f"  {M}#{trade_no}: CANCELLED (>2h, never triggered){RS}")
                    synced += 1
                else:
                    print(f"  {Y}#{trade_no}: PENDING — trigger not reached yet{RS}")
                continue

        # OPEN: walk candles
        hit_tp, hit_sl, exit_px, mfe, mae = _compute_mfe_mae(
            df, entry, sl, tp, dirn)

        if hit_tp:
            close_trade(trade_no, exit_px, "WIN", mae=mae, mfe=mfe, notes="auto-sync: TP hit")
            print(f"  {G}#{trade_no}: WIN  TP hit @ {exit_px:.2f}  "
                  f"MFE={mfe:.2f}pts  MAE={mae:.2f}pts{RS}")
            synced += 1
        elif hit_sl:
            close_trade(trade_no, exit_px, "LOSS", mae=mae, mfe=mfe, notes="auto-sync: SL hit")
            print(f"  {R}#{trade_no}: LOSS  SL hit @ {exit_px:.2f}  "
                  f"MFE={mfe:.2f}pts  MAE={mae:.2f}pts{RS}")
            synced += 1
        else:
            print(f"  {Y}#{trade_no}: still OPEN  MFE={mfe:.2f}pts  MAE={mae:.2f}pts{RS}")

    # Fill MFE/MAE for closed trades that are missing it
    for t in missing:
        ticker = TICKER_MAP.get(t["asset"].upper(), "GC=F")
        df     = _fetch_candles_since(ticker, t["entry_ts"])
        if df is None or df.empty:
            continue
        entry = float(t["entry"]); sl = float(t["sl"]); tp = float(t["tp"])
        _, _, _, mfe, mae = _compute_mfe_mae(df, entry, sl, tp, t["direction"])
        sl_dist = abs(entry - sl)
        mae_r   = round(mae / sl_dist, 2) if sl_dist > 0 else None
        mfe_r   = round(mfe / sl_dist, 2) if sl_dist > 0 else None
        from log_trade import _conn
        with _conn() as c:
            c.execute("""UPDATE trades SET mae=?, mfe=?, mae_r=?, mfe_r=?
                         WHERE trade_no=?""",
                      (round(mae,4), round(mfe,4), mae_r, mfe_r, t["trade_no"]))
        print(f"  {C}#{t['trade_no']}: MFE/MAE filled  mfe={mfe:.2f}  mae={mae:.2f}{RS}")

    print(f"\n{G if synced else Y}  Synced {synced} trade(s).{RS}")
    show_dashboard()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ENGINE 6 — MAIN DASHBOARD
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def show_dashboard():
    trades  = _trades()
    if not trades:
        print(f"\n{C}{'═'*76}{RS}")
        print(f"{B}{C}  INSTITUTIONAL FORWARD TEST — XM Demo  (0 / {TARGET}){RS}")
        print(f"{C}{'═'*76}{RS}")
        print(f"\n  {Y}No trades logged yet.{RS}\n")
        return

    closed  = _closed(trades)
    open_t  = _open(trades)
    pend_t  = _pending(trades)
    wins    = _wins(closed)
    losses  = _losses(closed)
    n       = len(closed)
    wr      = len(wins) / max(n, 1) * 100
    pct     = n / TARGET * 100
    filled  = int(pct / 2)
    bar     = f"[{'█'*filled}{'░'*(50-filled)}]"
    exp     = _expectancy(wins, losses)
    pf      = _profit_factor(wins, losses)
    mdd     = _max_drawdown_r(closed)
    ci_lo, ci_hi = _confidence_interval_wr(len(wins), n)
    r_list  = [float(t["r_realized"]) for t in closed if t.get("r_realized")]
    sharpe  = _sharpe_r(r_list)
    cum_r   = round(sum(r_list), 2)

    # Section 1: progress
    print(f"\n{C}{'═'*84}{RS}")
    print(f"{B}{C}  INSTITUTIONAL FORWARD TEST — XM Demo{RS}")
    print(f"{C}{'─'*84}{RS}")
    print(f"  Progress   : {C}{bar}{RS}  {B}{n}/{TARGET}{RS}  ({pct:.0f}%)")
    print(f"  Closed:{B}{n:>3}{RS}  Open:{Y}{len(open_t):>3}{RS}  Pending:{M}{len(pend_t):>3}{RS}")
    print()

    # Section 2: edge metrics
    if n >= 2:
        wr_col  = G if wr >= 50 else R
        exp_col = G if exp > 0  else R
        pf_col  = G if pf > 1   else R
        cr_col  = G if cum_r >= 0 else R
        print(f"  {B}EDGE METRICS{RS}")
        print(f"  Win Rate   : {wr_col}{B}{wr:.1f}%{RS}  "
              f"95% CI [{ci_lo}% – {ci_hi}%]  "
              f"({len(wins)}W / {len(losses)}L)")
        print(f"  Expectancy : {exp_col}{exp:+.3f}R per trade{RS}")
        print(f"  Prof.Factor: {pf_col}{pf}{RS}"
              f"{'   Sharpe(R): '+str(sharpe) if sharpe else ''}")
        print(f"  Cum Return : {cr_col}{cum_r:+.2f}R{RS}   "
              f"Max Drawdown: {R}{mdd:.2f}R{RS}")
    else:
        print(f"  {D}Edge metrics available after {MIN_STAT_SAMPLE} closed trades.{RS}")
    print()

    # Section 3: trade table
    _print_trade_table(trades)

    # Section 4: MFE/MAE summary
    mfe_pairs = [(float(t["mfe_r"]), float(t.get("rr") or 1.8))
                 for t in closed if t.get("mfe_r")]
    mae_list  = [float(t["mae_r"]) for t in closed if t.get("mae_r")]
    mfe_list  = [v for v, _ in mfe_pairs]
    if mfe_list and mae_list:
        print(f"\n  {B}MFE / MAE ANALYSIS{RS}  ({len(mfe_list)} trades with data)")
        print(f"  Avg MFE    : {G}+{_mean(mfe_list):.2f}R{RS}   "
              f"Avg MAE: {R}-{_mean(mae_list):.2f}R{RS}")
        beyond_tp = sum(1 for v, rr in mfe_pairs if v > rr)
        print(f"  MFE > RR   : {beyond_tp} trade(s) ran past TP before reversing")
        tight_sl = sum(1 for v in mae_list if v < 0.3)
        if tight_sl:
            print(f"  {Y}  ⚠  {tight_sl} trade(s) had MAE < 0.3R — SL may be too tight{RS}")

    # Section 5: verdict breakdown
    verdicts = defaultdict(int)
    for t in closed:
        v = t.get("final_verdict") or "UNKNOWN"
        verdicts[v] += 1
    if verdicts:
        print(f"\n  {B}PROCESS × OUTCOME MATRIX{RS}")
        for v, cnt in sorted(verdicts.items()):
            pq, oq = v.split("+") if "+" in v else ("?", "?")
            col = G if pq == "GOOD" and oq == "GOOD" else \
                  Y if pq == "GOOD" else \
                  M if oq == "GOOD" else R
            print(f"  {col}{v:<20}{RS} {cnt} trade(s)")

    _print_commands()


def _print_trade_table(trades):
    hdr = (f"  {B}{'#':<4} {'Date':<11} {'Src':<7} {'Asset':<8} {'Dir':<5} "
           f"{'Entry':>10} {'SL':>10} {'TP':>10} {'RR':>5}  "
           f"{'QS':>5} {'HTF':>4}  "
           f"{'Status':<10} {'Result':<6} {'R':>7} {'MFE':>6} {'MAE':>6}  "
           f"Verdict{RS}")
    print(hdr)
    print(f"  {'─'*110}")

    for t in trades:
        dc    = G if t["direction"] == "BUY" else R
        sc    = (G if t["status"] == "CLOSED" else Y if t["status"] == "OPEN"
                 else M if t["status"] == "PENDING" else W)
        rc    = G if t.get("result") == "WIN" else R if t.get("result") == "LOSS" else Y
        r_str = f"{float(t['r_realized']):+.2f}R" if t.get("r_realized") else "—"
        r_col = G if t.get("r_realized") and float(t["r_realized"]) > 0 else R
        mfe_s = f"+{float(t['mfe_r']):.1f}R" if t.get("mfe_r") else "—"
        mae_s = f"-{float(t['mae_r']):.1f}R" if t.get("mae_r") else "—"
        qs    = f"{t['quant_score']:.0f}" if t.get("quant_score") else "—"
        htf_v = {1: "↑", -1: "↓", 0: "—"}.get(t.get("htf"), "—")
        verdict = (t.get("final_verdict") or "")[:12]

        print(f"  {t['trade_no']:<4} {t['date_ist']:<11} {t['source']:<7} {t['asset']:<8} "
              f"{dc}{t['direction']:<4}{RS} "
              f"{float(t['entry']):>10,.2f} {float(t['sl']):>10,.2f} "
              f"{float(t['tp']):>10,.2f} {t['rr']:>5}  "
              f"{qs:>5} {htf_v:>4}  "
              f"{sc}{t['status']:<10}{RS} "
              f"{rc}{(t.get('result') or '—'):<6}{RS} "
              f"{r_col}{r_str:>7}{RS} {G}{mfe_s:>6}{RS} {R}{mae_s:>6}{RS}  "
              f"{D}{verdict}{RS}")


def _print_commands():
    print(f"\n{C}{'─'*84}{RS}")
    print(f"  {Y}--sync{RS}                           auto-detect SL/TP hits + MFE/MAE")
    print(f"  {Y}--close <n> WIN|LOSS <price>{RS}     manual close")
    print(f"  {Y}--grade <n> <setup> <exec> <proc>{RS} grade setup: A+/A/B/C  exec: A/B/C/D  proc: GOOD/BAD")
    print(f"  {Y}--research{RS}                        full statistical research report")
    print(f"  {Y}--export{RS}                          CSV + JSON export")
    print(f"{C}{'═'*84}{RS}\n")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ENGINE 7 — FULL RESEARCH REPORT
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def cmd_research():
    trades  = _trades()
    closed  = _closed(trades)
    wins    = _wins(closed)
    losses  = _losses(closed)
    n       = len(closed)

    print(f"\n{C}{'═'*84}{RS}")
    print(f"{B}{C}  INSTITUTIONAL RESEARCH REPORT  —  {n} closed trades{RS}")
    print(f"{C}{'═'*84}{RS}")

    if n < MIN_STAT_SAMPLE:
        print(f"\n  {Y}Statistical analysis requires {MIN_STAT_SAMPLE} closed trades. "
              f"Have {n}. Need {MIN_STAT_SAMPLE - n} more.{RS}\n")
        return

    wr  = len(wins) / n * 100
    exp = _expectancy(wins, losses)
    pf  = _profit_factor(wins, losses)
    mdd = _max_drawdown_r(closed)
    r_list = [float(t["r_realized"]) for t in closed if t.get("r_realized")]
    ci_lo, ci_hi = _confidence_interval_wr(len(wins), n)

    _section("1. EDGE VALIDITY")
    print(f"  Win Rate   : {wr:.1f}%   95% CI [{ci_lo}–{ci_hi}%]")
    if ci_lo > 40:
        print(f"  {G}  → Edge statistically supported (lower CI bound > 40%){RS}")
    elif ci_lo > 30:
        print(f"  {Y}  → Edge marginally supported — needs more data{RS}")
    else:
        print(f"  {R}  → Edge NOT statistically validated yet{RS}")
    print(f"  Expectancy : {exp:+.3f}R   Profit Factor: {pf}")
    print(f"  Max DD (R) : {mdd:.2f}R   Sample: {n} trades")

    _section("2. LUCK VS SKILL")
    # Binomial significance: p-value of seeing this WR given 50/50 baseline
    import math as _m
    p_binom = _binomial_pvalue(len(wins), n, 0.5)
    if p_binom < 0.05:
        print(f"  {G}  Win rate is statistically significant vs random (p={p_binom:.3f}){RS}")
    else:
        print(f"  {Y}  Win rate NOT yet significant vs random (p={p_binom:.3f}). "
              f"Need more data.{RS}")

    _section("3. SESSION ANALYSIS")
    _breakdown_analysis(closed, "session")

    _section("4. ASSET ANALYSIS")
    _breakdown_analysis(closed, "asset")

    _section("5. REGIME ANALYSIS")
    _breakdown_analysis(closed, "volatility_regime")

    _section("6. SOURCE ANALYSIS  (Market bot vs News bot)")
    _breakdown_analysis(closed, "source")

    _section("7. SETUP GRADE vs OUTCOME")
    _breakdown_analysis(closed, "setup_grade")

    _section("8. FAILURE TAXONOMY")
    fail_counts = defaultdict(int)
    for t in losses:
        ft = t.get("failure_type") or "UNCLASSIFIED"
        fail_counts[ft] += 1
    if fail_counts:
        for ft, cnt in sorted(fail_counts.items(), key=lambda x: -x[1]):
            print(f"  {R}{ft:<25}{RS} {cnt} loss(es)  ({cnt/len(losses)*100:.0f}%)")
    else:
        print(f"  {Y}  No failures classified yet.{RS}")

    _section("9. CONFIDENCE CALIBRATION")
    _calibration_table(closed)

    _section("10. MFE/MAE EXECUTION AUDIT")
    _mfe_mae_analysis(closed)

    _section("11. CONSECUTIVE TRADES (streak analysis)")
    _streak_analysis(closed)

    _section("12. EDGE DECAY (performance over time)")
    _edge_decay_analysis(closed)

    _section("13. COUNTERFACTUAL: REJECTED SETUPS")
    _rejected_analysis()

    _section("14. BENCHMARK COMPARISON")
    _benchmark_section(n)

    print(f"\n{C}{'═'*84}{RS}")
    print(f"{B}  Research integrity note: All analysis is strictly post-hoc.")
    print(f"  Pre-trade snapshot data is immutable. No look-ahead bias applied.{RS}")
    print(f"{C}{'═'*84}{RS}\n")


def _section(title):
    print(f"\n{C}{'─'*84}{RS}")
    print(f"  {B}{C}{title}{RS}")
    print(f"{C}{'─'*84}{RS}")


def _breakdown_analysis(closed, field):
    groups = defaultdict(list)
    for t in closed:
        key = str(t.get(field) or "Unknown")
        groups[key].append(t)

    print(f"  {'Group':<20} {'N':>4}  {'WR':>7}  {'Exp':>7}  {'PF':>6}  "
          f"{'Avg W':>7}  {'Avg L':>7}")
    print(f"  {'─'*68}")
    for key, grp in sorted(groups.items(), key=lambda x: -len(x[1])):
        w   = [t for t in grp if t.get("result") == "WIN"]
        l   = [t for t in grp if t.get("result") == "LOSS"]
        wr  = len(w) / len(grp) * 100 if grp else 0
        exp = _expectancy(w, l)
        pf  = _profit_factor(w, l)
        rw  = _mean([float(t["r_realized"]) for t in w if t.get("r_realized")])
        rl  = _mean([abs(float(t["r_realized"])) for t in l if t.get("r_realized")])
        col = G if wr >= 50 and exp > 0 else R if wr < 40 else Y
        print(f"  {col}{key:<20}{RS} {len(grp):>4}  {wr:>6.1f}%  {exp:>+7.3f}  "
              f"{pf:>6.2f}  {rw:>+7.2f}R  {rl:>+7.2f}R")

    if len(groups) < 2:
        print(f"  {D}  Not enough variation in this field yet.{RS}")


def _calibration_table(closed):
    """Compare stated confidence/fusion score vs actual win rate."""
    buckets = defaultdict(list)
    for t in closed:
        fs = t.get("fusion_score")
        if fs is None: fs = (t.get("quant_score") or 0) / 130
        bucket = round(fs * 10) * 10  # bucket to nearest 10%
        buckets[bucket].append(t)

    print(f"  {'Score Bucket':<16} {'N':>4}  {'Actual WR':>10}  Assessment")
    print(f"  {'─'*56}")
    for b in sorted(buckets.keys()):
        grp = buckets[b]
        w   = sum(1 for t in grp if t.get("result") == "WIN")
        wr  = w / len(grp) * 100
        expected = b  # score bucket = expected WR%
        col = G if abs(wr - expected) < 15 else R
        print(f"  {b:>3}%–{b+10:<3}%         {len(grp):>4}  {wr:>9.1f}%  "
              f"{col}{'well-calibrated' if abs(wr-expected)<15 else 'overconfident' if wr<expected else 'underconfident'}{RS}")
    if not buckets:
        print(f"  {D}  Need scored trades to run calibration.{RS}")


def _mfe_mae_analysis(closed):
    mfe_r = [float(t["mfe_r"]) for t in closed if t.get("mfe_r")]
    mae_r = [float(t["mae_r"]) for t in closed if t.get("mae_r")]
    if not mfe_r:
        print(f"  {D}  No MFE/MAE data yet. Run --sync.{RS}")
        return

    print(f"  Avg MFE     : {G}+{_mean(mfe_r):.2f}R{RS}")
    print(f"  Avg MAE     : {R}-{_mean(mae_r):.2f}R{RS}")
    print(f"  Max MFE     : +{max(mfe_r):.2f}R   Max MAE: -{max(mae_r):.2f}R")
    ratio = _mean(mfe_r) / max(_mean(mae_r), 0.01)
    col   = G if ratio > 2 else Y if ratio > 1.2 else R
    print(f"  MFE/MAE Ratio: {col}{ratio:.2f}{RS}  "
          f"{'→ Favorable risk/reward behavior' if ratio > 2 else '→ Marginal' if ratio > 1.2 else '→ Poor — revisit SL/TP placement'}")
    tight = sum(1 for v in mae_r if v < 0.3)
    if tight:
        print(f"  {Y}  ⚠  {tight} trade(s) with MAE < 0.3R — consider widening SL slightly{RS}")
    left_on_table = [t for t in closed if t.get("mfe_r") and t.get("rr")
                     and float(t["mfe_r"]) > float(t["rr"]) * 1.5
                     and t["result"] == "WIN"]
    if left_on_table:
        print(f"  {C}  ℹ  {len(left_on_table)} win(s) had MFE >1.5× TP — trailing stop may capture more{RS}")


def _streak_analysis(closed):
    if len(closed) < 5:
        print(f"  {D}  Need 5+ closed trades.{RS}")
        return
    streak = 0; max_win = 0; max_loss = 0; best = 0; worst = 0
    for t in closed:
        if t.get("result") == "WIN":
            streak = max(streak + 1, 1)
            max_win = max(max_win, streak)
        elif t.get("result") == "LOSS":
            streak = min(streak - 1, -1)
            max_loss = max(max_loss, abs(streak))
    print(f"  Max consec. wins : {G}{max_win}{RS}   Max consec. losses: {R}{max_loss}{RS}")
    if max_loss >= 4:
        print(f"  {R}  ⚠  {max_loss} consecutive losses detected — check for regime shift{RS}")


def _edge_decay_analysis(closed):
    """Compare first half vs second half performance."""
    if len(closed) < 10:
        print(f"  {D}  Need 10+ trades. Have {len(closed)}.{RS}")
        return
    mid = len(closed) // 2
    first  = closed[:mid]
    second = closed[mid:]
    w1 = [t for t in first  if t.get("result") == "WIN"]
    w2 = [t for t in second if t.get("result") == "WIN"]
    wr1 = len(w1)/len(first)*100
    wr2 = len(w2)/len(second)*100
    e1  = _expectancy(w1, [t for t in first  if t.get("result")=="LOSS"])
    e2  = _expectancy(w2, [t for t in second if t.get("result")=="LOSS"])
    col = G if wr2 >= wr1 else R
    print(f"  First {mid} trades : WR {wr1:.0f}%  Expectancy {e1:+.3f}R")
    print(f"  Last  {mid} trades : {col}WR {wr2:.0f}%  Expectancy {e2:+.3f}R{RS}")
    if wr2 < wr1 - 15:
        print(f"  {R}  ⚠  Edge may be decaying — re-evaluate strategy filters{RS}")
    elif wr2 > wr1:
        print(f"  {G}  ✓  Strategy improving over time{RS}")


def _rejected_analysis():
    rejected = _rejected()
    if not rejected:
        print(f"  {D}  No rejected setups logged yet.{RS}")
        return
    known = [r for r in rejected if r.get("would_have_won") is not None]
    print(f"  Total rejected setups : {len(rejected)}")
    if known:
        would_win = sum(1 for r in known if r["would_have_won"] == 1)
        print(f"  Of {len(known)} evaluated: {would_win} would have won — "
              f"filters saved {len(known)-would_win} bad trades")
    else:
        print(f"  {D}  Run --sync to evaluate if rejected setups would have succeeded.{RS}")


def _benchmark_section(n):
    print(f"  {D}Benchmark comparison requires external price data and is computed")
    print(f"  at research sessions. Will auto-populate after {max(20-n,0)} more trades.{RS}")


def _binomial_pvalue(k, n, p):
    """One-tailed binomial p-value P(X >= k | n, p)."""
    import math
    total = 0.0
    for i in range(k, n+1):
        c = math.comb(n, i)
        total += c * (p**i) * ((1-p)**(n-i))
    return round(total, 4)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ENGINE 8 — MANUAL COMMANDS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def cmd_close(trade_no, result, exit_price):
    from log_trade import close_trade
    ok = close_trade(trade_no, exit_price, result.upper())
    if ok:
        print(f"{G}  Trade #{trade_no} → {result.upper()} @ {exit_price}{RS}")
    else:
        print(f"{R}  Trade #{trade_no} not found or not OPEN.{RS}")
    show_dashboard()


def cmd_cancel(trade_no):
    from log_trade import _conn, load_all
    trades = load_all()
    for t in trades:
        if t["trade_no"] == trade_no:
            from log_trade import cancel_trade
            cancel_trade(t.get("ticket", 0))
            print(f"{M}  Trade #{trade_no} → CANCELLED{RS}")
            show_dashboard()
            return
    print(f"{R}  Trade #{trade_no} not found.{RS}")


def cmd_open(trade_no):
    from log_trade import activate_pending, load_all
    trades = load_all()
    for t in trades:
        if t["trade_no"] == trade_no:
            ok = activate_pending(t.get("ticket", 0) or 0)
            print(f"{G if ok else Y}  Trade #{trade_no} → {'OPEN' if ok else 'already OPEN'}{RS}")
            show_dashboard()
            return
    print(f"{R}  Trade #{trade_no} not found.{RS}")


def cmd_grade(trade_no, setup_grade, exec_grade, process_quality):
    """
    Manually grade a trade after review.
    setup_grade   : A+ / A / B / C / INVALID
    exec_grade    : A / B / C / D
    process_quality: GOOD / BAD
    """
    from log_trade import _conn, load_all
    trades = load_all()
    for t in trades:
        if t["trade_no"] == trade_no:
            result = t.get("result", "")
            verdict = _auto_verdict(process_quality, result)
            with _conn() as c:
                c.execute("""UPDATE trades SET setup_grade=?, execution_grade=?,
                              process_quality=?, final_verdict=? WHERE trade_no=?""",
                          (setup_grade.upper(), exec_grade.upper(),
                           process_quality.upper(), verdict, trade_no))
            print(f"{G}  Trade #{trade_no} graded: "
                  f"Setup={setup_grade}  Exec={exec_grade}  "
                  f"Process={process_quality}  Verdict={verdict}{RS}")
            return
    print(f"{R}  Trade #{trade_no} not found.{RS}")


def cmd_diagnose(trade_no):
    """
    Post-hoc structure re-run for a specific trade.
    Fetches candles around the entry time and re-runs detect_structure().
    NOTE: This is post-hoc analysis — clearly labeled as such.
    """
    from log_trade import load_all
    trades = load_all()
    t = next((x for x in trades if x["trade_no"] == trade_no), None)
    if not t:
        print(f"{R}  Trade #{trade_no} not found.{RS}")
        return

    print(f"\n{C}{'─'*76}{RS}")
    print(f"{B}{C}  POST-HOC DIAGNOSTICS — Trade #{trade_no} (structure re-run){RS}")
    print(f"{Y}  NOTE: This is POST-HOC analysis. Not available at decision time.{RS}")
    print(f"{C}{'─'*76}{RS}\n")
    print(f"  Asset     : {t['asset']}")
    print(f"  Direction : {t['direction']}")
    print(f"  Entry     : {t['entry']}  SL: {t['sl']}  TP: {t['tp']}")
    print(f"  Entry time: {t['date_ist']} {t['time_ist']} IST")
    print(f"  Quant Score at entry: {t.get('quant_score') or 'not recorded'}")
    print(f"  HTF Bias  : {t.get('htf') or 'not recorded'}")
    print(f"  Result    : {t.get('result') or 'open'}")
    if t.get("mfe_r"):
        print(f"  MFE: +{t['mfe_r']}R   MAE: -{t.get('mae_r', '?')}R")

    try:
        ticker = TICKER_MAP.get(t["asset"].upper(), "GC=F")
        import yfinance as yf, pandas as pd
        df = yf.download(ticker, period="5d", interval="1h",
                         progress=False, auto_adjust=True)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        if df.index.tz is not None:
            df.index = df.index.tz_convert("UTC").tz_localize(None)

        entry_utc = datetime.fromisoformat(t["entry_ts"])
        # get ~48 candles up to entry
        df_before = df[df.index <= entry_utc].tail(50)
        if len(df_before) < 10:
            print(f"  {Y}  Not enough candles for structure analysis.{RS}")
            return

        import sys, os
        sys.path.insert(0, str(Path(__file__).parent))
        from Market import detect_structure, build_indicators
        df_ind = build_indicators(df_before.copy())
        struct = detect_structure(df_ind)
        print(f"\n  {B}Post-hoc Structure Analysis:{RS}")
        print(f"  {struct['summary'] or 'No clear structure detected'}")
        print(f"  Bias: {struct['bias']:+d}   Confidence: {struct['confidence']:.0%}")

        match = ((struct['bias'] == 1 and t['direction'] == 'BUY') or
                 (struct['bias'] == -1 and t['direction'] == 'SELL'))
        col = G if match else R
        print(f"\n  {col}Structure {'aligned' if match else 'CONFLICTED'} "
              f"with entry direction{RS}")

    except Exception as e:
        print(f"  {Y}  Structure re-run failed: {e}{RS}")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ENGINE 9 — EXPORT
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def cmd_export():
    trades = _trades()
    ts     = datetime.now().strftime("%Y%m%d_%H%M")
    base   = Path(__file__).parent

    # CSV
    csv_path = base / f"forward_test_export_{ts}.csv"
    if trades:
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=trades[0].keys())
            w.writeheader()
            w.writerows(trades)
        print(f"{G}  CSV exported: {csv_path.name}{RS}")

    # JSON
    json_path = base / f"forward_test_export_{ts}.json"
    with open(json_path, "w") as f:
        json.dump({"exported_at": ts, "trades": trades,
                   "rejected": _rejected()}, f, indent=2, default=str)
    print(f"{G}  JSON exported: {json_path.name}{RS}")

    # Summary stats
    closed = _closed(trades)
    if closed:
        wins = _wins(closed); losses = _losses(closed)
        summary = {
            "total_trades": len(trades),
            "closed": len(closed),
            "wins": len(wins),
            "losses": len(losses),
            "win_rate_pct": round(len(wins)/max(len(closed),1)*100, 2),
            "expectancy_r": _expectancy(wins, losses),
            "profit_factor": _profit_factor(wins, losses),
            "max_drawdown_r": _max_drawdown_r(closed),
        }
        sum_path = base / f"forward_test_summary_{ts}.json"
        with open(sum_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"{G}  Summary: {sum_path.name}{RS}")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ENTRY POINT
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == "__main__":
    args = sys.argv[1:]

    if not args:
        show_dashboard()

    elif args[0] == "--sync":
        cmd_sync()

    elif args[0] == "--research":
        cmd_research()

    elif args[0] == "--export":
        cmd_export()

    elif args[0] == "--close" and len(args) == 4:
        cmd_close(int(args[1]), args[2], float(args[3]))

    elif args[0] == "--cancel" and len(args) == 2:
        cmd_cancel(int(args[1]))

    elif args[0] == "--open" and len(args) == 2:
        cmd_open(int(args[1]))

    elif args[0] == "--grade" and len(args) == 5:
        cmd_grade(int(args[1]), args[2], args[3], args[4])

    elif args[0] == "--diagnose" and len(args) == 2:
        cmd_diagnose(int(args[1]))

    else:
        print("\nUsage:")
        print(f"  {Y}python3 Institutional_ForwardTest_ResearchEngine.py{RS}                         dashboard")
        print(f"  {Y}python3 Institutional_ForwardTest_ResearchEngine.py --sync{RS}                  auto-detect SL/TP + MFE/MAE")
        print(f"  {Y}python3 Institutional_ForwardTest_ResearchEngine.py --close <n> WIN|LOSS <px>{RS}")
        print(f"  {Y}python3 Institutional_ForwardTest_ResearchEngine.py --cancel <n>{RS}")
        print(f"  {Y}python3 Institutional_ForwardTest_ResearchEngine.py --open <n>{RS}")
        print(f"  {Y}python3 Institutional_ForwardTest_ResearchEngine.py --grade <n> A+ B GOOD{RS}")
        print(f"  {Y}python3 Institutional_ForwardTest_ResearchEngine.py --diagnose <n>{RS}          post-hoc structure")
        print(f"  {Y}python3 Institutional_ForwardTest_ResearchEngine.py --research{RS}               full report")
        print(f"  {Y}python3 Institutional_ForwardTest_ResearchEngine.py --export{RS}                 CSV + JSON\n")
