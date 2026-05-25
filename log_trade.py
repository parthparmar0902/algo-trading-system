"""
Institutional Forward-Test Logger — SQLite backend
Shared between Market.py and news_trader.py
"""
import sqlite3, json
from datetime import datetime, timezone, timedelta
from pathlib import Path

DB_FILE = Path(__file__).parent / "forward_test.db"
IST     = timedelta(hours=5, minutes=30)

# ── Schema ─────────────────────────────────────────────────────
_DDL = """
CREATE TABLE IF NOT EXISTS trades (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    trade_no         INTEGER UNIQUE,
    entry_ts         TEXT,
    date_ist         TEXT,
    time_ist         TEXT,
    source           TEXT,          -- Market / News
    asset            TEXT,
    symbol           TEXT,          -- yfinance ticker
    session          TEXT,          -- London / NY / Asia / Off
    direction        TEXT,          -- BUY / SELL
    entry            REAL,
    sl               REAL,
    tp               REAL,
    rr               REAL,
    lots             REAL,
    ticket           INTEGER,
    status           TEXT DEFAULT 'OPEN',  -- OPEN/PENDING/CLOSED/CANCELLED

    -- Decision state frozen at entry
    quant_score      REAL,
    structure_score  REAL,
    vision_score     REAL,
    fusion_score     REAL,
    conviction       TEXT,
    htf              INTEGER,       -- +1 bull / -1 bear / 0 neutral
    d_bias           INTEGER,
    h4_bias          INTEGER,
    h1_bias          INTEGER,
    rsi_at_entry     REAL,
    atr_at_entry     REAL,
    regime           TEXT,          -- TRENDING / RANGING
    volatility_regime TEXT,         -- HIGH / NORMAL / LOW
    event_title      TEXT,          -- news_trader only
    event_category   TEXT,          -- A / B
    ai_analysis      TEXT,          -- full AI reasoning text

    -- Exit
    exit_price       REAL,
    exit_ts          TEXT,
    exit_date_ist    TEXT,
    result           TEXT,          -- WIN / LOSS / CANCELLED

    -- Post-trade metrics (populated by --sync or --diagnose)
    r_realized       REAL,
    mae              REAL,          -- Max Adverse Excursion (pts)
    mfe              REAL,          -- Max Favorable Excursion (pts)
    mae_r            REAL,          -- MAE in R multiples
    mfe_r            REAL,          -- MFE in R multiples

    -- Diagnostics (auto-filled where possible, manual override allowed)
    setup_grade      TEXT,          -- A+ / A / B / C / INVALID
    execution_grade  TEXT,          -- A / B / C / D
    process_quality  TEXT,          -- GOOD / BAD
    failure_type     TEXT,          -- STRUCTURAL/VOLATILITY/LIQUIDITY/TIMING/VISION/FUSION/RISK
    root_cause       TEXT,
    final_verdict    TEXT,          -- GOOD+GOOD / GOOD+BAD / BAD+GOOD / BAD+BAD
    notes            TEXT
);

CREATE TABLE IF NOT EXISTS rejected_setups (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    ts               TEXT,
    date_ist         TEXT,
    time_ist         TEXT,
    source           TEXT,
    asset            TEXT,
    direction        TEXT,
    quant_score      REAL,
    structure_score  REAL,
    vision_score     REAL,
    fusion_score     REAL,
    rejection_reason TEXT,
    would_have_won   INTEGER        -- 1=yes / 0=no / NULL=unknown (filled by --sync)
);
"""

def _conn():
    c = sqlite3.connect(DB_FILE)
    c.row_factory = sqlite3.Row
    c.executescript(_DDL)
    return c

def _next_no():
    with _conn() as c:
        row = c.execute("SELECT MAX(trade_no) FROM trades").fetchone()
        return (row[0] or 0) + 1

def _session_label(utc_now):
    h = utc_now.hour
    if  7 <= h < 16: return "London"
    if 12 <= h < 21: return "NY"
    if  0 <= h <  7: return "Asia"
    return "Off"

def _vol_regime(atr, atr_20_avg):
    if atr_20_avg and atr_20_avg > 0:
        ratio = atr / atr_20_avg
        if ratio > 1.4: return "HIGH"
        if ratio < 0.7: return "LOW"
    return "NORMAL"

TICKER_MAP = {
    "XAUUSD":  "GC=F",
    "GOLD.#":  "GC=F",
    "BTCUSD":  "BTC-USD",
    "BTCUSD#": "BTC-USD",
    "BTC":     "BTC-USD",
    "BTC/USD": "BTC-USD",
}

# ── Public API ─────────────────────────────────────────────────

def log_entry(source, asset, direction, entry, sl, tp, lots, ticket,
              quant_score=None, htf=None, d_bias=None, h4_bias=None,
              h1_bias=None, rsi=None, atr=None, regime=None,
              event_title=None, event_category=None, ai_analysis=None,
              notes=""):
    """
    Log a trade at the moment of execution.
    Call immediately after MT5 confirms the order.
    source = "Market" or "News"
    """
    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
    now_ist = now_utc + IST
    sl_dist = abs(entry - sl)
    tp_dist = abs(entry - tp)
    rr      = round(tp_dist / sl_dist, 2) if sl_dist > 0 else 0
    status  = "PENDING" if source == "News" else "OPEN"
    session = _session_label(now_utc)
    symbol  = TICKER_MAP.get(asset.upper(), asset)

    # Auto-derive regime from quant score
    if regime is None:
        regime = "TRENDING" if (htf or 0) != 0 else "RANGING"

    # Auto-setup grade from quant score + HTF alignment
    setup_grade = None
    if quant_score is not None and htf is not None:
        if htf != 0 and quant_score >= 100:
            setup_grade = "A+"
        elif htf != 0 and quant_score >= 85:
            setup_grade = "A"
        elif htf != 0 and quant_score >= 70:
            setup_grade = "B"
        elif htf != 0:
            setup_grade = "C"
        else:
            setup_grade = "INVALID"

    no = _next_no()
    with _conn() as c:
        c.execute("""
            INSERT INTO trades (
                trade_no, entry_ts, date_ist, time_ist, source, asset, symbol,
                session, direction, entry, sl, tp, rr, lots, ticket, status,
                quant_score, htf, d_bias, h4_bias, h1_bias,
                rsi_at_entry, atr_at_entry, regime,
                event_title, event_category, ai_analysis,
                setup_grade, notes
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (
            no,
            now_utc.isoformat(),
            now_ist.strftime("%Y-%m-%d"),
            now_ist.strftime("%H:%M"),
            source, asset, symbol, session, direction,
            round(entry, 2), round(sl, 2), round(tp, 2), rr, lots, ticket,
            status,
            quant_score, htf, d_bias, h4_bias, h1_bias,
            round(rsi, 2) if rsi else None,
            round(atr, 4) if atr else None,
            regime,
            event_title, event_category, ai_analysis,
            setup_grade, notes,
        ))

    print(f"[FWD #{no}] {source} {direction} {asset}  entry={entry:.2f}  "
          f"sl={sl:.2f}  tp={tp:.2f}  RR 1:{rr}  status={status}")
    return no


def activate_pending(ticket):
    """Upgrade PENDING → OPEN (order was filled)."""
    with _conn() as c:
        rows = c.execute(
            "UPDATE trades SET status='OPEN' WHERE ticket=? AND status='PENDING'",
            (ticket,)
        ).rowcount
    if rows:
        print(f"[FWD] Ticket #{ticket} → OPEN")
    return rows > 0


def cancel_trade(ticket):
    """Mark PENDING → CANCELLED (order was not filled)."""
    now_ist = (datetime.now(timezone.utc) + IST).strftime("%Y-%m-%d %H:%M")
    with _conn() as c:
        rows = c.execute(
            """UPDATE trades SET status='CANCELLED', result='CANCELLED',
               exit_date_ist=?
               WHERE ticket=? AND status='PENDING'""",
            (now_ist, ticket)
        ).rowcount
    if rows:
        print(f"[FWD] Ticket #{ticket} → CANCELLED")
    return rows > 0


def close_trade(trade_no, exit_price, result, mae=None, mfe=None, notes=""):
    """
    Mark an OPEN trade as CLOSED.
    result    : "WIN" or "LOSS"
    mae / mfe : pts, calculated by --sync from yfinance candles
    """
    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
    now_ist = (now_utc + IST).strftime("%Y-%m-%d %H:%M")

    with _conn() as c:
        row = c.execute(
            "SELECT entry, sl, direction, process_quality, quant_score FROM trades "
            "WHERE trade_no=? AND status='OPEN'", (trade_no,)
        ).fetchone()

        if not row:
            return False

        entry   = row["entry"]
        sl      = row["sl"]
        sl_dist = abs(entry - sl)
        if sl_dist > 0:
            r_real = ((exit_price - entry) / sl_dist if row["direction"] == "BUY"
                      else (entry - exit_price) / sl_dist)
        else:
            r_real = 0

        mae_r = round(mae / sl_dist, 2) if (mae is not None and sl_dist > 0) else None
        mfe_r = round(mfe / sl_dist, 2) if (mfe is not None and sl_dist > 0) else None

        # Auto-classify verdict
        process_q = row["process_quality"] or _auto_process_quality(
            row["quant_score"], row["direction"])
        outcome_q = "GOOD" if result.upper() == "WIN" else "BAD"
        verdict   = f"{process_q}+{outcome_q}"

        # Auto failure type for losses
        failure_type = None
        if result.upper() == "LOSS":
            if mae_r is not None and abs(mae_r) < 0.3:
                failure_type = "TIMING"  # barely clipped SL
            elif mfe_r is not None and mfe_r > 0.8:
                failure_type = "RISK"    # went to profit then reversed
            else:
                failure_type = "STRUCTURAL"

        update_fields = dict(
            status="CLOSED",
            exit_price=round(exit_price, 2),
            exit_ts=now_utc.isoformat(),
            exit_date_ist=now_ist,
            result=result.upper(),
            r_realized=round(r_real, 2),
            mae=round(mae, 4) if mae is not None else None,
            mfe=round(mfe, 4) if mfe is not None else None,
            mae_r=mae_r,
            mfe_r=mfe_r,
            process_quality=process_q,
            final_verdict=verdict,
            failure_type=failure_type if failure_type else None,
        )
        if notes:
            update_fields["notes"] = notes

        sets  = ", ".join(f"{k}=?" for k in update_fields)
        vals  = list(update_fields.values()) + [trade_no]
        c.execute(f"UPDATE trades SET {sets} WHERE trade_no=?", vals)

    return True


def log_rejected(source, asset, direction, quant_score=None,
                 structure_score=None, vision_score=None,
                 fusion_score=None, rejection_reason=""):
    """Log a setup that was evaluated but not traded."""
    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
    now_ist = now_utc + IST
    with _conn() as c:
        c.execute("""
            INSERT INTO rejected_setups
            (ts, date_ist, time_ist, source, asset, direction,
             quant_score, structure_score, vision_score, fusion_score,
             rejection_reason)
            VALUES (?,?,?,?,?,?,?,?,?,?,?)
        """, (
            now_utc.isoformat(),
            now_ist.strftime("%Y-%m-%d"),
            now_ist.strftime("%H:%M"),
            source, asset, direction,
            quant_score, structure_score, vision_score, fusion_score,
            rejection_reason,
        ))


def load_all():
    """Return all trades as list of dicts."""
    with _conn() as c:
        rows = c.execute("SELECT * FROM trades ORDER BY trade_no").fetchall()
    return [dict(r) for r in rows]


def load_rejected():
    with _conn() as c:
        rows = c.execute(
            "SELECT * FROM rejected_setups ORDER BY id").fetchall()
    return [dict(r) for r in rows]


def _auto_process_quality(quant_score, direction):
    """Rough heuristic — overrideable manually."""
    if quant_score is None:
        return "UNKNOWN"
    return "GOOD" if quant_score >= 70 else "BAD"
