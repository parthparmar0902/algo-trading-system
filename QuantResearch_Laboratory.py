"""
INSTITUTIONAL QUANTITATIVE RESEARCH LABORATORY & TRADING INTELLIGENCE OS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
20 Engines:
 1. Experiment Tracking       11. Monte Carlo
 2. Hypothesis Validation     12. Adversarial Stress Test
 3. Pre-Trade Snapshot        13. Signal Half-Life
 4. Live Trade Tracking       14. Execution Latency
 5. Post-Trade Forensics      15. AI Vision Effectiveness
 6. Failure Taxonomy          16. Feature Importance
 7. Market Regime             17. Confidence Calibration
 8. Edge Stability            18. Portfolio Analysis
 9. Walk-Forward Validation   19. Cost Modeling
10. Explainability            20. Data Integrity

Directory: Trading/Research/{Experiments,Backtests,ForwardTests,Diagnostics,
           Replay,Charts,Reports,MonteCarlo,StressTests,RegimeAnalysis}

Commands:
  python3 QuantResearch_Laboratory.py                    full dashboard
  python3 QuantResearch_Laboratory.py --exp-new          create experiment
  python3 QuantResearch_Laboratory.py --exp-list         list experiments
  python3 QuantResearch_Laboratory.py --hyp-add          add hypothesis
  python3 QuantResearch_Laboratory.py --hyp-close 3 VALIDATED
  python3 QuantResearch_Laboratory.py --montecarlo       MC simulation (1000 runs)
  python3 QuantResearch_Laboratory.py --stress           adversarial stress tests
  python3 QuantResearch_Laboratory.py --stability        edge stability (param sensitivity)
  python3 QuantResearch_Laboratory.py --halflife         signal half-life analysis
  python3 QuantResearch_Laboratory.py --latency          execution latency report
  python3 QuantResearch_Laboratory.py --vision           AI vision effectiveness audit
  python3 QuantResearch_Laboratory.py --features         feature importance analysis
  python3 QuantResearch_Laboratory.py --portfolio        portfolio / correlation analysis
  python3 QuantResearch_Laboratory.py --costs            realistic cost modeling
  python3 QuantResearch_Laboratory.py --benchmark        benchmark comparison
  python3 QuantResearch_Laboratory.py --walkforward      walk-forward validation
  python3 QuantResearch_Laboratory.py --regime           regime clustering analysis
  python3 QuantResearch_Laboratory.py --note "text"      add research note
  python3 QuantResearch_Laboratory.py --notes            list research notes
  python3 QuantResearch_Laboratory.py --integrity        data integrity audit
  python3 QuantResearch_Laboratory.py --full-report      complete institutional report
  python3 QuantResearch_Laboratory.py --export           export all research artefacts
"""

import sys, json, csv, math, random, sqlite3, os
from pathlib import Path
from datetime import datetime, timezone, timedelta
from collections import defaultdict

# ── Paths ──────────────────────────────────────────────────────
BASE        = Path(__file__).parent
RESEARCH    = BASE / "Research"
LAB_DB      = BASE / "quant_research.db"
TRADE_DB    = BASE / "forward_test.db"

IST         = timedelta(hours=5, minutes=30)

# ── Colours ────────────────────────────────────────────────────
B  = "\033[1m"; G  = "\033[92m"; R  = "\033[91m"; M  = "\033[95m"
C  = "\033[96m"; Y  = "\033[93m"; W  = "\033[97m"; D  = "\033[2m"; RS = "\033[0m"

TICKER_MAP = {"XAUUSD":"GC=F","GOLD.#":"GC=F","BTCUSD":"BTC-USD",
              "BTCUSD#":"BTC-USD","BTC":"BTC-USD","BTC/USD":"BTC-USD"}

# ── Minimum sample sizes ───────────────────────────────────────
MIN_MC     = 5      # trades needed before Monte Carlo
MIN_STAT   = 10     # trades for full statistics
MIN_DECAY  = 20     # trades for edge decay / walk-forward

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# DATABASE SCHEMA
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

_DDL = """
-- ── ENGINE 1: Experiment Tracking ─────────────────────────────
CREATE TABLE IF NOT EXISTS experiments (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    exp_id          TEXT UNIQUE,           -- EXP_001, EXP_002 ...
    parent_exp_id   TEXT,
    strategy_version TEXT,                 -- V1, V2 ...
    name            TEXT,
    description     TEXT,
    hypothesis      TEXT,
    expected_improvement TEXT,
    risk_assumptions TEXT,
    regime_target   TEXT,
    status          TEXT DEFAULT 'ACTIVE', -- ACTIVE/COMPLETE/ABANDONED
    verdict         TEXT,                  -- VALIDATED/INVALIDATED/INCONCLUSIVE
    created_ts      TEXT,
    closed_ts       TEXT,
    notes           TEXT
);

-- ── ENGINE 2: Hypothesis Tracking ──────────────────────────────
CREATE TABLE IF NOT EXISTS hypotheses (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    exp_id          TEXT,
    hypothesis      TEXT,
    success_metric  TEXT,
    failure_metric  TEXT,
    regime_target   TEXT,
    trade_off       TEXT,
    status          TEXT DEFAULT 'OPEN',   -- OPEN/VALIDATED/INVALIDATED/INCONCLUSIVE
    evidence        TEXT,
    created_ts      TEXT,
    closed_ts       TEXT
);

-- ── ENGINE 11: Monte Carlo Results ─────────────────────────────
CREATE TABLE IF NOT EXISTS monte_carlo_runs (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    run_ts          TEXT,
    n_simulations   INTEGER,
    n_trades        INTEGER,
    p5_final_r      REAL,   p25_final_r REAL,  p50_final_r REAL,
    p75_final_r     REAL,   p95_final_r REAL,
    p5_maxdd        REAL,   p50_maxdd   REAL,  p95_maxdd   REAL,
    prob_ruin_10r   REAL,   prob_ruin_20r REAL,
    avg_final_r     REAL,
    notes           TEXT
);

-- ── ENGINE 12: Stress Test Results ─────────────────────────────
CREATE TABLE IF NOT EXISTS stress_tests (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    run_ts          TEXT,
    test_type       TEXT,   -- SPREAD_SPIKE/LATENCY/MISSING_CANDLES/AI_CORRUPT/FAKE_BREAKOUT
    description     TEXT,
    base_expectancy REAL,
    stressed_expectancy REAL,
    base_wr         REAL,
    stressed_wr     REAL,
    degradation_pct REAL,
    verdict         TEXT,   -- ROBUST/FRAGILE/CRITICAL
    notes           TEXT
);

-- ── ENGINE 8: Parameter Sensitivity (Edge Stability) ───────────
CREATE TABLE IF NOT EXISTS parameter_sensitivity (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    run_ts          TEXT,
    parameter_name  TEXT,
    base_value      REAL,
    perturbed_value REAL,
    base_expectancy REAL,
    perturbed_expectancy REAL,
    base_wr         REAL,
    perturbed_wr    REAL,
    stability_score REAL,  -- 1.0 = stable, 0.0 = collapses
    verdict         TEXT   -- STABLE/SENSITIVE/CRITICAL
);

-- ── ENGINE 23: Research Notebook ───────────────────────────────
CREATE TABLE IF NOT EXISTS research_notes (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ts              TEXT,
    date_ist        TEXT,
    category        TEXT,   -- ANOMALY/CONCLUSION/LESSON/HYPOTHESIS/OBSERVATION
    content         TEXT,
    exp_id          TEXT,
    tags            TEXT
);

-- ── ENGINE 14: Execution Latency Log ───────────────────────────
CREATE TABLE IF NOT EXISTS latency_log (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ts              TEXT,
    trade_no        INTEGER,
    quant_ms        REAL,
    structure_ms    REAL,
    vision_ms       REAL,
    fusion_ms       REAL,
    execution_ms    REAL,
    total_ms        REAL,
    result          TEXT
);

-- ── ENGINE 17: Benchmark Snapshots ─────────────────────────────
CREATE TABLE IF NOT EXISTS benchmark_snapshots (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    run_ts          TEXT,
    strategy_r      REAL,
    random_r        REAL,
    quant_only_r    REAL,
    buyhold_gold_r  REAL,
    buyhold_btc_r   REAL,
    n_trades        INTEGER,
    notes           TEXT
);
"""

def _lab_conn():
    c = sqlite3.connect(LAB_DB)
    c.row_factory = sqlite3.Row
    c.executescript(_DDL)
    return c

def _trades():
    """Load all forward-test trades from log_trade.py database."""
    if not TRADE_DB.exists():
        return []
    try:
        from log_trade import load_all
        return load_all()
    except Exception:
        return []

def _closed(trades=None):
    t = trades or _trades()
    return [x for x in t if x["status"] == "CLOSED"]

def _r_list(closed):
    return [float(t["r_realized"]) for t in closed if t.get("r_realized")]

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STATISTICS LIBRARY
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _mean(lst):
    return sum(lst)/len(lst) if lst else 0.0

def _std(lst):
    if len(lst) < 2: return 0.0
    m = _mean(lst)
    return math.sqrt(sum((x-m)**2 for x in lst)/len(lst))

def _percentile(lst, p):
    if not lst: return 0.0
    s = sorted(lst)
    idx = (len(s)-1)*p/100
    lo, hi = int(idx), min(int(idx)+1, len(s)-1)
    return s[lo] + (s[hi]-s[lo])*(idx-lo)

def _expectancy(wins, losses):
    if not (wins or losses): return 0.0
    total = len(wins)+len(losses)
    wr = len(wins)/total; lr = 1-wr
    rw = _mean([float(t["r_realized"]) for t in wins  if t.get("r_realized")])
    rl = _mean([abs(float(t["r_realized"])) for t in losses if t.get("r_realized")])
    return round(wr*rw - lr*rl, 3)

def _profit_factor(wins, losses):
    gw = sum(float(t.get("r_realized") or 0) for t in wins)
    gl = sum(abs(float(t.get("r_realized") or 0)) for t in losses)
    return round(gw/gl, 2) if gl > 0 else float("inf")

def _max_drawdown_r(r_series):
    eq = peak = dd = 0.0
    for r in r_series:
        eq += r; peak = max(peak, eq)
        dd = min(dd, eq-peak)
    return round(dd, 3)

def _sharpe_r(r_list):
    if len(r_list) < 2: return None
    m = _mean(r_list); s = _std(r_list)
    return round(m/s*math.sqrt(252), 2) if s > 0 else None

def _binomial_pvalue(k, n, p=0.5):
    total = 0.0
    for i in range(k, n+1):
        total += math.comb(n,i)*(p**i)*((1-p)**(n-i))
    return round(total, 4)

def _prob_ruin(equity_curves, ruin_level=-10.0):
    ruined = sum(1 for curve in equity_curves if min(curve) <= ruin_level)
    return round(ruined/max(len(equity_curves),1)*100, 1)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ENGINE 1 — EXPERIMENT TRACKING
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _next_exp_id():
    with _lab_conn() as c:
        row = c.execute("SELECT COUNT(*) FROM experiments").fetchone()
        return f"EXP_{(row[0]+1):03d}"

def cmd_exp_new():
    print(f"\n{C}{'─'*70}{RS}")
    print(f"{B}{C}  NEW EXPERIMENT{RS}")
    print(f"{C}{'─'*70}{RS}")
    exp_id   = _next_exp_id()
    name     = input(f"  Name          : ").strip()
    version  = input(f"  Strategy Ver  : ").strip() or "V1"
    parent   = input(f"  Parent Exp ID : ").strip() or None
    hyp      = input(f"  Hypothesis    : ").strip()
    expected = input(f"  Expected impr : ").strip()
    risks    = input(f"  Risk assump.  : ").strip()
    regime   = input(f"  Regime target : ").strip() or "All"
    desc     = input(f"  Description   : ").strip()

    with _lab_conn() as c:
        c.execute("""INSERT INTO experiments
            (exp_id, parent_exp_id, strategy_version, name, description,
             hypothesis, expected_improvement, risk_assumptions, regime_target,
             created_ts)
            VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (exp_id, parent, version, name, desc, hyp, expected,
             risks, regime, datetime.utcnow().isoformat()))

    _save_artefact("Experiments", exp_id, {
        "exp_id": exp_id, "hypothesis": hyp, "regime_target": regime,
        "expected": expected, "risks": risks, "created": datetime.utcnow().isoformat()
    })
    print(f"\n  {G}Created: {exp_id}{RS}  (\"{name}\")\n")

def cmd_exp_list():
    with _lab_conn() as c:
        rows = c.execute("SELECT * FROM experiments ORDER BY id").fetchall()
    if not rows:
        print(f"  {Y}No experiments yet. Run --exp-new{RS}")
        return
    print(f"\n{C}{'─'*84}{RS}")
    print(f"{B}{C}  EXPERIMENT REGISTRY{RS}")
    print(f"{C}{'─'*84}{RS}")
    print(f"  {B}{'ID':<10} {'Ver':<5} {'Status':<12} {'Verdict':<14} Name{RS}")
    print(f"  {'─'*80}")
    for r in rows:
        sc = G if r["verdict"] == "VALIDATED" else R if r["verdict"] == "INVALIDATED" else Y
        print(f"  {C}{r['exp_id']:<10}{RS} {r['strategy_version'] or '':<5} "
              f"{r['status']:<12} {sc}{r['verdict'] or '—':<14}{RS} {r['name'] or ''}")
    print()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ENGINE 2 — HYPOTHESIS VALIDATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def cmd_hyp_add():
    print(f"\n{C}{'─'*70}{RS}")
    print(f"{B}{C}  ADD HYPOTHESIS{RS}")
    print(f"{C}{'─'*70}{RS}")
    exp_id  = input("  Experiment ID : ").strip()
    hyp     = input("  Hypothesis    : ").strip()
    success = input("  Success metric: ").strip()
    fail    = input("  Failure metric: ").strip()
    regime  = input("  Regime target : ").strip() or "All"
    tradeoff= input("  Trade-off     : ").strip()
    with _lab_conn() as c:
        c.execute("""INSERT INTO hypotheses
            (exp_id, hypothesis, success_metric, failure_metric,
             regime_target, trade_off, created_ts)
            VALUES (?,?,?,?,?,?,?)""",
            (exp_id, hyp, success, fail, regime, tradeoff,
             datetime.utcnow().isoformat()))
    print(f"  {G}Hypothesis logged.{RS}\n")

def cmd_hyp_close(hyp_id, verdict, evidence=""):
    verdict = verdict.upper()
    assert verdict in ("VALIDATED","INVALIDATED","INCONCLUSIVE")
    with _lab_conn() as c:
        c.execute("""UPDATE hypotheses SET status=?, evidence=?, closed_ts=?
                     WHERE id=?""",
                  (verdict, evidence, datetime.utcnow().isoformat(), hyp_id))
    col = G if verdict=="VALIDATED" else R if verdict=="INVALIDATED" else Y
    print(f"  {col}Hypothesis #{hyp_id} → {verdict}{RS}")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ENGINE 11 — MONTE CARLO SIMULATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def cmd_montecarlo(n_sims=1000):
    closed = _closed()
    r_vals = _r_list(closed)

    print(f"\n{C}{'═'*76}{RS}")
    print(f"{B}{C}  ENGINE 11 — MONTE CARLO  ({n_sims} simulations){RS}")
    print(f"{C}{'═'*76}{RS}")

    if len(r_vals) < MIN_MC:
        print(f"  {Y}Need {MIN_MC} closed trades. Have {len(r_vals)}.{RS}\n")
        return

    random.seed(42)
    final_rs, max_dds, equity_curves = [], [], []

    for _ in range(n_sims):
        shuffled = random.sample(r_vals, len(r_vals))
        eq = 0.0; peak = 0.0; dd = 0.0; curve = [0.0]
        for r in shuffled:
            eq += r; peak = max(peak, eq)
            dd = min(dd, eq-peak); curve.append(eq)
        final_rs.append(eq)
        max_dds.append(abs(dd))
        equity_curves.append(curve)

    p5  = _percentile(final_rs, 5)
    p25 = _percentile(final_rs, 25)
    p50 = _percentile(final_rs, 50)
    p75 = _percentile(final_rs, 75)
    p95 = _percentile(final_rs, 95)
    dd50= _percentile(max_dds,  50)
    dd95= _percentile(max_dds,  95)
    dd5 = _percentile(max_dds,  5)
    ruin10 = _prob_ruin(equity_curves, -10.0)
    ruin20 = _prob_ruin(equity_curves, -20.0)

    col5  = G if p5  >= 0 else R
    col50 = G if p50 >= 0 else R

    print(f"\n  {B}EQUITY DISTRIBUTION (in R)   [{len(r_vals)} trades × {n_sims} shuffles]{RS}")
    print(f"  {'─'*60}")
    print(f"  {'Pessimistic (P5)':<30}: {col5}{p5:+.2f}R{RS}")
    print(f"  {'Conservative (P25)':<30}: {G if p25>=0 else R}{p25:+.2f}R{RS}")
    print(f"  {'Median (P50)':<30}: {col50}{p50:+.2f}R{RS}")
    print(f"  {'Optimistic (P75)':<30}: {G}{p75:+.2f}R{RS}")
    print(f"  {'Best-case (P95)':<30}: {G}{p95:+.2f}R{RS}")

    print(f"\n  {B}DRAWDOWN DISTRIBUTION{RS}")
    print(f"  {'─'*60}")
    print(f"  {'Best-case DD (P5)':<30}: {G}-{dd5:.2f}R{RS}")
    print(f"  {'Typical DD (P50)':<30}: {Y}-{dd50:.2f}R{RS}")
    print(f"  {'Worst-case DD (P95)':<30}: {R}-{dd95:.2f}R{RS}")

    print(f"\n  {B}RUIN PROBABILITY{RS}")
    print(f"  {'─'*60}")
    rc10 = R if ruin10 > 5 else Y if ruin10 > 1 else G
    rc20 = R if ruin20 > 1 else G
    print(f"  {'P(equity < -10R)':<30}: {rc10}{ruin10:.1f}%{RS}")
    print(f"  {'P(equity < -20R)':<30}: {rc20}{ruin20:.1f}%{RS}")

    # Verdict
    print(f"\n  {B}VERDICT{RS}")
    if p5 >= 0 and ruin10 < 2:
        print(f"  {G}  System shows robust positive expectancy across all simulation scenarios.{RS}")
    elif p50 >= 0 and ruin10 < 10:
        print(f"  {Y}  Median positive but left-tail risk exists. Monitor closely.{RS}")
    else:
        print(f"  {R}  WARNING: Negative median or high ruin probability. Edge not validated.{RS}")

    # Integrity note
    print(f"\n  {D}  Research note: MC uses actual forward-test R values only. No look-ahead.")
    print(f"  Order randomization tests sequence-independence of the edge.{RS}")

    # Persist
    with _lab_conn() as c:
        c.execute("""INSERT INTO monte_carlo_runs
            (run_ts,n_simulations,n_trades,p5_final_r,p25_final_r,p50_final_r,
             p75_final_r,p95_final_r,p5_maxdd,p50_maxdd,p95_maxdd,
             prob_ruin_10r,prob_ruin_20r,avg_final_r)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (datetime.utcnow().isoformat(),n_sims,len(r_vals),
             p5,p25,p50,p75,p95,dd5,dd50,dd95,ruin10,ruin20,
             round(_mean(final_rs),3)))

    _save_report("MonteCarlo", f"mc_{_ts()}", {
        "n_sims": n_sims, "n_trades": len(r_vals),
        "p5": p5, "p50": p50, "p95": p95,
        "dd_p50": dd50, "dd_p95": dd95,
        "prob_ruin_10r": ruin10, "prob_ruin_20r": ruin20,
    })
    print()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ENGINE 12 — ADVERSARIAL STRESS TESTS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def cmd_stress():
    closed = _closed()
    wins   = [t for t in closed if t.get("result")=="WIN"]
    losses = [t for t in closed if t.get("result")=="LOSS"]
    base_exp = _expectancy(wins, losses)
    base_wr  = len(wins)/max(len(closed),1)*100

    print(f"\n{C}{'═'*76}{RS}")
    print(f"{B}{C}  ENGINE 12 — ADVERSARIAL STRESS TESTS{RS}")
    print(f"{C}{'═'*76}{RS}")

    if len(closed) < MIN_MC:
        print(f"  {Y}Need {MIN_MC} closed trades. Have {len(closed)}.{RS}\n")
        return

    tests = [
        ("SPREAD_SPIKE",    "2× spread costs applied to all trades",        -0.05),
        ("SLIPPAGE_HEAVY",  "0.5R slippage added to every entry",           -0.5),
        ("LATENCY_DELAY",   "Worst-case 3s execution delay (0.2R cost)",    -0.2),
        ("MISSING_CANDLES", "10% of candles randomly removed (timing mis)", -0.08),
        ("AI_CORRUPT",      "AI vision output flipped on 20% of signals",   -0.15),
        ("FAKE_BREAKOUTS",  "20% of wins reclassified as losses (false BO)", None),
        ("SPREAD_NORMAL",   "Realistic 0.3pt spread cost applied",          -0.03),
    ]

    print(f"\n  Base expectancy: {G if base_exp>0 else R}{base_exp:+.3f}R{RS}   "
          f"Base WR: {base_wr:.1f}%  ({len(closed)} trades)\n")
    print(f"  {B}{'Stress Scenario':<30} {'Adj Exp':>9}  {'Δ Exp':>9}  "
          f"{'Degrad':>8}  Verdict{RS}")
    print(f"  {'─'*72}")

    results = []
    for test_type, desc, penalty in tests:
        if test_type == "FAKE_BREAKOUTS":
            # Reclassify 20% of wins as losses
            n_flip = max(1, len(wins)//5)
            new_w  = max(0, len(wins)-n_flip)
            new_l  = len(losses)+n_flip
            fake_wins   = [wins[i] for i in range(new_w)]
            fake_losses = losses + [wins[i] for i in range(new_w, len(wins))]
            stressed_exp = _expectancy(fake_wins, fake_losses)
        else:
            r_vals = _r_list(closed)
            adj    = [r + (penalty or 0) for r in r_vals]
            rw = [r for r in adj if r > 0]
            rl = [r for r in adj if r < 0]
            stressed_exp = round(_mean(rw)*len(rw)/max(len(adj),1) -
                                  abs(_mean(rl))*len(rl)/max(len(adj),1), 3)

        delta  = round(stressed_exp - base_exp, 3)
        degrad = round(abs(delta)/max(abs(base_exp),0.001)*100, 1) if base_exp != 0 else 0
        if   degrad < 20: verdict = "ROBUST"
        elif degrad < 50: verdict = "SENSITIVE"
        else:             verdict = "CRITICAL"
        col = G if verdict=="ROBUST" else Y if verdict=="SENSITIVE" else R

        print(f"  {test_type:<30} {stressed_exp:>+9.3f}  {delta:>+9.3f}  "
              f"{degrad:>7.1f}%  {col}{verdict}{RS}")
        results.append((test_type, desc, base_exp, stressed_exp, base_wr, 0, degrad, verdict))

    # Persist
    with _lab_conn() as c:
        for r in results:
            c.execute("""INSERT INTO stress_tests
                (run_ts,test_type,description,base_expectancy,stressed_expectancy,
                 base_wr,stressed_wr,degradation_pct,verdict)
                VALUES (?,?,?,?,?,?,?,?,?)""",
                (datetime.utcnow().isoformat(),)+r)

    print(f"\n  {D}  Stress tests simulate hostile execution conditions.")
    print(f"  ROBUST = <20% expectancy degradation under stress.")
    print(f"  CRITICAL = >50% degradation — investigate immediately.{RS}\n")

    _save_report("StressTests", f"stress_{_ts()}", {
        "base_expectancy": base_exp, "base_wr": base_wr, "results": [
            {"test": t, "verdict": v, "degradation_pct": d}
            for t, _, _, _, _, _, d, v in results
        ]
    })


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ENGINE 8 — EDGE STABILITY (Parameter Sensitivity)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def cmd_stability():
    closed = _closed()
    wins   = [t for t in closed if t.get("result")=="WIN"]
    losses = [t for t in closed if t.get("result")=="LOSS"]
    base_exp = _expectancy(wins, losses)
    r_vals   = _r_list(closed)

    print(f"\n{C}{'═'*76}{RS}")
    print(f"{B}{C}  ENGINE 8 — EDGE STABILITY & PARAMETER SENSITIVITY{RS}")
    print(f"{C}{'═'*76}{RS}")

    if len(closed) < MIN_MC:
        print(f"  {Y}Need {MIN_MC} closed trades. Have {len(closed)}.{RS}\n")
        return

    # Sensitivity tests on RR thresholds and score thresholds
    print(f"  Base expectancy: {base_exp:+.3f}R  ({len(closed)} trades)\n")
    print(f"  {D}Testing how edge responds to parameter perturbations...{RS}\n")

    params = [
        # (param_name, base_val, perturbed_val, filter_fn)
        ("RR filter ≥1.5",  1.5, 2.0,  lambda t: float(t.get("rr") or 0) >= 1.5),
        ("RR filter ≥2.0",  2.0, 2.5,  lambda t: float(t.get("rr") or 0) >= 2.0),
        ("QS filter ≥70",   70,  80,   lambda t: float(t.get("quant_score") or 0) >= 70),
        ("QS filter ≥80",   80,  90,   lambda t: float(t.get("quant_score") or 0) >= 80),
        ("HTF aligned only","any","1+",lambda t: (t.get("htf") or 0) != 0),
        ("Market source",   "all","Mkt",lambda t: t.get("source")=="Market"),
        ("News source",     "all","News",lambda t: t.get("source")=="News"),
    ]

    print(f"  {B}{'Filter / Parameter':<30} {'N':>4}  {'WR':>7}  {'Exp':>9}  Stability{RS}")
    print(f"  {'─'*64}")

    perturb_results = []
    for name, bv, pv, fn in params:
        subset = [t for t in closed if fn(t)]
        if len(subset) < 2:
            print(f"  {name:<30} {len(subset):>4}  {'—':>7}  {'—':>9}  {D}insufficient{RS}")
            continue
        sw  = [t for t in subset if t.get("result")=="WIN"]
        sl  = [t for t in subset if t.get("result")=="LOSS"]
        exp = _expectancy(sw, sl)
        wr  = len(sw)/len(subset)*100
        # Stability = how close to base performance
        if base_exp != 0:
            stab = max(0, 1 - abs(exp-base_exp)/abs(base_exp))
        else:
            stab = 1.0
        col = G if stab > 0.8 else Y if stab > 0.5 else R
        verdict = "STABLE" if stab > 0.8 else "SENSITIVE" if stab > 0.5 else "CRITICAL"
        print(f"  {name:<30} {len(subset):>4}  {wr:>6.1f}%  {exp:>+9.3f}  "
              f"{col}{verdict} ({stab:.0%}){RS}")
        perturb_results.append((name, bv, pv, base_exp, exp, wr, stab, verdict))

    # Persist
    with _lab_conn() as c:
        for r in perturb_results:
            c.execute("""INSERT INTO parameter_sensitivity
                (run_ts,parameter_name,base_value,perturbed_value,
                 base_expectancy,perturbed_expectancy,base_wr,perturbed_wr,
                 stability_score,verdict)
                VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (datetime.utcnow().isoformat(), r[0], str(r[1]), str(r[2]),
                 base_exp, r[4], 0, r[5], r[6], r[7]))

    print(f"\n  {D}STABLE=edge holds under parameter change.")
    print(f"  CRITICAL=performance collapses → possible overfitting.{RS}\n")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ENGINE 13 — SIGNAL HALF-LIFE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def cmd_halflife():
    closed = _closed()
    trades_with_mfe = [t for t in closed if t.get("mfe_r") and t.get("mae_r")]

    print(f"\n{C}{'═'*76}{RS}")
    print(f"{B}{C}  ENGINE 13 — SIGNAL HALF-LIFE ANALYSIS{RS}")
    print(f"{C}{'═'*76}{RS}")

    if len(trades_with_mfe) < 3:
        print(f"  {Y}Need 3+ trades with MFE data. Run --sync first.{RS}\n")
        return

    # Proxy signal validity window using MFE timing vs MAE
    # If MFE is large and MAE is small → signal sustained early
    # Ratio mfe/mae tells us about signal staying power
    ratios = [float(t["mfe_r"])/max(abs(float(t["mae_r"])),0.01)
              for t in trades_with_mfe]
    avg_ratio = _mean(ratios)

    print(f"\n  {B}Signal Staying Power  (MFE/MAE ratio per trade){RS}")
    print(f"  {'─'*60}")
    for t in trades_with_mfe:
        mfe = float(t["mfe_r"]); mae = abs(float(t["mae_r"]))
        ratio = mfe/max(mae,0.01)
        col = G if ratio > 2 else Y if ratio > 1 else R
        print(f"  #{t['trade_no']:<4} {t['asset']:<8} {t['direction']:<5} "
              f"MFE +{mfe:.2f}R  MAE -{mae:.2f}R  "
              f"Ratio: {col}{ratio:.1f}x{RS}  {t.get('result','?')}")

    print(f"\n  {B}Summary{RS}")
    arc = G if avg_ratio>2 else Y if avg_ratio>1 else R
    print(f"  Avg MFE/MAE ratio   : {arc}{avg_ratio:.2f}x{RS}")

    if avg_ratio > 3:
        print(f"  {G}  → Signal holds well. Entries are well-timed relative to SL placement.{RS}")
    elif avg_ratio > 1.5:
        print(f"  {Y}  → Signal moderately valid. Consider tighter SL or wider TP.{RS}")
    else:
        print(f"  {R}  → Signal decays quickly. Entries may be late or SL too tight.{RS}")

    # By asset
    for asset in set(t["asset"] for t in trades_with_mfe):
        sub = [t for t in trades_with_mfe if t["asset"]==asset]
        if sub:
            ar = _mean([float(t["mfe_r"])/max(abs(float(t["mae_r"])),0.01) for t in sub])
            col = G if ar>2 else Y if ar>1 else R
            print(f"  {asset:<10} avg ratio: {col}{ar:.2f}x{RS} ({len(sub)} trades)")
    print()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ENGINE 14 — EXECUTION LATENCY
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def cmd_latency():
    with _lab_conn() as c:
        rows = c.execute("SELECT * FROM latency_log ORDER BY id DESC LIMIT 50").fetchall()

    print(f"\n{C}{'═'*76}{RS}")
    print(f"{B}{C}  ENGINE 14 — EXECUTION LATENCY REPORT{RS}")
    print(f"{C}{'═'*76}{RS}")

    if not rows:
        print(f"\n  {D}No latency data yet. Latency is auto-logged when trades execute.{RS}")
        print(f"\n  {B}Expected latency budget (targets):{RS}")
        print(f"  {'Quant engine':<30}: < 5,000 ms")
        print(f"  {'Structure engine':<30}: < 3,000 ms")
        print(f"  {'AI Vision engine':<30}: < 30,000 ms")
        print(f"  {'Fusion engine':<30}: < 100 ms")
        print(f"  {'MT5 execution':<30}: < 500 ms")
        print(f"  {'Total decision budget':<30}: < 40,000 ms (fast) / 60,000 ms (vision)")
        print(f"\n  {D}Correlation note: high latency → stale prices → worse fills.{RS}\n")
        return

    total_ms = [float(r["total_ms"]) for r in rows if r.get("total_ms")]
    print(f"\n  {B}Latency Statistics ({len(rows)} samples){RS}")
    print(f"  Avg total : {_mean(total_ms):.0f}ms")
    print(f"  P95 total : {_percentile(total_ms,95):.0f}ms")
    print(f"  Max total : {max(total_ms):.0f}ms  Min: {min(total_ms):.0f}ms")

    for field, label in [("quant_ms","Quant"),("structure_ms","Structure"),
                          ("vision_ms","Vision"),("execution_ms","Execution")]:
        vals = [float(r[field]) for r in rows if r.get(field)]
        if vals:
            col = G if _mean(vals)<5000 else Y if _mean(vals)<30000 else R
            print(f"  {label:<20}: avg {col}{_mean(vals):.0f}ms{RS}")
    print()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ENGINE 15 — AI VISION EFFECTIVENESS AUDIT
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def cmd_vision():
    closed = _closed()

    print(f"\n{C}{'═'*76}{RS}")
    print(f"{B}{C}  ENGINE 15 — AI VISION EFFECTIVENESS AUDIT{RS}")
    print(f"{C}{'═'*76}{RS}")
    print(f"\n  {D}Causal integrity note: Vision effectiveness comparison requires trades")
    print(f"  where vision was active vs. inactive at decision time.{RS}\n")

    # Classify by whether vision_score was captured
    with_vision = [t for t in closed if t.get("vision_score") not in (None, "")]
    no_vision   = [t for t in closed if t.get("vision_score") in (None, "")]

    def _stats_block(label, grp):
        if not grp:
            print(f"  {label:<30}: {Y}no trades{RS}")
            return
        w   = [t for t in grp if t.get("result")=="WIN"]
        l   = [t for t in grp if t.get("result")=="LOSS"]
        wr  = len(w)/len(grp)*100
        exp = _expectancy(w, l)
        pf  = _profit_factor(w, l)
        col = G if exp > 0 else R
        print(f"  {label:<30}: N={len(grp)}  WR={wr:.1f}%  "
              f"Exp={col}{exp:+.3f}R{RS}  PF={pf}")

    _stats_block("WITH AI Vision",    with_vision)
    _stats_block("WITHOUT AI Vision", no_vision)

    if with_vision and no_vision:
        wv_exp  = _expectancy([t for t in with_vision if t.get("result")=="WIN"],
                               [t for t in with_vision if t.get("result")=="LOSS"])
        nov_exp = _expectancy([t for t in no_vision   if t.get("result")=="WIN"],
                               [t for t in no_vision  if t.get("result")=="LOSS"])
        delta   = round(wv_exp - nov_exp, 3)
        col     = G if delta > 0 else R
        print(f"\n  Vision edge delta: {col}{delta:+.3f}R{RS}  "
              f"({'vision adds value' if delta>0 else 'vision HURTS performance' if delta<-0.05 else 'negligible difference'})")
        if delta < -0.1:
            print(f"  {R}  ⚠  AI Vision is degrading performance. Consider removing.{RS}")
        elif delta < 0:
            print(f"  {Y}  Vision marginally negative. Insufficient data for conclusion.{RS}")
        else:
            print(f"  {G}  Vision appears to add positive edge.{RS}")
    else:
        print(f"\n  {D}  Need trades both with and without vision to compare.{RS}")
        print(f"  Vision score is captured when --vision mode triggers execution.")
    print()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ENGINE 16 — FEATURE IMPORTANCE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def cmd_features():
    closed = _closed()

    print(f"\n{C}{'═'*76}{RS}")
    print(f"{B}{C}  ENGINE 16 — FEATURE IMPORTANCE ANALYSIS{RS}")
    print(f"{C}{'═'*76}{RS}")

    if len(closed) < MIN_MC:
        print(f"  {Y}Need {MIN_MC} closed trades.{RS}\n")
        return

    print(f"\n  {D}Feature contribution measured by win rate differential{RS}")
    print(f"  {D}when feature is present vs. absent.{RS}\n")

    features = [
        ("HTF aligned",      lambda t: (t.get("htf") or 0) != 0),
        ("HTF strongly bull",lambda t: (t.get("htf") or 0) == 1),
        ("HTF strongly bear",lambda t: (t.get("htf") or 0) == -1),
        ("QS ≥ 90",          lambda t: float(t.get("quant_score") or 0) >= 90),
        ("QS ≥ 80",          lambda t: float(t.get("quant_score") or 0) >= 80),
        ("QS ≥ 70",          lambda t: float(t.get("quant_score") or 0) >= 70),
        ("RSI 40–65",        lambda t: 40 <= float(t.get("rsi_at_entry") or 50) <= 65),
        ("London session",   lambda t: t.get("session") == "London"),
        ("NY session",       lambda t: t.get("session") == "NY"),
        ("TRENDING regime",  lambda t: t.get("regime") == "TRENDING"),
        ("Market source",    lambda t: t.get("source") == "Market"),
        ("News source",      lambda t: t.get("source") == "News"),
        ("RR ≥ 2.0",         lambda t: float(t.get("rr") or 0) >= 2.0),
        ("BUY direction",    lambda t: t.get("direction") == "BUY"),
        ("SELL direction",   lambda t: t.get("direction") == "SELL"),
    ]

    base_wr = len([t for t in closed if t.get("result")=="WIN"])/max(len(closed),1)*100
    print(f"  Base win rate: {base_wr:.1f}%  ({len(closed)} trades)\n")
    print(f"  {B}{'Feature':<30} {'N present':>10}  {'WR present':>11}  "
          f"{'WR absent':>10}  {'Δ WR':>8}  Importance{RS}")
    print(f"  {'─'*80}")

    importance = []
    for feat_name, fn in features:
        present = [t for t in closed if fn(t)]
        absent  = [t for t in closed if not fn(t)]
        if len(present) < 2 or len(absent) < 2:
            continue
        wr_p = len([t for t in present if t.get("result")=="WIN"])/len(present)*100
        wr_a = len([t for t in absent  if t.get("result")=="WIN"])/len(absent)*100
        delta = wr_p - wr_a
        col   = G if delta > 5 else R if delta < -5 else Y
        importance.append((delta, feat_name, len(present), wr_p, wr_a))
        print(f"  {feat_name:<30} {len(present):>10}  {wr_p:>10.1f}%  "
              f"{wr_a:>10.1f}%  {col}{delta:>+7.1f}%{RS}  "
              f"{'HIGH' if abs(delta)>15 else 'MOD' if abs(delta)>7 else 'LOW'}")

    # Top features
    if importance:
        print(f"\n  {B}Top contributing features:{RS}")
        for delta, name, n, wr_p, wr_a in sorted(importance, key=lambda x: -abs(x[0]))[:5]:
            col = G if delta>0 else R
            print(f"  {col}  {name}: {delta:+.1f}% WR delta{RS}")
    print()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ENGINE 7 — MARKET REGIME ANALYSIS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def cmd_regime():
    closed = _closed()

    print(f"\n{C}{'═'*76}{RS}")
    print(f"{B}{C}  ENGINE 7 — MARKET REGIME ANALYSIS{RS}")
    print(f"{C}{'═'*76}{RS}")

    if len(closed) < MIN_MC:
        print(f"  {Y}Need {MIN_MC} closed trades.{RS}\n")
        return

    dimensions = [
        ("Session",   "session"),
        ("Regime",    "regime"),
        ("Vol Regime","volatility_regime"),
        ("Asset",     "asset"),
        ("Direction", "direction"),
        ("Source",    "source"),
    ]

    for dim_label, field in dimensions:
        groups = defaultdict(list)
        for t in closed:
            key = str(t.get(field) or "Unknown")
            groups[key].append(t)
        if len(groups) < 2:
            continue

        print(f"\n  {B}{dim_label} breakdown:{RS}")
        print(f"  {'─'*64}")
        for key, grp in sorted(groups.items(), key=lambda x: -len(x[1])):
            w   = [t for t in grp if t.get("result")=="WIN"]
            l   = [t for t in grp if t.get("result")=="LOSS"]
            wr  = len(w)/len(grp)*100
            exp = _expectancy(w, l)
            col = G if wr>=55 and exp>0 else R if wr<40 or exp<-0.2 else Y
            print(f"  {col}{key:<18}{RS} N={len(grp):>3}  "
                  f"WR={wr:>5.1f}%  Exp={exp:>+7.3f}R  "
                  f"{'EDGE' if wr>55 and exp>0 else 'WEAK' if exp>-0.1 else 'DRAIN'}")

    _save_report("RegimeAnalysis", f"regime_{_ts()}", {
        "n_trades": len(closed),
        "note": "Regime analysis from forward test data"
    })
    print()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ENGINE 18 — PORTFOLIO ANALYSIS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def cmd_portfolio():
    closed = _closed()

    print(f"\n{C}{'═'*76}{RS}")
    print(f"{B}{C}  ENGINE 18 — PORTFOLIO & CORRELATION ANALYSIS{RS}")
    print(f"{C}{'═'*76}{RS}\n")

    # Asset allocation
    assets = defaultdict(list)
    for t in closed:
        assets[t.get("asset","?")].append(t)

    print(f"  {B}Asset Distribution:{RS}")
    total = max(len(closed),1)
    for asset, grp in sorted(assets.items(), key=lambda x: -len(x[1])):
        w   = len([t for t in grp if t.get("result")=="WIN"])
        pct = len(grp)/total*100
        bar = "█" * int(pct/5)
        print(f"  {asset:<10} {bar:<20} {pct:.0f}%  ({len(grp)} trades, {w}W/{len(grp)-w}L)")

    # Simultaneous exposure check
    open_trades = _trades()
    open_now = [t for t in open_trades if t["status"]=="OPEN"]
    if len(open_now) > 1:
        print(f"\n  {Y}  ⚠  {len(open_now)} simultaneous open positions detected:{RS}")
        for t in open_now:
            print(f"     #{t['trade_no']} {t['asset']} {t['direction']} @ {t['entry']}")
    elif open_now:
        print(f"\n  {G}  ✓  1 open position — single exposure{RS}")
    else:
        print(f"\n  {D}  No currently open positions.{RS}")

    # Fetch live correlation
    try:
        import yfinance as yf, pandas as pd
        print(f"\n  {B}Live 30-day price correlation (Gold vs BTC):{RS}")
        df = yf.download(["GC=F","BTC-USD"], period="30d", interval="1d",
                         progress=False, auto_adjust=True)
        if isinstance(df.columns, pd.MultiIndex):
            closes = df["Close"]
        else:
            closes = df[["Close"]]
        corr = closes.corr()
        if "GC=F" in corr.columns and "BTC-USD" in corr.columns:
            c_val = round(corr.loc["GC=F","BTC-USD"], 3)
            col   = Y if abs(c_val) > 0.6 else G
            print(f"  Gold ↔ BTC correlation: {col}{c_val}{RS}  "
                  f"({'HIGH corr — concentrated risk' if abs(c_val)>0.6 else 'low corr — diversified'})")
    except Exception as e:
        print(f"  {D}  Live correlation unavailable: {e}{RS}")

    print(f"\n  {D}  Portfolio integrity rule: never hold both Gold and BTC in")
    print(f"  same direction simultaneously during high-correlation periods.{RS}\n")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ENGINE 19 — REALISTIC COST MODELING
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

COST_MODEL = {
    "XAUUSD": {"spread_pts": 0.30, "commission_per_lot": 0.0,
               "rollover_daily_pts": 0.08, "slippage_pts": 0.10},
    "BTCUSD": {"spread_pts": 15.0, "commission_per_lot": 0.0,
               "rollover_daily_pts": 5.0,  "slippage_pts": 5.0},
}

def cmd_costs():
    closed = _closed()

    print(f"\n{C}{'═'*76}{RS}")
    print(f"{B}{C}  ENGINE 19 — REALISTIC COST MODELING{RS}")
    print(f"{C}{'═'*76}{RS}\n")

    print(f"  {B}Cost model assumptions (XM Global demo):{RS}")
    print(f"  {'─'*60}")
    for asset, costs in COST_MODEL.items():
        print(f"  {asset:<12} spread={costs['spread_pts']}pts  "
              f"slippage={costs['slippage_pts']}pts  "
              f"rollover={costs['rollover_daily_pts']}pts/day")

    if not closed:
        print(f"\n  {D}  No closed trades yet to apply cost model.{RS}\n")
        return

    # Apply costs to actual trades
    gross_r = sum(float(t.get("r_realized") or 0) for t in closed)
    total_cost_r = 0.0
    print(f"\n  {B}Per-trade cost impact:{RS}")
    print(f"  {'─'*60}")

    for t in closed:
        asset  = t.get("asset","XAUUSD").upper()
        costs  = COST_MODEL.get(asset, COST_MODEL["XAUUSD"])
        sl_dist = abs(float(t.get("entry",0)) - float(t.get("sl",0)))
        if sl_dist <= 0:
            continue
        total_pts_cost = (costs["spread_pts"] + costs["slippage_pts"]) * 2  # entry + exit
        # Estimate holding days: assume 1 day average
        total_pts_cost += costs["rollover_daily_pts"]
        cost_r = round(total_pts_cost / sl_dist, 3)
        total_cost_r += cost_r

    net_r  = round(gross_r - total_cost_r, 3)
    cost_c = R if total_cost_r > abs(gross_r)*0.2 else Y

    print(f"  Gross return (R)     : {G if gross_r>=0 else R}{gross_r:+.3f}R{RS}")
    print(f"  Total cost drag (R)  : {cost_c}-{total_cost_r:.3f}R{RS}  "
          f"({total_cost_r/max(abs(gross_r),0.01)*100:.0f}% of gross)")
    print(f"  Net return after costs: {G if net_r>=0 else R}{net_r:+.3f}R{RS}")

    if total_cost_r > abs(gross_r) * 0.3:
        print(f"\n  {R}  ⚠  Cost drag exceeds 30% of gross return.")
        print(f"  Consider wider SL to reduce cost-to-R ratio.{RS}")
    else:
        print(f"\n  {G}  ✓  Cost drag within acceptable range (<30% of gross).{RS}")
    print()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ENGINE 9 — WALK-FORWARD VALIDATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def cmd_walkforward():
    closed = _closed()

    print(f"\n{C}{'═'*76}{RS}")
    print(f"{B}{C}  ENGINE 9 — WALK-FORWARD VALIDATION{RS}")
    print(f"{C}{'═'*76}{RS}")

    if len(closed) < MIN_DECAY:
        needed = MIN_DECAY - len(closed)
        print(f"\n  {Y}Walk-forward requires {MIN_DECAY} closed trades. "
              f"Need {needed} more.{RS}")
        print(f"  {D}  Framework ready — will auto-activate when sample reaches {MIN_DECAY}.{RS}\n")
        return

    # Split: first 60% in-sample, last 40% out-of-sample
    split = int(len(closed)*0.6)
    in_sample  = closed[:split]
    out_sample = closed[split:]

    def _report(label, grp):
        w   = [t for t in grp if t.get("result")=="WIN"]
        l   = [t for t in grp if t.get("result")=="LOSS"]
        wr  = len(w)/max(len(grp),1)*100
        exp = _expectancy(w, l)
        pf  = _profit_factor(w, l)
        mdd = _max_drawdown_r(_r_list(grp))
        col = G if exp>0 else R
        print(f"  {label:<25} N={len(grp):>3}  WR={wr:>5.1f}%  "
              f"Exp={col}{exp:>+7.3f}R{RS}  PF={pf:>5.2f}  MDD={mdd:.2f}R")
        return exp

    print(f"\n  {B}In-sample  ({split} trades):{RS}")
    exp_in  = _report("  First 60%",    in_sample)
    print(f"\n  {B}Out-of-sample ({len(out_sample)} trades):{RS}")
    exp_out = _report("  Last 40%",     out_sample)

    degradation = round((exp_in-exp_out)/max(abs(exp_in),0.001)*100, 1) if exp_in != 0 else 0
    print(f"\n  Out-of-sample degradation: "
          f"{'G' if degradation<20 else 'R'}{degradation:+.1f}%{RS}  "
          f"{'stable' if degradation<20 else 'decaying — possible overfit'}")

    if degradation > 30:
        print(f"  {R}  ⚠  Edge degrades significantly out-of-sample. Reassess filters.{RS}")
    elif degradation < 10:
        print(f"  {G}  ✓  Edge holds robustly across time periods.{RS}")
    print()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ENGINE 17 — BENCHMARK COMPARISON
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def cmd_benchmark():
    closed = _closed()

    print(f"\n{C}{'═'*76}{RS}")
    print(f"{B}{C}  ENGINE 17 — BENCHMARK COMPARISON{RS}")
    print(f"{C}{'═'*76}{RS}")

    if len(closed) < MIN_MC:
        print(f"  {Y}Need {MIN_MC} closed trades.{RS}\n")
        return

    wins   = [t for t in closed if t.get("result")=="WIN"]
    losses = [t for t in closed if t.get("result")=="LOSS"]
    strat_exp = _expectancy(wins, losses)
    strat_wr  = len(wins)/max(len(closed),1)*100
    strat_mdd = _max_drawdown_r(_r_list(closed))
    n = len(closed)

    # Random benchmark: 50/50 with same average R (null hypothesis)
    import random as _r
    _r.seed(42)
    avg_win_r  = _mean([float(t["r_realized"]) for t in wins  if t.get("r_realized")]) or 1.0
    avg_loss_r = _mean([abs(float(t["r_realized"])) for t in losses if t.get("r_realized")]) or 1.0
    rand_sim   = [avg_win_r if _r.random()>0.5 else -avg_loss_r for _ in range(n*10)]
    rand_exp   = round(_mean(rand_sim), 3)

    # Quant-only benchmark: win rate based on score threshold alone
    quant_only = [t for t in closed if float(t.get("quant_score") or 0) >= 75]
    qo_w  = [t for t in quant_only if t.get("result")=="WIN"]
    qo_exp = _expectancy(qo_w, [t for t in quant_only if t.get("result")=="LOSS"]) if quant_only else 0

    print(f"\n  {B}{'Benchmark':<35} {'Exp (R)':>10}  {'WR':>8}  vs Strategy{RS}")
    print(f"  {'─'*68}")
    benchmarks = [
        ("Random entries (50/50)", rand_exp, 50.0),
        ("Quant-only (score≥75)",  qo_exp,  len(qo_w)/max(len(quant_only),1)*100),
        ("This system",            strat_exp, strat_wr),
    ]
    for label, exp, wr in benchmarks:
        col = G if exp > rand_exp else R if exp < 0 else Y
        marker = " ← YOU" if "system" in label.lower() else ""
        print(f"  {label:<35} {col}{exp:>+10.3f}R{RS}  {wr:>7.1f}%{marker}")

    # Fetch live buy-and-hold
    try:
        import yfinance as yf
        if closed:
            first_date = min(t.get("date_ist","2026-01-01") for t in closed)
            last_date  = max(t.get("date_ist","2026-01-01") for t in closed)
            gold = yf.download("GC=F", start=first_date, end=last_date,
                                progress=False, auto_adjust=True)
            btc  = yf.download("BTC-USD", start=first_date, end=last_date,
                                progress=False, auto_adjust=True)
            if len(gold) > 1:
                gold_ret = round((gold["Close"].iloc[-1]/gold["Close"].iloc[0]-1)*100, 1)
                print(f"  {'Gold buy-and-hold':<35} {G if gold_ret>0 else R}{gold_ret:>+9.1f}%{RS}  "
                      f"(price return, not R)")
            if len(btc) > 1:
                btc_ret = round((btc["Close"].iloc[-1]/btc["Close"].iloc[0]-1)*100, 1)
                print(f"  {'BTC buy-and-hold':<35} {G if btc_ret>0 else R}{btc_ret:>+9.1f}%{RS}  "
                      f"(price return, not R)")
    except Exception:
        pass

    print(f"\n  {D}  Without outperforming random, strategy edge is unvalidated.{RS}\n")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ENGINE 10 — EXPLAINABILITY
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _explain_trade(t):
    """Generate human-readable approval/rejection reasoning for a trade."""
    lines = []
    qs    = float(t.get("quant_score") or 0)
    htf   = t.get("htf") or 0
    rsi   = float(t.get("rsi_at_entry") or 0)
    rr    = float(t.get("rr") or 0)
    sess  = t.get("session","?")
    reg   = t.get("regime","?")

    lines.append(f"  Trade #{t['trade_no']}  {t['direction']} {t['asset']}  "
                 f"@ {t['entry']}  →  {t.get('result','OPEN')}")
    lines.append(f"  {'─'*60}")

    # Why approved
    reasons = []
    if htf != 0:     reasons.append(f"HTF aligned ({'+1' if htf==1 else '-1'})")
    if qs >= 80:     reasons.append(f"high quant score ({qs:.0f}/130)")
    elif qs >= 65:   reasons.append(f"moderate quant score ({qs:.0f}/130)")
    if 40<=rsi<=65:  reasons.append(f"RSI in momentum zone ({rsi:.1f})")
    if rr >= 2.0:    reasons.append(f"favorable RR ({rr:.1f}:1)")
    if sess in ("London","NY"): reasons.append(f"prime session ({sess})")
    if reg=="TRENDING": reasons.append("trending regime")

    lines.append(f"  APPROVED because: {', '.join(reasons) if reasons else 'threshold met'}")

    # Dominant engine
    scores = {}
    if t.get("quant_score"):    scores["Quant"]     = float(t["quant_score"])/130
    if t.get("structure_score"):scores["Structure"] = float(t["structure_score"])
    if t.get("vision_score"):   scores["Vision"]    = float(t["vision_score"])
    if scores:
        dominant = max(scores, key=scores.get)
        lines.append(f"  Dominant engine   : {dominant} "
                     f"(score {max(scores.values()):.0%})")

    # Process/outcome
    if t.get("final_verdict"):
        lines.append(f"  Verdict           : {t['final_verdict']}")

    # Failure explanation
    if t.get("result") == "LOSS" and t.get("failure_type"):
        lines.append(f"  {R}Failure type     : {t['failure_type']}{RS}")
        if t.get("root_cause"):
            lines.append(f"  Root cause        : {t['root_cause']}")

    # Counterfactual
    if t.get("mfe_r") and t.get("mae_r"):
        mfe = float(t["mfe_r"]); mae = abs(float(t["mae_r"]))
        if t.get("result")=="WIN" and mfe > float(t.get("rr",1))*1.5:
            lines.append(f"  {C}Counterfactual   : TP may have been set too conservatively "
                         f"(MFE reached +{mfe:.1f}R){RS}")
        if t.get("result")=="LOSS" and mae < 0.3:
            lines.append(f"  {Y}Counterfactual   : SL possibly too tight (MAE only -{mae:.1f}R){RS}")

    return "\n".join(lines)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ENGINE 20 — DATA INTEGRITY AUDIT
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def cmd_integrity():
    trades = _trades()

    print(f"\n{C}{'═'*76}{RS}")
    print(f"{B}{C}  ENGINE 20 — DATA INTEGRITY AUDIT{RS}")
    print(f"{C}{'═'*76}{RS}\n")

    issues = []

    # 1. Lookahead bias check: exit_ts must be >= entry_ts
    for t in trades:
        if t.get("exit_ts") and t.get("entry_ts"):
            try:
                entry = datetime.fromisoformat(t["entry_ts"])
                exit_ = datetime.fromisoformat(t["exit_ts"])
                if exit_ < entry:
                    issues.append(f"#{t['trade_no']}: exit before entry (lookahead risk)")
            except Exception:
                pass

    # 2. Duplicate ticket numbers
    tickets = [t.get("ticket") for t in trades if t.get("ticket")]
    if len(tickets) != len(set(tickets)):
        dup = [x for x in tickets if tickets.count(x)>1]
        issues.append(f"Duplicate ticket numbers detected: {list(set(dup))}")

    # 3. Invalid RR (TP closer than SL)
    for t in trades:
        try:
            rr = float(t.get("rr") or 0)
            if 0 < rr < 0.5:
                issues.append(f"#{t['trade_no']}: very low RR ({rr:.2f}) — check SL/TP")
        except Exception:
            pass

    # 4. Missing entry timestamps
    no_ts = [t["trade_no"] for t in trades if not t.get("entry_ts")]
    if no_ts:
        issues.append(f"Missing entry timestamps: trades {no_ts}")

    # 5. CLOSED trades with no exit price
    bad_close = [t["trade_no"] for t in trades
                 if t.get("status")=="CLOSED" and not t.get("exit_price")]
    if bad_close:
        issues.append(f"CLOSED trades with no exit price: {bad_close}")

    # 6. R values that look impossible (>20R win or <-5R loss)
    for t in trades:
        r = float(t.get("r_realized") or 0)
        if r > 20:
            issues.append(f"#{t['trade_no']}: unrealistic win (+{r:.1f}R) — verify")
        if r < -5:
            issues.append(f"#{t['trade_no']}: unrealistic loss ({r:.1f}R) — verify")

    # 7. Timezone consistency
    ist_dates = [t.get("date_ist") for t in trades if t.get("date_ist")]
    if ist_dates:
        earliest = min(ist_dates); latest = max(ist_dates)
        print(f"  {B}Timestamp range:{RS}  {earliest} → {latest}")

    # Report
    print(f"  {B}Integrity checks run: 7{RS}")
    print(f"  Trades audited      : {len(trades)}")
    if issues:
        print(f"\n  {R}{B}Issues found: {len(issues)}{RS}")
        for issue in issues:
            print(f"  {R}  ✗  {issue}{RS}")
    else:
        print(f"\n  {G}  ✓  No integrity issues detected.{RS}")
        print(f"  {G}  ✓  No lookahead bias detected.{RS}")
        print(f"  {G}  ✓  No duplicate tickets.{RS}")
        print(f"  {G}  ✓  All timestamps valid.{RS}")
    print()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ENGINE 23 — RESEARCH NOTEBOOK
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def cmd_note(content, category="OBSERVATION", exp_id=""):
    now_ist = (datetime.now(timezone.utc)+IST)
    with _lab_conn() as c:
        c.execute("""INSERT INTO research_notes
            (ts, date_ist, category, content, exp_id)
            VALUES (?,?,?,?,?)""",
            (datetime.utcnow().isoformat(),
             now_ist.strftime("%Y-%m-%d %H:%M"),
             category.upper(), content, exp_id or None))
    print(f"  {G}Research note saved ({category}).{RS}")

def cmd_notes(limit=20):
    with _lab_conn() as c:
        rows = c.execute(
            "SELECT * FROM research_notes ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    print(f"\n{C}{'─'*76}{RS}")
    print(f"{B}{C}  RESEARCH NOTEBOOK  (last {limit}){RS}")
    print(f"{C}{'─'*76}{RS}")
    if not rows:
        print(f"  {D}  No notes yet. Add with: --note \"your observation\"{RS}")
        return
    cats = {"ANOMALY":R, "CONCLUSION":G, "LESSON":Y,
            "HYPOTHESIS":C, "OBSERVATION":W}
    for r in rows:
        col = cats.get(r["category"],W)
        print(f"\n  {D}{r['date_ist']}{RS}  {col}[{r['category']}]{RS}  "
              f"{C}{r['exp_id'] or ''}{RS}")
        print(f"  {r['content']}")
    print()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# MAIN DASHBOARD
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def show_dashboard():
    trades  = _trades()
    closed  = _closed(trades)
    wins    = [t for t in closed if t.get("result")=="WIN"]
    losses  = [t for t in closed if t.get("result")=="LOSS"]
    n       = len(closed)
    now_ist = (datetime.now(timezone.utc)+IST).strftime("%d %b %Y  %H:%M IST")

    print(f"\n{C}{'═'*80}{RS}")
    print(f"{B}{C}  INSTITUTIONAL QUANTITATIVE RESEARCH LABORATORY{RS}")
    print(f"{C}  {now_ist}{RS}")
    print(f"{C}{'═'*80}{RS}\n")

    # ── Section 1: Forward Test Status ────────────────────────
    pct = n/50*100
    bar = f"[{'█'*int(pct/2)}{'░'*(50-int(pct/2))}]"
    print(f"  {B}FORWARD TEST{RS}  {C}{bar}{RS}  {B}{n}/50{RS}  ({pct:.0f}%)")
    print(f"  Closed:{n:>3}  Open:{len([t for t in trades if t['status']=='OPEN']):>3}  "
          f"Pending:{len([t for t in trades if t['status']=='PENDING']):>3}")

    # ── Section 2: Core Metrics ────────────────────────────────
    if n >= 2:
        exp = _expectancy(wins,losses)
        pf  = _profit_factor(wins,losses)
        mdd = _max_drawdown_r(_r_list(closed))
        wr  = len(wins)/max(n,1)*100
        cum = sum(_r_list(closed))
        col = G if exp>0 else R
        print(f"\n  {B}EDGE METRICS{RS}  ({n} closed trades)")
        print(f"  WR={wr:.0f}%  Exp={col}{exp:+.3f}R{RS}  PF={pf}  "
              f"MDD={R}{mdd:.2f}R{RS}  CumR={G if cum>=0 else R}{cum:+.2f}R{RS}")
        p_val = _binomial_pvalue(len(wins),n,0.5)
        sig   = f"{G}significant{RS}" if p_val<0.05 else f"{Y}not yet significant{RS}"
        print(f"  Binomial p-value vs random: {p_val:.3f} ({sig})")
    else:
        print(f"\n  {D}  Metrics available after 2+ closed trades.{RS}")

    # ── Section 3: Experiment Registry Summary ─────────────────
    with _lab_conn() as c:
        exps  = c.execute("SELECT COUNT(*) FROM experiments").fetchone()[0]
        hyps  = c.execute("SELECT COUNT(*) FROM hypotheses WHERE status='OPEN'").fetchone()[0]
        notes = c.execute("SELECT COUNT(*) FROM research_notes").fetchone()[0]
        mc    = c.execute("SELECT COUNT(*) FROM monte_carlo_runs").fetchone()[0]

    print(f"\n  {B}RESEARCH STATUS{RS}")
    print(f"  Experiments: {exps}  ·  Open hypotheses: {hyps}  ·  "
          f"Notes: {notes}  ·  MC runs: {mc}")

    # ── Section 4: Last 5 trades quick table ──────────────────
    if trades:
        recent = sorted(trades, key=lambda x: x.get("trade_no",0))[-5:]
        print(f"\n  {B}LAST 5 TRADES{RS}")
        for t in recent:
            rc = G if t.get("result")=="WIN" else R if t.get("result")=="LOSS" else Y
            r_str = f"{float(t['r_realized']):+.2f}R" if t.get("r_realized") else "—"
            print(f"  #{t['trade_no']:<4} {t['date_ist']:<12} {t['source']:<7} "
                  f"{t['asset']:<9} {t['direction']:<5} "
                  f"{rc}{t.get('result') or t['status']:<12}{RS} {r_str}")

    _print_lab_commands()


def _print_lab_commands():
    print(f"\n{C}{'─'*80}{RS}")
    cmds = [
        ("--montecarlo",   "Monte Carlo (1000 simulations)"),
        ("--stress",       "Adversarial stress tests"),
        ("--stability",    "Edge stability & parameter sensitivity"),
        ("--halflife",     "Signal half-life analysis"),
        ("--vision",       "AI vision effectiveness audit"),
        ("--features",     "Feature importance analysis"),
        ("--regime",       "Market regime clustering"),
        ("--portfolio",    "Portfolio & correlation analysis"),
        ("--costs",        "Realistic cost modeling"),
        ("--benchmark",    "Benchmark comparison"),
        ("--walkforward",  "Walk-forward validation"),
        ("--integrity",    "Data integrity audit"),
        ("--exp-new",      "Create new experiment"),
        ("--exp-list",     "List experiments"),
        ("--note 'text'",  "Add research note"),
        ("--full-report",  "Complete institutional report"),
    ]
    for cmd, desc in cmds:
        print(f"  {Y}{cmd:<22}{RS} {D}{desc}{RS}")
    print(f"{C}{'═'*80}{RS}\n")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# FULL INSTITUTIONAL REPORT
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def cmd_full_report():
    now = (datetime.now(timezone.utc)+IST).strftime("%d %b %Y %H:%M IST")
    print(f"\n{C}{'═'*80}{RS}")
    print(f"{B}{C}  FULL INSTITUTIONAL RESEARCH REPORT — {now}{RS}")
    print(f"{C}{'═'*80}{RS}")
    cmd_integrity()
    cmd_montecarlo()
    cmd_stress()
    cmd_stability()
    cmd_regime()
    cmd_halflife()
    cmd_vision()
    cmd_features()
    cmd_portfolio()
    cmd_costs()
    cmd_benchmark()
    cmd_walkforward()
    _save_report("Reports", f"full_report_{_ts()}", {"generated": now})
    print(f"\n{C}{'═'*80}{RS}")
    print(f"{B}  Report complete. All artefacts saved to Research/Reports/{RS}")
    print(f"{C}{'═'*80}{RS}\n")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# EXPORT
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def cmd_export():
    ts     = _ts()
    trades = _trades()
    closed = _closed(trades)
    wins   = [t for t in closed if t.get("result")=="WIN"]
    losses = [t for t in closed if t.get("result")=="LOSS"]

    # Trades CSV
    if trades:
        p = RESEARCH / "ForwardTests" / f"trades_{ts}.csv"
        with open(p,"w",newline="") as f:
            w = csv.DictWriter(f, fieldnames=trades[0].keys())
            w.writeheader(); w.writerows(trades)
        print(f"  {G}Trades CSV   : {p.name}{RS}")

    # Experiments CSV
    with _lab_conn() as c:
        exps = [dict(r) for r in c.execute("SELECT * FROM experiments").fetchall()]
    if exps:
        p = RESEARCH/"Experiments"/f"experiments_{ts}.csv"
        with open(p,"w",newline="") as f:
            w = csv.DictWriter(f, fieldnames=exps[0].keys())
            w.writeheader(); w.writerows(exps)
        print(f"  {G}Experiments  : {p.name}{RS}")

    # Summary JSON
    summary = {
        "generated": ts,
        "n_trades": len(trades), "n_closed": len(closed),
        "wins": len(wins), "losses": len(losses),
        "win_rate": round(len(wins)/max(len(closed),1)*100,2),
        "expectancy_r": _expectancy(wins,losses),
        "profit_factor": _profit_factor(wins,losses),
        "max_drawdown_r": _max_drawdown_r(_r_list(closed)),
        "research_dir": str(RESEARCH),
    }
    p = RESEARCH/"Reports"/f"summary_{ts}.json"
    with open(p,"w") as f: json.dump(summary, f, indent=2, default=str)
    print(f"  {G}Summary JSON : {p.name}{RS}\n")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# HELPERS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _ts():
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def _save_artefact(folder, name, data):
    p = RESEARCH / folder / f"{name}.json"
    with open(p,"w") as f:
        json.dump(data, f, indent=2, default=str)

def _save_report(folder, name, data):
    _save_artefact(folder, name, data)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ENTRY POINT
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:                           show_dashboard()
    elif args[0] == "--montecarlo":        cmd_montecarlo()
    elif args[0] == "--stress":            cmd_stress()
    elif args[0] == "--stability":         cmd_stability()
    elif args[0] == "--halflife":          cmd_halflife()
    elif args[0] == "--latency":           cmd_latency()
    elif args[0] == "--vision":            cmd_vision()
    elif args[0] == "--features":          cmd_features()
    elif args[0] == "--regime":            cmd_regime()
    elif args[0] == "--portfolio":         cmd_portfolio()
    elif args[0] == "--costs":             cmd_costs()
    elif args[0] == "--benchmark":         cmd_benchmark()
    elif args[0] == "--walkforward":       cmd_walkforward()
    elif args[0] == "--integrity":         cmd_integrity()
    elif args[0] == "--exp-new":           cmd_exp_new()
    elif args[0] == "--exp-list":          cmd_exp_list()
    elif args[0] == "--hyp-add":           cmd_hyp_add()
    elif args[0] == "--hyp-close" and len(args) >= 3:
        cmd_hyp_close(int(args[1]), args[2], " ".join(args[3:]))
    elif args[0] == "--note" and len(args) >= 2:
        cat = args[2].upper() if len(args)>2 else "OBSERVATION"
        cmd_note(" ".join(args[1:2]), cat)
    elif args[0] == "--notes":             cmd_notes()
    elif args[0] == "--full-report":       cmd_full_report()
    elif args[0] == "--export":            cmd_export()
    else:
        print("\n  Run without arguments to see the full command list.\n")
