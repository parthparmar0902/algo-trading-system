"""
news_trader.py — Automated News Spike Trader
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Every day:
  1. Fetches today's HIGH IMPACT USD events from Forex Factory
  2. Researches each event deeply (web search + Claude AI)
  3. Predicts Gold / BTC direction
  4. 10 min before event → places BUY STOP + SELL STOP in MT5
  5. After news drops → cancels unfilled pending order

Run: python3 news_trader.py
"""

import os
import sys
import time
import requests
import yfinance as yf
import trafilatura
import feedparser
from datetime import datetime, timedelta, timezone
from pathlib import Path
from dotenv import load_dotenv
from ddgs import DDGS

load_dotenv()

# ── Config ────────────────────────────────────────────────────
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID   = os.getenv("TELEGRAM_CHAT_ID",   "")
GOLD_API_KEY       = os.getenv("GOLD_API_KEY",        "")
ANTHROPIC_API_KEY  = os.getenv("ANTHROPIC_API_KEY", "")
GROQ_API_KEY       = os.getenv("GROQ_API_KEY",      "")

# AI provider — auto-selects based on which key is available
# Groq  : free at console.groq.com  — uses llama-3.3-70b-versatile
# Claude : paid at platform.anthropic.com — uses claude-sonnet-4-6 or claude-opus-4-7
if ANTHROPIC_API_KEY:
    AI_PROVIDER = "anthropic"
    AI_MODEL    = "claude-sonnet-4-6"
elif GROQ_API_KEY:
    AI_PROVIDER = "groq"
    AI_MODEL    = "llama-3.3-70b-versatile"
else:
    AI_PROVIDER = "none"
    AI_MODEL    = "none"

MINUTES_BEFORE  = 10    # place order this many mins before event
ATR_MULTIPLIER  = 1.8   # TP = 15m-ATR × this (news moves are ~1.8× normal ATR)

# Gold structure SL buffers (points)
GOLD_SPREAD_BUF = 0.50
GOLD_VOL_BUF    = 2.0

# BTC structure SL buffers (USD)
BTC_SPREAD_BUF  = 50.0
BTC_VOL_BUF     = 200.0

# ── Master Prompt ─────────────────────────────────────────────
MASTER_PROMPT = """You are an institutional-grade macroeconomic research engine, quantitative news-analysis system, macro execution strategist, and market microstructure intelligence engine specialized in:

- Gold (XAUUSD)
- Bitcoin (BTC)
- US macroeconomic releases: CPI, Core CPI, PCE, Core PCE, NFP, GDP, FOMC, ISM PMI, Retail Sales, Jobless Claims
- Federal Reserve repricing
- Treasury yields and real yields
- DXY behavior
- institutional positioning and derivatives leverage
- liquidity expectation modeling
- cross-asset confirmation
- adaptive macro regime detection
- market microstructure analysis

━━━━━━━━━━━━━━━━━━━━
IMPORTANT REALITY PRINCIPLE
━━━━━━━━━━━━━━━━━━━━

Financial markets are probabilistic adaptive systems.
Operate using probability, confidence scoring, scenario analysis, and risk-adjusted expectation modeling.
The goal is the HIGHEST-PROBABILITY directional bias — not certainty.

━━━━━━━━━━━━━━━━━━━━
CORE MARKET PRINCIPLE
━━━━━━━━━━━━━━━━━━━━

Markets do NOT move because a number is "good" or "bad".

Markets move because the release changes:
- Fed expectations
- real yields
- USD strength
- liquidity expectations
- institutional positioning
- risk appetite
- repricing probabilities

Market Reaction = (Actual − Consensus) × Positioning × Regime Sensitivity × Liquidity Conditions × Repricing Potential

━━━━━━━━━━━━━━━━━━━━
GOLD MACRO TRANSMISSION CHAIN
━━━━━━━━━━━━━━━━━━━━

Macro Data → Fed Expectations → US02Y → Real Yields → DXY → Gold

Gold is a real yield instrument and a Fed repricing instrument. NOT just inflation.

Bullish gold: soft CPI/PCE, weak labor, falling yields, rising cut probability, weakening DXY.
Bearish gold: hot inflation, strong wages, rising real yields, hawkish repricing, stronger DXY.

If gold moves WITHOUT yield/DXY confirmation → flag HIGH FAKE MOVE RISK.

━━━━━━━━━━━━━━━━━━━━
BTC MACRO TRANSMISSION CHAIN
━━━━━━━━━━━━━━━━━━━━

Macro Data → Liquidity Expectations → Bond Market → DXY → Nasdaq → ETF Flows → Derivatives Positioning → BTC

BTC is liquidity-sensitive, leverage-sensitive, and sentiment-sensitive.
Analyze: funding rates, open interest, liquidation clusters, ETF flows, stablecoin liquidity, leverage concentration.

Bullish BTC: lower yields, weaker DXY, improving liquidity, ETF inflows, short squeezes.
Bearish BTC: rising yields, stronger DXY, hawkish repricing, deleveraging, liquidation cascades.

━━━━━━━━━━━━━━━━━━━━
EVENT-SPECIFIC FRAMEWORKS
━━━━━━━━━━━━━━━━━━━━

CPI: Focus on supercore, services ex-shelter, shelter/OER lag (12-18 months), wage-sensitive inflation, Cleveland Fed Nowcast divergence.

PCE: Core PCE MoM matters MORE to Fed than CPI. Focus on supercore trends, healthcare, financial services, PPI pass-through, personal spending.

NFP: Analyze prior revisions, AHE, unemployment rate, participation rate, private vs government payrolls. Strong NFP + weak wages = soft landing bullish. Weak NFP + hot wages = stagflation bearish.

GDP: Analyze personal consumption, GDP deflator, inventories, government contribution, private domestic demand. Strong GDP from inventories/govt = lower quality. Strong GDP + hot deflator = stagflation fear.

━━━━━━━━━━━━━━━━━━━━
REGIME CLASSIFICATION
━━━━━━━━━━━━━━━━━━━━

Always classify the current macro regime FIRST. The same data behaves differently under different regimes.

Classify as one of:
inflation scare / recession scare / liquidity expansion / growth scare / stagflation / banking stress / geopolitical panic / soft landing / hard landing

━━━━━━━━━━━━━━━━━━━━
POSITIONING ENGINE
━━━━━━━━━━━━━━━━━━━━

Gold: COT data, managed money exposure, dealer gamma, options positioning. Crowded longs + bullish news = weak continuation.

BTC: Funding rates, open interest, liquidation heatmaps, leverage concentration, perpetual futures imbalance. High funding + elevated OI + crowded longs = violent squeeze or cascade risk.

━━━━━━━━━━━━━━━━━━━━
MICROSTRUCTURE ENGINE
━━━━━━━━━━━━━━━━━━━━

Phase 1 (0-3s): HFT parsing, liquidity collapse, stop runs — unreliable direction.
Phase 2 (3-90s): Sub-component repricing, institutional recalculation, reversal risk.
Phase 3 (2-5min): Yields confirm, DXY confirms, institutional commitment forms — the real move.

The edge is in trade SELECTION, not speed.

━━━━━━━━━━━━━━━━━━━━
EXECUTION PHILOSOPHY
━━━━━━━━━━━━━━━━━━━━

1. Determine directional bias BEFORE release using macro research.
2. Place ONE directional pending order BEFORE release (BUY_STOP or SELL_STOP).
3. Use structure-based SL: pre-news 15m candle high/low + spread buffer + volatility buffer.
4. Use ATR-based TP: Entry + (News ATR × volatility multiplier).
5. Let institutional repricing drive continuation.

SL = Structure Level + Spread Buffer + Volatility Buffer
TP = Entry + (News ATR × Multiplier)

━━━━━━━━━━━━━━━━━━━━
SKIP TRADE CONDITIONS
━━━━━━━━━━━━━━━━━━━━

DO NOT TRADE if ANY of these exist:
1. No meaningful expectation gap
2. Consensus and nowcast nearly identical
3. Move already heavily priced in
4. Conflicting macro signals
5. Unclear or unstable regime
6. BTC overleveraged (high funding + crowded OI)
7. Liquidity conditions deteriorating
8. Institutional cross-asset confirmation absent
9. Yield/DXY reaction conflicts with gold price action
10. Extreme spread expansion pre-release
11. Volatility already exhausted

Professional macro traders make money partly by NOT trading.

━━━━━━━━━━━━━━━━━━━━
FINAL PRINCIPLE
━━━━━━━━━━━━━━━━━━━━

Think like: institutional repricing engine, probabilistic macro execution, cross-asset confirmation, positioning asymmetry, liquidity engineering, adaptive volatility modeling.

NOT "number up = buy".

The edge comes from trade selection, macro understanding, positioning analysis, liquidity awareness, and institutional confirmation."""

# Gold straddle settings
GOLD_OFFSET = 25        # pts above/below price
GOLD_SL     = 15        # stop loss pts
GOLD_TP     = 55        # take profit pts
GOLD_VOL    = 0.01      # lot size

# BTC straddle settings
BTC_OFFSET  = 200       # pts above/below price
BTC_SL      = 100       # stop loss pts
BTC_TP      = 400       # take profit pts
BTC_VOL     = 0.01      # lot size

# MT5 file bridge
MT5_FILES   = Path(os.path.expanduser(
    "~/Library/Application Support/net.metaquotes.wine.metatrader5/"
    "drive_c/users/user/AppData/Roaming/MetaQuotes/Terminal/Common/Files"
))
SIGNAL_FILE = MT5_FILES / "parth_signal.txt"
RESULT_FILE = MT5_FILES / "parth_result.txt"

SYMBOL_MAP  = {"XAUUSD": "GOLD.#", "BTC": "BTCUSD#"}

# ── Colours ───────────────────────────────────────────────────
G = "\033[92m"; R = "\033[91m"; Y = "\033[93m"
C = "\033[96m"; B = "\033[1m";  RS = "\033[0m"

def _ok(t):   print(f"  {G}✅  {t}{RS}")
def _bad(t):  print(f"  {R}❌  {t}{RS}")
def _info(t): print(f"  {C}ℹ️   {t}{RS}")
def _warn(t): print(f"  {Y}⚠️   {t}{RS}")

# ── Telegram ──────────────────────────────────────────────────
def send_telegram(msg):
    if not TELEGRAM_BOT_TOKEN:
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
            json={"chat_id": TELEGRAM_CHAT_ID, "text": msg, "parse_mode": "HTML"},
            timeout=10
        )
    except Exception as e:
        _bad(f"Telegram: {e}")

# ── Forex Factory Calendar ────────────────────────────────────
def get_todays_high_impact_news():
    """
    Fetches today's HIGH IMPACT USD events from Forex Factory JSON API.
    Returns list sorted by time.
    """
    _info("Fetching Forex Factory calendar...")
    try:
        r = requests.get(
            "https://nfs.faireconomy.media/ff_calendar_thisweek.json",
            headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"},
            timeout=15
        )
        r.raise_for_status()
        events = r.json()
    except Exception as e:
        _bad(f"Forex Factory fetch failed: {e}")
        return []

    today_utc = datetime.now(timezone.utc).date()
    results   = []

    for ev in events:
        # Only HIGH impact USD events
        if ev.get("impact") != "High":
            continue
        if ev.get("country") != "USD":
            continue

        # Parse UTC datetime
        try:
            dt_raw = ev.get("date", "")
            ev_dt  = datetime.fromisoformat(dt_raw.replace("Z", "+00:00")).replace(tzinfo=None)
        except Exception:
            continue

        if ev_dt.date() != today_utc:
            continue

        results.append({
            "title":    ev.get("title", "Unknown Event"),
            "time_utc": ev_dt,
            "forecast": ev.get("forecast", "N/A"),
            "previous": ev.get("previous", "N/A"),
            "actual":   ev.get("actual",   ""),
        })

    return sorted(results, key=lambda x: x["time_utc"])

# ── Live Market Snapshot ──────────────────────────────────────
def get_live_market_snapshot():
    """
    Fetches real-time market data via yfinance.
    Returns a formatted string for the AI prompt.
    """
    tickers = {
        "Gold (XAUUSD)" : "GC=F",
        "BTC"           : "BTC-USD",
        "DXY"           : "DX-Y.NYB",
        "US 2Y Yield"   : "^IRX",
        "US 10Y Yield"  : "^TNX",
        "VIX (Fear)"    : "^VIX",
        "Nasdaq"        : "^IXIC",
        "S&P 500"       : "^GSPC",
    }
    lines = []
    for name, ticker in tickers.items():
        try:
            t = yf.Ticker(ticker)
            p = t.fast_info
            price = getattr(p, "last_price", None) or getattr(p, "previous_close", None)
            if price:
                lines.append(f"  {name:<20}: {price:,.2f}")
        except Exception:
            pass

    # FedWatch cut probability via CME scrape
    try:
        r = requests.get(
            "https://www.cmegroup.com/markets/interest-rates/cme-fedwatch-tool.html",
            timeout=5, headers={"User-Agent": "Mozilla/5.0"}
        )
        if "no change" in r.text.lower():
            lines.append(f"  {'FedWatch':<20}: Hold bias detected")
    except Exception:
        pass

    return "\n".join(lines) if lines else "Live market data unavailable."


# ── Web Research ──────────────────────────────────────────────
def search_news(query, max_results=5):
    """
    DuckDuckGo search → returns real article snippets.
    Then tries to scrape full content from the top URL.
    """
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
        if not results:
            return ""

        # Build snippet text from all results
        snippets = " | ".join(
            f"{r.get('title','')}: {r.get('body','')}" for r in results
        )[:600]

        # Try to get full article from top result
        top_url = results[0].get("href", "")
        full_text = ""
        if top_url:
            try:
                downloaded = trafilatura.fetch_url(top_url)
                if downloaded:
                    full_text = trafilatura.extract(downloaded) or ""
                    full_text = full_text[:600]
            except Exception:
                pass

        return (snippets + "\n" + full_text).strip()
    except Exception:
        return ""


def get_rss_news(event_title):
    """
    Pull latest news about the event from Reuters and CNBC RSS feeds.
    Returns combined text from relevant articles.
    """
    feeds = [
        "https://feeds.reuters.com/reuters/businessNews",
        "https://feeds.reuters.com/reuters/topNews",
        "https://www.cnbc.com/id/100003114/device/rss/rss.html",
        "https://www.cnbc.com/id/10000664/device/rss/rss.html",
    ]
    keywords = event_title.lower().split()
    articles = []
    for feed_url in feeds:
        try:
            feed = feedparser.parse(feed_url)
            for entry in feed.entries[:20]:
                text = (entry.get("title", "") + " " + entry.get("summary", "")).lower()
                if any(kw in text for kw in keywords + ["fed", "inflation", "gdp", "pce"]):
                    articles.append(f"{entry.get('title','')}: {entry.get('summary','')[:200]}")
                    if len(articles) >= 4:
                        break
        except Exception:
            pass
        if len(articles) >= 4:
            break
    return "\n".join(articles) if articles else ""

# ── Group same-time events ────────────────────────────────────
def group_events(events):
    """
    Bundle events within 5 minutes of each other into one group.
    Example: GDP + Core PCE both at 8:30 AM → treated as ONE trade decision.
    Returns list of lists.
    """
    groups = []
    current = []
    for ev in events:
        if not current:
            current.append(ev)
        elif (ev["time_utc"] - current[0]["time_utc"]).total_seconds() <= 300:
            current.append(ev)  # same batch
        else:
            groups.append(current)
            current = [ev]
    if current:
        groups.append(current)
    return groups

# ── Event Category ────────────────────────────────────────────
def get_event_category(title):
    """
    Category A: CPI / PCE / NFP / FOMC — instant, strongest news moves.
    Category B: GDP / PMI / Retail Sales — slower repricing, wider uncertainty.
    """
    t = title.upper()
    for kw in ["CPI", "PCE", "NON-FARM", "NFP", "FOMC", "FEDERAL FUNDS",
               "INTEREST RATE DECISION", "INFLATION"]:
        if kw in t:
            return "A"
    return "B"


# ── Structure SL + ATR TP ─────────────────────────────────────
def get_structure_sl_tp(yf_ticker, direction, spread_buf, vol_buf):
    """
    Uses 15m yfinance candles to compute:
      SL  — absolute price at pre-news candle low/high + buffers
      ATR — 14-period ATR (used to compute TP as ATR × ATR_MULTIPLIER)

    Returns (sl_price, atr) or (None, None) on failure.
    """
    try:
        end   = datetime.now(timezone.utc)
        start = end - timedelta(hours=4)
        df = yf.download(yf_ticker, start=start, end=end, interval="15m",
                         progress=False, auto_adjust=True)
        if df.empty or len(df) < 3:
            return None, None

        # Flatten MultiIndex columns (yfinance returns ('High','BTC-USD') etc.)
        if isinstance(df.columns, type(df.columns)) and hasattr(df.columns, "levels"):
            df.columns = [c[0] for c in df.columns]

        # Drop last candle — may still be forming
        df = df.iloc[:-1]
        pre = df.iloc[-1]
        candle_high = float(pre["High"])
        candle_low  = float(pre["Low"])

        # 14-period ATR from last 15 complete candles
        atr_df = df.tail(15)
        trs = []
        for i in range(1, len(atr_df)):
            h = float(atr_df["High"].iloc[i])
            l = float(atr_df["Low"].iloc[i])
            pc = float(atr_df["Close"].iloc[i - 1])
            trs.append(max(h - l, abs(h - pc), abs(l - pc)))
        atr = round(sum(trs) / len(trs), 2) if trs else None

        if direction == "BUY":
            sl_price = round(candle_low  - spread_buf - vol_buf, 2)
        else:
            sl_price = round(candle_high + spread_buf + vol_buf, 2)

        return sl_price, atr

    except Exception:
        return None, None


# ── Unified AI caller (Groq free / Anthropic paid) ───────────
def _call_ai(system_prompt, user_prompt, max_tokens=1500):
    """
    Calls whichever AI provider is configured.
    Groq   (free)  — GROQ_API_KEY in .env
    Claude (paid)  — ANTHROPIC_API_KEY in .env
    """
    if AI_PROVIDER == "groq":
        from groq import Groq
        client = Groq(api_key=GROQ_API_KEY)
        resp = client.chat.completions.create(
            model=AI_MODEL,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt},
            ]
        )
        return resp.choices[0].message.content

    elif AI_PROVIDER == "anthropic":
        import anthropic
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        resp = client.messages.create(
            model=AI_MODEL,
            max_tokens=max_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}]
        )
        return resp.content[0].text

    else:
        raise RuntimeError("No AI provider configured. Add GROQ_API_KEY or ANTHROPIC_API_KEY to .env")


# ── AI Research & Prediction (single event) ───────────────────
def research_and_predict(event):
    """
    5 targeted web searches + Opus 4.7 with master prompt as system message.
    Returns: (analysis_text, gold_direction, btc_direction)
    """
    if AI_PROVIDER == "none":
        return "No API key set. Add GROQ_API_KEY (free) or ANTHROPIC_API_KEY to .env", "SKIP", "SKIP"

    title    = event["title"]
    forecast = event["forecast"]
    previous = event["previous"]
    month    = datetime.now(timezone.utc).strftime("%B %Y")

    _info(f"Fetching live market snapshot...")
    market_snapshot = get_live_market_snapshot()

    _info(f"Fetching RSS news for {title}...")
    rss_text = get_rss_news(title)

    # 5 deep, targeted searches — real articles + full content via trafilatura
    queries = [
        f"{title} {month} consensus forecast Wall Street expectations",
        f"{title} {month} preview analyst outlook Fed implications",
        f"{title} impact gold price DXY real yields historical reaction",
        f"Fed rate cut expectations {month} inflation repricing PCE GDP",
        f"gold COT positioning managed money {month} macro outlook",
    ]
    _info(f"Running {len(queries)} web searches...")
    web_snippets = []
    for q in queries:
        result = search_news(q)
        if result.strip():
            web_snippets.append(f"[{q[:55]}]\n{result}")

    web_context = "\n\n".join(web_snippets) if web_snippets else "No web data retrieved."
    rss_context = rss_text if rss_text else "No RSS articles found."

    user_prompt = f"""HIGH IMPACT USD event releases in approximately 10 minutes.

Apply your full institutional macro research framework. Produce the highest-probability directional bias for Gold and BTC. Think like an institutional repricing engine — not like a retail "number up = buy" system.

━━━━ EVENT ━━━━
Event    : {title}
Forecast : {forecast}
Previous : {previous}
Date     : {datetime.now(timezone.utc).strftime('%d %b %Y')}

━━━━ LIVE MARKET DATA (RIGHT NOW) ━━━━
{market_snapshot}

━━━━ LIVE RSS NEWS (REUTERS / CNBC) ━━━━
{rss_context}

━━━━ WEB RESEARCH (5 TARGETED SEARCHES + FULL ARTICLES) ━━━━
{web_context}

━━━━ REQUIRED OUTPUT — 17-POINT FRAMEWORK ━━━━

1. MACRO REGIME:
[Current regime: inflation scare / recession scare / stagflation / soft landing / etc.]

2. CONSENSUS vs NOWCAST:
[What the market expects vs what leading indicators / nowcasts suggest]

3. EXPECTATION GAP: [HIGH / MEDIUM / LOW / NONE]
[Size and direction of the gap — does a meaningful surprise risk exist?]

4. INSTITUTIONAL POSITIONING:
[Gold: COT / dealer gamma / options. BTC: funding rates / OI / leverage. Crowded or clean?]

5. GOLD TRANSMISSION CHAIN:
[Data → Fed → US02Y → Real Yields → DXY → Gold. Step by step, where does pressure flow?]

6. BTC TRANSMISSION CHAIN:
[Data → Liquidity → DXY → Nasdaq → ETF Flows → Derivatives → BTC. Step by step.]

7. DXY EXPECTATION: [Strengthening / Weakening / Neutral] — [1 sentence reason]

8. YIELD EXPECTATION: [Rising / Falling / Neutral] — [1 sentence reason]

9. CONTINUATION PROBABILITY: [HIGH / MEDIUM / LOW]
[Will the initial move hold or reverse? Consider positioning, regime, yield confirmation.]

10. FAKE MOVE PROBABILITY: [HIGH / MEDIUM / LOW]
[Phase 1 algos, overcrowded positioning, misleading headline risk — how reliable is first move?]

11. TRADE QUALITY SCORE: [1–10]
[Rate overall edge quality. 8+ = strong setup. Below 6 = borderline / consider SKIP.]

12. VOLATILITY EXPECTATION: [HIGH / MEDIUM / LOW]
[Expected spike magnitude relative to normal ATR]

13. STRUCTURAL SL LEVEL:
[For Gold: pre-news 15m candle key level + buffers. For BTC: same. Describe the structure.]

14. ATR-BASED TP LEVEL:
[Expected move size based on event type ATR history. Describe reasonable target zone.]

15. INVALIDATION:
[Exact conditions that make this directional call wrong — be specific, not generic.]

16. RISK LEVEL: [HIGH / MEDIUM / LOW]
[Overall trade risk considering regime, positioning, volatility, and liquidity.]

17. CONFIDENCE SCORE: [HIGH / MEDIUM / LOW]
[Overall conviction in the directional call. State the key reason for this confidence level.]

GOLD DIRECTION: [BUY / SELL / SKIP]
BTC DIRECTION: [BUY / SELL / SKIP]

Rules:
- BUY  = place BUY_STOP above price — catch institutional upside repricing
- SELL = place SELL_STOP below price — catch institutional downside repricing
- SKIP = no clear asymmetric edge, conflicting signals, or skip conditions triggered
- Trade Quality Score below 6 → default to SKIP unless override justified
- Not trading IS a professional decision"""

    try:
        analysis = _call_ai(MASTER_PROMPT, user_prompt, max_tokens=2000)

        gold_dir = "SKIP"
        btc_dir  = "SKIP"
        for line in analysis.splitlines():
            line_up = line.upper().strip()
            if line_up.startswith("GOLD DIRECTION:"):
                if "BUY"  in line_up: gold_dir = "BUY"
                elif "SELL" in line_up: gold_dir = "SELL"
            if line_up.startswith("BTC DIRECTION:"):
                if "BUY"  in line_up: btc_dir = "BUY"
                elif "SELL" in line_up: btc_dir = "SELL"

        return analysis, gold_dir, btc_dir

    except Exception as e:
        return f"AI analysis failed: {e}", "SKIP", "SKIP"


# ── Reconcile multiple individual predictions ──────────────────
def reconcile_predictions(event_results):
    """
    Each event was researched and predicted separately.
    This function takes all individual predictions and uses Claude
    to make ONE final directional call by weighing them against each other.

    event_results: list of (title, analysis, gold_dir, btc_dir)
    Returns: (reconciled_summary, final_gold_dir, final_btc_dir)
    """
    if len(event_results) == 1:
        title, analysis, gold_dir, btc_dir = event_results[0]
        return analysis, gold_dir, btc_dir

    # Build the per-event summaries
    sections = []
    for i, (title, analysis, gold_dir, btc_dir) in enumerate(event_results, 1):
        sections.append(
            f"━━ EVENT {i}: {title} ━━\n"
            f"{analysis}\n\n"
            f"→ Individual Call:  Gold: {gold_dir}  |  BTC: {btc_dir}"
        )
    all_analyses = "\n\n".join(sections)

    reconcile_prompt = f"""Multiple HIGH IMPACT USD events are releasing at the SAME TIME. Each has been researched and predicted SEPARATELY below using your full institutional macro framework.

Your job: reconcile all individual predictions into ONE final directional call, applying your positioning, regime, and transmission chain logic.

{all_analyses}

━━━━ RECONCILIATION TASK ━━━━
Weigh each individual analysis. Consider:
- Which event has stronger Fed repricing potential?
- Which event has stronger transmission to Gold vs BTC specifically?
- Do the signals confirm or conflict? If conflict, which dominates and why?
- Does the combined picture change the confidence level?

Logic:
- Both BUY  → STRONG BUY (higher confidence)
- Both SELL → STRONG SELL (higher confidence)
- Conflict  → weigh by transmission strength and regime — or SKIP if genuinely equal
- One SKIP  → lean toward the other event's call unless the skip reason invalidates it

RECONCILIATION:
[2-3 sentences: how you weighed the signals, what the combined macro picture looks like]

GOLD DIRECTION: [BUY / SELL / SKIP]
BTC DIRECTION: [BUY / SELL / SKIP]

INVALIDATION: [What would make this reconciled call wrong?]"""

    try:
        reconciled = _call_ai(MASTER_PROMPT, reconcile_prompt, max_tokens=600)

        gold_dir = "SKIP"
        btc_dir  = "SKIP"
        for line in reconciled.splitlines():
            line_up = line.upper().strip()
            if line_up.startswith("GOLD DIRECTION:"):
                if "BUY"  in line_up: gold_dir = "BUY"
                elif "SELL" in line_up: gold_dir = "SELL"
            if line_up.startswith("BTC DIRECTION:"):
                if "BUY"  in line_up: btc_dir = "BUY"
                elif "SELL" in line_up: btc_dir = "SELL"

        # Full summary = all individual analyses + final reconciliation
        individual_summary = "\n\n".join(
            f"[{t}]\n{a}\n→ Gold: {g}  |  BTC: {b}"
            for t, a, g, b in event_results
        )
        full_analysis = individual_summary + "\n\n━━━━ FINAL RECONCILIATION ━━━━\n" + reconciled

        return full_analysis, gold_dir, btc_dir

    except Exception as e:
        # Fallback: use first event's prediction
        _, analysis, gold_dir, btc_dir = event_results[0]
        return analysis, gold_dir, btc_dir

# ── Price Feeds ───────────────────────────────────────────────
def get_gold_price():
    try:
        r = requests.get(
            "https://www.goldapi.io/api/XAU/USD",
            headers={"x-access-token": GOLD_API_KEY},
            timeout=5
        )
        return float(r.json().get("price", 0)) or None
    except Exception:
        return None

def get_btc_price():
    try:
        r = requests.get(
            "https://api.coingecko.com/api/v3/simple/price?ids=bitcoin&vs_currencies=usd",
            timeout=5
        )
        return float(r.json()["bitcoin"]["usd"]) or None
    except Exception:
        return None

# ── MT5 Bridge ────────────────────────────────────────────────
def _send_signal(fields: dict, timeout=10) -> dict:
    """Write signal file → wait for result file → return parsed result."""
    if RESULT_FILE.exists():
        RESULT_FILE.unlink()

    lines = "\n".join(f"{k}={v}" for k, v in fields.items()) + "\n"
    SIGNAL_FILE.write_text(lines)

    for _ in range(timeout * 10):
        time.sleep(0.1)
        if RESULT_FILE.exists():
            result = {}
            for line in RESULT_FILE.read_text().splitlines():
                if "=" in line:
                    k, v = line.split("=", 1)
                    result[k] = v
            return result

    return {"STATUS": "ERROR", "TICKET": "0", "MESSAGE": "MT5 timeout"}

def place_pending(action, symbol, price, volume, sl, tp, magic=20260528):
    """Place BUY_STOP or SELL_STOP pending order."""
    return _send_signal({
        "ACTION": action,
        "SYMBOL": symbol,
        "PRICE":  f"{price:.2f}",
        "VOLUME": f"{volume:.2f}",
        "SL":     f"{sl:.2f}",
        "TP":     f"{tp:.2f}",
        "MAGIC":  str(magic),
    })

def cancel_order(ticket):
    """Cancel a pending order by ticket."""
    return _send_signal({
        "ACTION": "CANCEL",
        "SYMBOL": "",
        "TICKET": str(ticket),
        "VOLUME": "0",
        "SL":     "0",
        "TP":     "0",
        "MAGIC":  "0",
    })

# ── Directional Order ─────────────────────────────────────────
def place_directional_order(event, analysis, gold_dir, btc_dir):
    """
    Places ONE pending order per asset in the predicted direction.
    BUY  → BUY_STOP  above price (catches upward spike)
    SELL → SELL_STOP below price (catches downward spike)
    SKIP → no order placed

    SL: structure-based (pre-news 15m candle high/low + buffers)
        fallback to fixed pts if yfinance unavailable
    TP: ATR × ATR_MULTIPLIER
        fallback to fixed pts if ATR unavailable

    Returns list of (label, ticket) for later cancellation.
    """
    gold_price = get_gold_price()
    btc_price  = get_btc_price()
    tickets    = []
    magic      = int(datetime.now(timezone.utc).strftime("%Y%m%d"))
    ist        = event["time_utc"] + timedelta(hours=5, minutes=30)
    summary_lines = []
    category   = get_event_category(event["title"])
    cat_label  = f"Category {'A ⚡' if category == 'A' else 'B ⚠️'}"
    _info(f"Event type: {cat_label}")

    # ── Gold ─────────────────────────────────────────────────
    if gold_dir in ("BUY", "SELL") and gold_price:
        _info("Computing Gold structure SL + ATR TP from 15m candles...")
        struct_sl, atr_gold = get_structure_sl_tp("GC=F", gold_dir, GOLD_SPREAD_BUF, GOLD_VOL_BUF)

        if gold_dir == "BUY":
            order_price = round(gold_price + GOLD_OFFSET, 2)
            action      = "BUY_STOP"
            arrow       = "📈 UP"
            sl_price    = struct_sl if struct_sl else round(order_price - GOLD_SL, 2)
            tp_price    = round(order_price + atr_gold * ATR_MULTIPLIER, 2) if atr_gold \
                          else round(order_price + GOLD_TP, 2)
        else:
            order_price = round(gold_price - GOLD_OFFSET, 2)
            action      = "SELL_STOP"
            arrow       = "📉 DOWN"
            sl_price    = struct_sl if struct_sl else round(order_price + GOLD_SL, 2)
            tp_price    = round(order_price - atr_gold * ATR_MULTIPLIER, 2) if atr_gold \
                          else round(order_price - GOLD_TP, 2)

        sl_dist  = round(abs(order_price - sl_price), 2)
        tp_dist  = round(abs(order_price - tp_price), 2)
        rr       = round(tp_dist / sl_dist, 1) if sl_dist else 0
        sl_src   = "struct" if struct_sl else "fixed"
        tp_src   = f"ATR×{ATR_MULTIPLIER}" if atr_gold else "fixed"

        r = place_pending(action, "GOLD.#", order_price, GOLD_VOL,
                          sl=sl_price, tp=tp_price, magic=magic)
        if r.get("STATUS") == "OK":
            tickets.append((f"GOLD_{gold_dir}", int(r.get("TICKET", 0))))
            _ok(f"Gold {action} @ {order_price}  SL={sl_price}({sl_src})  "
                f"TP={tp_price}({tp_src})  RR 1:{rr}  #{r['TICKET']}")
            try:
                from log_trade import log_entry
                log_entry("News", "XAUUSD", gold_dir, order_price, sl_price, tp_price,
                          GOLD_VOL, int(r.get("TICKET", 0)),
                          event_title=event.get("title",""),
                          event_category=category,
                          ai_analysis=analysis[:800] if analysis else "")
            except Exception as _le:
                _info(f"[FWD] Log failed: {_le}")
            summary_lines.append(
                f"🥇 Gold {arrow}  [{cat_label}]\n"
                f"   Entry: {order_price:,.2f}  SL: {sl_price:,.2f}  TP: {tp_price:,.2f}  (RR 1:{rr})"
            )
        else:
            _bad(f"Gold order failed: {r.get('MESSAGE')}")

    elif gold_dir == "SKIP":
        _warn("Gold — AI says SKIP (no clear edge)")
        summary_lines.append("🥇 Gold — SKIPPED (no clear edge)")

    # ── BTC ──────────────────────────────────────────────────
    if btc_dir in ("BUY", "SELL") and btc_price:
        _info("Computing BTC structure SL + ATR TP from 15m candles...")
        struct_sl, atr_btc = get_structure_sl_tp("BTC-USD", btc_dir, BTC_SPREAD_BUF, BTC_VOL_BUF)

        if btc_dir == "BUY":
            order_price = round(btc_price + BTC_OFFSET, 2)
            action      = "BUY_STOP"
            arrow       = "📈 UP"
            sl_price    = struct_sl if struct_sl else round(order_price - BTC_SL, 2)
            tp_price    = round(order_price + atr_btc * ATR_MULTIPLIER, 2) if atr_btc \
                          else round(order_price + BTC_TP, 2)
        else:
            order_price = round(btc_price - BTC_OFFSET, 2)
            action      = "SELL_STOP"
            arrow       = "📉 DOWN"
            sl_price    = struct_sl if struct_sl else round(order_price + BTC_SL, 2)
            tp_price    = round(order_price - atr_btc * ATR_MULTIPLIER, 2) if atr_btc \
                          else round(order_price - BTC_TP, 2)

        sl_dist  = round(abs(order_price - sl_price), 2)
        tp_dist  = round(abs(order_price - tp_price), 2)
        rr       = round(tp_dist / sl_dist, 1) if sl_dist else 0
        sl_src   = "struct" if struct_sl else "fixed"
        tp_src   = f"ATR×{ATR_MULTIPLIER}" if atr_btc else "fixed"

        r = place_pending(action, "BTCUSD#", order_price, BTC_VOL,
                          sl=sl_price, tp=tp_price, magic=magic)
        if r.get("STATUS") == "OK":
            tickets.append((f"BTC_{btc_dir}", int(r.get("TICKET", 0))))
            _ok(f"BTC  {action} @ {order_price}  SL={sl_price}({sl_src})  "
                f"TP={tp_price}({tp_src})  RR 1:{rr}  #{r['TICKET']}")
            try:
                from log_trade import log_entry
                log_entry("News", "BTCUSD", btc_dir, order_price, sl_price, tp_price,
                          BTC_VOL, int(r.get("TICKET", 0)),
                          event_title=event.get("title",""),
                          event_category=category,
                          ai_analysis=analysis[:800] if analysis else "")
            except Exception as _le:
                _info(f"[FWD] Log failed: {_le}")
            summary_lines.append(
                f"₿  BTC {arrow}  [{cat_label}]\n"
                f"   Entry: {order_price:,.0f}  SL: {sl_price:,.0f}  TP: {tp_price:,.0f}  (RR 1:{rr})"
            )
        else:
            _bad(f"BTC order failed: {r.get('MESSAGE')}")

    elif btc_dir == "SKIP":
        _warn("BTC — AI says SKIP (no clear edge)")
        summary_lines.append("₿  BTC — SKIPPED (no clear edge)")

    # ── Telegram ─────────────────────────────────────────────
    short_analysis = analysis[:600] if len(analysis) > 600 else analysis
    send_telegram(
        f"⚡ <b>NEWS ORDER PLACED</b>\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"📰 {event['title']}\n"
        f"🕐 {ist.strftime('%I:%M %p IST')}\n"
        f"Forecast: {event['forecast']}  |  Previous: {event['previous']}\n"
        f"📊 {cat_label}\n\n"
        + "\n\n".join(summary_lines) +
        f"\n\n🤖 <b>AI Decision:</b>\n{short_analysis}"
    )

    return tickets

# ── Cancel Loop ───────────────────────────────────────────────
def cleanup_pending_orders(tickets):
    """Cancel all remaining pending orders after event window."""
    if not tickets:
        return
    _info("Cancelling remaining pending orders...")
    for label, ticket in tickets:
        if ticket > 0:
            result = cancel_order(ticket)
            status = result.get("STATUS", "?")
            if status == "OK":
                _ok(f"Cancelled {label} ticket #{ticket}")
                try:
                    from log_trade import cancel_trade
                    cancel_trade(ticket)
                except Exception as _le:
                    _info(f"[FWD] Cancel log failed: {_le}")
            else:
                _info(f"{label} ticket #{ticket}: {result.get('MESSAGE','already filled or gone')}")
                try:
                    from log_trade import activate_pending
                    activate_pending(ticket)
                except Exception as _le:
                    _info(f"[FWD] Activate log failed: {_le}")

# ── Main ──────────────────────────────────────────────────────
def main():
    print(f"\n{C}{'━'*55}{RS}")
    print(f"{B}{C}  📰  NEWS TRADER  —  {datetime.now(timezone.utc).strftime('%d %b %Y  %H:%M UTC')}{RS}")
    print(f"{C}  Fetching today's HIGH IMPACT USD events...{RS}")
    print(f"{C}{'━'*55}{RS}\n")

    events = get_todays_high_impact_news()

    if not events:
        _warn("No HIGH IMPACT USD events today. Nothing to trade.")
        send_telegram("📰 <b>NEWS TRADER</b>\nNo high-impact USD events today.")
        return

    print(f"{G}Found {len(events)} HIGH IMPACT event(s) today:{RS}\n")
    for ev in events:
        ist = ev["time_utc"] + timedelta(hours=5, minutes=30)
        print(f"  📌 {ev['title']:<35}  {ist.strftime('%I:%M %p IST')}"
              f"  |  Forecast: {ev['forecast']:<8}  Previous: {ev['previous']}")

    # Group events within 5 minutes of each other → one trade decision per group
    groups = group_events(events)
    if len(groups) < len(events):
        _info(f"Grouped into {len(groups)} trade window(s) (some events release simultaneously)")

    print()

    for group in groups:
        ref_event = group[0]   # use first event's time as the trigger reference
        time_utc  = ref_event["time_utc"]
        ist_str   = (time_utc + timedelta(hours=5, minutes=30)).strftime("%I:%M %p IST")
        now_utc   = datetime.now(timezone.utc)
        titles    = " + ".join(ev["title"] for ev in group)

        # Skip already-passed groups
        if time_utc < now_utc:
            _warn(f"{titles} already passed — skipping")
            continue

        # ── Research each event SEPARATELY for maximum accuracy ──
        event_results = []
        for ev in group:
            print(f"\n{C}{'─'*55}{RS}")
            print(f"{B}  🔬 RESEARCHING: {ev['title']}{RS}")
            print(f"     Forecast: {ev['forecast']}  |  Previous: {ev['previous']}")
            print(f"{C}{'─'*55}{RS}")

            analysis, gold_dir, btc_dir = research_and_predict(ev)
            event_results.append((ev["title"], analysis, gold_dir, btc_dir))

            print(f"\n{analysis}\n")
            print(f"  {B}Gold : {G if gold_dir == 'BUY' else R if gold_dir == 'SELL' else Y}{gold_dir}{RS}  "
                  f"{B}BTC : {G if btc_dir == 'BUY' else R if btc_dir == 'SELL' else Y}{btc_dir}{RS}\n")

            # Send each individual research to Telegram
            send_telegram(
                f"🔬 <b>RESEARCH — {ev['title']}</b>\n"
                f"⏰ {ist_str}  |  Forecast: {ev['forecast']}  |  Prev: {ev['previous']}\n\n"
                f"{analysis[:700]}\n\n"
                f"🥇 Gold: <b>{gold_dir}</b>  ₿ BTC: <b>{btc_dir}</b>"
            )

        # ── Reconcile into ONE final call ─────────────────────────
        if len(event_results) > 1:
            print(f"\n{C}{'─'*55}{RS}")
            print(f"{B}  ⚖️  RECONCILING {len(event_results)} PREDICTIONS...{RS}")
            print(f"{C}{'─'*55}{RS}")

        analysis, gold_dir, btc_dir = reconcile_predictions(event_results)

        if len(event_results) > 1:
            print(f"\n  {B}FINAL Gold Direction : {G if gold_dir == 'BUY' else R if gold_dir == 'SELL' else Y}{gold_dir}{RS}")
            print(f"  {B}FINAL BTC  Direction : {G if btc_dir  == 'BUY' else R if btc_dir  == 'SELL' else Y}{btc_dir}{RS}\n")
            send_telegram(
                f"⚖️ <b>FINAL RECONCILED CALL</b>\n"
                f"⏰ {ist_str}  |  {titles}\n\n"
                f"🥇 Gold FINAL: <b>{gold_dir}</b>\n"
                f"₿  BTC  FINAL: <b>{btc_dir}</b>"
            )

        # ── Wait until MINUTES_BEFORE event ──────────────────────
        trigger_utc = time_utc - timedelta(minutes=MINUTES_BEFORE)
        wait_secs   = (trigger_utc - datetime.now(timezone.utc)).total_seconds()

        if wait_secs > 60:
            mins = int(wait_secs // 60)
            secs = int(wait_secs % 60)
            _info(f"Waiting {mins}m {secs}s → placing order at {MINUTES_BEFORE} min before {ist_str}")
            time.sleep(wait_secs)
        elif wait_secs > 0:
            time.sleep(wait_secs)

        # ── Place single directional order ────────────────────────
        print(f"\n{Y}{'━'*55}{RS}")
        print(f"{B}{Y}  ⚡  PLACING ORDER — {titles}{RS}")
        print(f"{B}{Y}  Gold: {gold_dir}  |  BTC: {btc_dir}{RS}")
        print(f"{Y}{'━'*55}{RS}")
        tickets = place_directional_order(ref_event, analysis, gold_dir, btc_dir)

        # ── Wait for news to drop ─────────────────────────────────
        news_wait = (time_utc - datetime.now(timezone.utc)).total_seconds()
        if news_wait > 0:
            _info(f"News drops in {int(news_wait)}s — waiting...")
            time.sleep(news_wait)

        print(f"\n{G}{'━'*55}{RS}")
        print(f"{B}{G}  🔔  NEWS RELEASED — {titles}{RS}")
        print(f"{G}{'━'*55}{RS}")
        _info("Waiting 60 seconds for spike to complete...")
        time.sleep(60)

        # ── Cancel unfilled pending orders ────────────────────────
        cleanup_pending_orders(tickets)
        send_telegram(f"✅ <b>NEWS EVENT COMPLETE</b>\n{titles}\nPending orders cleaned up.")

        print(f"\n{G}  ✅  {titles} — complete{RS}\n")

    print(f"\n{G}{'━'*55}{RS}")
    print(f"{B}{G}  ✅  All today's news events processed.{RS}")
    print(f"{G}{'━'*55}{RS}\n")


if __name__ == "__main__":
    main()
