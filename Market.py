# ==============================================================
#   PARTH'S INSTITUTIONAL ANALYSIS SYSTEM v1.0
#   Assets  : XAUUSD | BTC/USD | ETH/USD | SOL/USD
#   Output  : Terminal Report + Visual Chart + Telegram Alert
#   Data    : Yahoo Finance (Free)
#   Author  : Built for Parth Parmar — Ahmedabad, India
# ==============================================================

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.dates as mdates
import requests
import os
import warnings
from datetime import datetime

warnings.filterwarnings('ignore')

# ──────────────────────────────────────────────────────────────
#  CONFIGURATION — EDIT THESE
# ──────────────────────────────────────────────────────────────
TELEGRAM_BOT_TOKEN = "YOUR_BOT_TOKEN_HERE"    # ← Paste your Telegram bot token
TELEGRAM_CHAT_ID   = "YOUR_CHAT_ID_HERE"      # ← Paste your Telegram chat ID

SAVE_DIR = os.path.dirname(os.path.abspath(__file__))   # Same folder as this file

ASSETS = {
    "XAUUSD" : "GC=F",
    "BTC/USD" : "BTC-USD",
    "ETH/USD" : "ETH-USD",
    "SOL/USD" : "SOL-USD",
}

# ──────────────────────────────────────────────────────────────
#  YOUR TRADE HISTORY — Add real trades here after each trade
#  Format: entry/exit price, direction (LONG/SHORT), result, R:R
# ──────────────────────────────────────────────────────────────
MY_TRADES = [
    # Example entries — replace with your real trades
    # {'asset':'XAUUSD','entry':2300,'exit':2380,'direction':'LONG','result':'WIN','rr':3.2},
    # {'asset':'BTC/USD','entry':60000,'exit':58000,'direction':'LONG','result':'LOSS','rr':-1.0},
]

# ──────────────────────────────────────────────────────────────
#  TERMINAL STYLES
# ──────────────────────────────────────────────────────────────
BOLD  = "\033[1m"
GREEN = "\033[92m"
RED   = "\033[91m"
CYAN  = "\033[96m"
YELLOW= "\033[93m"
RESET = "\033[0m"
LINE  = "─" * 58
DLINE = "═" * 58

def header(text):
    print(f"\n{CYAN}{DLINE}{RESET}")
    print(f"{BOLD}{CYAN}  {text}{RESET}")
    print(f"{CYAN}{DLINE}{RESET}")

def subheader(text):
    print(f"\n{YELLOW}  {LINE}{RESET}")
    print(f"{BOLD}{YELLOW}  {text}{RESET}")
    print(f"{YELLOW}  {LINE}{RESET}")

def ok(text):   print(f"  {GREEN}✅  {text}{RESET}")
def warn(text): print(f"  {YELLOW}⚠️   {text}{RESET}")
def bad(text):  print(f"  {RED}❌  {text}{RESET}")
def info(text): print(f"  {CYAN}ℹ️   {text}{RESET}")

# ──────────────────────────────────────────────────────────────
#  STEP 1 — FETCH DATA
# ──────────────────────────────────────────────────────────────
def fetch_data(ticker, period="3mo", interval="1h"):
    df = yf.download(ticker, period=period, interval=interval,
                     progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df

# ──────────────────────────────────────────────────────────────
#  STEP 2 — CALCULATE INDICATORS (No external ta library needed)
# ──────────────────────────────────────────────────────────────
def ema(series, window):
    return series.ewm(span=window, adjust=False).mean()

def rsi(series, window=14):
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(window).mean()
    loss  = (-delta.clip(upper=0)).rolling(window).mean()
    rs    = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def macd(series, fast=12, slow=26, signal=9):
    macd_line   = ema(series, fast) - ema(series, slow)
    signal_line = ema(macd_line, signal)
    histogram   = macd_line - signal_line
    return macd_line, signal_line, histogram

def atr(high, low, close, window=14):
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low  - close.shift()).abs()
    ], axis=1).max(axis=1)
    return tr.rolling(window).mean()

def bollinger(series, window=20, std_dev=2):
    mid   = series.rolling(window).mean()
    std   = series.rolling(window).std()
    upper = mid + std_dev * std
    lower = mid - std_dev * std
    return upper, mid, lower

def calculate_indicators(df):
    c = df['Close']
    h = df['High']
    l = df['Low']

    df['EMA20']  = ema(c, 20)
    df['EMA50']  = ema(c, 50)
    df['EMA200'] = ema(c, 200)
    df['RSI']    = rsi(c, 14)

    df['MACD'], df['MACD_Signal'], df['MACD_Hist'] = macd(c)
    df['ATR']    = atr(h, l, c, 14)
    df['BB_Upper'], df['BB_Mid'], df['BB_Lower'] = bollinger(c, 20)

    return df

# ──────────────────────────────────────────────────────────────
#  STEP 3 — BIAS DETECTOR (Trend Direction)
# ──────────────────────────────────────────────────────────────
def get_bias(df):
    r = df.iloc[-1]
    price = float(r['Close'])
    e20   = float(r['EMA20'])
    e50   = float(r['EMA50'])
    e200  = float(r['EMA200'])
    rsi_v = float(r['RSI'])

    if price > e20 > e50 > e200:
        trend, score = "STRONG BULLISH 🟢🟢", 3
    elif price > e50 > e200:
        trend, score = "BULLISH 🟢", 2
    elif price < e20 < e50 < e200:
        trend, score = "STRONG BEARISH 🔴🔴", -3
    elif price < e50 < e200:
        trend, score = "BEARISH 🔴", -2
    else:
        trend, score = "NEUTRAL / RANGING ⚪", 0

    if rsi_v > 70:   rsi_label = "OVERBOUGHT ⚠️"
    elif rsi_v < 30: rsi_label = "OVERSOLD ⚠️"
    elif rsi_v > 55: rsi_label = "Bullish Zone 📈"
    elif rsi_v < 45: rsi_label = "Bearish Zone 📉"
    else:            rsi_label = "Neutral"

    return trend, score, rsi_v, rsi_label

# ──────────────────────────────────────────────────────────────
#  STEP 4 — KEY LEVELS (Support / Resistance)
# ──────────────────────────────────────────────────────────────
def get_key_levels(df, lookback=50):
    tail = df.tail(lookback)
    resistance   = round(float(tail['High'].max()), 2)
    support      = round(float(tail['Low'].min()), 2)
    recent_high  = round(float(df['High'].tail(10).max()), 2)
    recent_low   = round(float(df['Low'].tail(10).min()), 2)
    return support, resistance, recent_low, recent_high

# ──────────────────────────────────────────────────────────────
#  STEP 5 — QUANT MODEL 2 PRO — PROBABILITY SCORE (0-100)
# ──────────────────────────────────────────────────────────────
def probability_score(df):
    r     = df.iloc[-1]
    price = float(r['Close'])
    score = 0
    log   = []

    # Gate 1 — EMA Trend (20 pts)
    if price > float(r['EMA50']):
        score += 20; log.append(("✅", "Price above EMA50",     "+20"))
    else:
        log.append(("❌", "Price below EMA50",                   " +0"))

    # Gate 2 — RSI Zone (20 pts)
    rv = float(r['RSI'])
    if 40 < rv < 65:
        score += 20; log.append(("✅", f"RSI healthy ({rv:.1f})", "+20"))
    elif rv > 70 or rv < 30:
        score += 5;  log.append(("⚠️", f"RSI extreme ({rv:.1f})", " +5"))
    else:
        score += 10; log.append(("⚡", f"RSI neutral ({rv:.1f})", "+10"))

    # Gate 3 — MACD (20 pts)
    if float(r['MACD']) > float(r['MACD_Signal']):
        score += 20; log.append(("✅", "MACD bullish crossover",  "+20"))
    else:
        log.append(("❌", "MACD bearish",                         " +0"))

    # Gate 4 — EMA Stack (15 pts)
    if float(r['EMA20']) > float(r['EMA50']):
        score += 15; log.append(("✅", "EMA20 > EMA50 stack",    "+15"))
    else:
        log.append(("❌", "EMA stack bearish",                    " +0"))

    # Gate 5 — Bollinger Position (15 pts)
    if price > float(r['BB_Mid']):
        score += 15; log.append(("✅", "Above BB midline",        "+15"))
    else:
        log.append(("❌", "Below BB midline",                     " +0"))

    # Gate 6 — ATR Volatility Health (10 pts)
    atr_v   = float(r['ATR'])
    atr_pct = (atr_v / price) * 100
    if 0.2 < atr_pct < 2.5:
        score += 10; log.append(("✅", f"ATR healthy ({atr_pct:.2f}%)", "+10"))
    else:
        log.append(("⚠️", f"ATR extreme ({atr_pct:.2f}%)",         " +0"))

    return min(score, 100), log

# ──────────────────────────────────────────────────────────────
#  STEP 6 — PRE-TRADE CHECKLIST (printed to terminal)
# ──────────────────────────────────────────────────────────────
def pre_trade_checklist(asset_name, df):
    subheader(f"📋  PRE-TRADE CHECKLIST — {asset_name}")

    r     = df.iloc[-1]
    price = float(r['Close'])
    atr_v = float(r['ATR'])
    trend, _, rsi_v, rsi_label = get_bias(df)
    sup, res, r_low, r_high    = get_key_levels(df)
    score, gates               = probability_score(df)

    print(f"\n  {'Price':20s}: {BOLD}{price:,.2f}{RESET}")
    print(f"  {'Trend Bias':20s}: {trend}")
    print(f"  {'RSI':20s}: {rsi_v:.1f}  —  {rsi_label}")
    print(f"  {'ATR (Volatility)':20s}: {atr_v:.2f}")
    print(f"  {'Support (50-bar)':20s}: {sup:,.2f}")
    print(f"  {'Resistance (50-bar)':20s}: {res:,.2f}")
    print(f"  {'Recent Swing Low':20s}: {r_low:,.2f}")
    print(f"  {'Recent Swing High':20s}: {r_high:,.2f}")

    print(f"\n  {BOLD}Quant Model 2 Pro — Gate Scores:{RESET}")
    for emoji, label, pts in gates:
        print(f"    {emoji}  {label:35s} {BOLD}{pts}{RESET}")

    bar_filled = int(score / 5)
    bar = "█" * bar_filled + "░" * (20 - bar_filled)
    colour = GREEN if score >= 70 else YELLOW if score >= 50 else RED
    print(f"\n  {BOLD}Probability Score: {colour}{score}/100{RESET}")
    print(f"  [{colour}{bar}{RESET}]")

    if score >= 70:
        signal = f"{GREEN}{BOLD}✅  HIGH PROBABILITY — TRADE READY{RESET}"
    elif score >= 50:
        signal = f"{YELLOW}{BOLD}⚡  MODERATE — WAIT FOR CONFLUENCE{RESET}"
    else:
        signal = f"{RED}{BOLD}❌  LOW PROBABILITY — STAY OUT{RESET}"

    print(f"\n  🚦 SIGNAL: {signal}")

    return score, price, atr_v, trend, rsi_v

# ──────────────────────────────────────────────────────────────
#  STEP 7 — BACKTEST ANALYSIS (EMA20/50 crossover on 1H data)
# ──────────────────────────────────────────────────────────────
def backtest_analysis(df, asset_name):
    subheader(f"🔄  BACKTEST ANALYSIS — {asset_name}  (Last 3 Months)")

    df = df.copy()
    df['Signal']   = np.where(df['EMA20'] > df['EMA50'], 1, -1)
    df['Returns']  = df['Close'].pct_change()
    df['Strat_R']  = df['Signal'].shift(1) * df['Returns']

    total_ret = (1 + df['Strat_R'].dropna()).prod() - 1
    wins  = df[df['Strat_R'] > 0]['Strat_R']
    loss  = df[df['Strat_R'] < 0]['Strat_R']
    total_signals = len(wins) + len(loss)

    win_rate  = (len(wins) / total_signals * 100) if total_signals > 0 else 0
    avg_win   = wins.mean() * 100 if len(wins)  > 0 else 0
    avg_loss  = abs(loss.mean() * 100) if len(loss) > 0 else 0
    rr        = avg_win / avg_loss if avg_loss > 0 else 0

    ret_colour = GREEN if total_ret > 0 else RED

    print(f"\n  {'Total Return':30s}: {ret_colour}{total_ret*100:.2f}%{RESET}")
    print(f"  {'Win Rate':30s}: {win_rate:.1f}%")
    print(f"  {'Avg Win (per bar)':30s}: {avg_win:.4f}%")
    print(f"  {'Avg Loss (per bar)':30s}: {avg_loss:.4f}%")
    print(f"  {'R:R Ratio':30s}: {rr:.2f}")
    print(f"  {'Data Points Analysed':30s}: {len(df)}")

    if win_rate >= 50 and rr >= 1.5:
        ok("EDGE CONFIRMED — EMA crossover has positive expectancy")
    elif win_rate >= 40 and rr >= 2.5:
        ok("EDGE EXISTS — Low win rate offset by strong R:R")
    else:
        warn("WEAK EDGE — Review confluence filters before live trading")

# ──────────────────────────────────────────────────────────────
#  STEP 8 — POST-TRADE REVIEW
# ──────────────────────────────────────────────────────────────
def post_trade_analysis(trades):
    subheader("📊  POST-TRADE PERFORMANCE REVIEW")

    if not trades:
        warn("No trades logged yet. Add your trades in MY_TRADES at top of file.")
        return

    df_t    = pd.DataFrame(trades)
    total   = len(df_t)
    wins    = len(df_t[df_t['result'] == 'WIN'])
    losses  = total - wins
    win_r   = (wins / total * 100) if total > 0 else 0
    avg_rr  = df_t['rr'].mean()
    best    = df_t['rr'].max()
    worst   = df_t['rr'].min()

    print(f"\n  {'Total Trades':30s}: {total}")
    print(f"  {'Wins':30s}: {GREEN}{wins} 🟢{RESET}")
    print(f"  {'Losses':30s}: {RED}{losses} 🔴{RESET}")
    print(f"  {'Win Rate':30s}: {win_r:.1f}%")
    print(f"  {'Average R:R':30s}: {avg_rr:.2f}")
    print(f"  {'Best Trade R:R':30s}: {best:.2f}")
    print(f"  {'Worst Trade R:R':30s}: {worst:.2f}")

    expectancy = (win_r/100 * avg_rr) - ((1 - win_r/100) * 1)
    print(f"  {'System Expectancy':30s}: {expectancy:.3f}  (>0 = edge)")

    if expectancy > 0.3:
        ok("Strong edge — system has positive expectancy. Keep executing.")
    elif expectancy > 0:
        warn("Marginal edge — be selective, only A+ setups.")
    else:
        bad("Negative expectancy — STOP and review setups before trading.")

    # Asset breakdown
    print(f"\n  {BOLD}By Asset:{RESET}")
    for asset in df_t['asset'].unique():
        sub = df_t[df_t['asset'] == asset]
        w   = len(sub[sub['result'] == 'WIN'])
        print(f"    {asset:12s} — {w}/{len(sub)} wins  | avg R:R: {sub['rr'].mean():.2f}")

# ──────────────────────────────────────────────────────────────
#  STEP 9 — VISUAL CHART (Dark Institutional Style)
# ──────────────────────────────────────────────────────────────
def plot_analysis(asset_name, df, save_dir):
    tail = df.tail(120).copy()
    tail.index = pd.to_datetime(tail.index)

    BG      = '#0a0a0f'
    PANEL   = '#0f0f1a'
    GRID    = '#1e1e2e'
    PRICE_C = '#00e5a0'
    E20_C   = '#ffd700'
    E50_C   = '#ff8c00'
    E200_C  = '#ff3355'
    RSI_C   = '#aa88ff'
    MACD_C  = '#00aaff'
    SIG_C   = '#ff4488'

    fig = plt.figure(figsize=(18, 11), facecolor=BG)
    gs  = gridspec.GridSpec(4, 1,
                            height_ratios=[4, 1.2, 1.2, 1],
                            hspace=0.06,
                            figure=fig)

    ax_price = fig.add_subplot(gs[0])
    ax_rsi   = fig.add_subplot(gs[1], sharex=ax_price)
    ax_macd  = fig.add_subplot(gs[2], sharex=ax_price)
    ax_info  = fig.add_subplot(gs[3])

    def style_ax(ax):
        ax.set_facecolor(PANEL)
        ax.tick_params(colors='#8888aa', labelsize=8)
        ax.grid(color=GRID, linewidth=0.5, alpha=0.7)
        for spine in ax.spines.values():
            spine.set_color(GRID)

    # ── Price Panel ──────────────────────────────────────────
    style_ax(ax_price)
    ax_price.plot(tail.index, tail['Close'],   color=PRICE_C, lw=1.6, label='Price', zorder=5)
    ax_price.plot(tail.index, tail['EMA20'],   color=E20_C,  lw=1.0, label='EMA20', alpha=0.85)
    ax_price.plot(tail.index, tail['EMA50'],   color=E50_C,  lw=1.0, label='EMA50', alpha=0.85)
    ax_price.plot(tail.index, tail['EMA200'],  color=E200_C, lw=1.0, label='EMA200',alpha=0.85)
    ax_price.fill_between(tail.index, tail['BB_Upper'], tail['BB_Lower'],
                          color='#00aaff', alpha=0.05, label='Bollinger')

    title_txt = (f"  {asset_name} — Institutional Analysis  |  "
                 f"{datetime.now().strftime('%Y-%m-%d %H:%M')}")
    ax_price.set_title(title_txt, color='white', fontsize=13,
                       fontweight='bold', loc='left', pad=10)

    legend = ax_price.legend(loc='upper left', facecolor='#111122',
                              labelcolor='#ccccdd', fontsize=8,
                              framealpha=0.8, edgecolor=GRID)
    ax_price.tick_params(labelbottom=False)

    # ── RSI Panel ────────────────────────────────────────────
    style_ax(ax_rsi)
    ax_rsi.plot(tail.index, tail['RSI'], color=RSI_C, lw=1.2)
    ax_rsi.axhline(70, color='#ff3355', ls='--', lw=0.8, alpha=0.6)
    ax_rsi.axhline(30, color='#00e5a0', ls='--', lw=0.8, alpha=0.6)
    ax_rsi.axhline(50, color='#555577', ls='--', lw=0.6, alpha=0.5)
    ax_rsi.fill_between(tail.index, tail['RSI'], 70,
                        where=tail['RSI'] >= 70, color='#ff3355', alpha=0.15)
    ax_rsi.fill_between(tail.index, tail['RSI'], 30,
                        where=tail['RSI'] <= 30, color='#00e5a0', alpha=0.15)
    ax_rsi.set_ylim(0, 100)
    ax_rsi.set_ylabel('RSI', color='#8888aa', fontsize=8)
    ax_rsi.tick_params(labelbottom=False)

    # ── MACD Panel ───────────────────────────────────────────
    style_ax(ax_macd)
    ax_macd.plot(tail.index, tail['MACD'],        color=MACD_C, lw=1.0, label='MACD')
    ax_macd.plot(tail.index, tail['MACD_Signal'], color=SIG_C,  lw=1.0, label='Signal')
    hist_colours = [('#00e5a0' if v >= 0 else '#ff3355') for v in tail['MACD_Hist']]
    ax_macd.bar(tail.index, tail['MACD_Hist'], color=hist_colours, alpha=0.55, width=0.025)
    ax_macd.axhline(0, color='#555577', lw=0.6)
    ax_macd.set_ylabel('MACD', color='#8888aa', fontsize=8)
    ax_macd.legend(loc='upper left', facecolor='#111122', labelcolor='#ccccdd',
                   fontsize=7, framealpha=0.8, edgecolor=GRID)
    ax_macd.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
    ax_macd.tick_params(axis='x', rotation=30, labelsize=7, colors='#8888aa')
    ax_macd.tick_params(labelbottom=False)

    # ── Info Panel ───────────────────────────────────────────
    ax_info.set_facecolor(BG)
    ax_info.axis('off')
    last  = df.iloc[-1]
    price = float(last['Close'])
    rsi_v = float(last['RSI'])
    atr_v = float(last['ATR'])
    sc, _ = probability_score(df)
    trend, _, _, _ = get_bias(df)

    info_txt = (f"  Price: {price:,.2f}   |   RSI: {rsi_v:.1f}   |   "
                f"ATR: {atr_v:.2f}   |   Probability: {sc}/100   |   "
                f"Trend: {trend.replace('🟢','').replace('🔴','').replace('⚪','').strip()}")
    ax_info.text(0.01, 0.5, info_txt, transform=ax_info.transAxes,
                 color='#aaaacc', fontsize=9, va='center',
                 bbox=dict(facecolor='#111122', edgecolor=GRID,
                           boxstyle='round,pad=0.4', alpha=0.8))

    plt.setp(ax_price.get_xticklabels(), visible=False)
    plt.setp(ax_rsi.get_xticklabels(),   visible=False)

    safe_name = asset_name.replace('/', '_')
    out_path  = os.path.join(save_dir, f"{safe_name}_analysis.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor=BG)
    plt.close(fig)

    ok(f"Chart saved → {safe_name}_analysis.png")
    return out_path

# ──────────────────────────────────────────────────────────────
#  STEP 10 — TELEGRAM ALERT
# ──────────────────────────────────────────────────────────────
def send_telegram(message, token=TELEGRAM_BOT_TOKEN, chat_id=TELEGRAM_CHAT_ID):
    if token == "YOUR_BOT_TOKEN_HERE":
        warn("Telegram not configured — skipping alert.")
        return
    url  = f"https://api.telegram.org/bot{token}/sendMessage"
    data = {"chat_id": chat_id, "text": message, "parse_mode": "HTML"}
    try:
        r = requests.post(url, json=data, timeout=10)
        if r.status_code == 200:
            ok("Telegram alert sent ✈️")
        else:
            warn(f"Telegram error: {r.text[:80]}")
    except Exception as e:
        bad(f"Telegram failed: {e}")

def build_telegram_message(asset_name, price, trend, rsi_v, score, atr_v, gates):
    gate_txt = "\n".join([f"  {e} {label} — {pts}" for e, label, pts in gates])

    signal = ("✅ HIGH PROBABILITY — TRADE READY"  if score >= 70
              else "⚡ MODERATE — WAIT FOR CONFLUENCE" if score >= 50
              else "❌ LOW PROBABILITY — STAY OUT")

    return (
        f"🔔 <b>ANALYSIS — {asset_name}</b>\n"
        f"📅 {datetime.now().strftime('%Y-%m-%d %H:%M')} IST\n\n"
        f"💰 Price : <b>{price:,.2f}</b>\n"
        f"📈 Trend : <b>{trend}</b>\n"
        f"🎯 RSI   : <b>{rsi_v:.1f}</b>\n"
        f"📏 ATR   : <b>{atr_v:.2f}</b>\n\n"
        f"<b>Quant Gates:</b>\n{gate_txt}\n\n"
        f"🔢 Score : <b>{score}/100</b>\n"
        f"🚦 Signal: <b>{signal}</b>"
    )

# ──────────────────────────────────────────────────────────────
#  MAIN RUNNER
# ──────────────────────────────────────────────────────────────
def main():
    print(f"\n{CYAN}{DLINE}")
    print(f"  🤖  PARTH'S INSTITUTIONAL ANALYSIS SYSTEM  v1.0")
    print(f"  📅  {datetime.now().strftime('%A, %d %B %Y — %H:%M:%S')}")
    print(f"  ⚡  XAUUSD  |  BTC/USD  |  ETH/USD  |  SOL/USD")
    print(f"{DLINE}{RESET}")

    all_telegram = []

    for asset_name, ticker in ASSETS.items():
        header(f"📡  LOADING {asset_name}  ({ticker})")

        try:
            df = fetch_data(ticker, period="3mo", interval="1h")

            if df is None or df.empty:
                bad(f"No data returned for {asset_name} — skipping.")
                continue

            info(f"Fetched {len(df)} hourly candles for {asset_name}")
            df = calculate_indicators(df)
            df.dropna(inplace=True)

            # ── 1. PRE-TRADE CHECKLIST ──
            score, price, atr_v, trend, rsi_v = pre_trade_checklist(asset_name, df)

            # ── 2. BACKTEST ANALYSIS ──
            backtest_analysis(df, asset_name)

            # ── 3. VISUAL CHART ──
            subheader(f"📊  GENERATING CHART — {asset_name}")
            plot_analysis(asset_name, df, SAVE_DIR)

            # ── 4. BUILD TELEGRAM MSG ──
            _, _, _, gates = get_bias(df)
            _, gate_log    = probability_score(df)
            msg = build_telegram_message(asset_name, price, trend,
                                         rsi_v, score, atr_v, gate_log)
            all_telegram.append(msg)

        except Exception as e:
            bad(f"Error processing {asset_name}: {e}")
            import traceback; traceback.print_exc()

    # ── POST-TRADE REVIEW (all assets combined) ──
    header("📊  POST-TRADE PERFORMANCE REVIEW")
    post_trade_analysis(MY_TRADES)

    # ── SEND TELEGRAM ──
    header("✈️  SENDING TELEGRAM ALERTS")
    for msg in all_telegram:
        send_telegram(msg)

    print(f"\n{GREEN}{DLINE}")
    print(f"  ✅  ANALYSIS COMPLETE — All 4 assets processed.")
    print(f"  📁  Charts saved in your Trading folder.")
    print(f"{DLINE}{RESET}\n")

# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
