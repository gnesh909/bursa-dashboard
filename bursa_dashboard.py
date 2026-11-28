"""
Bursa Malaysia Stock Dashboard
Mobile-friendly Streamlit app covering every Bursa listing (Main, ACE, LEAP, ETFs, REITs):
search, daily/weekly candlesticks with indicators, fundamentals, a simple scorecard and CSV export.

Data sources (automatic fallback):
  - Stock list : bursa_stocks.csv (bundled) + live TradingView screener for new listings
  - Prices     : Yahoo Finance (yfinance)  ->  TradingView if Yahoo fails or is stale
  - Fundamentals: Yahoo Finance            ->  TradingView fills any gaps
For education only - not investment advice.
"""

from __future__ import annotations

import json
import random
import re
import string
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots

try:
    import websocket  # websocket-client, for TradingView price history
except ImportError:  # pragma: no cover
    websocket = None

APP_DIR = Path(__file__).parent
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/124 Safari/537.36"}
TV_SCAN_URL = "https://scanner.tradingview.com/malaysia/scan"

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Bursa Dashboard",
    page_icon="📈",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.2rem; padding-bottom: 2rem; max-width: 900px;}
      div[data-testid="stMetric"] {
          background: rgba(128,128,128,0.08);
          border-radius: 10px; padding: 8px 12px;
      }
      div[data-testid="stMetricValue"] {font-size: 1.25rem;}
      div[data-testid="stMetricLabel"] p {font-size: 0.8rem;}
      .score-box {border-radius: 12px; padding: 14px 16px; margin: 6px 0 12px 0;
                  font-size: 1.05rem; font-weight: 600; text-align: center;}
      @media (max-width: 640px) {
          h1 {font-size: 1.5rem !important;}
          h2, h3 {font-size: 1.15rem !important;}
          .block-container {padding-left: 0.6rem; padding-right: 0.6rem;}
          div[data-testid="stMetricValue"] {font-size: 1.05rem;}
      }
    </style>
    """,
    unsafe_allow_html=True,
)

# Extra words people search by that are not in the official name
SEARCH_TAGS = {
    "TENAGA": "TNB",
    "PCHEM": "Petronas",
    "PETGAS": "Petronas",
    "PETDAG": "Petronas Mesra",
    "PBBANK": "Public Bank",
    "CDB": "Celcom Digi",
    "SIMEPLT": "Sime Darby Plantation",
    "GENM": "Resorts World",
    "TM": "Unifi",
}


# ---------------------------------------------------------------------------
# Stock universe
# ---------------------------------------------------------------------------
def _tv_scan(body: dict, timeout: int = 15) -> list[dict]:
    r = requests.post(TV_SCAN_URL, json=body, headers=UA, timeout=timeout)
    r.raise_for_status()
    return r.json().get("data", [])


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def load_universe() -> tuple[pd.DataFrame, str]:
    """All Bursa listings. Bundled CSV gives stock codes; live TradingView adds new listings."""
    cols = ["short", "code", "company", "sector", "subsector", "market", "shariah", "tv", "yahoo"]
    csv_path = APP_DIR / "bursa_stocks.csv"
    if csv_path.exists():
        base = pd.read_csv(csv_path, dtype=str).fillna("")
    else:
        base = pd.DataFrame(columns=cols)
    note = f"{len(base)} listings from bundled list"

    try:
        data = _tv_scan({
            "filter": [{"left": "exchange", "operation": "equal", "right": "MYX"},
                       {"left": "type", "operation": "in_range", "right": ["stock", "dr", "fund"]}],
            "columns": ["name", "description", "sector"],
            "range": [0, 5000],
        })
        live = pd.DataFrame([{"short": d["d"][0], "company": d["d"][1], "sector": d["d"][2] or "",
                              "tv": d["s"]} for d in data])
        new = live[~live["short"].isin(base["short"])]
        if len(new):
            new = new.assign(code="", subsector="", market="", shariah="", yahoo="")[cols]
            base = pd.concat([base, new], ignore_index=True)
        note = f"{len(base)} listings ({len(new)} new from live TradingView list)"
    except Exception:
        pass

    if base.empty:
        return base, "Stock list unavailable"
    base = base.drop_duplicates("short").sort_values("short").reset_index(drop=True)
    return base, note


def label_row(r) -> str:
    code = f" · {r['code']}" if r["code"] else ""
    tag = f" ({SEARCH_TAGS[r['short']]})" if r["short"] in SEARCH_TAGS else ""
    return f"{r['short']}{code} — {r['company']}{tag}"


# ---------------------------------------------------------------------------
# Price history: Yahoo first, TradingView as fallback
# ---------------------------------------------------------------------------
def yahoo_history(ticker: str) -> pd.DataFrame:
    df = yf.Ticker(ticker).history(period="10y", interval="1d", auto_adjust=False)
    if df is None or df.empty:
        return pd.DataFrame()
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    return df


def tradingview_history(symbol: str, bars: int = 2600) -> pd.DataFrame:
    """Daily OHLCV from TradingView's public chart feed (no login needed)."""
    if websocket is None:
        raise RuntimeError("websocket-client not installed")

    def frame(method, params):
        s = json.dumps({"m": method, "p": params}, separators=(",", ":"))
        return f"~m~{len(s)}~m~{s}"

    sid = "cs_" + "".join(random.choices(string.ascii_lowercase, k=12))
    ws = websocket.create_connection(
        "wss://data.tradingview.com/socket.io/websocket",
        header=["Origin: https://www.tradingview.com", f"User-Agent: {UA['User-Agent']}"],
        timeout=15,
    )
    try:
        for m, p in [
            ("set_auth_token", ["unauthorized_user_token"]),
            ("chart_create_session", [sid, ""]),
            ("resolve_symbol", [sid, "sym_1", json.dumps({"symbol": symbol, "adjustment": "splits"})]),
            ("create_series", [sid, "s1", "s1", "sym_1", "1D", bars]),
        ]:
            ws.send(frame(m, p))
        raw, t0 = "", time.time()
        while time.time() - t0 < 25:
            msg = ws.recv()
            if re.fullmatch(r"~m~\d+~m~~h~\d+", msg):   # heartbeat - echo back
                ws.send(msg)
                continue
            raw += msg
            if "series_completed" in msg or "symbol_error" in msg or "series_error" in msg:
                break
    finally:
        ws.close()

    m = re.search(r'"s":\[(.*?)\],"ns"', raw)
    if not m:
        return pd.DataFrame()
    bars_ = [b["v"] for b in json.loads("[" + m.group(1) + "]")]
    df = pd.DataFrame(bars_, columns=["t", "Open", "High", "Low", "Close", "Volume"][: len(bars_[0])])
    if "Volume" not in df:
        df["Volume"] = 0.0
    idx = pd.to_datetime(df.pop("t"), unit="s", utc=True).dt.tz_convert("Asia/Kuala_Lumpur")
    df.index = idx.dt.tz_localize(None).dt.normalize()
    df.index.name = None
    return df[~df.index.duplicated(keep="last")]


@st.cache_data(ttl=900, show_spinner=False)
def load_history(yahoo: str, tv: str, prefer: str = "Auto") -> tuple[pd.DataFrame, str, list[str]]:
    """Return (daily OHLCV, source used, notes about failed sources)."""
    notes: list[str] = []
    order = ["Yahoo", "TradingView"] if prefer in ("Auto", "Yahoo") else ["TradingView", "Yahoo"]
    for src in order:
        try:
            if src == "Yahoo":
                if not yahoo:
                    notes.append("Yahoo: no ticker for this listing")
                    continue
                df = yahoo_history(yahoo)
            else:
                df = tradingview_history(tv)
        except Exception as e:
            notes.append(f"{src}: {type(e).__name__}")
            continue
        if df.empty:
            notes.append(f"{src}: no data")
            continue
        age = (pd.Timestamp.now(tz="Asia/Kuala_Lumpur").tz_localize(None).normalize() - df.index[-1]).days
        if age > 10 and src != order[-1]:
            notes.append(f"{src}: data stale ({age} days old)")
            continue
        return df, src, notes
    return pd.DataFrame(), "", notes


# ---------------------------------------------------------------------------
# Fundamentals: Yahoo first, TradingView fills gaps
# ---------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def load_yahoo_info(ticker: str) -> dict:
    if not ticker:
        return {}
    try:
        return yf.Ticker(ticker).info or {}
    except Exception:
        return {}


TV_FUND_COLS = ["total_revenue_ttm", "total_revenue", "net_margin_ttm", "return_on_equity_fq",
                "debt_to_equity_fq", "price_earnings_ttm", "price_book_fq", "dividends_yield_current",
                "market_cap_basic", "sector", "industry", "description"]


@st.cache_data(ttl=3600, show_spinner=False)
def load_tv_fundamentals(tv: str) -> dict:
    try:
        data = _tv_scan({"symbols": {"tickers": [tv]}, "columns": TV_FUND_COLS})
        return dict(zip(TV_FUND_COLS, data[0]["d"])) if data else {}
    except Exception:
        return {}


def _num(v):
    return float(v) if isinstance(v, (int, float)) and not (isinstance(v, float) and np.isnan(v)) else None


def fundamentals(yinfo: dict, tvf: dict, last_price: float | None) -> tuple[dict, dict]:
    """Return (values, source-per-metric)."""
    y = {k: _num(yinfo.get(k)) for k in yinfo}

    # Yahoo values
    yv = {}
    yv["Revenue (TTM)"] = y.get("totalRevenue")
    yv["Profit margin"] = y.get("profitMargins")
    yv["ROE"] = y.get("returnOnEquity")
    de = y.get("debtToEquity")
    yv["Debt / Equity"] = de / 100 if de is not None else None      # Yahoo gives percent
    yv["P/E"] = y.get("trailingPE") or y.get("forwardPE")
    pb = y.get("priceToBook")
    if pb is None and last_price and y.get("bookValue"):
        pb = last_price / y["bookValue"]
    yv["P/B"] = pb
    rate = y.get("dividendRate") or y.get("trailingAnnualDividendRate")
    yv["Dividend yield"] = (rate / last_price) if (rate and last_price) else y.get("trailingAnnualDividendYield")
    yv["Market cap"] = y.get("marketCap")

    # TradingView values (percent fields converted to fractions)
    t = {k: _num(tvf.get(k)) for k in TV_FUND_COLS}
    pct = lambda v: v / 100 if v is not None else None
    tv = {
        "Revenue (TTM)": t["total_revenue_ttm"] or t["total_revenue"],
        "Profit margin": pct(t["net_margin_ttm"]),
        "ROE": pct(t["return_on_equity_fq"]),
        "Debt / Equity": t["debt_to_equity_fq"],
        "P/E": t["price_earnings_ttm"],
        "P/B": t["price_book_fq"],
        "Dividend yield": pct(t["dividends_yield_current"]),
        "Market cap": t["market_cap_basic"],
    }

    values, source = {}, {}
    for k in yv:
        if yv[k] is not None:
            values[k], source[k] = yv[k], "Yahoo"
        elif tv.get(k) is not None:
            values[k], source[k] = tv[k], "TradingView"
        else:
            values[k], source[k] = None, "—"
    values["Sector"] = yinfo.get("sector") or tvf.get("sector")
    values["Industry"] = yinfo.get("industry") or tvf.get("industry")
    return values, source


def fmt_money(v):
    if v is None:
        return "N/A"
    for unit, div in (("T", 1e12), ("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(v) >= div:
            return f"RM {v / div:,.2f}{unit}"
    return f"RM {v:,.0f}"


def fmt_pct(v):
    return "N/A" if v is None else f"{v * 100:.1f}%"


def fmt_x(v):
    return "N/A" if v is None else f"{v:.2f}x"


# ---------------------------------------------------------------------------
# Indicators
# ---------------------------------------------------------------------------
def to_weekly(df: pd.DataFrame) -> pd.DataFrame:
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    return df.resample("W-FRI").agg(agg).dropna(subset=["Close"])


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    c = out["Close"]
    for n in (20, 50, 200):
        out[f"SMA{n}"] = c.rolling(n).mean()
    std = c.rolling(20).std()
    out["BB_Mid"] = out["SMA20"]
    out["BB_Upper"] = out["SMA20"] + 2 * std
    out["BB_Lower"] = out["SMA20"] - 2 * std
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    out["RSI14"] = 100 - 100 / (1 + rs)
    out.loc[(loss == 0) & gain.notna(), "RSI14"] = 100
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    out["MACD"] = ema12 - ema26
    out["MACD_Signal"] = out["MACD"].ewm(span=9, adjust=False).mean()
    out["MACD_Hist"] = out["MACD"] - out["MACD_Signal"]
    return out


# ---------------------------------------------------------------------------
# Scorecard
# ---------------------------------------------------------------------------
def scorecard(f: dict, d: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    last = d.iloc[-1]
    rows = []

    def ok(x):
        return x is not None and not pd.isna(x)

    def add(group, check, value, passed):
        rows.append({"Area": group, "Check": check, "Value": value,
                     "Result": "—" if passed is None else ("✅" if passed else "❌"), "_p": passed})

    add("Quality", "ROE above 10%", fmt_pct(f["ROE"]),
        None if f["ROE"] is None else f["ROE"] > 0.10)
    add("Quality", "Profit margin above 10%", fmt_pct(f["Profit margin"]),
        None if f["Profit margin"] is None else f["Profit margin"] > 0.10)
    add("Quality", "Debt/Equity below 1.0x", fmt_x(f["Debt / Equity"]),
        None if f["Debt / Equity"] is None else f["Debt / Equity"] < 1.0)
    add("Value", "P/E between 0 and 15", fmt_x(f["P/E"]),
        None if f["P/E"] is None else 0 < f["P/E"] <= 15)
    add("Value", "P/B below 1.5x", fmt_x(f["P/B"]),
        None if f["P/B"] is None else f["P/B"] < 1.5)
    add("Income", "Dividend yield above 3%", fmt_pct(f["Dividend yield"]),
        None if f["Dividend yield"] is None else f["Dividend yield"] > 0.03)
    add("Trend", "Price above SMA200",
        f"{last['Close']:.3f} vs {last['SMA200']:.3f}" if ok(last["SMA200"]) else "N/A",
        bool(last["Close"] > last["SMA200"]) if ok(last["SMA200"]) else None)
    add("Trend", "SMA50 above SMA200",
        ("Golden" if last["SMA50"] > last["SMA200"] else "Death") if ok(last["SMA200"]) else "N/A",
        bool(last["SMA50"] > last["SMA200"]) if ok(last["SMA200"]) and ok(last["SMA50"]) else None)
    add("Momentum", "RSI between 40 and 70", f"{last['RSI14']:.1f}" if ok(last["RSI14"]) else "N/A",
        bool(40 <= last["RSI14"] <= 70) if ok(last["RSI14"]) else None)
    add("Momentum", "MACD above signal", f"{last['MACD_Hist']:+.4f}" if ok(last["MACD_Hist"]) else "N/A",
        bool(last["MACD"] > last["MACD_Signal"]) if ok(last["MACD"]) else None)

    table = pd.DataFrame(rows)
    scored = table["_p"].dropna()
    return table.drop(columns="_p"), int(scored.sum()), int(len(scored))


# ---------------------------------------------------------------------------
# Chart
# ---------------------------------------------------------------------------
def build_chart(d: pd.DataFrame, title: str, show: set[str], daily: bool) -> go.Figure:
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        row_heights=[0.55, 0.13, 0.16, 0.16])
    fig.add_trace(go.Candlestick(
        x=d.index, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"],
        name="Price", increasing_line_color="#16a34a", decreasing_line_color="#dc2626",
        showlegend=False,
    ), row=1, col=1)

    if "Bollinger Bands" in show:
        fig.add_trace(go.Scatter(x=d.index, y=d["BB_Upper"], name="BB upper",
                                 line=dict(width=1, color="rgba(120,120,120,0.6)")), row=1, col=1)
        fig.add_trace(go.Scatter(x=d.index, y=d["BB_Lower"], name="BB lower",
                                 line=dict(width=1, color="rgba(120,120,120,0.6)"),
                                 fill="tonexty", fillcolor="rgba(120,120,120,0.08)"), row=1, col=1)
    for s, col in {"SMA20": "#f59e0b", "SMA50": "#3b82f6", "SMA200": "#a855f7"}.items():
        if s in show:
            fig.add_trace(go.Scatter(x=d.index, y=d[s], name=s,
                                     line=dict(width=1.4, color=col)), row=1, col=1)

    vol_colors = np.where(d["Close"] >= d["Open"], "rgba(22,163,74,0.5)", "rgba(220,38,38,0.5)")
    fig.add_trace(go.Bar(x=d.index, y=d["Volume"], marker_color=vol_colors,
                         name="Volume", showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["RSI14"], name="RSI 14",
                             line=dict(width=1.3, color="#0ea5e9"), showlegend=False), row=3, col=1)
    for lvl in (30, 70):
        fig.add_hline(y=lvl, line_dash="dot", line_color="gray", line_width=1, row=3, col=1)
    hist_colors = np.where(d["MACD_Hist"] >= 0, "rgba(22,163,74,0.6)", "rgba(220,38,38,0.6)")
    fig.add_trace(go.Bar(x=d.index, y=d["MACD_Hist"], marker_color=hist_colors,
                         name="MACD hist", showlegend=False), row=4, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["MACD"], name="MACD",
                             line=dict(width=1.2, color="#2563eb"), showlegend=False), row=4, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["MACD_Signal"], name="Signal",
                             line=dict(width=1.2, color="#f97316"), showlegend=False), row=4, col=1)

    fig.update_yaxes(title_text="RM", row=1, col=1, title_standoff=2)
    fig.update_yaxes(title_text="Vol", row=2, col=1, title_standoff=2)
    fig.update_yaxes(title_text="RSI", range=[0, 100], row=3, col=1, title_standoff=2)
    fig.update_yaxes(title_text="MACD", row=4, col=1, title_standoff=2)
    fig.update_xaxes(rangeslider_visible=False)
    if daily:
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    fig.update_layout(
        title=dict(text=title, x=0.01, font=dict(size=14)),
        height=720, margin=dict(l=8, r=8, t=40, b=8),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, font=dict(size=10)),
        hovermode="x unified", dragmode="pan", font=dict(size=11),
    )
    return fig


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.title("📈 Bursa Malaysia Dashboard")

with st.spinner("Loading Bursa stock list…"):
    universe, universe_note = load_universe()
if universe.empty:
    st.error("Could not load the Bursa stock list. Please try again shortly.")
    st.stop()

st.caption(f"Search all {len(universe):,} Bursa listings by name, short code (MAYBANK, TNB) or stock code (1155).")

with st.expander("Filter list (market, sector, Shariah)"):
    markets = sorted([m for m in universe["market"].unique() if m])
    sectors = sorted([s for s in universe["sector"].unique() if s])
    f_market = st.multiselect("Market", markets)
    f_sector = st.multiselect("Sector", sectors)
    f_shariah = st.checkbox("Shariah-compliant only")
    src_pref = st.radio("Price data source", ["Auto", "Yahoo", "TradingView"], horizontal=True,
                        help="Auto tries Yahoo first and switches to TradingView if Yahoo fails or is stale.")

pool = universe
if f_market:
    pool = pool[pool["market"].isin(f_market)]
if f_sector:
    pool = pool[pool["sector"].isin(f_sector)]
if f_shariah:
    pool = pool[pool["shariah"].astype(str).str.lower() == "true"]
if pool.empty:
    st.warning("No stocks match those filters — showing the full list.")
    pool = universe

labels = pool.apply(label_row, axis=1).tolist()
shorts = pool["short"].tolist()
default = shorts.index("MAYBANK") if "MAYBANK" in shorts else 0
choice = st.selectbox(f"Stock ({len(pool):,} listed) — tap and type to search",
                      options=range(len(pool)), index=default, format_func=lambda i: labels[i])
row = pool.iloc[choice]
display = f"{row['short']} — {row['company']}"

c1, c2 = st.columns(2)
with c1:
    timeframe = st.radio("Timeframe", ["Daily", "Weekly"], horizontal=True)
with c2:
    if timeframe == "Daily":
        rng = st.selectbox("Range", ["3M", "6M", "1Y", "2Y", "5Y"], index=2)
    else:
        rng = st.selectbox("Range", ["1Y", "2Y", "5Y", "10Y"], index=2)

with st.expander("Chart overlays"):
    show = set(st.multiselect("Show on price chart", ["SMA20", "SMA50", "SMA200", "Bollinger Bands"],
                              default=["SMA20", "SMA50", "SMA200", "Bollinger Bands"]))

with st.spinner(f"Loading {row['short']}…"):
    daily, price_src, price_notes = load_history(row["yahoo"], row["tv"], src_pref)
    yinfo = load_yahoo_info(row["yahoo"])
    tvf = load_tv_fundamentals(row["tv"])

if daily.empty:
    st.error(f"No price data for {row['short']} from Yahoo or TradingView right now. "
             "It may be suspended or newly listed — try again in a minute.")
    if price_notes:
        st.caption(" · ".join(price_notes))
    st.stop()

daily_ind = add_indicators(daily)
weekly_ind = add_indicators(to_weekly(daily))
data_full = daily_ind if timeframe == "Daily" else weekly_ind
offsets = {"3M": pd.DateOffset(months=3), "6M": pd.DateOffset(months=6), "1Y": pd.DateOffset(years=1),
           "2Y": pd.DateOffset(years=2), "5Y": pd.DateOffset(years=5), "10Y": pd.DateOffset(years=10)}
view = data_full[data_full.index >= data_full.index[-1] - offsets[rng]]

last = daily_ind.iloc[-1]
prev = daily_ind.iloc[-2] if len(daily_ind) > 1 else last
chg = last["Close"] - prev["Close"]
chg_pct = chg / prev["Close"] * 100 if prev["Close"] else 0
hi52 = daily_ind["High"].iloc[-252:].max()
lo52 = daily_ind["Low"].iloc[-252:].min()

st.subheader(display)
meta = [x for x in [row["code"], row["market"], row["sector"],
                    "Shariah ✓" if str(row["shariah"]).lower() == "true" else ""] if x]
st.caption(" · ".join(meta))
fallback_msg = f" (Yahoo unavailable — {price_notes[0].split(': ', 1)[-1]})" if price_src == "TradingView" and price_notes else ""
st.caption(f"Prices from **{price_src}**{fallback_msg} · last bar {daily_ind.index[-1]:%d %b %Y} · RM, may be delayed")

m1, m2 = st.columns(2)
m1.metric("Last price", f"RM {last['Close']:.3f}", f"{chg:+.3f} ({chg_pct:+.2f}%)")
m2.metric("52-week range", f"{lo52:.3f} – {hi52:.3f}")
m3, m4 = st.columns(2)
m3.metric("RSI 14 (daily)", f"{last['RSI14']:.1f}" if not pd.isna(last["RSI14"]) else "N/A")
m4.metric("Volume", f"{last['Volume']:,.0f}")

tab_chart, tab_fund, tab_score, tab_data = st.tabs(["📊 Chart", "🏦 Fundamentals", "✅ Scorecard", "⬇️ Data"])

with tab_chart:
    fig = build_chart(view, f"{row['short']} · {timeframe}", show, daily=timeframe == "Daily")
    st.plotly_chart(fig, width="stretch",
                    config={"displayModeBar": False, "scrollZoom": False, "responsive": True})
    st.caption("Panels: price with SMA 20/50/200 and Bollinger Bands (20, 2) · volume · RSI 14 · MACD (12, 26, 9).")

f, fsrc = fundamentals(yinfo, tvf, float(last["Close"]))

with tab_fund:
    if not yinfo and not tvf:
        st.info("Fundamentals unavailable right now from Yahoo and TradingView. Try again later.")
    pairs = [("Revenue (TTM)", fmt_money), ("Market cap", fmt_money), ("Profit margin", fmt_pct),
             ("ROE", fmt_pct), ("P/E", fmt_x), ("P/B", fmt_x), ("Debt / Equity", fmt_x),
             ("Dividend yield", fmt_pct)]
    for i in range(0, len(pairs), 2):
        cols = st.columns(2)
        for col, (k, fn) in zip(cols, pairs[i:i + 2]):
            col.metric(k, fn(f[k]))
    if f["Sector"] or f["Industry"]:
        st.caption(f"Sector: {f['Sector'] or '—'} · Industry: {f['Industry'] or '—'}")
    from_tv = [k for k, s in fsrc.items() if s == "TradingView"]
    from_y = [k for k, s in fsrc.items() if s == "Yahoo"]
    if from_y and from_tv:
        st.caption(f"Source: Yahoo, with TradingView filling {', '.join(from_tv)}.")
    elif from_tv:
        st.caption("Source: TradingView (Yahoo returned no fundamentals).")
    elif from_y:
        st.caption("Source: Yahoo Finance.")
    st.caption("Banks often show high or N/A Debt/Equity — customer deposits distort that ratio.")

with tab_score:
    table, passed, total = scorecard(f, daily_ind)
    pct = passed / total if total else 0
    verdict, bg = (("Strong", "rgba(22,163,74,0.18)") if pct >= 0.7 else
                   ("Fair", "rgba(245,158,11,0.18)") if pct >= 0.5 else
                   ("Weak", "rgba(220,38,38,0.18)"))
    st.markdown(f"<div class='score-box' style='background:{bg}'>Score: {passed} / {total} · {verdict}</div>",
                unsafe_allow_html=True)
    st.progress(pct)
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption("Checks with no data are skipped, not counted as fails. "
               "A simple screen for learning — not a buy/sell signal or financial advice.")

with tab_data:
    export = view.copy()
    export.index.name = "Date"
    export = export.round(4)
    st.dataframe(export.tail(30).iloc[::-1], width="stretch", height=320)
    st.download_button(
        "Download CSV",
        data=export.to_csv().encode("utf-8"),
        file_name=f"{row['short']}_{timeframe.lower()}_{rng}_{datetime.now():%Y%m%d}.csv",
        mime="text/csv",
        width="stretch",
    )
    st.caption(f"{len(export)} rows · OHLCV plus SMA, Bollinger, RSI and MACD · prices from {price_src}.")

st.divider()
st.caption(f"Data: Yahoo Finance and TradingView · {universe_note}. For education only — not investment advice.")
