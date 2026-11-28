"""
Bursa Malaysia Stock Dashboard
Mobile-friendly Streamlit app: search, candlestick charts with indicators,
fundamentals, a simple investment scorecard and CSV export.

Data: Yahoo Finance via yfinance (Bursa tickers end in ".KL").
For education only - not investment advice.
"""

from __future__ import annotations

import re
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Bursa Dashboard",
    page_icon="📈",
    layout="centered",          # centered reads better on phones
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

# ---------------------------------------------------------------------------
# Stock universe: short name -> (Yahoo ticker, company name)
# ---------------------------------------------------------------------------
STOCKS: dict[str, tuple[str, str]] = {
    # Banks & financials
    "MAYBANK": ("1155.KL", "Malayan Banking Bhd"),
    "PBBANK": ("1295.KL", "Public Bank Bhd"),
    "CIMB": ("1023.KL", "CIMB Group Holdings Bhd"),
    "HLBANK": ("5819.KL", "Hong Leong Bank Bhd"),
    "HLFG": ("1082.KL", "Hong Leong Financial Group Bhd"),
    "RHBBANK": ("1066.KL", "RHB Bank Bhd"),
    "AMBANK": ("1015.KL", "AMMB Holdings Bhd"),
    "BIMB": ("5258.KL", "Bank Islam Malaysia Bhd"),
    "BURSA": ("1818.KL", "Bursa Malaysia Bhd"),
    # Utilities & energy
    "TENAGA": ("5347.KL", "Tenaga Nasional Bhd (TNB)"),
    "PCHEM": ("5183.KL", "Petronas Chemicals Group Bhd"),
    "PETGAS": ("6033.KL", "Petronas Gas Bhd"),
    "PETDAG": ("5681.KL", "Petronas Dagangan Bhd"),
    "YTL": ("4677.KL", "YTL Corporation Bhd"),
    "YTLPOWR": ("6742.KL", "YTL Power International Bhd"),
    "DIALOG": ("7277.KL", "Dialog Group Bhd"),
    "MISC": ("3816.KL", "MISC Bhd"),
    "ARMADA": ("5210.KL", "Bumi Armada Bhd"),
    # Gaming & consumer
    "GENM": ("4715.KL", "Genting Malaysia Bhd"),
    "GENTING": ("3182.KL", "Genting Bhd"),
    "NESTLE": ("4707.KL", "Nestle (Malaysia) Bhd"),
    "MRDIY": ("5296.KL", "MR D.I.Y. Group (M) Bhd"),
    "QL": ("7084.KL", "QL Resources Bhd"),
    "PPB": ("4065.KL", "PPB Group Bhd"),
    "99SMART": ("5326.KL", "99 Speed Mart Retail Holdings Bhd"),
    "FRASER": ("3689.KL", "Fraser & Neave Holdings Bhd"),
    # Telco
    "CDB": ("6947.KL", "CelcomDigi Bhd"),
    "MAXIS": ("6012.KL", "Maxis Bhd"),
    "AXIATA": ("6888.KL", "Axiata Group Bhd"),
    "TM": ("4863.KL", "Telekom Malaysia Bhd"),
    # Healthcare & gloves
    "IHH": ("5225.KL", "IHH Healthcare Bhd"),
    "KPJ": ("5878.KL", "KPJ Healthcare Bhd"),
    "TOPGLOV": ("7113.KL", "Top Glove Corporation Bhd"),
    "HARTA": ("5168.KL", "Hartalega Holdings Bhd"),
    # Plantation
    "SIMEPLT": ("5285.KL", "SD Guthrie Bhd (ex-Sime Darby Plantation)"),
    "IOICORP": ("1961.KL", "IOI Corporation Bhd"),
    "KLK": ("2445.KL", "Kuala Lumpur Kepong Bhd"),
    # Industrial, property & construction
    "SIME": ("4197.KL", "Sime Darby Bhd"),
    "PMETAL": ("8869.KL", "Press Metal Aluminium Holdings Bhd"),
    "GAMUDA": ("5398.KL", "Gamuda Bhd"),
    "SUNWAY": ("5211.KL", "Sunway Bhd"),
    "IJM": ("3336.KL", "IJM Corporation Bhd"),
    "SPSETIA": ("8664.KL", "S P Setia Bhd"),
    "KLCC": ("5235SS.KL", "KLCC Property Holdings (Stapled)"),
    "MAHB": ("5014.KL", "Malaysia Airports Holdings Bhd"),
    # Tech
    "INARI": ("0166.KL", "Inari Amertron Bhd"),
    "FRONTKN": ("0128.KL", "Frontken Corporation Bhd"),
    "VITROX": ("0097.KL", "ViTrox Corporation Bhd"),
    "MPI": ("3867.KL", "Malaysian Pacific Industries Bhd"),
    "UWC": ("5292.KL", "UWC Bhd"),
}

# Friendly aliases people type
ALIASES = {
    "TNB": "TENAGA",
    "PETRONAS": "PCHEM",
    "PUBLIC BANK": "PBBANK",
    "PUBLICBANK": "PBBANK",
    "CELCOMDIGI": "CDB",
    "DIGI": "CDB",
    "TOP GLOVE": "TOPGLOV",
    "HARTALEGA": "HARTA",
    "SD GUTHRIE": "SIMEPLT",
    "PRESS METAL": "PMETAL",
}


def label_for(code: str) -> str:
    ticker, name = STOCKS[code]
    return f"{code} — {name} ({ticker.replace('.KL', '')})"


def resolve_query(query: str) -> tuple[str, str] | None:
    """Turn free text (name, short code, or 4-digit Bursa code) into (ticker, display name)."""
    q = query.strip().upper()
    if not q:
        return None
    if q in ALIASES:
        q = ALIASES[q]
    if q in STOCKS:
        return STOCKS[q][0], f"{q} — {STOCKS[q][1]}"
    # Bursa numeric code, e.g. 1155 or 1155.KL or 0166
    m = re.fullmatch(r"(\d{4}[A-Z]{0,2})(\.KL)?", q)
    if m:
        ticker = f"{m.group(1)}.KL"
        for code, (t, name) in STOCKS.items():
            if t == ticker:
                return t, f"{code} — {name}"
        return ticker, ticker
    # Substring match on names / codes
    for code, (t, name) in STOCKS.items():
        if q in name.upper() or q in code:
            return t, f"{code} — {name}"
    # Fall back to Yahoo search, Bursa listings only
    try:
        res = yf.Search(query, max_results=10)
        for quote in getattr(res, "quotes", []) or []:
            sym = quote.get("symbol", "")
            if sym.endswith(".KL"):
                return sym, quote.get("longname") or quote.get("shortname") or sym
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
@st.cache_data(ttl=900, show_spinner=False)
def load_history(ticker: str) -> pd.DataFrame:
    df = yf.Ticker(ticker).history(period="10y", interval="1d", auto_adjust=False)
    if df is None or df.empty:
        return pd.DataFrame()
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df


@st.cache_data(ttl=3600, show_spinner=False)
def load_info(ticker: str) -> dict:
    try:
        return yf.Ticker(ticker).info or {}
    except Exception:
        return {}


def to_weekly(df: pd.DataFrame) -> pd.DataFrame:
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    return df.resample("W-FRI").agg(agg).dropna(subset=["Close"])


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    c = out["Close"]
    for n in (20, 50, 200):
        out[f"SMA{n}"] = c.rolling(n).mean()
    # Bollinger Bands (20, 2)
    std = c.rolling(20).std()
    out["BB_Mid"] = out["SMA20"]
    out["BB_Upper"] = out["SMA20"] + 2 * std
    out["BB_Lower"] = out["SMA20"] - 2 * std
    # RSI 14 (Wilder)
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    out["RSI14"] = 100 - 100 / (1 + rs)
    out.loc[loss == 0, "RSI14"] = 100
    # MACD 12/26/9
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    out["MACD"] = ema12 - ema26
    out["MACD_Signal"] = out["MACD"].ewm(span=9, adjust=False).mean()
    out["MACD_Hist"] = out["MACD"] - out["MACD_Signal"]
    return out


# ---------------------------------------------------------------------------
# Fundamentals
# ---------------------------------------------------------------------------
def fundamentals(info: dict, last_price: float | None) -> dict:
    def num(key):
        v = info.get(key)
        return float(v) if isinstance(v, (int, float)) and not np.isnan(v) else None

    # Dividend yield: yfinance has changed units over time, so compute it ourselves
    div_yield = None
    rate = num("dividendRate") or num("trailingAnnualDividendRate")
    price = last_price or num("currentPrice") or num("regularMarketPrice")
    if rate and price:
        div_yield = rate / price
    elif num("trailingAnnualDividendYield") is not None:
        div_yield = num("trailingAnnualDividendYield")

    # Debt/equity: yfinance reports it as a percentage (e.g. 45.0 = 0.45x)
    de = num("debtToEquity")
    de = de / 100 if de is not None else None

    pe = num("trailingPE") or num("forwardPE")
    pb = num("priceToBook")
    if pb is None and price and num("bookValue"):
        pb = price / num("bookValue")

    return {
        "Revenue (TTM)": num("totalRevenue"),
        "Profit margin": num("profitMargins"),
        "ROE": num("returnOnEquity"),
        "Debt / Equity": de,
        "P/E": pe,
        "P/B": pb,
        "Dividend yield": div_yield,
        "Market cap": num("marketCap"),
        "Sector": info.get("sector"),
        "Industry": info.get("industry"),
    }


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
# Scorecard
# ---------------------------------------------------------------------------
def scorecard(f: dict, d: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    last = d.iloc[-1]
    rows = []

    def add(group, check, value, passed):
        rows.append({
            "Area": group,
            "Check": check,
            "Value": value,
            "Result": "—" if passed is None else ("✅" if passed else "❌"),
            "_p": passed,
        })

    # Quality
    add("Quality", "ROE above 10%", fmt_pct(f["ROE"]),
        None if f["ROE"] is None else f["ROE"] > 0.10)
    add("Quality", "Profit margin above 10%", fmt_pct(f["Profit margin"]),
        None if f["Profit margin"] is None else f["Profit margin"] > 0.10)
    add("Quality", "Debt/Equity below 1.0x", fmt_x(f["Debt / Equity"]),
        None if f["Debt / Equity"] is None else f["Debt / Equity"] < 1.0)
    # Value & income
    add("Value", "P/E between 0 and 15", fmt_x(f["P/E"]),
        None if f["P/E"] is None else 0 < f["P/E"] <= 15)
    add("Value", "P/B below 1.5x", fmt_x(f["P/B"]),
        None if f["P/B"] is None else f["P/B"] < 1.5)
    add("Income", "Dividend yield above 3%", fmt_pct(f["Dividend yield"]),
        None if f["Dividend yield"] is None else f["Dividend yield"] > 0.03)
    # Trend & momentum (daily)
    def ok(x):
        return x is not None and not pd.isna(x)

    add("Trend", "Price above SMA200", f"{last['Close']:.3f} vs {last['SMA200']:.3f}" if ok(last["SMA200"]) else "N/A",
        bool(last["Close"] > last["SMA200"]) if ok(last["SMA200"]) else None)
    add("Trend", "SMA50 above SMA200", "Golden" if ok(last["SMA200"]) and last["SMA50"] > last["SMA200"] else ("Death" if ok(last["SMA200"]) else "N/A"),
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
def build_chart(d: pd.DataFrame, title: str, show: set[str]) -> go.Figure:
    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.03,
        row_heights=[0.55, 0.13, 0.16, 0.16],
    )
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
    colors = {"SMA20": "#f59e0b", "SMA50": "#3b82f6", "SMA200": "#a855f7"}
    for s, col in colors.items():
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
    # Hide weekends on daily charts
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    fig.update_layout(
        title=dict(text=title, x=0.01, font=dict(size=14)),
        height=720, margin=dict(l=8, r=8, t=40, b=8),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1,
                    font=dict(size=10)),
        hovermode="x unified", dragmode="pan",
        font=dict(size=11),
    )
    return fig


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.title("📈 Bursa Malaysia Dashboard")
st.caption("Search by company name, short code (e.g. MAYBANK, TNB) or Bursa stock code (e.g. 1155).")

codes = list(STOCKS.keys())
default_idx = codes.index("MAYBANK")
picked = st.selectbox(
    "Pick a stock (type to filter)",
    options=codes,
    index=default_idx,
    format_func=label_for,
)
custom = st.text_input("…or search any Bursa stock", placeholder="e.g. Public Bank, 5347, TNB, petronas gas")

if custom.strip():
    resolved = resolve_query(custom)
    if resolved is None:
        st.warning(f"Couldn't find a Bursa stock for “{custom}”. Showing {picked} instead.")
        ticker, display = STOCKS[picked][0], label_for(picked)
    else:
        ticker, display = resolved
else:
    ticker, display = STOCKS[picked][0], label_for(picked)

c1, c2 = st.columns(2)
with c1:
    timeframe = st.radio("Timeframe", ["Daily", "Weekly"], horizontal=True)
with c2:
    if timeframe == "Daily":
        rng = st.selectbox("Range", ["3M", "6M", "1Y", "2Y", "5Y"], index=2)
    else:
        rng = st.selectbox("Range", ["1Y", "2Y", "5Y", "10Y"], index=2)

with st.expander("Chart overlays"):
    show = set(st.multiselect(
        "Show on price chart",
        ["SMA20", "SMA50", "SMA200", "Bollinger Bands"],
        default=["SMA20", "SMA50", "SMA200", "Bollinger Bands"],
    ))

with st.spinner(f"Loading {ticker}…"):
    daily = load_history(ticker)
    info = load_info(ticker)

if daily.empty:
    st.error(f"No price data returned for {ticker}. Yahoo Finance may be rate-limiting — try again in a minute.")
    st.stop()

daily_ind = add_indicators(daily)
weekly_ind = add_indicators(to_weekly(daily))
data_full = daily_ind if timeframe == "Daily" else weekly_ind

offsets = {"3M": pd.DateOffset(months=3), "6M": pd.DateOffset(months=6), "1Y": pd.DateOffset(years=1),
           "2Y": pd.DateOffset(years=2), "5Y": pd.DateOffset(years=5), "10Y": pd.DateOffset(years=10)}
start = data_full.index[-1] - offsets[rng]
view = data_full[data_full.index >= start]

# Header metrics
last = daily_ind.iloc[-1]
prev = daily_ind.iloc[-2] if len(daily_ind) > 1 else last
chg = last["Close"] - prev["Close"]
chg_pct = chg / prev["Close"] * 100 if prev["Close"] else 0
hi52 = daily_ind["High"].iloc[-252:].max()
lo52 = daily_ind["Low"].iloc[-252:].min()

st.subheader(info.get("longName") or display)
st.caption(f"{ticker} · last bar {daily_ind.index[-1]:%d %b %Y} · prices in RM, data may be delayed")

m1, m2 = st.columns(2)
m1.metric("Last price", f"RM {last['Close']:.3f}", f"{chg:+.3f} ({chg_pct:+.2f}%)")
m2.metric("52-week range", f"{lo52:.2f} – {hi52:.2f}")
m3, m4 = st.columns(2)
m3.metric("RSI 14 (daily)", f"{last['RSI14']:.1f}" if not pd.isna(last["RSI14"]) else "N/A")
m4.metric("Volume", f"{last['Volume']:,.0f}")

tab_chart, tab_fund, tab_score, tab_data = st.tabs(["📊 Chart", "🏦 Fundamentals", "✅ Scorecard", "⬇️ Data"])

with tab_chart:
    fig = build_chart(view, f"{display} · {timeframe}", show)
    if timeframe == "Weekly":
        fig.update_xaxes(rangebreaks=[])
    st.plotly_chart(
        fig, width="stretch",
        config={"displayModeBar": False, "scrollZoom": False, "responsive": True},
    )
    st.caption("Panels: price with SMA 20/50/200 and Bollinger Bands (20, 2) · volume · RSI 14 · MACD (12, 26, 9).")

f = fundamentals(info, float(last["Close"]))

with tab_fund:
    if not info:
        st.info("Fundamentals unavailable right now (Yahoo Finance returned nothing). Try again later.")
    a, b = st.columns(2)
    a.metric("Revenue (TTM)", fmt_money(f["Revenue (TTM)"]))
    b.metric("Market cap", fmt_money(f["Market cap"]))
    a, b = st.columns(2)
    a.metric("Profit margin", fmt_pct(f["Profit margin"]))
    b.metric("ROE", fmt_pct(f["ROE"]))
    a, b = st.columns(2)
    a.metric("P/E", fmt_x(f["P/E"]))
    b.metric("P/B", fmt_x(f["P/B"]))
    a, b = st.columns(2)
    a.metric("Debt / Equity", fmt_x(f["Debt / Equity"]))
    b.metric("Dividend yield", fmt_pct(f["Dividend yield"]))
    if f["Sector"] or f["Industry"]:
        st.caption(f"Sector: {f['Sector'] or '—'} · Industry: {f['Industry'] or '—'}")
    st.caption("Banks often show Debt/Equity as N/A — deposits make that ratio meaningless for them.")

with tab_score:
    table, passed, total = scorecard(f, daily_ind)
    pct = passed / total if total else 0
    if pct >= 0.7:
        verdict, bg = "Strong", "rgba(22,163,74,0.18)"
    elif pct >= 0.5:
        verdict, bg = "Fair", "rgba(245,158,11,0.18)"
    else:
        verdict, bg = "Weak", "rgba(220,38,38,0.18)"
    st.markdown(
        f"<div class='score-box' style='background:{bg}'>Score: {passed} / {total} · {verdict}</div>",
        unsafe_allow_html=True,
    )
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
        file_name=f"{ticker.replace('.KL', '')}_{timeframe.lower()}_{rng}_{datetime.now():%Y%m%d}.csv",
        mime="text/csv",
        width="stretch",
    )
    st.caption(f"{len(export)} rows · OHLCV plus SMA, Bollinger, RSI and MACD for the selected range.")

st.divider()
st.caption("Data: Yahoo Finance via yfinance. For education only — not investment advice.")
