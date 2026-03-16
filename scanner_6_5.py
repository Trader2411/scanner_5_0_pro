from __future__ import annotations

import json
import math
import os
import smtplib
import ssl
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Wedge
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import yfinance as yf


# ============================================================
# Scanner 6.5
# Erweiterungen:
# - ETF / Index Universen
# - Liquiditäts-Pre-Filter
# - Momentum Heatmap
# - Sector Rotation
# - Top 20 institutionelles Momentum
# Grundoptik bleibt bewusst nah an 6.3
# ============================================================

APP_NAME = "Scanner 6.5"
APP_SUBTITLE = "Scanner, Fear & Greed, globale Aktien, ETFs, Rohstoffe, kompakte Heatmap, Sector Rotation, Watchlist, Portfolio, Browser-Alerts und Backtest"

DEFAULT_PERIOD = "1y"
DEFAULT_INTERVAL = "1d"
MIN_HISTORY_BARS = 220
MAX_WORKERS = min(12, max(4, (os.cpu_count() or 8)))
REQUEST_SLEEP_SECONDS = 0.01

DATA_DIR = "data"
PORTFOLIO_FILE = os.path.join(DATA_DIR, "portfolio_scanner_6_5.csv")
WATCHLIST_FILE = os.path.join(DATA_DIR, "watchlist_scanner_6_5.csv")
ALERTS_STATE_FILE = os.path.join(DATA_DIR, "alerts_state_scanner_6_5.json")


# ============================================================
# Grund-Universen
# ============================================================

STOCKS_US = {
    "AAPL": {"name": "Apple", "wkn": "865985"},
    "MSFT": {"name": "Microsoft", "wkn": "870747"},
    "NVDA": {"name": "NVIDIA", "wkn": "918422"},
    "AMZN": {"name": "Amazon", "wkn": "906866"},
    "META": {"name": "Meta Platforms", "wkn": "A1JWVX"},
    "GOOGL": {"name": "Alphabet", "wkn": "A14Y6F"},
    "TSLA": {"name": "Tesla", "wkn": "A1CX3T"},
    "AVGO": {"name": "Broadcom", "wkn": "A2JG9Z"},
    "AMD": {"name": "Advanced Micro Devices", "wkn": "863186"},
    "NFLX": {"name": "Netflix", "wkn": "552484"},
    "PLTR": {"name": "Palantir Technologies", "wkn": "A2QA4J"},
    "CRWD": {"name": "CrowdStrike", "wkn": "A2PK2R"},
    "PANW": {"name": "Palo Alto Networks", "wkn": "A1JZ0Q"},
    "ANET": {"name": "Arista Networks", "wkn": "A11099"},
    "SMCI": {"name": "Super Micro Computer", "wkn": "A0MKJF"},
    "LLY": {"name": "Eli Lilly", "wkn": "858560"},
    "JPM": {"name": "JPMorgan Chase", "wkn": "850628"},
    "XOM": {"name": "Exxon Mobil", "wkn": "852549"},
    "CAT": {"name": "Caterpillar", "wkn": "850598"},
    "DE": {"name": "Deere", "wkn": "850866"},
    "UBER": {"name": "Uber Technologies", "wkn": "A2PHHG"},
    "SHOP": {"name": "Shopify", "wkn": "A14TJP"},
    "ARM": {"name": "Arm Holdings", "wkn": "A3EUCD"},
    "ASML": {"name": "ASML ADR", "wkn": "A1J4U4"},
    "NOW": {"name": "ServiceNow", "wkn": "A1JX4P"},
}

STOCKS_EU = {
    "SAP.DE": {"name": "SAP", "wkn": "716460"},
    "SIE.DE": {"name": "Siemens", "wkn": "723610"},
    "ALV.DE": {"name": "Allianz", "wkn": "840400"},
    "MUV2.DE": {"name": "Munich Re", "wkn": "843002"},
    "RHM.DE": {"name": "Rheinmetall", "wkn": "703000"},
    "AIR.PA": {"name": "Airbus", "wkn": "938914"},
    "MC.PA": {"name": "LVMH", "wkn": "853292"},
    "SU.PA": {"name": "Schneider Electric", "wkn": "860180"},
    "OR.PA": {"name": "L'Oreal", "wkn": "853888"},
    "SAN.PA": {"name": "Sanofi", "wkn": "920657"},
    "ASML.AS": {"name": "ASML", "wkn": "A1J4U4"},
    "ADS.DE": {"name": "adidas", "wkn": "A1EWWW"},
    "DTE.DE": {"name": "Deutsche Telekom", "wkn": "555750"},
    "BAS.DE": {"name": "BASF", "wkn": "BASF11"},
    "IFX.DE": {"name": "Infineon", "wkn": "623100"},
}

COMMODITIES = {
    "GC=F": {"name": "Gold", "wkn": "-"},
    "SI=F": {"name": "Silber", "wkn": "-"},
    "HG=F": {"name": "Kupfer", "wkn": "-"},
    "PL=F": {"name": "Platin", "wkn": "-"},
    "PA=F": {"name": "Palladium", "wkn": "-"},
    "CL=F": {"name": "WTI Rohöl", "wkn": "-"},
    "BZ=F": {"name": "Brent Rohöl", "wkn": "-"},
    "NG=F": {"name": "Erdgas", "wkn": "-"},
    "ZC=F": {"name": "Mais", "wkn": "-"},
    "ZW=F": {"name": "Weizen", "wkn": "-"},
    "ZS=F": {"name": "Sojabohnen", "wkn": "-"},
    "KC=F": {"name": "Kaffee", "wkn": "-"},
    "SB=F": {"name": "Zucker", "wkn": "-"},
    "CC=F": {"name": "Kakao", "wkn": "-"},
}

ETFS_AND_INDICES = {
    "SPY": {"name": "SPDR S&P 500 ETF", "wkn": "-"},
    "QQQ": {"name": "Invesco QQQ", "wkn": "-"},
    "DIA": {"name": "SPDR Dow Jones ETF", "wkn": "-"},
    "IWM": {"name": "Russell 2000 ETF", "wkn": "-"},
    "EEM": {"name": "iShares Emerging Markets ETF", "wkn": "-"},
    "TLT": {"name": "20+ Year Treasury Bond ETF", "wkn": "-"},
    "GLD": {"name": "SPDR Gold Shares", "wkn": "-"},
    "XLF": {"name": "Financials Select Sector SPDR", "wkn": "-"},
    "XLK": {"name": "Technology Select Sector SPDR", "wkn": "-"},
    "XLE": {"name": "Energy Select Sector SPDR", "wkn": "-"},
    "XLV": {"name": "Health Care Select Sector SPDR", "wkn": "-"},
    "XLI": {"name": "Industrial Select Sector SPDR", "wkn": "-"},
    "XLY": {"name": "Consumer Discretionary SPDR", "wkn": "-"},
    "XLP": {"name": "Consumer Staples SPDR", "wkn": "-"},
    "XLB": {"name": "Materials Select Sector SPDR", "wkn": "-"},
    "XLU": {"name": "Utilities Select Sector SPDR", "wkn": "-"},
    "XLRE": {"name": "Real Estate Select Sector SPDR", "wkn": "-"},
    "XLC": {"name": "Communication Services SPDR", "wkn": "-"},
    "SMH": {"name": "VanEck Semiconductor ETF", "wkn": "-"},
    "ARKK": {"name": "ARK Innovation ETF", "wkn": "-"},
}

SECTOR_ETFS = {
    "XLK": "Technologie",
    "XLF": "Finanzen",
    "XLE": "Energie",
    "XLV": "Gesundheit",
    "XLI": "Industrie",
    "XLY": "Konsum zyklisch",
    "XLP": "Konsum defensiv",
    "XLB": "Materialien",
    "XLU": "Versorger",
    "XLRE": "Immobilien",
    "XLC": "Kommunikation",
}

BENCHMARK_OPTIONS = {
    "Alle": "ACWI",
    "S&P 500": "^GSPC",
    "Nasdaq 100": "^NDX",
    "Dow Jones": "^DJI",
    "DAX": "^GDAXI",
    "Euro Stoxx 50": "^STOXX50E",
    "MSCI World Proxy": "URTH",
    "ACWI ETF": "ACWI",
}

FIXED_UNIVERSES = {
    "Klein: US-Aktien": STOCKS_US,
    "Klein: Europa-Aktien": STOCKS_EU,
    "Klein: Rohstoffe": COMMODITIES,
    "Klein: ETFs / Indizes": ETFS_AND_INDICES,
    "Klein: US + Europa": {**STOCKS_US, **STOCKS_EU},
    "Klein: Alles": {**STOCKS_US, **STOCKS_EU, **COMMODITIES},
    "Alle": {**STOCKS_US, **STOCKS_EU, **COMMODITIES, **ETFS_AND_INDICES},
}


# ============================================================
# Datenmodell
# ============================================================

@dataclass
class MarketRegime:
    symbol: str
    price: Optional[float]
    sma50: Optional[float]
    sma200: Optional[float]
    momentum_1m: Optional[float]
    label: str
    risk_mode: str
    allow_new_positions: bool


# ============================================================
# Setup
# ============================================================

st.set_page_config(
    page_title=APP_NAME,
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
:root {
    --card-bg: linear-gradient(180deg, #0f172a 0%, #111827 100%);
    --card-border: rgba(100, 116, 139, 0.22);
    --card-text: #ffffff;
    --card-soft: #cbd5e1;
    --green: #16a34a;
    --yellow: #d97706;
    --red: #dc2626;
    --blue: #2563eb;
    --gray: #475569;
}

.block-container {
    padding-top: 1rem;
    padding-bottom: 2rem;
    max-width: 1380px;
}

.title-main {
    font-size: 2.1rem;
    font-weight: 800;
    margin-bottom: 0.15rem;
}

.title-sub {
    font-size: 0.95rem;
    color: #475569;
    margin-bottom: 1.0rem;
}

.dark-card {
    background: var(--card-bg);
    border: 1px solid var(--card-border);
    border-radius: 18px;
    padding: 1rem;
    margin-bottom: 0.9rem;
    color: var(--card-text);
    box-shadow: 0 6px 20px rgba(15, 23, 42, 0.10);
}

.metric-label {
    font-size: 0.8rem;
    color: var(--card-soft);
    margin-bottom: 0.18rem;
}

.metric-value {
    font-size: 1.18rem;
    font-weight: 800;
    color: #ffffff;
}

.asset-symbol {
    font-size: 1.45rem;
    font-weight: 800;
    line-height: 1.1;
    margin-bottom: 0.15rem;
}

.asset-name {
    font-size: 0.95rem;
    color: #e2e8f0;
    margin-bottom: 0.2rem;
}

.asset-line {
    font-size: 0.85rem;
    color: #cbd5e1;
    line-height: 1.5;
}

.badge-green,
.badge-yellow,
.badge-red,
.badge-blue,
.badge-gray {
    display: inline-block;
    border-radius: 999px;
    padding: 0.28rem 0.6rem;
    font-size: 0.72rem;
    font-weight: 800;
    color: white;
}

.badge-green { background: var(--green); }
.badge-yellow { background: var(--yellow); }
.badge-red { background: var(--red); }
.badge-blue { background: var(--blue); }
.badge-gray { background: var(--gray); }

.link-inline {
    color: #ffffff;
    text-decoration: none;
    border-bottom: 1px dashed rgba(255,255,255,0.35);
}
.link-inline:hover {
    color: #93c5fd;
}
</style>
""",
    unsafe_allow_html=True,
)


# ============================================================
# Helfer
# ============================================================

def ensure_data_dir() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)


def safe_float(value) -> Optional[float]:
    try:
        if value is None or pd.isna(value):
            return None
        return float(value)
    except Exception:
        return None


def fmt(value, digits: int = 2, suffix: str = "") -> str:
    if value is None or pd.isna(value):
        return "-"
    return f"{float(value):.{digits}f}{suffix}"


def fmt_int(value) -> str:
    if value is None or pd.isna(value):
        return "-"
    return f"{int(value):,}".replace(",", ".")


def clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, float(value)))


def build_wkn_link(wkn: str) -> str:
    if not wkn or wkn == "-":
        return "#"
    return f"https://www.onvista.de/suche?searchValue={wkn}"


def build_symbol_link(symbol: str) -> str:
    if not symbol:
        return "#"
    return f"https://finance.yahoo.com/quote/{symbol}"


def signal_badge(text: str) -> str:
    if text == "Kaufen":
        return '<span class="badge-green">Kaufen</span>'
    if text == "Watchlist":
        return '<span class="badge-yellow">Watchlist</span>'
    if text == "Halten":
        return '<span class="badge-blue">Halten</span>'
    if text == "Verkaufen":
        return '<span class="badge-red">Verkaufen</span>'
    if text == "Gewinne prüfen":
        return '<span class="badge-yellow">Gewinne prüfen</span>'
    return '<span class="badge-gray">Neutral</span>'


def metric_card(label: str, value: str) -> None:
    st.markdown(
        f"""
<div class="dark-card">
    <div class="metric-label">{label}</div>
    <div class="metric-value">{value}</div>
</div>
""",
        unsafe_allow_html=True,
    )


def series_from_df(df: pd.DataFrame, column: str) -> pd.Series:
    if df is None or df.empty or column not in df.columns:
        return pd.Series(dtype=float)
    s = df[column]
    if isinstance(s, pd.DataFrame):
        if s.empty:
            return pd.Series(dtype=float)
        s = s.iloc[:, 0]
    return pd.to_numeric(s, errors="coerce").dropna()


def normalize_hist(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()

    result = df.copy()

    if isinstance(result.columns, pd.MultiIndex):
        result.columns = [c[0] if isinstance(c, tuple) else c for c in result.columns]

    rename_map = {}
    for col in result.columns:
        low = str(col).strip().lower()
        if low == "open":
            rename_map[col] = "Open"
        elif low == "high":
            rename_map[col] = "High"
        elif low == "low":
            rename_map[col] = "Low"
        elif low == "close":
            rename_map[col] = "Close"
        elif low == "adj close":
            rename_map[col] = "Adj Close"
        elif low == "volume":
            rename_map[col] = "Volume"

    result = result.rename(columns=rename_map).sort_index()

    required = {"Open", "High", "Low", "Close", "Volume"}
    if not required.issubset(result.columns):
        return pd.DataFrame()

    return result.dropna(subset=["Close"]).copy()


def normalize_symbol(symbol: str) -> str:
    return str(symbol).strip().upper()


def parse_symbol_text(text: str) -> List[str]:
    if not text:
        return []
    raw = text.replace("\n", ",").replace(";", ",").split(",")
    symbols = []
    seen = set()
    for item in raw:
        sym = normalize_symbol(item)
        if sym and sym not in seen:
            seen.add(sym)
            symbols.append(sym)
    return symbols


def get_meta_for_symbol(symbol: str, fallback_name: Optional[str] = None) -> Dict[str, str]:
    if symbol in STOCKS_US:
        return STOCKS_US[symbol]
    if symbol in STOCKS_EU:
        return STOCKS_EU[symbol]
    if symbol in COMMODITIES:
        return COMMODITIES[symbol]
    if symbol in ETFS_AND_INDICES:
        return ETFS_AND_INDICES[symbol]
    return {"name": fallback_name or symbol, "wkn": "-"}


# ============================================================
# Datenabruf
# ============================================================

@st.cache_data(show_spinner=False, ttl=3600)
def load_history(symbol: str, period: str = DEFAULT_PERIOD, interval: str = DEFAULT_INTERVAL) -> pd.DataFrame:
    try:
        df = yf.download(
            tickers=symbol,
            period=period,
            interval=interval,
            auto_adjust=False,
            progress=False,
            threads=False,
        )
        return normalize_hist(df)
    except Exception:
        return pd.DataFrame()


@st.cache_data(show_spinner=False, ttl=120)
def get_latest_price(symbol: str) -> Optional[float]:
    hist = load_history(symbol, period="3mo", interval="1d")
    close = series_from_df(hist, "Close")
    if close.empty:
        return None
    return safe_float(close.iloc[-1])


@st.cache_data(show_spinner=False, ttl=3600)
def fetch_sp500_universe() -> Dict[str, Dict[str, str]]:
    result = {}
    try:
        tables = pd.read_html("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies")
        df = tables[0]
        for _, row in df.iterrows():
            symbol = normalize_symbol(str(row.get("Symbol", "")).replace(".", "-"))
            name = str(row.get("Security", symbol)).strip()
            if symbol:
                result[symbol] = get_meta_for_symbol(symbol, name)
    except Exception:
        pass
    return result


@st.cache_data(show_spinner=False, ttl=3600)
def fetch_nasdaq100_universe() -> Dict[str, Dict[str, str]]:
    result = {}
    try:
        tables = pd.read_html("https://en.wikipedia.org/wiki/Nasdaq-100")
        df = None
        for t in tables:
            cols = [str(c).lower() for c in t.columns]
            if any("ticker" in c for c in cols) and any("company" in c or "name" in c for c in cols):
                df = t
                break
        if df is not None:
            ticker_col = next(c for c in df.columns if "ticker" in str(c).lower())
            name_col = next(c for c in df.columns if "company" in str(c).lower() or "name" in str(c).lower())
            for _, row in df.iterrows():
                symbol = normalize_symbol(str(row.get(ticker_col, "")).replace(".", "-"))
                name = str(row.get(name_col, symbol)).strip()
                if symbol:
                    result[symbol] = get_meta_for_symbol(symbol, name)
    except Exception:
        pass
    return result


@st.cache_data(show_spinner=False, ttl=3600)
def fetch_dax_universe() -> Dict[str, Dict[str, str]]:
    result = {}
    try:
        tables = pd.read_html("https://en.wikipedia.org/wiki/DAX")
        df = None
        for t in tables:
            cols = [str(c).lower() for c in t.columns]
            if any("ticker" in c or "symbol" in c for c in cols) and any("company" in c or "name" in c for c in cols):
                df = t
                break
        if df is not None:
            sym_col = next(c for c in df.columns if "ticker" in str(c).lower() or "symbol" in str(c).lower())
            name_col = next(c for c in df.columns if "company" in str(c).lower() or "name" in str(c).lower())
            for _, row in df.iterrows():
                symbol = normalize_symbol(str(row.get(sym_col, "")))
                if symbol and "." not in symbol:
                    symbol = f"{symbol}.DE"
                name = str(row.get(name_col, symbol)).strip()
                if symbol:
                    result[symbol] = get_meta_for_symbol(symbol, name)
    except Exception:
        pass
    return result


def apply_suffix_if_missing(symbol: str, suffix: str) -> str:
    symbol = normalize_symbol(symbol).replace("/", "-")
    if not symbol:
        return ""
    if symbol.startswith("^") or "=" in symbol:
        return symbol
    if "." in symbol:
        return symbol
    if suffix:
        return f"{symbol}{suffix}"
    return symbol


def guess_europe_suffix(row: pd.Series, default_suffix: str = "") -> str:
    joined = " ".join(str(row.get(col, "")) for col in row.index).lower()
    mapping = [
        ("germany", ".DE"),
        ("france", ".PA"),
        ("netherlands", ".AS"),
        ("belgium", ".BR"),
        ("spain", ".MC"),
        ("italy", ".MI"),
        ("switzerland", ".SW"),
        ("sweden", ".ST"),
        ("denmark", ".CO"),
        ("finland", ".HE"),
        ("norway", ".OL"),
        ("austria", ".VI"),
    ]
    for key, suffix in mapping:
        if key in joined:
            return suffix
    return default_suffix


@st.cache_data(show_spinner=False, ttl=3600)
def fetch_ftse100_universe() -> Dict[str, Dict[str, str]]:
    result = {}
    try:
        tables = pd.read_html("https://en.wikipedia.org/wiki/FTSE_100_Index")
        df = None
        for t in tables:
            cols = [str(c).lower() for c in t.columns]
            if any("ticker" in c or "epic" in c for c in cols) and any("company" in c or "name" in c for c in cols):
                df = t
                break
        if df is not None:
            sym_col = next(c for c in df.columns if "ticker" in str(c).lower() or "epic" in str(c).lower())
            name_col = next(c for c in df.columns if "company" in str(c).lower() or "name" in str(c).lower())
            for _, row in df.iterrows():
                symbol = apply_suffix_if_missing(str(row.get(sym_col, "")).replace(".", "-"), ".L")
                name = str(row.get(name_col, symbol)).strip()
                if symbol:
                    result[symbol] = get_meta_for_symbol(symbol, name)
    except Exception:
        pass
    return result


@st.cache_data(show_spinner=False, ttl=3600)
def fetch_cac40_universe() -> Dict[str, Dict[str, str]]:
    result = {}
    try:
        tables = pd.read_html("https://en.wikipedia.org/wiki/CAC_40")
        df = None
        for t in tables:
            cols = [str(c).lower() for c in t.columns]
            if any("ticker" in c or "symbol" in c for c in cols) and any("company" in c or "name" in c for c in cols):
                df = t
                break
        if df is not None:
            sym_col = next(c for c in df.columns if "ticker" in str(c).lower() or "symbol" in str(c).lower())
            name_col = next(c for c in df.columns if "company" in str(c).lower() or "name" in str(c).lower())
            for _, row in df.iterrows():
                symbol = apply_suffix_if_missing(str(row.get(sym_col, "")).replace(".", "-"), ".PA")
                name = str(row.get(name_col, symbol)).strip()
                if symbol:
                    result[symbol] = get_meta_for_symbol(symbol, name)
    except Exception:
        pass
    return result


@st.cache_data(show_spinner=False, ttl=3600)
def fetch_stoxx600_universe() -> Dict[str, Dict[str, str]]:
    result = {}
    try:
        tables = pd.read_html("https://en.wikipedia.org/wiki/STOXX_Europe_600")
        df = None
        for t in tables:
            cols = [str(c).lower() for c in t.columns]
            if any("ticker" in c or "symbol" in c for c in cols) and any("company" in c or "name" in c for c in cols):
                df = t
                break
        if df is not None:
            sym_col = next(c for c in df.columns if "ticker" in str(c).lower() or "symbol" in str(c).lower())
            name_col = next(c for c in df.columns if "company" in str(c).lower() or "name" in str(c).lower())
            for _, row in df.iterrows():
                symbol = apply_suffix_if_missing(str(row.get(sym_col, "")).replace(".", "-"), guess_europe_suffix(row))
                name = str(row.get(name_col, symbol)).strip()
                if symbol:
                    result[symbol] = get_meta_for_symbol(symbol, name)
    except Exception:
        pass
    return result


def build_dynamic_universe(mode: str, custom_symbols_text: str = "") -> Dict[str, Dict[str, str]]:
    if mode in FIXED_UNIVERSES:
        return FIXED_UNIVERSES[mode]

    if mode == "Groß: S&P 500":
        return fetch_sp500_universe()

    if mode == "Groß: Nasdaq 100":
        return fetch_nasdaq100_universe()

    if mode == "Groß: DAX":
        return fetch_dax_universe()

    if mode == "Groß: FTSE 100":
        return fetch_ftse100_universe()

    if mode == "Groß: CAC 40":
        return fetch_cac40_universe()

    if mode == "Groß: STOXX Europe 600":
        return fetch_stoxx600_universe()

    if mode == "Groß: Globale Aktien (1000+)":
        universe = {}
        universe.update(fetch_sp500_universe())
        universe.update(fetch_nasdaq100_universe())
        universe.update(fetch_dax_universe())
        universe.update(fetch_ftse100_universe())
        universe.update(fetch_cac40_universe())
        universe.update(fetch_stoxx600_universe())
        return universe

    if mode == "Groß: Globale Aktien (1000+) + Rohstoffe":
        universe = build_dynamic_universe("Groß: Globale Aktien (1000+)")
        universe.update(COMMODITIES)
        return universe

    if mode == "Groß: Globale Aktien + ETFs + Rohstoffe":
        universe = build_dynamic_universe("Groß: Globale Aktien (1000+)")
        universe.update(ETFS_AND_INDICES)
        universe.update(COMMODITIES)
        return universe

    if mode == "Groß: S&P 500 + Nasdaq 100 + Rohstoffe":
        universe = {}
        universe.update(fetch_sp500_universe())
        universe.update(fetch_nasdaq100_universe())
        universe.update(COMMODITIES)
        return universe

    if mode == "Groß: S&P 500 + Nasdaq 100 + DAX + Rohstoffe":
        universe = {}
        universe.update(fetch_sp500_universe())
        universe.update(fetch_nasdaq100_universe())
        universe.update(fetch_dax_universe())
        universe.update(COMMODITIES)
        return universe

    if mode == "Eigene Symbol-Liste":
        result = {}
        for symbol in parse_symbol_text(custom_symbols_text):
            meta = get_meta_for_symbol(symbol, symbol)
            result[symbol] = meta
        return result

    return FIXED_UNIVERSES["Alle"]


# ============================================================
# Indikatoren / Scores
# ============================================================

def calc_sma(series: pd.Series, window: int) -> Optional[float]:
    if series is None or len(series) < window:
        return None
    return safe_float(series.rolling(window).mean().iloc[-1])


def calc_ema(series: pd.Series, window: int) -> Optional[float]:
    if series is None or len(series) < window:
        return None
    return safe_float(series.ewm(span=window, adjust=False).mean().iloc[-1])


def calc_rsi(series: pd.Series, period: int = 14) -> Optional[float]:
    if series is None or len(series) < period + 5:
        return None
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return safe_float(rsi.iloc[-1])


def calc_macd(series: pd.Series) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    if series is None or len(series) < 35:
        return None, None, None
    ema12 = series.ewm(span=12, adjust=False).mean()
    ema26 = series.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    macd_signal = macd_line.ewm(span=9, adjust=False).mean()
    macd_hist = macd_line - macd_signal
    return safe_float(macd_line.iloc[-1]), safe_float(macd_signal.iloc[-1]), safe_float(macd_hist.iloc[-1])


def calc_atr(hist: pd.DataFrame, period: int = 14) -> Optional[float]:
    if hist is None or hist.empty or len(hist) < period + 5:
        return None
    high = series_from_df(hist, "High")
    low = series_from_df(hist, "Low")
    close = series_from_df(hist, "Close")
    if high.empty or low.empty or close.empty:
        return None
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(period).mean()
    return safe_float(atr.iloc[-1])


def calc_momentum_pct(series: pd.Series, bars: int) -> Optional[float]:
    if series is None or len(series) <= bars:
        return None
    prev = safe_float(series.iloc[-1 - bars])
    curr = safe_float(series.iloc[-1])
    if prev is None or curr is None or prev == 0:
        return None
    return ((curr / prev) - 1.0) * 100.0


def calc_distance_to_52w_high(series: pd.Series) -> Optional[float]:
    if series is None or len(series) < 200:
        return None
    current_price = safe_float(series.iloc[-1])
    high_52w = safe_float(series.tail(252).max())
    if current_price is None or high_52w is None or high_52w == 0:
        return None
    return ((current_price / high_52w) - 1.0) * 100.0


def calc_avg_dollar_volume(hist: pd.DataFrame, bars: int = 20) -> Optional[float]:
    if hist is None or hist.empty or len(hist) < bars:
        return None
    close = series_from_df(hist, "Close")
    volume = series_from_df(hist, "Volume")
    if close.empty or volume.empty:
        return None
    df = pd.DataFrame({"Close": close, "Volume": volume}).dropna()
    if df.empty:
        return None
    dollar_vol = df["Close"] * df["Volume"]
    if len(dollar_vol) < bars:
        return None
    return safe_float(dollar_vol.tail(bars).mean())


def calc_volume_factor(hist: pd.DataFrame, bars: int = 20) -> Optional[float]:
    if hist is None or hist.empty or len(hist) < bars + 5:
        return None
    volume = series_from_df(hist, "Volume")
    if volume.empty or len(volume) < bars + 1:
        return None
    avg_volume = safe_float(volume.tail(bars + 1).iloc[:-1].mean())
    last_volume = safe_float(volume.iloc[-1])
    if avg_volume is None or last_volume is None or avg_volume == 0:
        return None
    return last_volume / avg_volume


def calc_breakout_strength(series: pd.Series, lookback: int = 50) -> Optional[float]:
    if series is None or len(series) < lookback + 5:
        return None
    curr = safe_float(series.iloc[-1])
    prior_high = safe_float(series.tail(lookback + 1).iloc[:-1].max())
    if curr is None or prior_high is None or prior_high == 0:
        return None
    return ((curr / prior_high) - 1.0) * 100.0


def calc_relative_strength(stock_close: pd.Series, benchmark_close: pd.Series, bars: int = 63) -> Optional[float]:
    if stock_close is None or benchmark_close is None or stock_close.empty or benchmark_close.empty:
        return None

    df = pd.DataFrame({"stock": stock_close, "benchmark": benchmark_close}).dropna()
    if len(df) <= bars:
        return None

    stock_return = calc_momentum_pct(df["stock"], bars)
    benchmark_return = calc_momentum_pct(df["benchmark"], bars)
    if stock_return is None or benchmark_return is None:
        return None

    rs = 50 + (stock_return - benchmark_return) * 2.0
    return clamp(rs, 1, 100)


def normalize_linear(value: Optional[float], low: float, high: float) -> Optional[float]:
    if value is None:
        return None
    if high == low:
        return None
    score = ((float(value) - low) / (high - low)) * 100.0
    return clamp(score, 1, 100)


def weighted_score(parts: Dict[str, Tuple[Optional[float], float]]) -> Optional[float]:
    num = 0.0
    den = 0.0
    for _, (value, weight) in parts.items():
        if value is None:
            continue
        num += float(value) * float(weight)
        den += float(weight)
    if den == 0:
        return None
    return num / den


def score_rsi(rsi: Optional[float]) -> Optional[float]:
    if rsi is None:
        return None
    if 45 <= rsi <= 70:
        return 90
    if 35 <= rsi < 45 or 70 < rsi <= 78:
        return 70
    if 25 <= rsi < 35 or 78 < rsi <= 85:
        return 45
    return 25


def score_macd(macd_line: Optional[float], macd_signal: Optional[float]) -> Optional[float]:
    if macd_line is None or macd_signal is None:
        return None
    if macd_line > macd_signal:
        return 90
    if abs(macd_line - macd_signal) <= 0.05:
        return 60
    return 25


def classify_buy_signal(score: Optional[float], breakout_pct: Optional[float], macd_line: Optional[float], macd_signal: Optional[float]) -> str:
    if score is None:
        return "Neutral"
    macd_ok = macd_line is not None and macd_signal is not None and macd_line > macd_signal
    breakout_ok = breakout_pct is not None and breakout_pct > -2
    if score >= 80 and breakout_ok and macd_ok:
        return "Kaufen"
    if score >= 65:
        return "Watchlist"
    return "Neutral"


def calc_stop_price(current_price: Optional[float], atr: Optional[float], sma50: Optional[float]) -> Optional[float]:
    if current_price is None:
        return None
    base_stop = current_price * 0.92
    if atr is not None:
        base_stop = max(base_stop, current_price - 2.0 * atr)
    if sma50 is not None:
        base_stop = max(base_stop, sma50)
    return base_stop


def calc_target_price(current_price: Optional[float], atr: Optional[float], rr_multiple: float = 2.5) -> Optional[float]:
    if current_price is None:
        return None
    if atr is None:
        return current_price * 1.08
    return current_price + atr * rr_multiple


def calc_position_size(
    depot_value: float,
    risk_pct: float,
    entry_price: Optional[float],
    stop_price: Optional[float],
) -> Tuple[Optional[int], Optional[float], Optional[float]]:
    if entry_price is None or stop_price is None or entry_price <= 0:
        return None, None, None
    risk_per_share = entry_price - stop_price
    if risk_per_share <= 0:
        return None, None, None
    total_risk = depot_value * (risk_pct / 100.0)
    shares = int(total_risk // risk_per_share)
    if shares <= 0:
        return 0, 0.0, risk_per_share
    return shares, shares * entry_price, risk_per_share


# ============================================================
# Fear & Greed / Marktregime
# ============================================================

def analyze_market_regime(benchmark_symbol: str) -> MarketRegime:
    symbol = benchmark_symbol if benchmark_symbol != "ACWI" else "ACWI"
    hist = load_history(symbol)
    close = series_from_df(hist, "Close")

    price = safe_float(close.iloc[-1]) if not close.empty else None
    sma50 = calc_sma(close, 50) if not close.empty else None
    sma200 = calc_sma(close, 200) if not close.empty else None
    momentum_1m = calc_momentum_pct(close, 21) if not close.empty else None

    if price is not None and sma50 is not None and sma200 is not None:
        if price > sma50 > sma200:
            label = "Bullisch"
            risk_mode = "Normal"
            allow_new_positions = True
        elif price > sma50 and sma50 <= sma200:
            label = "Neutral"
            risk_mode = "Reduziert"
            allow_new_positions = True
        else:
            label = "Bärisch"
            risk_mode = "Defensiv"
            allow_new_positions = False
    else:
        label = "Neutral"
        risk_mode = "Reduziert"
        allow_new_positions = True

    return MarketRegime(
        symbol=symbol,
        price=price,
        sma50=sma50,
        sma200=sma200,
        momentum_1m=momentum_1m,
        label=label,
        risk_mode=risk_mode,
        allow_new_positions=allow_new_positions,
    )


def calc_fear_greed_score(benchmark_symbol: str) -> Tuple[float, str]:
    hist = load_history(benchmark_symbol if benchmark_symbol != "ACWI" else "ACWI")
    close = series_from_df(hist, "Close")

    price = safe_float(close.iloc[-1]) if not close.empty else None
    sma50 = calc_sma(close, 50) if not close.empty else None
    sma200 = calc_sma(close, 200) if not close.empty else None
    momentum_1m = calc_momentum_pct(close, 21) if not close.empty else None
    momentum_3m = calc_momentum_pct(close, 63) if not close.empty else None
    rsi = calc_rsi(close, 14) if not close.empty else None

    parts = {
        "above50": (100 if price is not None and sma50 is not None and price > sma50 else 25, 0.30),
        "above200": (100 if price is not None and sma200 is not None and price > sma200 else 25, 0.25),
        "mom1m": (normalize_linear(momentum_1m, -8, 8), 0.20),
        "mom3m": (normalize_linear(momentum_3m, -12, 15), 0.15),
        "rsi": (normalize_linear(rsi, 30, 70), 0.10),
    }
    score = weighted_score(parts)
    score = round(float(score or 50.0), 1)

    if score >= 70:
        label = "Greed"
    elif score >= 55:
        label = "Positiv"
    elif score >= 40:
        label = "Neutral"
    elif score >= 25:
        label = "Fear"
    else:
        label = "Extreme Fear"

    return score, label


def draw_fear_greed_gauge(value: float):
    value = clamp(value, 0, 100)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.set_aspect("equal")
    ax.axis("off")

    segments = [
        (180, 144, "#b91c1c"),
        (144, 108, "#ef4444"),
        (108, 72, "#d97706"),
        (72, 36, "#16a34a"),
        (36, 0, "#15803d"),
    ]

    for start, end, color in segments:
        ax.add_patch(Wedge((0, 0), 1.0, end, start, width=0.22, facecolor=color, edgecolor="white"))

    angle = 180 - (value / 100.0) * 180.0
    rad = math.radians(angle)
    x = 0.78 * math.cos(rad)
    y = 0.78 * math.sin(rad)

    ax.plot([0, x], [0, y], linewidth=3, color="#0f172a")
    ax.add_patch(Circle((0, 0), 0.055, color="#0f172a"))
    ax.text(0, -0.10, f"{value:.1f}", ha="center", va="center", fontsize=28, fontweight="bold", color="#0f172a")
    ax.text(0, -0.28, "Fear & Greed", ha="center", va="center", fontsize=12, color="#475569")

    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-0.35, 1.12)
    fig.tight_layout()
    return fig


# ============================================================
# Liquidität / Vorfilter
# ============================================================

def passes_liquidity_filter(
    hist: pd.DataFrame,
    min_price: float,
    min_avg_dollar_vol: float,
    apply_filter: bool = True,
) -> Tuple[bool, Optional[float], Optional[float]]:
    close = series_from_df(hist, "Close")
    if close.empty:
        return False, None, None
    price = safe_float(close.iloc[-1])
    avg_dollar_vol = calc_avg_dollar_volume(hist, 20)
    if not apply_filter:
        return True, price, avg_dollar_vol
    price_ok = price is not None and price >= min_price
    liquidity_ok = avg_dollar_vol is not None and avg_dollar_vol >= min_avg_dollar_vol
    return bool(price_ok and liquidity_ok), price, avg_dollar_vol


# ============================================================
# Einzelscan
# ============================================================

def analyze_symbol(
    symbol: str,
    meta: Dict[str, str],
    benchmark_close: pd.Series,
    market_regime: MarketRegime,
    min_price: float,
    min_avg_dollar_vol: float,
    apply_liquidity_filter: bool,
) -> Dict:
    hist = load_history(symbol)
    if hist.empty:
        return {"Symbol": symbol, "Name": meta["name"], "WKN": meta["wkn"], "Status": "Keine Daten"}

    passed, current_price, avg_dollar_vol = passes_liquidity_filter(
        hist,
        min_price=min_price,
        min_avg_dollar_vol=min_avg_dollar_vol,
        apply_filter=apply_liquidity_filter,
    )
    if not passed:
        return {"Symbol": symbol, "Name": meta["name"], "WKN": meta["wkn"], "Status": "Liquidity Filter"}

    close = series_from_df(hist, "Close")
    if close.empty or len(close) < MIN_HISTORY_BARS:
        return {"Symbol": symbol, "Name": meta["name"], "WKN": meta["wkn"], "Status": "Zu wenig Historie"}

    sma50 = calc_sma(close, 50)
    sma200 = calc_sma(close, 200)
    ema21 = calc_ema(close, 21)
    momentum_1m = calc_momentum_pct(close, 21)
    momentum_3m = calc_momentum_pct(close, 63)
    momentum_6m = calc_momentum_pct(close, 126)
    rs_score = calc_relative_strength(close, benchmark_close, 63)
    rsi = calc_rsi(close, 14)
    macd_line, macd_signal, macd_hist = calc_macd(close)
    atr = calc_atr(hist, 14)
    dist_52w_high = calc_distance_to_52w_high(close)
    volume_factor = calc_volume_factor(hist, 20)
    breakout_pct = calc_breakout_strength(close, 50)

    trend_score = None
    if current_price is not None and sma50 is not None and sma200 is not None:
        trend_score = 0
        if current_price > sma50:
            trend_score += 50
        if sma50 > sma200:
            trend_score += 50

    momentum_score = normalize_linear(momentum_3m, -10, 35)
    momentum_6m_score = normalize_linear(momentum_6m, -15, 50)
    breakout_score = normalize_linear(breakout_pct, -8, 8)
    high_score = normalize_linear(dist_52w_high, -25, 0)
    volume_score = normalize_linear(volume_factor, 0.7, 2.0)
    rsi_score = score_rsi(rsi)
    macd_score = score_macd(macd_line, macd_signal)

    institutional_score = weighted_score(
        {
            "trend": (trend_score, 0.24),
            "mom3": (momentum_score, 0.22),
            "mom6": (momentum_6m_score, 0.18),
            "rs": (rs_score, 0.22),
            "volume": (volume_score, 0.08),
            "high": (high_score, 0.06),
        }
    )

    total_score = weighted_score(
        {
            "trend": (trend_score, 0.22),
            "mom3": (momentum_score, 0.20),
            "mom6": (momentum_6m_score, 0.12),
            "rs": (rs_score, 0.20),
            "rsi": (rsi_score, 0.08),
            "macd": (macd_score, 0.10),
            "breakout": (breakout_score, 0.05),
            "high": (high_score, 0.02),
            "volume": (volume_score, 0.01),
        }
    )

    stop_price = calc_stop_price(current_price, atr, sma50)
    target_price = calc_target_price(current_price, atr, rr_multiple=2.5)

    signal = classify_buy_signal(total_score, breakout_pct, macd_line, macd_signal)
    if market_regime.label == "Bärisch" and signal == "Kaufen":
        signal = "Watchlist"

    return {
        "Symbol": symbol,
        "Name": meta["name"],
        "WKN": meta["wkn"],
        "Status": "OK",
        "Signal": signal,
        "Score": round(total_score, 2),
        "Institutionell Score": round(institutional_score, 2),
        "Preis": current_price,
        "SMA50": sma50,
        "SMA200": sma200,
        "EMA21": ema21,
        "Momentum 1M %": momentum_1m,
        "Momentum 3M %": momentum_3m,
        "Momentum 6M %": momentum_6m,
        "RS Score": rs_score,
        "RSI": rsi,
        "MACD": macd_line,
        "MACD Signal": macd_signal,
        "MACD Hist": macd_hist,
        "ATR": atr,
        "Distanz 52W Hoch %": dist_52w_high,
        "Volumen Faktor": volume_factor,
        "Durchschn. $ Volumen": avg_dollar_vol,
        "Breakout %": breakout_pct,
        "Stop": stop_price,
        "Ziel": target_price,
        "Trend OK": bool(current_price is not None and sma50 is not None and sma200 is not None and current_price > sma50 > sma200),
    }


def scan_universe(
    symbols_map: Dict[str, Dict[str, str]],
    benchmark_symbol: str,
    min_price: float,
    min_avg_dollar_vol: float,
    apply_liquidity_filter: bool,
) -> Tuple[pd.DataFrame, MarketRegime]:
    market_regime = analyze_market_regime(benchmark_symbol)
    benchmark_hist = load_history(benchmark_symbol)
    benchmark_close = series_from_df(benchmark_hist, "Close")

    symbols = list(symbols_map.items())
    total = len(symbols)
    progress = st.progress(0, text="Scanner startet ...")
    status_box = st.empty()
    rows: List[Dict] = []
    done = 0

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = {
            ex.submit(
                analyze_symbol,
                symbol,
                meta,
                benchmark_close,
                market_regime,
                min_price,
                min_avg_dollar_vol,
                apply_liquidity_filter,
            ): (symbol, meta)
            for symbol, meta in symbols
        }
        for future in as_completed(futures):
            rows.append(future.result())
            done += 1
            status_box.caption(f"Analysiere {done}/{total}")
            progress.progress(done / total, text=f"{done}/{total} Symbole verarbeitet")
            time.sleep(REQUEST_SLEEP_SECONDS)

    progress.empty()
    status_box.empty()

    df = pd.DataFrame(rows)
    if not df.empty and "Status" in df.columns:
        df = df[df["Status"] == "OK"].copy()

    if not df.empty and "Score" in df.columns:
        df["Score"] = pd.to_numeric(df["Score"], errors="coerce")
        df = df.dropna(subset=["Score"]).sort_values("Score", ascending=False).reset_index(drop=True)

    return df, market_regime


# ============================================================
# Watchlist / Portfolio
# ============================================================

WATCHLIST_COLUMNS = ["Symbol", "Name", "WKN", "Notiz"]
PORTFOLIO_COLUMNS = ["Symbol", "Name", "WKN", "Kaufdatum", "Kaufkurs", "Stück", "Notiz"]


def load_csv_table(path: str, columns: List[str]) -> pd.DataFrame:
    ensure_data_dir()
    if not os.path.exists(path):
        return pd.DataFrame(columns=columns)
    try:
        df = pd.read_csv(path)
    except Exception:
        return pd.DataFrame(columns=columns)
    for col in columns:
        if col not in df.columns:
            df[col] = None
    return df[columns].copy()


def save_csv_table(df: pd.DataFrame, path: str) -> None:
    ensure_data_dir()
    df.to_csv(path, index=False)


def load_watchlist() -> pd.DataFrame:
    return load_csv_table(WATCHLIST_FILE, WATCHLIST_COLUMNS)


def save_watchlist(df: pd.DataFrame) -> None:
    save_csv_table(df, WATCHLIST_FILE)


def load_portfolio() -> pd.DataFrame:
    return load_csv_table(PORTFOLIO_FILE, PORTFOLIO_COLUMNS)


def save_portfolio(df: pd.DataFrame) -> None:
    save_csv_table(df, PORTFOLIO_FILE)


def derive_portfolio_action(current_price: Optional[float], buy_price: Optional[float], sma50: Optional[float], momentum_3m: Optional[float], stop_price: Optional[float], rsi: Optional[float], market_regime: str) -> str:
    if current_price is None or buy_price is None:
        return "Halten"
    if stop_price is not None and current_price < stop_price:
        return "Verkaufen"
    if sma50 is not None and current_price < sma50 and momentum_3m is not None and momentum_3m < 0:
        return "Verkaufen"
    if rsi is not None and rsi > 78 and current_price > buy_price * 1.20:
        return "Gewinne prüfen"
    if market_regime == "Bärisch" and momentum_3m is not None and momentum_3m < 0:
        return "Verkaufen"
    return "Halten"


def analyze_portfolio_positions(portfolio_df: pd.DataFrame, benchmark_symbol: str) -> pd.DataFrame:
    if portfolio_df is None or portfolio_df.empty:
        return pd.DataFrame()

    market_regime = analyze_market_regime(benchmark_symbol)
    rows = []

    for _, row in portfolio_df.iterrows():
        symbol = normalize_symbol(row.get("Symbol", ""))
        if not symbol:
            continue

        name = row.get("Name", symbol)
        wkn = row.get("WKN", "-")
        buy_price = safe_float(row.get("Kaufkurs"))
        shares = safe_float(row.get("Stück"))

        hist = load_history(symbol)
        close = series_from_df(hist, "Close")
        if close.empty:
            continue

        current_price = safe_float(close.iloc[-1])
        sma50 = calc_sma(close, 50)
        momentum_3m = calc_momentum_pct(close, 63)
        rsi = calc_rsi(close, 14)
        atr = calc_atr(hist, 14)
        stop_price = calc_stop_price(current_price, atr, sma50)

        pnl_abs = None
        pnl_pct = None
        position_value = None

        if current_price is not None and buy_price is not None and shares is not None:
            pnl_abs = (current_price - buy_price) * shares
            if buy_price > 0:
                pnl_pct = ((current_price / buy_price) - 1.0) * 100.0
            position_value = current_price * shares

        action = derive_portfolio_action(
            current_price=current_price,
            buy_price=buy_price,
            sma50=sma50,
            momentum_3m=momentum_3m,
            stop_price=stop_price,
            rsi=rsi,
            market_regime=market_regime.label,
        )

        rows.append(
            {
                "Symbol": symbol,
                "Name": name,
                "WKN": wkn,
                "Kaufkurs": buy_price,
                "Aktuell": current_price,
                "Stück": shares,
                "Positionswert": position_value,
                "P&L €": pnl_abs,
                "P&L %": pnl_pct,
                "SMA50": sma50,
                "Momentum 3M %": momentum_3m,
                "RSI": rsi,
                "Stop": stop_price,
                "Empfehlung": action,
            }
        )

    result = pd.DataFrame(rows)
    if not result.empty and "P&L €" in result.columns:
        result = result.sort_values("P&L €", ascending=False).reset_index(drop=True)
    return result


# ============================================================
# E-Mail Alerts
# ============================================================

def send_email_alert(
    smtp_host: str,
    smtp_port: int,
    smtp_user: str,
    smtp_password: str,
    from_email: str,
    to_email: str,
    subject: str,
    body: str,
) -> Tuple[bool, str]:
    try:
        msg = MIMEMultipart()
        msg["From"] = from_email
        msg["To"] = to_email
        msg["Subject"] = subject
        msg.attach(MIMEText(body, "plain", "utf-8"))

        context = ssl.create_default_context()
        with smtplib.SMTP(smtp_host, smtp_port) as server:
            server.starttls(context=context)
            server.login(smtp_user, smtp_password)
            server.sendmail(from_email, [to_email], msg.as_string())
        return True, "E-Mail erfolgreich gesendet."
    except Exception as e:
        return False, f"E-Mail Fehler: {e}"


def build_buy_signal_mail(df: pd.DataFrame, title: str = "Scanner 6.5 Kaufsignale") -> str:
    if df is None or df.empty:
        return f"{title}\n\nKeine aktuellen Kaufsignale."
    lines = [title, ""]
    for _, row in df.iterrows():
        lines.append(
            f"{row.get('Symbol')} | {row.get('Name')} | Score {fmt(row.get('Score'))} | Preis {fmt(row.get('Preis'))} | Stop {fmt(row.get('Stop'))} | Ziel {fmt(row.get('Ziel'))}"
        )
    return "\n".join(lines)


def load_alerts_state() -> Dict:
    ensure_data_dir()
    if not os.path.exists(ALERTS_STATE_FILE):
        return {"buy_alerts": {}, "portfolio_sell_alerts": {}, "daily_summary": ""}
    try:
        with open(ALERTS_STATE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {"buy_alerts": {}, "portfolio_sell_alerts": {}, "daily_summary": ""}
        data.setdefault("buy_alerts", {})
        data.setdefault("portfolio_sell_alerts", {})
        data.setdefault("daily_summary", "")
        return data
    except Exception:
        return {"buy_alerts": {}, "portfolio_sell_alerts": {}, "daily_summary": ""}


def save_alerts_state(state: Dict) -> None:
    ensure_data_dir()
    with open(ALERTS_STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def _float_or_none(value) -> Optional[float]:
    v = safe_float(value)
    return None if v is None else round(float(v), 4)


def build_browser_alert_payload(
    scan_df: pd.DataFrame,
    portfolio_df: pd.DataFrame,
    enable_buy_alerts: bool,
    enable_portfolio_alerts: bool,
    enable_daily_summary: bool,
) -> Tuple[List[Dict[str, str]], Dict]:
    state = load_alerts_state()
    notifications: List[Dict[str, str]] = []

    current_buy_state = {}
    if scan_df is not None and not scan_df.empty:
        buy_df = scan_df[scan_df["Signal"].astype(str) == "Kaufen"].copy()
        for _, row in buy_df.iterrows():
            symbol = str(row.get("Symbol", "")).strip()
            if not symbol:
                continue
            current_buy_state[symbol] = {
                "score": _float_or_none(row.get("Score")),
                "price": _float_or_none(row.get("Preis")),
                "stop": _float_or_none(row.get("Stop")),
                "target": _float_or_none(row.get("Ziel")),
            }

    prev_buy_state = state.get("buy_alerts", {})
    if enable_buy_alerts:
        for symbol, payload in current_buy_state.items():
            if symbol not in prev_buy_state:
                notifications.append(
                    {
                        "title": "🟢 Neues Kaufsignal",
                        "message": (
                            f"{symbol}\n"
                            f"Score: {fmt(payload.get('score'))}\n"
                            f"Preis: {fmt(payload.get('price'))}\n"
                            f"Stop: {fmt(payload.get('stop'))}\n"
                            f"Ziel: {fmt(payload.get('target'))}"
                        ),
                    }
                )

    current_sell_state = {}
    if portfolio_df is not None and not portfolio_df.empty and "Empfehlung" in portfolio_df.columns:
        sell_df = portfolio_df[portfolio_df["Empfehlung"].astype(str).isin(["Verkaufen", "Gewinne prüfen"])].copy()
        for _, row in sell_df.iterrows():
            symbol = str(row.get("Symbol", "")).strip()
            if not symbol:
                continue
            current_sell_state[symbol] = {
                "action": str(row.get("Empfehlung", "")),
                "price": _float_or_none(row.get("Aktuell")),
                "stop": _float_or_none(row.get("Stop")),
                "pnl_pct": _float_or_none(row.get("P&L %")),
            }

    prev_sell_state = state.get("portfolio_sell_alerts", {})
    if enable_portfolio_alerts:
        for symbol, payload in current_sell_state.items():
            prev_payload = prev_sell_state.get(symbol, {})
            if prev_payload.get("action") != payload.get("action"):
                emoji = "🔴" if payload.get("action") == "Verkaufen" else "🟠"
                notifications.append(
                    {
                        "title": f"{emoji} Portfolio-Signal",
                        "message": (
                            f"{symbol}\n"
                            f"Status: {payload.get('action')}\n"
                            f"Preis: {fmt(payload.get('price'))}\n"
                            f"Stop: {fmt(payload.get('stop'))}\n"
                            f"P&L %: {fmt(payload.get('pnl_pct'), suffix='%')}"
                        ),
                    }
                )

    if enable_daily_summary:
        today_key = pd.Timestamp.today().strftime("%Y-%m-%d")
        if state.get("daily_summary") != today_key:
            buy_count = len(current_buy_state)
            sell_count = len(current_sell_state)
            top_symbols = list(current_buy_state.keys())[:3]
            top_text = ", ".join(top_symbols) if top_symbols else "keine"
            notifications.append(
                {
                    "title": "📊 Scanner Tagesüberblick",
                    "message": (
                        f"Kaufsignale: {buy_count}\n"
                        f"Portfolio-Signale: {sell_count}\n"
                        f"Top: {top_text}"
                    ),
                }
            )
            state["daily_summary"] = today_key

    state["buy_alerts"] = current_buy_state
    state["portfolio_sell_alerts"] = current_sell_state
    save_alerts_state(state)
    return notifications, state


def render_browser_notifications(notifications: List[Dict[str, str]], enabled: bool) -> None:
    if not enabled:
        return

    payload = json.dumps(notifications, ensure_ascii=False)

    html = f"""
    <script>
    const notifications = {payload};

    async function runNotifications() {{
        try {{
            if (!("Notification" in window)) {{
                return;
            }}

            if (Notification.permission === "default") {{
                const permission = await Notification.requestPermission();
                if (permission !== "granted") {{
                    return;
                }}
            }}

            if (Notification.permission !== "granted") {{
                return;
            }}

            notifications.forEach((item) => {{
                try {{
                    new Notification(item.title, {{ body: item.message }});
                }} catch (e) {{
                    console.log("Notification error:", e);
                }}
            }});
        }} catch (e) {{
            console.log("Browser notification setup error:", e);
        }}
    }}

    runNotifications();
    </script>
    """
    components.html(html, height=0)


# ============================================================
# Backtest
# ============================================================

def backtest_symbol(symbol: str, initial_capital: float = 10000.0) -> Tuple[pd.DataFrame, Dict]:
    hist = load_history(symbol, period="5y", interval="1d")
    if hist.empty or len(hist) < 260:
        return pd.DataFrame(), {}

    close = series_from_df(hist, "Close")
    high = series_from_df(hist, "High")
    low = series_from_df(hist, "Low")
    if close.empty or high.empty or low.empty:
        return pd.DataFrame(), {}

    df = pd.DataFrame(index=close.index)
    df["Close"] = close
    df["SMA50"] = close.rolling(50).mean()
    df["SMA200"] = close.rolling(200).mean()
    df["Momentum63"] = close.pct_change(63) * 100
    df["EMA12"] = close.ewm(span=12, adjust=False).mean()
    df["EMA26"] = close.ewm(span=26, adjust=False).mean()
    df["MACD"] = df["EMA12"] - df["EMA26"]
    df["MACDSignal"] = df["MACD"].ewm(span=9, adjust=False).mean()

    prev_close = close.shift(1)
    tr = pd.concat([(high - low).abs(), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    df["ATR"] = tr.rolling(14).mean()
    df = df.dropna().copy()

    cash = initial_capital
    shares = 0
    stop = None
    equity_curve = []
    trades = []

    for dt, row in df.iterrows():
        price = safe_float(row["Close"])
        sma50 = safe_float(row["SMA50"])
        sma200 = safe_float(row["SMA200"])
        mom63 = safe_float(row["Momentum63"])
        macd = safe_float(row["MACD"])
        macd_signal = safe_float(row["MACDSignal"])
        atr = safe_float(row["ATR"])

        buy_signal = (
            price is not None and sma50 is not None and sma200 is not None and
            mom63 is not None and macd is not None and macd_signal is not None and
            price > sma50 > sma200 and mom63 > 8 and macd > macd_signal
        )

        if shares == 0 and buy_signal and price and price > 0:
            shares = int(cash // price)
            if shares > 0:
                stop = max(price - 2 * atr, sma50) if atr is not None and sma50 is not None else price * 0.92
                cash -= shares * price
                trades.append({"Datum": dt, "Aktion": "Kauf", "Preis": price, "Stück": shares})

        elif shares > 0:
            if atr is not None and sma50 is not None and price is not None:
                stop = max(stop or 0, price - 2 * atr, sma50)

            exit_signal = False
            if stop is not None and price is not None and price < stop:
                exit_signal = True
            if sma50 is not None and price is not None and macd is not None and macd_signal is not None:
                if price < sma50 and macd < macd_signal:
                    exit_signal = True

            if exit_signal and price is not None:
                cash += shares * price
                trades.append({"Datum": dt, "Aktion": "Verkauf", "Preis": price, "Stück": shares})
                shares = 0
                stop = None

        equity = cash + shares * (price or 0)
        equity_curve.append({"Datum": dt, "Equity": equity})

    equity_df = pd.DataFrame(equity_curve)
    if equity_df.empty:
        return pd.DataFrame(), {}

    total_return = ((equity_df["Equity"].iloc[-1] / initial_capital) - 1) * 100
    running_max = equity_df["Equity"].cummax()
    drawdown = (equity_df["Equity"] / running_max - 1) * 100
    max_drawdown = drawdown.min()

    stats = {
        "Startkapital": initial_capital,
        "Endkapital": round(float(equity_df["Equity"].iloc[-1]), 2),
        "Rendite %": round(float(total_return), 2),
        "Max Drawdown %": round(float(max_drawdown), 2),
        "Trades": int(len(trades) / 2) if trades else 0,
    }
    return equity_df, stats


def draw_backtest_chart(equity_df: pd.DataFrame, symbol: str):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(equity_df["Datum"], equity_df["Equity"])
    ax.set_title(f"Backtest Equity Curve: {symbol}")
    ax.set_ylabel("Kapital")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig

# ============================================================
# Heatmap / Sector Rotation
# ============================================================

def draw_momentum_heatmap(df: pd.DataFrame):
    if df is None or df.empty:
        return None

    required_cols = [
        "Symbol",
        "Name",
        "WKN",
        "Score",
        "Momentum 1M %",
        "Momentum 3M %",
        "Momentum 6M %",
    ]

    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        return None

    heat_df = df[required_cols].copy()
    heat_df["Score"] = pd.to_numeric(heat_df["Score"], errors="coerce")
    heat_df = heat_df.dropna(subset=["Score"])
    heat_df = heat_df.sort_values("Score", ascending=False).head(5).copy()

    if heat_df.empty:
        return None

    heat_df["Label"] = heat_df.apply(
        lambda r: f"{str(r['Name'])} ({str(r['Symbol'])}) | WKN {str(r['WKN'])}",
        axis=1,
    )

    display_cols = ["Momentum 1M %", "Momentum 3M %", "Momentum 6M %"]
    for col in display_cols:
        heat_df[col] = pd.to_numeric(heat_df[col], errors="coerce").fillna(0.0)

    values = heat_df[display_cols].values

    vmax = max(12.0, float(np.nanmax(np.abs(values))) if values.size else 12.0)

    fig_height = max(3.4, len(heat_df) * 0.78)
    fig, ax = plt.subplots(figsize=(11.2, fig_height))
    im = ax.imshow(values, aspect="auto", cmap="RdYlGn", vmin=-vmax, vmax=vmax)

    ax.set_xticks(range(len(display_cols)))
    ax.set_xticklabels(display_cols, fontsize=10, fontweight="bold")
    ax.set_yticks(range(len(heat_df)))
    ax.set_yticklabels(list(heat_df["Label"]), fontsize=9)
    ax.set_title("Momentum Heatmap Top 5", fontsize=15, fontweight="bold", pad=14)

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            val = values[i, j]
            txt_color = "white" if abs(val) > vmax * 0.45 else "#111827"
            ax.text(
                j,
                i,
                f"{val:.1f}%",
                ha="center",
                va="center",
                fontsize=9,
                color=txt_color,
                fontweight="bold",
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.028, pad=0.03)
    cbar.set_label("Momentum in %", rotation=90)

    ax.set_xlabel("Zeithorizont", labelpad=10)
    ax.set_ylabel("")

    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.tight_layout()
    return fig


def analyze_sector_rotation(benchmark_symbol: str) -> pd.DataFrame:
    benchmark_hist = load_history(benchmark_symbol)
    benchmark_close = series_from_df(benchmark_hist, "Close")

    rows = []
    for symbol, sector_name in SECTOR_ETFS.items():
        hist = load_history(symbol)
        close = series_from_df(hist, "Close")
        if close.empty:
            continue
        rows.append(
            {
                "Symbol": symbol,
                "Sektor": sector_name,
                "Momentum 1M %": calc_momentum_pct(close, 21),
                "Momentum 3M %": calc_momentum_pct(close, 63),
                "Momentum 6M %": calc_momentum_pct(close, 126),
                "RS Score": calc_relative_strength(close, benchmark_close, 63),
                "Preis": safe_float(close.iloc[-1]),
                "SMA50": calc_sma(close, 50),
                "Trend OK": bool(
                    safe_float(close.iloc[-1]) is not None and
                    calc_sma(close, 50) is not None and
                    calc_sma(close, 200) is not None and
                    safe_float(close.iloc[-1]) > calc_sma(close, 50) > calc_sma(close, 200)
                ),
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    df["Sector Score"] = (
        pd.to_numeric(df["Momentum 1M %"], errors="coerce").fillna(0) * 0.20 +
        pd.to_numeric(df["Momentum 3M %"], errors="coerce").fillna(0) * 0.35 +
        pd.to_numeric(df["Momentum 6M %"], errors="coerce").fillna(0) * 0.25 +
        pd.to_numeric(df["RS Score"], errors="coerce").fillna(50) * 0.20
    )
    return df.sort_values("Sector Score", ascending=False).reset_index(drop=True)


# ============================================================
# Tabellen / Anzeige
# ============================================================

def build_position_sizing_table(df: pd.DataFrame, depot_value: float, risk_pct: float) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()

    result = df.copy()
    shares_list = []
    pos_value_list = []
    risk_per_unit_list = []

    for _, row in result.iterrows():
        shares, pos_value, risk_per_unit = calc_position_size(
            depot_value=depot_value,
            risk_pct=risk_pct,
            entry_price=safe_float(row.get("Preis")),
            stop_price=safe_float(row.get("Stop")),
        )
        shares_list.append(shares)
        pos_value_list.append(pos_value)
        risk_per_unit_list.append(risk_per_unit)

    result["Stück"] = shares_list
    result["Positionswert"] = pos_value_list
    result["Risiko/Aktie"] = risk_per_unit_list
    return result


def format_dataframe_for_display(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    result = df.copy()
    round_cols = [
        "Score", "Institutionell Score", "Preis", "Stop", "Ziel",
        "Momentum 1M %", "Momentum 3M %", "Momentum 6M %",
        "RS Score", "RSI", "ATR", "Breakout %", "Distanz 52W Hoch %",
        "Volumen Faktor", "Durchschn. $ Volumen",
        "Positionswert", "Risiko/Aktie",
        "Kaufkurs", "Aktuell", "P&L €", "P&L %", "SMA50", "Sector Score"
    ]
    for col in round_cols:
        if col in result.columns:
            result[col] = pd.to_numeric(result[col], errors="coerce").round(2)
    return result


def render_asset_card(row: pd.Series, kind: str = "scan") -> None:
    symbol = row.get("Symbol", "-")
    name = row.get("Name", "-")
    wkn = row.get("WKN", "-")
    symbol_link = build_symbol_link(str(symbol))
    wkn_link = build_wkn_link(str(wkn))

    if kind == "scan":
        badge = signal_badge(str(row.get("Signal", "-")))
        body = f"""
        Score: <b>{fmt(row.get("Score"))}</b> |
        Inst. Score: <b>{fmt(row.get("Institutionell Score"))}</b> |
        Preis: <b>{fmt(row.get("Preis"))}</b><br>
        Stop: <b>{fmt(row.get("Stop"))}</b> |
        Ziel: <b>{fmt(row.get("Ziel"))}</b> |
        RS: <b>{fmt(row.get("RS Score"))}</b> |
        RSI: <b>{fmt(row.get("RSI"))}</b><br>
        Momentum 3M: <b>{fmt(row.get("Momentum 3M %"), suffix="%")}</b> |
        Momentum 6M: <b>{fmt(row.get("Momentum 6M %"), suffix="%")}</b> |
        Breakout: <b>{fmt(row.get("Breakout %"), suffix="%")}</b><br>
        Volumen: <b>{fmt(row.get("Volumen Faktor"))}</b> |
        $ Volumen: <b>{fmt(row.get("Durchschn. $ Volumen"))}</b> |
        Stück: <b>{fmt_int(row.get("Stück"))}</b>
        """
    else:
        badge = signal_badge(str(row.get("Empfehlung", "-")))
        body = f"""
        Kaufkurs: <b>{fmt(row.get("Kaufkurs"))}</b> |
        Aktuell: <b>{fmt(row.get("Aktuell"))}</b> |
        Stück: <b>{fmt_int(row.get("Stück"))}</b><br>
        P&amp;L: <b>{fmt(row.get("P&L €"))} €</b> |
        P&amp;L %: <b>{fmt(row.get("P&L %"), suffix="%")}</b> |
        Stop: <b>{fmt(row.get("Stop"))}</b><br>
        Momentum 3M: <b>{fmt(row.get("Momentum 3M %"), suffix="%")}</b> |
        RSI: <b>{fmt(row.get("RSI"))}</b> |
        Positionswert: <b>{fmt(row.get("Positionswert"))} €</b>
        """

    st.markdown(
        f"""
<div class="dark-card">
    <div style="display:flex;justify-content:space-between;gap:12px;align-items:flex-start;flex-wrap:wrap;">
        <div>
            <div class="asset-symbol"><a class="link-inline" href="{symbol_link}" target="_blank">{symbol}</a></div>
            <div class="asset-name">{name}</div>
            <div class="asset-line">WKN: <a class="link-inline" href="{wkn_link}" target="_blank">{wkn}</a></div>
        </div>
        <div>{badge}</div>
    </div>
    <div class="asset-line" style="margin-top:0.75rem;">{body}</div>
</div>
""",
        unsafe_allow_html=True,
    )


# ============================================================
# Kopf
# ============================================================

st.markdown(f'<div class="title-main">{APP_NAME}</div>', unsafe_allow_html=True)
st.markdown(f'<div class="title-sub">{APP_SUBTITLE}</div>', unsafe_allow_html=True)


# ============================================================
# Sidebar
# ============================================================

UNIVERSE_OPTIONS = [
    "Alle",
    "Klein: US-Aktien",
    "Klein: Europa-Aktien",
    "Klein: Rohstoffe",
    "Klein: ETFs / Indizes",
    "Klein: US + Europa",
    "Klein: Alles",
    "Groß: S&P 500",
    "Groß: Nasdaq 100",
    "Groß: DAX",
    "Groß: FTSE 100",
    "Groß: CAC 40",
    "Groß: STOXX Europe 600",
    "Groß: Globale Aktien (1000+)",
    "Groß: Globale Aktien (1000+) + Rohstoffe",
    "Groß: Globale Aktien + ETFs + Rohstoffe",
    "Groß: S&P 500 + Nasdaq 100 + Rohstoffe",
    "Groß: S&P 500 + Nasdaq 100 + DAX + Rohstoffe",
    "Eigene Symbol-Liste",
]

with st.sidebar:
    st.header("Einstellungen")

    universe_mode = st.selectbox("Universum", UNIVERSE_OPTIONS, index=0)
    benchmark_name = st.selectbox("Benchmark / Markt", list(BENCHMARK_OPTIONS.keys()), index=0)
    benchmark_symbol = BENCHMARK_OPTIONS[benchmark_name]

    custom_symbols_text = st.text_area(
        "Eigene Symbole (nur bei 'Eigene Symbol-Liste')",
        value="",
        height=120,
        placeholder="Beispiel:\nAAPL, MSFT, NVDA, SAP.DE, GC=F, SPY",
    )

    max_results = st.slider("Top-Ergebnisse", min_value=5, max_value=50, value=12, step=1)
    min_score = st.slider("Mindest-Score", min_value=40, max_value=90, value=65, step=1)
    only_buy_signals = st.checkbox("Nur Kaufsignale zeigen", value=True)

    st.divider()
    with st.expander("Liquiditäts-Filter", expanded=True):
        apply_liquidity_filter = st.checkbox("Liquiditäts-Filter aktiv", value=True)
        min_price = st.number_input("Mindest-Preis", min_value=0.0, value=5.0, step=1.0)
        min_avg_dollar_vol_m = st.number_input("Mindest Ø Dollar-Volumen (Mio.)", min_value=0.0, value=20.0, step=5.0)
        min_avg_dollar_vol = float(min_avg_dollar_vol_m) * 1_000_000.0

    st.divider()
    with st.expander("Risiko", expanded=False):
        depot_value = st.number_input("Depotgröße (€)", min_value=1000.0, value=10000.0, step=500.0)
        risk_pct = st.number_input("Risiko pro Trade (%)", min_value=0.25, max_value=5.0, value=1.0, step=0.25)

    st.divider()
    with st.expander("Portfolio", expanded=False):
        st.caption("Portfolio: neue Position")
        p_symbol = st.text_input("Symbol")
        p_name = st.text_input("Name")
        p_wkn = st.text_input("WKN")
        p_buy_date = st.text_input("Kaufdatum")
        p_buy_price = st.number_input("Kaufkurs", min_value=0.0, value=0.0, step=0.1)
        p_shares = st.number_input("Stück", min_value=0.0, value=0.0, step=1.0)
        p_note = st.text_input("Notiz")
        add_position = st.button("Position speichern", use_container_width=True)

    st.divider()
    with st.expander("Browser Alerts", expanded=False):
        st.caption("Kostenlos direkt in der App. Funktioniert im Browser nach Freigabe von Benachrichtigungen. Ohne offenen Browser sind keine echten Handy-Pushs möglich.")
        enable_browser_notifications = st.checkbox("Browser-Benachrichtigungen aktiv", value=True)
        enable_buy_alerts = st.checkbox("Neue Kaufsignale melden", value=True)
        enable_portfolio_alerts = st.checkbox("Portfolio-Signale melden", value=True)
        enable_daily_summary = st.checkbox("Tagesüberblick 1x pro Tag", value=False)
        test_browser_alert = st.button("Test-Benachrichtigung", use_container_width=True)

    with st.expander("Mail Alerts", expanded=False):
        smtp_host = st.text_input("SMTP Host", value="")
        smtp_port = st.number_input("SMTP Port", min_value=1, max_value=65535, value=587, step=1)
        smtp_user = st.text_input("SMTP User", value="")
        smtp_password = st.text_input("SMTP Passwort", value="", type="password")
        from_email = st.text_input("Absender", value="")
        to_email = st.text_input("Empfänger", value="")
        send_mail_button = st.button("Kaufsignale mailen", use_container_width=True)

    st.divider()
    run_scan = st.button("Scanner starten", type="primary", use_container_width=True)


if "enable_browser_notifications" not in locals():
    enable_browser_notifications = True
if "enable_buy_alerts" not in locals():
    enable_buy_alerts = True
if "enable_portfolio_alerts" not in locals():
    enable_portfolio_alerts = True
if "enable_daily_summary" not in locals():
    enable_daily_summary = False
if "test_browser_alert" not in locals():
    test_browser_alert = False

if test_browser_alert:
    render_browser_notifications(
        [{"title": "🔔 Scanner 6.5 Test", "message": "Browser-Benachrichtigungen sind aktiv."}],
        enabled=enable_browser_notifications,
    )
    st.sidebar.success("Test-Benachrichtigung wurde ausgelöst. Falls nichts erschien, bitte Browser-Benachrichtigungen erlauben.")


# ============================================================
# Portfolio speichern
# ============================================================

if add_position:
    if not str(p_symbol).strip():
        st.sidebar.warning("Bitte ein Symbol eingeben.")
    else:
        pf = load_portfolio()
        symbol = normalize_symbol(p_symbol)
        fallback_meta = get_meta_for_symbol(symbol, symbol)
        new_row = pd.DataFrame(
            [
                {
                    "Symbol": symbol,
                    "Name": str(p_name).strip() if str(p_name).strip() else fallback_meta["name"],
                    "WKN": str(p_wkn).strip() if str(p_wkn).strip() else fallback_meta["wkn"],
                    "Kaufdatum": str(p_buy_date).strip(),
                    "Kaufkurs": safe_float(p_buy_price),
                    "Stück": safe_float(p_shares),
                    "Notiz": str(p_note).strip(),
                }
            ]
        )
        pf = pd.concat([pf, new_row], ignore_index=True)
        save_portfolio(pf)
        st.sidebar.success("Position gespeichert.")

# ============================================================
# Main
# ============================================================

if run_scan:
    universe = build_dynamic_universe(universe_mode, custom_symbols_text)
    if not universe:
        st.warning("Kein Universum gefunden.")
        st.stop()

    st.caption(f"Aktuell ausgewähltes Universum: {len(universe)} Symbole")

    with st.spinner("Scanner lädt Marktdaten ..."):
        full_df, regime = scan_universe(
            symbols_map=universe,
            benchmark_symbol=benchmark_symbol,
            min_price=min_price,
            min_avg_dollar_vol=min_avg_dollar_vol,
            apply_liquidity_filter=apply_liquidity_filter,
        )

    if full_df.empty:
        st.warning("Keine Treffer im aktuellen Universum.")
        st.stop()

    full_df = format_dataframe_for_display(full_df)
    sized_full = build_position_sizing_table(full_df, depot_value, risk_pct)
    sized_full = format_dataframe_for_display(sized_full)

    fg_value, fg_label = calc_fear_greed_score(benchmark_symbol)

    filtered_df = sized_full.copy()
    filtered_df = filtered_df[pd.to_numeric(filtered_df["Score"], errors="coerce") >= min_score].copy()

    if only_buy_signals:
        filtered_df = filtered_df[filtered_df["Signal"].astype(str) == "Kaufen"].copy()

    sized_filtered = filtered_df.sort_values("Score", ascending=False).head(max_results).reset_index(drop=True)

    top3_stocks = sized_filtered[
        ~sized_filtered["Symbol"].astype(str).isin(list(COMMODITIES.keys()))
    ].head(3).reset_index(drop=True)

    top3_commodities = sized_filtered[
        sized_filtered["Symbol"].astype(str).isin(list(COMMODITIES.keys()))
    ].head(3).reset_index(drop=True)

    top3_symbols = set(top3_stocks.get("Symbol", pd.Series(dtype=str)).astype(str).tolist())
    top3_symbols.update(top3_commodities.get("Symbol", pd.Series(dtype=str)).astype(str).tolist())
    additional_setups = sized_filtered[~sized_filtered["Symbol"].astype(str).isin(top3_symbols)].reset_index(drop=True)

    institutional_top20 = sized_full[
        (pd.to_numeric(sized_full["Institutionell Score"], errors="coerce") >= 70) &
        (pd.to_numeric(sized_full["Preis"], errors="coerce") >= min_price)
    ].sort_values("Institutionell Score", ascending=False).head(20).reset_index(drop=True)

    # Mail
    if send_mail_button:
        buy_df = sized_full[sized_full["Signal"] == "Kaufen"].copy().head(20)
        subject = f"Scanner 6.5 Kaufsignale ({len(buy_df)})"
        body = build_buy_signal_mail(buy_df, "Aktuelle Scanner 6.5 Kaufsignale")
        if smtp_host and smtp_user and smtp_password and from_email and to_email:
            ok, msg = send_email_alert(
                smtp_host=smtp_host,
                smtp_port=int(smtp_port),
                smtp_user=smtp_user,
                smtp_password=smtp_password,
                from_email=from_email,
                to_email=to_email,
                subject=subject,
                body=body,
            )
            if ok:
                st.success(msg)
            else:
                st.error(msg)
        else:
            st.warning("Bitte SMTP Host, User, Passwort, Absender und Empfänger ausfüllen.")

    # Marktüberblick
    st.subheader("Marktüberblick")
    left, right = st.columns([1.1, 1.6])

    with left:
        fig = draw_fear_greed_gauge(fg_value)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with right:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            metric_card("Fear & Greed", f"{fmt(fg_value)}")
        with c2:
            metric_card("Sentiment", fg_label)
        with c3:
            metric_card("Marktregime", regime.label)
        with c4:
            metric_card("Risk Mode", regime.risk_mode)

        c5, c6, c7 = st.columns(3)
        with c5:
            metric_card("Benchmark", regime.symbol)
        with c6:
            metric_card("Preis / SMA50", f"{fmt(regime.price)} / {fmt(regime.sma50)}")
        with c7:
            metric_card("Momentum 1M", f"{fmt(regime.momentum_1m, suffix='%')}")

    if regime.label == "Bullisch":
        st.success("Markt ist bullisch. Neue Positionen sind grundsätzlich erlaubt.")
    elif regime.label == "Neutral":
        st.info("Markt ist neutral. Selektiv handeln und Positionen eher kleiner halten.")
    else:
        st.warning("Markt ist bärisch. Neue Käufe nur vorsichtig oder nur Watchlist.")

    # Top 3
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Top 3 Aktien / ETFs")
        if top3_stocks.empty:
            st.info("Keine Aktien oder ETFs im aktuellen Ergebnis.")
        else:
            for _, row in top3_stocks.iterrows():
                render_asset_card(row, kind="scan")

    with col_b:
        st.subheader("Top 3 Rohstoffe")
        if top3_commodities.empty:
            st.info("Keine Rohstoffe im aktuellen Ergebnis.")
        else:
            for _, row in top3_commodities.iterrows():
                render_asset_card(row, kind="scan")

    st.subheader("Weitere Top-Setups")
    if additional_setups.empty:
        st.info("Keine weiteren Setups außerhalb der bereits gezeigten Top 3 gefunden.")
    else:
        for _, row in additional_setups.iterrows():
            render_asset_card(row, kind="scan")

    st.subheader("Top 20 institutionelles Momentum")
    if institutional_top20.empty:
        st.info("Keine Werte erfüllen aktuell die institutionellen Momentum-Kriterien.")
    else:
        st.dataframe(
            institutional_top20[
                [
                    "Signal", "Symbol", "Name", "Institutionell Score", "Score", "Preis",
                    "Momentum 3M %", "Momentum 6M %", "RS Score",
                    "Durchschn. $ Volumen", "Breakout %"
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("Momentum Heatmap")
    st.caption("Legende: Grün = stark positiv, Gelb = neutral bis leicht positiv, Rot = negativ. Die drei Spalten zeigen Momentum über 1, 3 und 6 Monate. Es werden nur die Top 5 nach Score angezeigt.")
    heatmap_fig = draw_momentum_heatmap(sized_full.sort_values("Score", ascending=False))
    if heatmap_fig is not None:
        st.pyplot(heatmap_fig, use_container_width=True)
        plt.close(heatmap_fig)

    with st.expander("Sector Rotation", expanded=False):
        sector_df = analyze_sector_rotation(benchmark_symbol)
        sector_df = format_dataframe_for_display(sector_df)
        if sector_df.empty:
            st.info("Sector Rotation aktuell nicht verfügbar.")
        else:
            st.dataframe(
                sector_df[["Symbol", "Sektor", "Sector Score", "Momentum 1M %", "Momentum 3M %", "Momentum 6M %", "RS Score", "Trend OK"]],
                use_container_width=True,
                hide_index=True,
            )

    # Watchlist
    st.subheader("Watchlist")
    watchlist_df = load_watchlist()

    with st.expander("Watchlist bearbeiten", expanded=False):
        if not sized_full.empty:
            options = sized_full["Symbol"].astype(str).tolist()
            selected_watch_symbols = st.multiselect("Aus Scan zur Watchlist hinzufügen", options)
            if st.button("Auswahl zur Watchlist speichern"):
                existing = load_watchlist()
                for sym in selected_watch_symbols:
                    row = sized_full[sized_full["Symbol"] == sym].head(1)
                    if not row.empty:
                        existing = pd.concat(
                            [
                                existing,
                                pd.DataFrame(
                                    [
                                        {
                                            "Symbol": sym,
                                            "Name": row.iloc[0]["Name"],
                                            "WKN": row.iloc[0]["WKN"],
                                            "Notiz": "",
                                        }
                                    ]
                                ),
                            ],
                            ignore_index=True,
                        )
                existing = existing.drop_duplicates(subset=["Symbol"], keep="last").reset_index(drop=True)
                save_watchlist(existing)
                st.success("Watchlist gespeichert.")
                watchlist_df = existing

        watchlist_edit = watchlist_df.copy()
        if not watchlist_edit.empty:
            watchlist_edit.insert(0, "Löschen", False)
        edited_watchlist = st.data_editor(
            watchlist_edit,
            use_container_width=True,
            num_rows="dynamic",
            hide_index=True,
            key="watchlist_editor",
        )
        if st.button("Watchlist Änderungen speichern"):
            if "Löschen" in edited_watchlist.columns:
                edited_watchlist = edited_watchlist[~edited_watchlist["Löschen"].fillna(False)].copy()
                edited_watchlist = edited_watchlist.drop(columns=["Löschen"])
            save_watchlist(edited_watchlist)
            st.success("Watchlist aktualisiert.")
            watchlist_df = edited_watchlist

    if watchlist_df.empty:
        st.info("Noch keine Werte in der Watchlist.")
    else:
        watch_rows = []
        benchmark_close = series_from_df(load_history(benchmark_symbol), "Close")
        for _, row in watchlist_df.iterrows():
            symbol = normalize_symbol(row.get("Symbol", ""))
            meta = {"name": row.get("Name", symbol), "wkn": row.get("WKN", "-")}
            scan_row = analyze_symbol(
                symbol,
                meta,
                benchmark_close,
                regime,
                min_price=0,
                min_avg_dollar_vol=0,
                apply_liquidity_filter=False,
            )
            if scan_row.get("Status") == "OK":
                scan_row["Notiz"] = row.get("Notiz", "")
                watch_rows.append(scan_row)
        watch_scan_df = pd.DataFrame(watch_rows)
        if not watch_scan_df.empty:
            watch_scan_df = build_position_sizing_table(watch_scan_df, depot_value, risk_pct)
            watch_scan_df = format_dataframe_for_display(watch_scan_df)
            for _, row in watch_scan_df.sort_values("Score", ascending=False).iterrows():
                render_asset_card(row, kind="scan")

    # Portfolio
    st.subheader("Portfolio Manager")
    portfolio_df = load_portfolio()

    with st.expander("Portfolio bearbeiten / löschen", expanded=False):
        portfolio_edit = portfolio_df.copy()
        if not portfolio_edit.empty:
            portfolio_edit.insert(0, "Löschen", False)
        edited_pf = st.data_editor(
            portfolio_edit,
            use_container_width=True,
            num_rows="dynamic",
            hide_index=True,
            key="portfolio_editor",
        )
        if st.button("Portfolio Änderungen speichern"):
            if "Löschen" in edited_pf.columns:
                edited_pf = edited_pf[~edited_pf["Löschen"].fillna(False)].copy()
                edited_pf = edited_pf.drop(columns=["Löschen"])
            save_portfolio(edited_pf)
            st.success("Portfolio aktualisiert.")
            portfolio_df = edited_pf

    portfolio_analysis = analyze_portfolio_positions(portfolio_df, benchmark_symbol)
    portfolio_analysis = format_dataframe_for_display(portfolio_analysis)

    notifications, _alert_state = build_browser_alert_payload(
        scan_df=sized_full,
        portfolio_df=portfolio_analysis,
        enable_buy_alerts=enable_buy_alerts,
        enable_portfolio_alerts=enable_portfolio_alerts,
        enable_daily_summary=enable_daily_summary,
    )
    render_browser_notifications(notifications, enabled=enable_browser_notifications)

    if portfolio_analysis.empty:
        st.info("Noch keine Positionen im Portfolio gespeichert.")
    else:
        total_value = safe_float(pd.to_numeric(portfolio_analysis["Positionswert"], errors="coerce").sum())
        total_pnl = safe_float(pd.to_numeric(portfolio_analysis["P&L €"], errors="coerce").sum())

        p1, p2, p3 = st.columns(3)
        with p1:
            metric_card("Portfolio-Wert", f"{fmt(total_value)} €")
        with p2:
            metric_card("Gesamt P&L", f"{fmt(total_pnl)} €")
        with p3:
            metric_card("Positionen", f"{len(portfolio_analysis)}")

        for _, row in portfolio_analysis.iterrows():
            render_asset_card(row, kind="portfolio")

        st.dataframe(portfolio_analysis, use_container_width=True, hide_index=True)

    # Backtest
    st.subheader("Backtest")
    backtest_candidates = sorted(set(
        sized_full["Symbol"].astype(str).tolist() +
        load_watchlist()["Symbol"].astype(str).tolist() +
        load_portfolio()["Symbol"].astype(str).tolist()
    ))
    if not backtest_candidates:
        st.info("Keine Symbole für Backtest verfügbar.")
    else:
        bt_symbol = st.selectbox("Backtest Symbol", backtest_candidates)
        if st.button("Backtest starten"):
            with st.spinner("Backtest läuft ..."):
                equity_df, stats = backtest_symbol(bt_symbol, initial_capital=10000.0)

            if equity_df.empty:
                st.warning("Für dieses Symbol konnte kein Backtest erstellt werden.")
            else:
                b1, b2, b3, b4, b5 = st.columns(5)
                with b1:
                    metric_card("Startkapital", f"{fmt(stats.get('Startkapital'))} €")
                with b2:
                    metric_card("Endkapital", f"{fmt(stats.get('Endkapital'))} €")
                with b3:
                    metric_card("Rendite", f"{fmt(stats.get('Rendite %'), suffix='%')}")
                with b4:
                    metric_card("Max Drawdown", f"{fmt(stats.get('Max Drawdown %'), suffix='%')}")
                with b5:
                    metric_card("Trades", str(stats.get("Trades", 0)))

                fig_bt = draw_backtest_chart(equity_df, bt_symbol)
                st.pyplot(fig_bt, use_container_width=True)
                plt.close(fig_bt)

    # Tabellen
    with st.expander("Top-Tabelle", expanded=False):
        top_cols = [
            "Signal", "Symbol", "Name", "WKN", "Score", "Institutionell Score",
            "Preis", "Stop", "Ziel", "Momentum 3M %", "Momentum 6M %",
            "RS Score", "RSI", "Breakout %", "Volumen Faktor",
            "Durchschn. $ Volumen", "Stück", "Positionswert"
        ]
        top_cols = [c for c in top_cols if c in sized_filtered.columns]
        st.dataframe(sized_filtered[top_cols], use_container_width=True, hide_index=True)

    with st.expander("Komplette Scanner-Tabelle", expanded=False):
        full_cols = [
            "Signal", "Symbol", "Name", "WKN", "Score", "Institutionell Score",
            "Preis", "Stop", "Ziel", "Momentum 1M %", "Momentum 3M %", "Momentum 6M %",
            "RS Score", "RSI", "ATR", "Breakout %", "Distanz 52W Hoch %",
            "Volumen Faktor", "Durchschn. $ Volumen", "Stück", "Positionswert"
        ]
        full_cols = [c for c in full_cols if c in sized_full.columns]
        st.dataframe(sized_full[full_cols], use_container_width=True, hide_index=True)

    with st.expander("Kurze Lesehilfe"):
        st.write(
            """
            **Fear & Greed** zeigt die Marktstimmung.  
            **Top 3 Aktien / ETFs** und **Top 3 Rohstoffe** sind die aktuell stärksten Kandidaten.  
            **Top 20 institutionelles Momentum** zeigt trendstarke, liquide Kandidaten.  
            **Sector Rotation** zeigt, welche Sektoren aktuell Stärke oder Schwäche haben.  
            **Kaufen** = starkes Setup, **Watchlist** = beobachten, **Kein Trade** = aktuell nicht attraktiv.  
            """
        )
else:
    st.info("Links Einstellungen wählen und dann auf **Scanner starten** klicken.")