from __future__ import annotations

import os
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

try:
    from streamlit_autorefresh import st_autorefresh
except Exception:
    st_autorefresh = None


# ============================================================
# APP
# ============================================================

APP_NAME = "Scanner 5.0"
APP_SUBTITLE = "Globaler Momentum Scanner – mobile optimiert"

DEFAULT_PERIOD = "1y"
DEFAULT_INTERVAL = "1d"
MIN_HISTORY_BARS = 220
MAX_WORKERS = min(10, max(4, (os.cpu_count() or 8)))
DATA_DIR = "data"
PORTFOLIO_FILE = os.path.join(DATA_DIR, "portfolio_scanner_5_0_pro.csv")

st.set_page_config(
    page_title=APP_NAME,
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
:root {
    --card-bg: linear-gradient(135deg, #08162e 0%, #06152a 50%, #031127 100%);
    --card-border: rgba(148, 163, 184, 0.16);
    --card-text: #ffffff;
    --card-soft: #dbeafe;
    --accent: #60a5fa;
    --green: #16a34a;
    --yellow: #d97706;
    --red: #dc2626;
    --blue: #2563eb;
    --gray: #475569;
}

.block-container {
    max-width: 1450px;
    padding-top: 1rem;
    padding-bottom: 2rem;
}

.title-main {
    font-size: 2.25rem;
    font-weight: 800;
    color: #1e293b;
    margin-bottom: 0.15rem;
}

.title-sub {
    color: #6b7280;
    margin-bottom: 1.15rem;
}

.metric-mini {
    background: var(--card-bg);
    border-radius: 16px;
    border: 1px solid var(--card-border);
    padding: 0.9rem;
    color: white;
    margin-bottom: 0.75rem;
}

.metric-mini-label {
    color: #cbd5e1;
    font-size: 0.8rem;
    margin-bottom: 0.2rem;
}

.metric-mini-value {
    color: white;
    font-size: 1.1rem;
    font-weight: 800;
}

.card-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 14px;
    margin-bottom: 1rem;
}

.scanner-card {
    background: var(--card-bg);
    border: 1px solid var(--card-border);
    border-radius: 18px;
    padding: 1rem;
    color: var(--card-text);
    box-shadow: 0 8px 22px rgba(2, 6, 23, 0.14);
    min-height: 235px;
}

.asset-symbol {
    font-size: 1.35rem;
    font-weight: 800;
    line-height: 1.15;
    margin-bottom: 0.08rem;
}

.asset-name {
    font-size: 0.98rem;
    color: #cfe4ff;
    font-weight: 600;
    margin-bottom: 0.42rem;
}

.asset-line {
    font-size: 0.92rem;
    line-height: 1.6;
    color: #ffffff;
}

.link-inline {
    color: #93c5fd !important;
    text-decoration: none !important;
    font-weight: 800;
}
.link-inline:hover {
    text-decoration: underline !important;
}

.badge {
    display: inline-block;
    border-radius: 999px;
    padding: 0.2rem 0.62rem;
    color: white;
    font-size: 0.72rem;
    font-weight: 800;
    margin-right: 0.35rem;
    margin-bottom: 0.3rem;
}
.badge-green { background: var(--green); }
.badge-yellow { background: var(--yellow); }
.badge-red { background: var(--red); }
.badge-blue { background: var(--blue); }
.badge-gray { background: var(--gray); }

.small-note {
    color: #64748b;
    font-size: 0.86rem;
}

@media (max-width: 1100px) {
    .card-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}

@media (max-width: 760px) {
    .card-grid {
        grid-template-columns: 1fr;
    }
    .scanner-card {
        min-height: auto;
    }
    .title-main {
        font-size: 1.9rem;
    }
}
</style>
""",
    unsafe_allow_html=True,
)


# ============================================================
# HELPERS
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
    v = safe_float(value)
    if v is None:
        return "-"
    return f"{v:.{digits}f}{suffix}"


def clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, float(value)))


def normalize_symbol(symbol: str) -> str:
    return str(symbol).strip().upper()


def build_symbol_link(symbol: str) -> str:
    symbol = normalize_symbol(symbol)
    if not symbol:
        return "#"
    return f"https://finance.yahoo.com/quote/{symbol}"


def build_wkn_link(wkn: str) -> str:
    if not wkn or wkn == "-":
        return "#"
    return f"https://www.onvista.de/suche?searchValue={wkn}"


def metric_card(label: str, value: str) -> None:
    st.markdown(
        f"""
<div class="metric-mini">
    <div class="metric-mini-label">{label}</div>
    <div class="metric-mini-value">{value}</div>
</div>
""",
        unsafe_allow_html=True,
    )


def get_series(df: pd.DataFrame, col: str) -> pd.Series:
    if df is None or df.empty or col not in df.columns:
        return pd.Series(dtype=float)
    s = df[col]
    if isinstance(s, pd.DataFrame):
        if s.empty:
            return pd.Series(dtype=float)
        s = s.iloc[:, 0]
    return pd.to_numeric(s, errors="coerce").dropna()


def normalize_hist(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()

    out = df.copy()

    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [c[0] if isinstance(c, tuple) else c for c in out.columns]

    rename_map = {}
    for col in out.columns:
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

    out = out.rename(columns=rename_map).sort_index()

    required = {"Open", "High", "Low", "Close", "Volume"}
    if not required.issubset(set(out.columns)):
        return pd.DataFrame()

    return out.dropna(subset=["Close"]).copy()


# ============================================================
# DATA MODEL
# ============================================================

@dataclass
class MarketState:
    label: str
    color: str


# ============================================================
# UNIVERSES
# ============================================================

CORE_STOCKS: Dict[str, Dict[str, str]] = {
    "AAPL": {"name": "Apple", "wkn": "865985"},
    "MSFT": {"name": "Microsoft", "wkn": "870747"},
    "NVDA": {"name": "NVIDIA", "wkn": "918422"},
    "AMZN": {"name": "Amazon", "wkn": "906866"},
    "GOOGL": {"name": "Alphabet", "wkn": "A14Y6F"},
    "META": {"name": "Meta Platforms", "wkn": "A1JWVX"},
    "TSLA": {"name": "Tesla", "wkn": "A1CX3T"},
    "AVGO": {"name": "Broadcom", "wkn": "A2JG9Z"},
    "AMD": {"name": "Advanced Micro Devices", "wkn": "863186"},
    "ASML": {"name": "ASML ADR", "wkn": "A1J4U4"},
    "NOW": {"name": "ServiceNow", "wkn": "A1JX4P"},
    "JPM": {"name": "JPMorgan Chase", "wkn": "850628"},
    "SHOP": {"name": "Shopify", "wkn": "A14TJP"},
    "PLTR": {"name": "Palantir Technologies", "wkn": "A2QA4J"},
    "RHM.DE": {"name": "Rheinmetall", "wkn": "703000"},
    "MUV2.DE": {"name": "Munich Re", "wkn": "843002"},
    "SAP.DE": {"name": "SAP", "wkn": "716460"},
    "SIE.DE": {"name": "Siemens", "wkn": "723610"},
    "ASML.AS": {"name": "ASML", "wkn": "A1J4U4"},
    "1211.HK": {"name": "BYD", "wkn": "A0M4W9"},
    "BYDDF": {"name": "BYD OTC", "wkn": "A0M4W9"},
}

COMMODITIES: Dict[str, Dict[str, str]] = {
    "GC=F": {"name": "Gold", "wkn": "-"},
    "SI=F": {"name": "Silber", "wkn": "-"},
    "CL=F": {"name": "WTI Rohöl", "wkn": "-"},
    "BZ=F": {"name": "Brent Rohöl", "wkn": "-"},
    "HG=F": {"name": "Kupfer", "wkn": "-"},
    "NG=F": {"name": "Erdgas", "wkn": "-"},
    "PL=F": {"name": "Platin", "wkn": "-"},
    "PA=F": {"name": "Palladium", "wkn": "-"},
}

SECTOR_ETFS = {
    "XLE": "Energie",
    "XLI": "Industrie",
    "XLV": "Gesundheit",
    "XLK": "Technologie",
    "XLF": "Finanzen",
    "XLB": "Materialien",
    "XLU": "Versorger",
    "XLP": "Konsum defensiv",
    "XLY": "Konsum zyklisch",
    "XLC": "Kommunikation",
    "XLRE": "Immobilien",
}

BENCHMARK_OPTIONS = {
    "S&P 500": "^GSPC",
    "Nasdaq 100": "^NDX",
    "DAX": "^GDAXI",
    "MSCI World Proxy": "URTH",
    "ACWI ETF": "ACWI",
}


def get_meta_for_symbol(symbol: str, fallback_name: Optional[str] = None) -> Dict[str, str]:
    symbol = normalize_symbol(symbol)
    if symbol in CORE_STOCKS:
        return CORE_STOCKS[symbol]
    if symbol in COMMODITIES:
        return COMMODITIES[symbol]
    return {"name": fallback_name or symbol, "wkn": "-"}


def merge_universes(*maps: Dict[str, Dict[str, str]]) -> Dict[str, Dict[str, str]]:
    result: Dict[str, Dict[str, str]] = {}
    for m in maps:
        for symbol, meta in m.items():
            result[normalize_symbol(symbol)] = {
                "name": str(meta.get("name", symbol)),
                "wkn": str(meta.get("wkn", "-")),
            }
    return result


def apply_suffix_if_missing(symbol: str, suffix: str) -> str:
    symbol = normalize_symbol(symbol).replace("/", "-")
    if not symbol:
        return ""
    if symbol.startswith("^") or "=" in symbol or "." in symbol:
        return symbol
    return f"{symbol}{suffix}" if suffix else symbol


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
        ("uk", ".L"),
        ("united kingdom", ".L"),
    ]
    for key, suffix in mapping:
        if key in joined:
            return suffix
    return default_suffix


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
                symbol = apply_suffix_if_missing(str(row.get(sym_col, "")), ".DE")
                name = str(row.get(name_col, symbol)).strip()
                if symbol:
                    result[symbol] = get_meta_for_symbol(symbol, name)
    except Exception:
        pass
    return result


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
                suffix = guess_europe_suffix(row)
                symbol = apply_suffix_if_missing(str(row.get(sym_col, "")).replace(".", "-"), suffix)
                name = str(row.get(name_col, symbol)).strip()
                if symbol:
                    result[symbol] = get_meta_for_symbol(symbol, name)
    except Exception:
        pass
    return result


@st.cache_data(show_spinner=False, ttl=3600)
def fetch_nikkei225_universe() -> Dict[str, Dict[str, str]]:
    result = {}
    try:
        tables = pd.read_html("https://en.wikipedia.org/wiki/Nikkei_225")
        df = None
        for t in tables:
            cols = [str(c).lower() for c in t.columns]
            if any("ticker" in c or "code" in c for c in cols) and any("company" in c or "name" in c for c in cols):
                df = t
                break
        if df is not None:
            sym_col = next(c for c in df.columns if "ticker" in str(c).lower() or "code" in str(c).lower())
            name_col = next(c for c in df.columns if "company" in str(c).lower() or "name" in str(c).lower())
            for _, row in df.iterrows():
                raw = str(row.get(sym_col, "")).strip().split()[0]
                symbol = apply_suffix_if_missing(raw.replace(".", ""), ".T")
                name = str(row.get(name_col, symbol)).strip()
                if symbol:
                    result[symbol] = get_meta_for_symbol(symbol, name)
    except Exception:
        pass
    return result


@st.cache_data(show_spinner=False, ttl=3600)
def fetch_asx200_universe() -> Dict[str, Dict[str, str]]:
    result = {}
    try:
        tables = pd.read_html("https://en.wikipedia.org/wiki/S%26P/ASX_200")
        df = None
        for t in tables:
            cols = [str(c).lower() for c in t.columns]
            if any("asx code" in c or "ticker" in c or "symbol" in c for c in cols) and any("company" in c or "name" in c for c in cols):
                df = t
                break
        if df is not None:
            sym_col = next(c for c in df.columns if "asx code" in str(c).lower() or "ticker" in str(c).lower() or "symbol" in str(c).lower())
            name_col = next(c for c in df.columns if "company" in str(c).lower() or "name" in str(c).lower())
            for _, row in df.iterrows():
                symbol = apply_suffix_if_missing(str(row.get(sym_col, "")), ".AX")
                name = str(row.get(name_col, symbol)).strip()
                if symbol:
                    result[symbol] = get_meta_for_symbol(symbol, name)
    except Exception:
        pass
    return result


def build_universe(mode: str) -> Dict[str, Dict[str, str]]:
    if mode == "Klein: Kernaktien":
        return CORE_STOCKS
    if mode == "Klein: Kernaktien + Rohstoffe":
        return merge_universes(CORE_STOCKS, COMMODITIES)
    if mode == "Groß: S&P 500":
        return fetch_sp500_universe() or CORE_STOCKS
    if mode == "Groß: Nasdaq 100":
        return fetch_nasdaq100_universe() or CORE_STOCKS
    if mode == "Groß: 1500+ Aktien weltweit":
        return merge_universes(
            fetch_sp500_universe(),
            fetch_nasdaq100_universe(),
            fetch_stoxx600_universe(),
            fetch_ftse100_universe(),
            fetch_nikkei225_universe(),
            fetch_asx200_universe(),
            fetch_dax_universe(),
            CORE_STOCKS,
        ) or CORE_STOCKS
    if mode == "Groß: 1500+ Aktien + Rohstoffe":
        return merge_universes(build_universe("Groß: 1500+ Aktien weltweit"), COMMODITIES)
    return merge_universes(CORE_STOCKS, COMMODITIES)


# ============================================================
# DATA LOAD
# ============================================================

@st.cache_data(show_spinner=False, ttl=900)
def load_history(symbol: str, period: str = DEFAULT_PERIOD, interval: str = DEFAULT_INTERVAL) -> pd.DataFrame:
    symbol = normalize_symbol(symbol)
    for _ in range(2):
        try:
            df = yf.download(
                tickers=symbol,
                period=period,
                interval=interval,
                auto_adjust=False,
                progress=False,
                threads=False,
            )
            hist = normalize_hist(df)
            if not hist.empty:
                return hist
        except Exception:
            pass
        time.sleep(0.15)
    return pd.DataFrame()


# ============================================================
# INDICATORS
# ============================================================

def calc_sma(close: pd.Series, window: int) -> Optional[float]:
    if close is None or len(close) < window:
        return None
    return safe_float(close.rolling(window).mean().iloc[-1])


def calc_ema(close: pd.Series, window: int) -> Optional[float]:
    if close is None or len(close) < window:
        return None
    return safe_float(close.ewm(span=window, adjust=False).mean().iloc[-1])


def calc_rsi(close: pd.Series, period: int = 14) -> Optional[float]:
    if close is None or len(close) < period + 1:
        return None
    delta = close.diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    ma_up = up.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    ma_down = down.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    last_down = safe_float(ma_down.iloc[-1])
    if last_down is None:
        return None
    if last_down == 0:
        return 100.0

    rs = safe_float(ma_up.iloc[-1] / ma_down.iloc[-1])
    if rs is None:
        return None
    return safe_float(100 - (100 / (1 + rs)))


def momentum_pct(close: pd.Series, lookback: int) -> Optional[float]:
    if close is None or len(close) <= lookback:
        return None
    start = safe_float(close.iloc[-lookback - 1])
    end = safe_float(close.iloc[-1])
    if start is None or end is None or start == 0:
        return None
    return ((end / start) - 1.0) * 100.0


def calc_atr(df: pd.DataFrame, period: int = 14) -> Optional[float]:
    if df is None or df.empty or len(df) < period + 1:
        return None
    high = get_series(df, "High")
    low = get_series(df, "Low")
    close = get_series(df, "Close")
    if high.empty or low.empty or close.empty:
        return None

    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low).abs(), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return safe_float(tr.rolling(period).mean().iloc[-1])


def calc_avg_dollar_volume(df: pd.DataFrame, window: int = 20) -> Optional[float]:
    if df is None or df.empty:
        return None
    close = get_series(df, "Close")
    volume = get_series(df, "Volume")
    if close.empty or volume.empty:
        return None
    joined = pd.concat([close.rename("c"), volume.rename("v")], axis=1).dropna()
    if len(joined) < window:
        return None
    return safe_float((joined["c"] * joined["v"]).tail(window).mean())


def calc_volume_factor(df: pd.DataFrame, window: int = 20) -> Optional[float]:
    if df is None or df.empty:
        return None
    volume = get_series(df, "Volume")
    if len(volume) < window + 1:
        return None
    last = safe_float(volume.iloc[-1])
    avg = safe_float(volume.tail(window).mean())
    if last is None or avg is None or avg == 0:
        return None
    return last / avg


def calc_breakout_strength(close: pd.Series, lookback: int = 50) -> Optional[float]:
    if close is None or len(close) < lookback + 1:
        return None
    current = safe_float(close.iloc[-1])
    prior_high = safe_float(close.iloc[-lookback:-1].max())
    if current is None or prior_high is None or prior_high == 0:
        return None
    return ((current / prior_high) - 1.0) * 100.0


def calc_relative_strength(stock_close: pd.Series, bench_close: pd.Series, lookback: int = 63) -> Optional[float]:
    if stock_close is None or bench_close is None:
        return None
    joined = pd.concat([stock_close.rename("s"), bench_close.rename("b")], axis=1, join="inner").dropna()
    if len(joined) <= lookback:
        return None

    s1 = safe_float(joined["s"].iloc[-lookback])
    s2 = safe_float(joined["s"].iloc[-1])
    b1 = safe_float(joined["b"].iloc[-lookback])
    b2 = safe_float(joined["b"].iloc[-1])

    if None in (s1, s2, b1, b2):
        return None
    if min(s1, s2, b1, b2) <= 0:
        return None

    diff = ((s2 / s1) - 1.0) - ((b2 / b1) - 1.0)
    return clamp(50 + diff * 250, 0, 100)


# ============================================================
# SCORING / STATES
# ============================================================

def normalize_linear(value: Optional[float], low: float, high: float) -> Optional[float]:
    v = safe_float(value)
    if v is None or high == low:
        return None
    return clamp((v - low) / (high - low) * 100, 0, 100)


def weighted_score(parts: Dict[str, Tuple[Optional[float], float]]) -> float:
    total_weight = 0.0
    weighted_sum = 0.0
    for _, (value, weight) in parts.items():
        if value is None:
            continue
        weighted_sum += float(value) * float(weight)
        total_weight += float(weight)
    if total_weight == 0:
        return 0.0
    return round(weighted_sum / total_weight, 2)


def trend_phase(price: Optional[float], sma50: Optional[float], sma200: Optional[float], rsi: Optional[float]) -> str:
    price = safe_float(price)
    sma50 = safe_float(sma50)
    sma200 = safe_float(sma200)
    rsi = safe_float(rsi)

    if price is None or sma50 is None or sma200 is None:
        return "Neutral"

    if price > sma50 > sma200:
        if rsi is not None and rsi > 75:
            return "Überdehnt"
        if price < sma50 * 1.03:
            return "Pullback"
        return "Trend"

    if price < sma200:
        return "Abwärtstrend"

    return "Neutral"


def entry_hint(phase: str, rsi: Optional[float]) -> str:
    rsi = safe_float(rsi)
    if phase == "Pullback":
        return "Guter Pullback"
    if phase == "Trend" and rsi is not None and rsi < 65:
        return "Jetzt möglich"
    if phase == "Überdehnt":
        return "Zu spät"
    if phase == "Abwärtstrend":
        return "Warten"
    return "Beobachten"


def signal_label(score: float, phase: str, breakout: Optional[float]) -> str:
    breakout = safe_float(breakout)
    if score >= 80 and phase in ("Pullback", "Trend") and (breakout is None or breakout > -2):
        return "Kaufen"
    if score >= 60:
        return "Watchlist"
    return "Neutral"


def swing_score(m1: Optional[float], m3: Optional[float], rs: Optional[float], phase: str) -> float:
    m1 = safe_float(m1) or 0
    m3 = safe_float(m3) or 0
    rs = safe_float(rs) or 0

    phase_bonus = 0
    if phase == "Pullback":
        phase_bonus = 25
    elif phase == "Trend":
        phase_bonus = 15
    elif phase == "Überdehnt":
        phase_bonus = -5

    score = (m1 * 0.35) + (m3 * 0.25) + (rs * 0.20) + phase_bonus
    return round(clamp(score, 0, 100), 2)


def institutional_score(m3: Optional[float], m6: Optional[float], rs: Optional[float]) -> float:
    m3 = safe_float(m3) or 0
    m6 = safe_float(m6) or 0
    rs = safe_float(rs) or 0
    score = (m3 * 0.40) + (m6 * 0.40) + (rs * 0.20)
    return round(clamp(score, 0, 100), 2)


# ============================================================
# RISK / TARGET / PORTFOLIO
# ============================================================

def calc_stop_price(price: Optional[float], atr: Optional[float], sma50: Optional[float]) -> Optional[float]:
    price = safe_float(price)
    atr = safe_float(atr)
    sma50 = safe_float(sma50)
    if price is None or price <= 0:
        return None

    candidates = []
    if atr is not None and atr > 0:
        candidates.append(price - 2.0 * atr)
    if sma50 is not None and 0 < sma50 < price:
        candidates.append(sma50)
    candidates.append(price * 0.92)

    candidates = [c for c in candidates if c is not None and 0 < c < price]
    if not candidates:
        return price * 0.92
    return max(candidates)


def calc_target_price(price: Optional[float], atr: Optional[float]) -> Optional[float]:
    price = safe_float(price)
    atr = safe_float(atr)
    if price is None or price <= 0:
        return None
    if atr is None or atr <= 0:
        return price * 1.15
    return price + 2.5 * atr


def derive_portfolio_action(current_price: Optional[float], buy_price: Optional[float], stop: Optional[float], sma50: Optional[float], momentum_3m: Optional[float], rsi: Optional[float]) -> str:
    cp = safe_float(current_price)
    bp = safe_float(buy_price)
    stop = safe_float(stop)
    sma50 = safe_float(sma50)
    m3 = safe_float(momentum_3m)
    rsi = safe_float(rsi)

    if cp is None:
        return "Neutral"
    if stop is not None and cp < stop:
        return "Verkaufen"
    if sma50 is not None and m3 is not None and cp < sma50 and m3 < 0:
        return "Verkaufen"
    if bp is not None and rsi is not None and rsi > 78 and cp > bp * 1.20:
        return "Gewinne prüfen"
    return "Halten"


def parse_portfolio_text(text: str) -> pd.DataFrame:
    rows = []
    if not text.strip():
        return pd.DataFrame(columns=["Symbol", "Kaufkurs", "Stück"])

    for raw_line in text.replace(";", "\n").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        symbol = normalize_symbol(parts[0])
        buy_price = safe_float(parts[1]) if len(parts) >= 2 else None
        shares = safe_float(parts[2]) if len(parts) >= 3 else None
        rows.append({"Symbol": symbol, "Kaufkurs": buy_price, "Stück": shares})
    return pd.DataFrame(rows)


def load_portfolio_table() -> pd.DataFrame:
    ensure_data_dir()
    if not os.path.exists(PORTFOLIO_FILE):
        return pd.DataFrame(columns=["Symbol", "Kaufkurs", "Stück"])
    try:
        df = pd.read_csv(PORTFOLIO_FILE)
        for col in ["Symbol", "Kaufkurs", "Stück"]:
            if col not in df.columns:
                df[col] = None
        return df[["Symbol", "Kaufkurs", "Stück"]].copy()
    except Exception:
        return pd.DataFrame(columns=["Symbol", "Kaufkurs", "Stück"])


def save_portfolio_table(df: pd.DataFrame) -> None:
    ensure_data_dir()
    df.to_csv(PORTFOLIO_FILE, index=False)


# ============================================================
# MARKET STATUS
# ============================================================

def market_ampel(benchmark_symbol: str) -> MarketState:
    hist = load_history(benchmark_symbol)
    close = get_series(hist, "Close")
    if close.empty or len(close) < 200:
        return MarketState("Neutral", "yellow")

    price = safe_float(close.iloc[-1])
    sma50 = calc_sma(close, 50)
    sma200 = calc_sma(close, 200)
    m1 = momentum_pct(close, 21)

    if None in (price, sma50, sma200):
        return MarketState("Neutral", "yellow")

    if price > sma50 > sma200 and (m1 is not None and m1 > 0):
        return MarketState("Risk On", "green")
    if price < sma200 and sma50 < sma200:
        return MarketState("Risk Off", "red")
    return MarketState("Neutral", "yellow")


def crash_warning(benchmark_symbol: str) -> bool:
    hist = load_history(benchmark_symbol)
    close = get_series(hist, "Close")
    if close.empty or len(close) < 200:
        return False
    price = safe_float(close.iloc[-1])
    sma50 = calc_sma(close, 50)
    sma200 = calc_sma(close, 200)
    if None in (price, sma50, sma200):
        return False
    return bool(price < sma200 and sma50 < sma200)


# ============================================================
# ANALYSIS
# ============================================================

def passes_liquidity_filter(hist: pd.DataFrame, min_price: float, min_avg_dollar_vol: float, apply_filter: bool) -> Tuple[bool, Optional[float], Optional[float]]:
    close = get_series(hist, "Close")
    if hist.empty or close.empty:
        return False, None, None

    price = safe_float(close.iloc[-1])
    avg_dollar_vol = calc_avg_dollar_volume(hist, 20)

    if not apply_filter:
        return True, price, avg_dollar_vol

    if price is None or avg_dollar_vol is None:
        return False, price, avg_dollar_vol

    return bool(price >= min_price and avg_dollar_vol >= min_avg_dollar_vol), price, avg_dollar_vol


def analyze_symbol(symbol: str, meta: Dict[str, str], benchmark_close: pd.Series, min_price: float, min_avg_dollar_vol: float, apply_liquidity: bool) -> Optional[Dict]:
    hist = load_history(symbol)
    if hist.empty:
        return None

    passed, price, avg_dollar_vol = passes_liquidity_filter(
        hist=hist,
        min_price=min_price,
        min_avg_dollar_vol=min_avg_dollar_vol,
        apply_filter=apply_liquidity,
    )
    if not passed:
        return None

    close = get_series(hist, "Close")
    if close.empty or len(close) < MIN_HISTORY_BARS:
        return None

    sma50 = calc_sma(close, 50)
    sma200 = calc_sma(close, 200)
    ema21 = calc_ema(close, 21)
    rsi = calc_rsi(close)
    m1 = momentum_pct(close, 21)
    m3 = momentum_pct(close, 63)
    m6 = momentum_pct(close, 126)
    rs = calc_relative_strength(close, benchmark_close, 63)
    atr = calc_atr(hist, 14)
    breakout = calc_breakout_strength(close, 50)
    vol_factor = calc_volume_factor(hist, 20)

    phase = trend_phase(price, sma50, sma200, rsi)
    entry = entry_hint(phase, rsi)
    swing = swing_score(m1, m3, rs, phase)
    inst = institutional_score(m3, m6, rs)
    stop = calc_stop_price(price, atr, sma50)
    target = calc_target_price(price, atr)

    total_score = weighted_score(
        {
            "m1": (normalize_linear(m1, -10, 15), 0.22),
            "m3": (normalize_linear(m3, -15, 35), 0.24),
            "m6": (normalize_linear(m6, -20, 50), 0.18),
            "rs": (rs, 0.20),
            "breakout": (normalize_linear(breakout, -8, 8), 0.08),
            "volume": (normalize_linear(vol_factor, 0.7, 2.0), 0.08),
        }
    )

    signal = signal_label(total_score, phase, breakout)

    return {
        "Symbol": symbol,
        "Name": meta.get("name", symbol),
        "WKN": meta.get("wkn", "-"),
        "Preis": price,
        "SMA50": sma50,
        "SMA200": sma200,
        "EMA21": ema21,
        "Momentum 1M %": safe_float(m1) or 0,
        "Momentum 3M %": safe_float(m3) or 0,
        "Momentum 6M %": safe_float(m6) or 0,
        "RS Score": safe_float(rs) or 0,
        "RSI": safe_float(rsi) or 0,
        "ATR": atr,
        "Breakout %": breakout,
        "Volumen Faktor": vol_factor,
        "Durchschn. $ Volumen": avg_dollar_vol,
        "Trendphase": phase,
        "Einstieg": entry,
        "Swing Score": swing,
        "Institutionell Score": inst,
        "Score": total_score,
        "Signal": signal,
        "Stop": stop,
        "Ziel": target,
        "Trend OK": bool(price is not None and sma50 is not None and sma200 is not None and price > sma50 > sma200),
    }


def scan_universe(symbols_map: Dict[str, Dict[str, str]], benchmark_symbol: str, min_price: float, min_avg_dollar_vol: float, apply_liquidity: bool) -> pd.DataFrame:
    benchmark_hist = load_history(benchmark_symbol)
    benchmark_close = get_series(benchmark_hist, "Close")
    if benchmark_close.empty:
        return pd.DataFrame()

    rows: List[Dict] = []
    items = list(symbols_map.items())
    total = len(items)

    progress = st.progress(0, text="Scanner läuft ...")
    status = st.empty()

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = {
            ex.submit(
                analyze_symbol,
                symbol,
                meta,
                benchmark_close,
                min_price,
                min_avg_dollar_vol,
                apply_liquidity,
            ): symbol
            for symbol, meta in items
        }

        done = 0
        for fut in as_completed(futures):
            try:
                result = fut.result()
                if result is not None:
                    rows.append(result)
            except Exception:
                pass
            done += 1
            progress.progress(done / total, text=f"{done}/{total} Symbole verarbeitet")
            status.caption(f"Analysiere {done}/{total}")

    progress.empty()
    status.empty()

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("Score", ascending=False).reset_index(drop=True)
    return df


# ============================================================
# UI HELPERS
# ============================================================

def badge_for_signal(signal: str) -> str:
    if signal == "Kaufen":
        return f'<span class="badge badge-green">Signal: Kaufen</span>'
    if signal == "Watchlist":
        return f'<span class="badge badge-yellow">Signal: Watchlist</span>'
    return f'<span class="badge badge-gray">Signal: Neutral</span>'


def badge_for_entry(entry: str) -> str:
    if entry == "Guter Pullback":
        return f'<span class="badge badge-green">Einstieg: Pullback</span>'
    if entry == "Jetzt möglich":
        return f'<span class="badge badge-blue">Einstieg: Jetzt</span>'
    if entry == "Zu spät":
        return f'<span class="badge badge-red">Einstieg: Zu spät</span>'
    if entry == "Warten":
        return f'<span class="badge badge-gray">Einstieg: Warten</span>'
    return f'<span class="badge badge-blue">Einstieg: Beobachten</span>'


def build_card_html(row: pd.Series) -> str:
    symbol = str(row.get("Symbol", "-"))
    name = str(row.get("Name", "-"))
    wkn = str(row.get("WKN", "-"))
    signal = str(row.get("Signal", "Neutral"))
    entry = str(row.get("Einstieg", "Beobachten"))

    symbol_html = f'<a class="link-inline" href="{build_symbol_link(symbol)}" target="_blank">{symbol}</a>'
    wkn_html = (
        f'<a class="link-inline" href="{build_wkn_link(wkn)}" target="_blank">{wkn}</a>'
        if wkn != "-"
        else "-"
    )

    return f"""
<div class="scanner-card">
    <div class="asset-symbol">{symbol_html}</div>
    <div class="asset-name">{name}</div>
    <div class="asset-line">
        {badge_for_signal(signal)}
        {badge_for_entry(entry)}
    </div>
    <div class="asset-line">
        WKN: <b>{wkn_html}</b><br>
        Preis: <b>{fmt(row.get("Preis"))}</b> |
        Stop: <b>{fmt(row.get("Stop"))}</b> |
        Ziel: <b>{fmt(row.get("Ziel"))}</b><br>
        Score: <b>{fmt(row.get("Score"))}</b> |
        Swing: <b>{fmt(row.get("Swing Score"))}</b> |
        Inst.: <b>{fmt(row.get("Institutionell Score"))}</b><br>
        Trendphase: <b>{row.get("Trendphase", "-")}</b> |
        RS: <b>{fmt(row.get("RS Score"))}</b> |
        RSI: <b>{fmt(row.get("RSI"))}</b><br>
        Momentum 1M: <b>{fmt(row.get("Momentum 1M %"), suffix="%")}</b> |
        Momentum 3M: <b>{fmt(row.get("Momentum 3M %"), suffix="%")}</b> |
        Momentum 6M: <b>{fmt(row.get("Momentum 6M %"), suffix="%")}</b><br>
        Breakout: <b>{fmt(row.get("Breakout %"), suffix="%")}</b> |
        $ Volumen: <b>{fmt(row.get("Durchschn. $ Volumen"))}</b>
    </div>
</div>
"""


def render_card_grid(df: pd.DataFrame) -> None:
    if df is None or df.empty:
        st.info("Keine Daten vorhanden.")
        return
    html = '<div class="card-grid">'
    for _, row in df.iterrows():
        html += build_card_html(row)
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


def draw_heatmap(df: pd.DataFrame):
    if df is None or df.empty:
        return None

    heat_df = df.sort_values("Swing Score", ascending=False).head(5).copy()
    heat_df["Label"] = heat_df["Name"].astype(str)
    values = heat_df[["Momentum 1M %", "Momentum 3M %", "Momentum 6M %"]].values

    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    im = ax.imshow(values, aspect="auto")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["1M", "3M", "6M"])
    ax.set_yticks(range(len(heat_df)))
    ax.set_yticklabels(list(heat_df["Label"]))
    ax.set_title("Momentum Heatmap", fontsize=13, pad=10)

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            val = values[i, j]
            txt = "-" if pd.isna(val) else f"{val:.1f}"
            ax.text(j, i, txt, ha="center", va="center", color="white", fontsize=9.5, fontweight="bold")

    fig.tight_layout()
    return fig


def analyze_sector_rotation(benchmark_symbol: str) -> pd.DataFrame:
    benchmark_hist = load_history(benchmark_symbol)
    benchmark_close = get_series(benchmark_hist, "Close")
    rows = []

    for symbol, sector_name in SECTOR_ETFS.items():
        hist = load_history(symbol)
        close = get_series(hist, "Close")
        if close.empty:
            continue

        price = safe_float(close.iloc[-1])
        sma50 = calc_sma(close, 50)
        sma200 = calc_sma(close, 200)
        rows.append(
            {
                "Symbol": symbol,
                "Sektor": sector_name,
                "Momentum 1M %": momentum_pct(close, 21),
                "Momentum 3M %": momentum_pct(close, 63),
                "Momentum 6M %": momentum_pct(close, 126),
                "RS Score": calc_relative_strength(close, benchmark_close, 63),
                "Preis": price,
                "Trend OK": bool(price is not None and sma50 is not None and sma200 is not None and price > sma50 > sma200),
            }
        )

    sector_df = pd.DataFrame(rows)
    if sector_df.empty:
        return sector_df

    sector_df["Sector Score"] = (
        pd.to_numeric(sector_df["Momentum 1M %"], errors="coerce").fillna(0) * 0.20
        + pd.to_numeric(sector_df["Momentum 3M %"], errors="coerce").fillna(0) * 0.35
        + pd.to_numeric(sector_df["Momentum 6M %"], errors="coerce").fillna(0) * 0.25
        + pd.to_numeric(sector_df["RS Score"], errors="coerce").fillna(50) * 0.20
    )
    return sector_df.sort_values("Sector Score", ascending=False).reset_index(drop=True)


def backtest_symbol(symbol: str, initial_capital: float = 10000.0) -> Tuple[pd.DataFrame, Dict]:
    hist = load_history(symbol, period="5y", interval="1d")
    if hist.empty or len(hist) < 260:
        return pd.DataFrame(), {}

    close = get_series(hist, "Close")
    high = get_series(hist, "High")
    low = get_series(hist, "Low")
    if close.empty or high.empty or low.empty:
        return pd.DataFrame(), {}

    df = pd.DataFrame(index=close.index)
    df["Close"] = close
    df["SMA50"] = close.rolling(50).mean()
    df["SMA200"] = close.rolling(200).mean()
    df["Momentum63"] = close.pct_change(63) * 100
    df["ATR"] = pd.concat(
        [(high - low).abs(), (high - close.shift(1)).abs(), (low - close.shift(1)).abs()],
        axis=1,
    ).max(axis=1).rolling(14).mean()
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
        atr = safe_float(row["ATR"])

        if None in (price, sma50, sma200):
            continue

        buy_signal = price > sma50 > sma200 and (mom63 is not None and mom63 > 8)

        if shares == 0 and buy_signal:
            shares = int(cash // price)
            if shares > 0:
                stop = max(price - 2 * (atr or 0), sma50)
                cash -= shares * price
                trades.append({"Datum": dt, "Aktion": "Kauf", "Preis": price, "Stück": shares})

        elif shares > 0:
            if atr is not None:
                stop = max(stop or 0, price - 2 * atr, sma50)

            exit_signal = False
            if stop is not None and price < stop:
                exit_signal = True
            if price < sma50 and (mom63 is not None and mom63 < 0):
                exit_signal = True

            if exit_signal:
                cash += shares * price
                trades.append({"Datum": dt, "Aktion": "Verkauf", "Preis": price, "Stück": shares})
                shares = 0
                stop = None

        equity_curve.append({"Datum": dt, "Equity": cash + shares * price})

    equity_df = pd.DataFrame(equity_curve)
    if equity_df.empty:
        return pd.DataFrame(), {}

    total_return = ((equity_df["Equity"].iloc[-1] / initial_capital) - 1) * 100
    running_max = equity_df["Equity"].cummax()
    drawdown = (equity_df["Equity"] / running_max - 1) * 100

    stats = {
        "Startkapital": initial_capital,
        "Endkapital": round(float(equity_df["Equity"].iloc[-1]), 2),
        "Rendite %": round(float(total_return), 2),
        "Max Drawdown %": round(float(drawdown.min()), 2),
        "Trades": int(len(trades) / 2) if trades else 0,
    }
    return equity_df, stats


def draw_backtest_chart(equity_df: pd.DataFrame, symbol: str):
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(equity_df["Datum"], equity_df["Equity"])
    ax.set_title(f"Backtest Equity Curve: {symbol}")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.title("Scanner")

    auto_refresh_enabled = st.checkbox("Auto-Refresh (15 Min.)", value=False)
    if auto_refresh_enabled and st_autorefresh is not None:
        st_autorefresh(interval=900000, key="scanner_refresh")

    start_scan = st.button("Scanner starten", use_container_width=True)

    st.markdown("### Universum")
    universe_mode = st.selectbox(
        "Aktien / Rohstoffe",
        [
            "Klein: Kernaktien",
            "Klein: Kernaktien + Rohstoffe",
            "Groß: S&P 500",
            "Groß: Nasdaq 100",
            "Groß: 1500+ Aktien weltweit",
            "Groß: 1500+ Aktien + Rohstoffe",
        ],
        index=5,
    )

    st.markdown("### Benchmark")
    benchmark_label = st.selectbox("Benchmark / Markt", list(BENCHMARK_OPTIONS.keys()), index=0)
    benchmark_symbol = BENCHMARK_OPTIONS[benchmark_label]

    st.markdown("### Watchlist")
    watch_search = st.text_input("Unternehmen suchen", placeholder="z.B. Nvidia, Rhein, BYD")

    st.markdown("### Top-Ergebnisse")
    top_n = st.slider("Top-Ergebnisse", min_value=3, max_value=20, value=8, step=1)

    st.markdown("### Mindset Score")
    st.metric("Mindset", "60")

    st.markdown("### Liquiditäts-Filter")
    apply_liquidity = st.checkbox("Liquiditäts-Filter aktiv", value=True)
    min_price = st.number_input("Mindest-Preis", min_value=1.0, max_value=100.0, value=5.0, step=1.0)
    min_dollar_vol_m = st.number_input("Mindest Ø Dollar-Volumen (Mio.)", min_value=1.0, max_value=200.0, value=20.0, step=1.0)
    with st.expander("Liquiditäts-Filter Info"):
        st.write("Filtert illiquide Aktien heraus.")
        st.write("Empfohlen: Preis > 5 USD und Ø Dollar-Volumen > 20 Mio.")

    st.markdown("### Portfolio")
    default_portfolio_df = load_portfolio_table()
    default_text = "\n".join(
        [
            ",".join(
                [
                    str(row.get("Symbol", "")),
                    "" if pd.isna(row.get("Kaufkurs")) else str(row.get("Kaufkurs")),
                    "" if pd.isna(row.get("Stück")) else str(row.get("Stück")),
                ]
            ).rstrip(",")
            for _, row in default_portfolio_df.iterrows()
        ]
    )
    portfolio_text = st.text_area(
        "Format: TICKER oder TICKER,Kaufkurs oder TICKER,Kaufkurs,Stück",
        value=default_text if default_text else "AAPL,180,10\nMSFT,400,5",
        height=150,
    )
    if st.button("Portfolio speichern", use_container_width=True):
        save_portfolio_table(parse_portfolio_text(portfolio_text))
        st.success("Portfolio gespeichert.")


# ============================================================
# HEADER
# ============================================================

st.markdown(f'<div class="title-main">{APP_NAME}</div>', unsafe_allow_html=True)
st.markdown(f'<div class="title-sub">{APP_SUBTITLE}</div>', unsafe_allow_html=True)

market_state = market_ampel(benchmark_symbol)
color_icon = {"green": "🟢", "yellow": "🟡", "red": "🔴"}
st.subheader("Marktstatus")
st.write(f"{color_icon.get(market_state.color, '🟡')} **{market_state.label}**")

if crash_warning(benchmark_symbol):
    st.error("⚠️ Crash-Warnung: Benchmark unter SMA200 / defensives Umfeld.")

# ============================================================
# SEARCH
# ============================================================

universe_for_search = build_universe(universe_mode)

if watch_search.strip():
    query = watch_search.strip().lower()
    matches = []
    for sym, meta in universe_for_search.items():
        if query in meta.get("name", "").lower():
            matches.append((sym, meta.get("name", sym), meta.get("wkn", "-")))
    if matches:
        with st.expander("Watchlist Treffer", expanded=True):
            for sym, name, wkn in matches[:12]:
                extra = f" | WKN: {wkn}" if wkn != "-" else ""
                st.write(f"**{sym}** — {name}{extra}")
    else:
        st.info("Keine Treffer gefunden.")

# ============================================================
# SCAN TRIGGER
# ============================================================

if "scan_requested" not in st.session_state:
    st.session_state["scan_requested"] = False

if start_scan:
    st.session_state["scan_requested"] = True

if st.session_state["scan_requested"]:
    symbols_map = build_universe(universe_mode)
    with st.spinner("Scanner läuft ..."):
        df_scan = scan_universe(
            symbols_map=symbols_map,
            benchmark_symbol=benchmark_symbol,
            min_price=min_price,
            min_avg_dollar_vol=min_dollar_vol_m * 1_000_000,
            apply_liquidity=apply_liquidity,
        )
    st.session_state["scan_df"] = df_scan

df_scan = st.session_state.get("scan_df", pd.DataFrame())

# ============================================================
# MAIN CONTENT
# ============================================================

if df_scan is not None and not df_scan.empty:
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Gescannt / Treffer", f"{len(df_scan)}")
    with c2:
        metric_card("Beste Aktie Score", fmt(df_scan["Score"].max()))
    with c3:
        metric_card("Beste Swing Score", fmt(df_scan["Swing Score"].max()))
    with c4:
        metric_card("Benchmark", benchmark_label)

    stocks_only = df_scan[~df_scan["Symbol"].isin(COMMODITIES.keys())].copy()
    commodities_only = df_scan[df_scan["Symbol"].isin(COMMODITIES.keys())].copy()

    st.subheader("Top 3 Aktien")
    top3_stocks = stocks_only.sort_values("Momentum 1M %", ascending=False).head(3)
    render_card_grid(top3_stocks)

    st.subheader("Top 3 Rohstoffe")
    top3_comm = commodities_only.sort_values("Momentum 1M %", ascending=False).head(3)
    if top3_comm.empty:
        st.info("Keine Rohstoffe im aktuellen Universum.")
    else:
        render_card_grid(top3_comm)

    st.subheader("Top 5 Swing Trends (1–4 Wochen)")
    swing_top5 = stocks_only.sort_values("Swing Score", ascending=False).head(5)
    render_card_grid(swing_top5)

    with st.expander("Weitere Top-Setups", expanded=False):
        more_setups = stocks_only.sort_values("Score", ascending=False).head(max(top_n, 8)).iloc[3:8]
        if more_setups.empty:
            st.info("Keine weiteren Top-Setups gefunden.")
        else:
            render_card_grid(more_setups)

    st.subheader("Momentum Heatmap")
    heatmap_fig = draw_heatmap(stocks_only)
    if heatmap_fig is not None:
        st.pyplot(heatmap_fig)
        st.caption("Legende: 1M = kurzfristig, 3M = mittelfristig, 6M = langfristig. Hellere Felder = stärkeres Momentum.")

    with st.expander("Top 20 institutionelles Momentum", expanded=False):
        inst20 = stocks_only.sort_values("Institutionell Score", ascending=False).head(20)
        st.dataframe(
            inst20[
                [
                    "Symbol",
                    "Name",
                    "WKN",
                    "Institutionell Score",
                    "Score",
                    "Preis",
                    "Stop",
                    "Ziel",
                    "Trendphase",
                    "Einstieg",
                    "Momentum 3M %",
                    "Momentum 6M %",
                    "RS Score",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

    with st.expander("Sector Rotation", expanded=False):
        sector_df = analyze_sector_rotation(benchmark_symbol)
        if sector_df.empty:
            st.info("Keine Sektor-Daten verfügbar.")
        else:
            st.dataframe(sector_df, use_container_width=True, hide_index=True)

    with st.expander("Portfolio", expanded=True):
        portfolio_df = parse_portfolio_text(portfolio_text)
        if portfolio_df.empty:
            st.info("Kein Portfolio eingegeben.")
        else:
            rows = []
            scan_by_symbol = {str(r["Symbol"]): r for _, r in df_scan.iterrows()}
            for _, p_row in portfolio_df.iterrows():
                symbol = normalize_symbol(p_row["Symbol"])
                buy_price = safe_float(p_row.get("Kaufkurs"))
                shares = safe_float(p_row.get("Stück"))

                if symbol in scan_by_symbol:
                    r = scan_by_symbol[symbol]
                    current_price = safe_float(r.get("Preis"))
                    sma50 = safe_float(r.get("SMA50"))
                    m3 = safe_float(r.get("Momentum 3M %"))
                    rsi = safe_float(r.get("RSI"))
                    stop = safe_float(r.get("Stop"))
                    name = str(r.get("Name", symbol))
                else:
                    meta = get_meta_for_symbol(symbol, symbol)
                    hist = load_history(symbol)
                    close = get_series(hist, "Close")
                    current_price = safe_float(close.iloc[-1]) if not close.empty else None
                    sma50 = calc_sma(close, 50) if not close.empty else None
                    m3 = momentum_pct(close, 63) if not close.empty else None
                    rsi = calc_rsi(close) if not close.empty else None
                    atr = calc_atr(hist, 14) if not hist.empty else None
                    stop = calc_stop_price(current_price, atr, sma50)
                    name = meta.get("name", symbol)

                action = derive_portfolio_action(current_price, buy_price, stop, sma50, m3, rsi)

                pnl_abs = None
                pnl_pct = None
                pos_value = None
                if current_price is not None and buy_price is not None and shares is not None:
                    pnl_abs = (current_price - buy_price) * shares
                    if buy_price > 0:
                        pnl_pct = ((current_price / buy_price) - 1.0) * 100.0
                    pos_value = current_price * shares

                rows.append(
                    {
                        "Symbol": symbol,
                        "Name": name,
                        "Kaufkurs": buy_price,
                        "Aktuell": current_price,
                        "Stück": shares,
                        "Positionswert": pos_value,
                        "P&L": pnl_abs,
                        "P&L %": pnl_pct,
                        "Stop": stop,
                        "RSI": rsi,
                        "Momentum 3M %": m3,
                        "Empfehlung": action,
                    }
                )

            port_view = pd.DataFrame(rows)
            st.dataframe(port_view, use_container_width=True, hide_index=True)

    with st.expander("Backtest", expanded=False):
        backtest_symbols = list(stocks_only["Symbol"].head(30)) if not stocks_only.empty else list(CORE_STOCKS.keys())
        if backtest_symbols:
            backtest_symbol_choice = st.selectbox("Backtest Symbol", backtest_symbols, index=0)
            if st.button("Backtest starten"):
                eq_df, stats = backtest_symbol(backtest_symbol_choice)
                if eq_df.empty:
                    st.warning("Für dieses Symbol sind nicht genug Daten verfügbar.")
                else:
                    b1, b2, b3, b4 = st.columns(4)
                    b1.metric("Startkapital", fmt(stats.get("Startkapital")))
                    b2.metric("Endkapital", fmt(stats.get("Endkapital")))
                    b3.metric("Rendite %", fmt(stats.get("Rendite %"), suffix="%"))
                    b4.metric("Max DD %", fmt(stats.get("Max Drawdown %"), suffix="%"))
                    st.pyplot(draw_backtest_chart(eq_df, backtest_symbol_choice))

    with st.expander("Top-Tabelle", expanded=False):
        top_table = stocks_only.sort_values("Score", ascending=False).head(top_n)
        st.dataframe(
            top_table[
                [
                    "Signal",
                    "Einstieg",
                    "Symbol",
                    "Name",
                    "WKN",
                    "Score",
                    "Swing Score",
                    "Institutionell Score",
                    "Preis",
                    "Stop",
                    "Ziel",
                    "Trendphase",
                    "Momentum 1M %",
                    "Momentum 3M %",
                    "Momentum 6M %",
                    "RS Score",
                    "RSI",
                    "Breakout %",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

    with st.expander("Komplette Scanner Tabelle", expanded=False):
        st.dataframe(df_scan, use_container_width=True, hide_index=True)

else:
    st.info("Starte den Scan über die Sidebar.")