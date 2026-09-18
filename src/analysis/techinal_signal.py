"""
NEPSE Technical Signal
Generates: reports/technical_signal.html

A single, UNIFIED technical-analysis lookup page -- not split into
report sections. One search box lets you enter a stock symbol or a
sector name; leaving it blank (or not finding a match) defaults to
NEPSE (the overall market). Whatever is selected, the SAME single
panel updates in place to show that instrument's RSI(14) and
MACD(12,26,9): current readings, descriptive status/momentum/
crossover, and the RSI/MACD history charts.

Output: a STATIC filename, reports/technical_signal.html (never
date-stamped) -- same convention as index.html/broker.html, so the
"Technical Signal" nav link on every page keeps resolving to the
latest run instead of going stale. See OUTPUT_HTML below.

Data is read directly from the raw CSVs (independent of the main
nepse_summary_report_sector_analysis_html_gen__v*.py report
generator, so this page keeps working even if that script changes):

    NEPSE (overall market) <- data/raw/market_summary/market_summary.csv
    Individual stocks      <- data/raw/historic_stock_data/historic_stock_data.csv
    Sectors                <- data/raw/sector_summary/sector_data.csv

RSI(14) is standard Wilder RSI (SMA-seeded, then recursively
smoothed); MACD is the standard 12/26/9 EMA-based calculation. Both
are computed independently per instrument (per stock, per sector, and
for NEPSE itself) from each instrument's own full chronological Close
history -- never from a single day's % change, and never mixing rows
across different stocks/sectors. See compute_rsi()/compute_macd()
below for the exact formulas.
"""

from pathlib import Path
from datetime import date
import json
import numpy as np
import pandas as pd

# ============================================================
# 1. Configuration
# ============================================================
# Same PROJECT_ROOT convention as the main report generator (two
# levels up from src/analysis/<this file>.py), with the project path
# given for this task as an explicit fallback so the script still
# resolves correctly if it's ever run from somewhere else.
_this_file = Path(__file__).resolve()
_candidate_roots = []
if len(_this_file.parents) > 2:
    _candidate_roots.append(_this_file.parents[2])
_candidate_roots.append(Path(r"E:\nepse-market-report"))
PROJECT_ROOT = next(
    (p for p in _candidate_roots if (p / "data" / "raw").exists()),
    _candidate_roots[-1],
)

MARKET_SUMMARY_CSV = PROJECT_ROOT / "data" / "raw" / "market_summary" / "market_summary.csv"
SECTOR_CSV = PROJECT_ROOT / "data" / "raw" / "sector_summary" / "sector_data.csv"
STOCK_CSV = PROJECT_ROOT / "data" / "raw" / "historic_stock_data" / "historic_stock_data.csv"

OUTPUT_DIR = PROJECT_ROOT / "reports"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TODAY = date.today()

# Static filename (not date-stamped) so the nav link on every page
# (<a href="technical_signal.html">) always resolves to the latest
# run -- same convention as index.html/broker.html.
OUTPUT_HTML = OUTPUT_DIR / "technical_signal.html"

# Minimum look-back (trading sessions) before RSI/MACD are considered
# reliable enough to show -- below this, the reading stays None/N/A,
# never a fabricated 0. Same thresholds as the main report generator.
MIN_HISTORY_FOR = {"rsi14": 15, "macd": 35}


# ============================================================
# 2. Core reusable RSI(14) / MACD(12,26,9) math (Wilder RSI, standard
#    MACD) -- single source of truth, used identically for NEPSE,
#    every stock, and every sector below.
# ============================================================

def compute_rsi(series, period=14):
    """
    Standard Wilder RSI(period), computed EXACTLY per the classic
    recursive definition:

        Avg Gain (seed) = mean(first `period` gains)
        Avg Loss (seed) = mean(first `period` losses)
        Avg Gain[t]      = (Avg Gain[t-1]*(period-1) + Gain[t]) / period
        Avg Loss[t]      = (Avg Loss[t-1]*(period-1) + Loss[t]) / period
        RS               = Avg Gain / Avg Loss
        RSI              = 100 - 100 / (1 + RS)

    `series` MUST already be sorted chronologically (oldest -> newest)
    for a SINGLE instrument -- this function never mixes rows across
    different symbols/sectors/indices, and never looks ahead (every
    step only uses .diff()/.rolling()/.ewm(), which are backward-only).

    Returns a Series aligned to `series.index`:
      - NaN wherever fewer than `period` price changes are available
        yet (insufficient history is NEVER backfilled with 0).
      - 100.0 wherever the smoothed average loss is exactly 0 while
        the average gain is > 0 (no losses at all in the smoothing
        window so far).
      - NaN (not 50, not 0) for a perfectly flat run where both the
        average gain and average loss are 0 -- a flat series does not
        get a fabricated/misleading RSI value.
    """
    s = pd.to_numeric(series, errors="coerce")
    delta = s.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    def _wilder_smooth(x):
        # Seed = simple mean of the first `period` valid values (the
        # classic Wilder seed), placed at the row where that window
        # first completes; before that row -> NaN (not enough history).
        # From the seed row onward, ewm(alpha=1/period, adjust=False)
        # reproduces the recursive "(prev*(period-1)+current)/period"
        # update exactly, using the RAW (unseeded) values at every
        # step after the seed -- i.e. true Wilder smoothing, not a
        # plain EMA approximation.
        seed = x.rolling(period, min_periods=period).mean()
        first_idx = seed.first_valid_index()
        if first_idx is None:
            return pd.Series(np.nan, index=x.index)
        pos = x.index.get_loc(first_idx)
        seeded = x.copy()
        seeded.iloc[:pos] = np.nan
        seeded.iloc[pos] = seed.loc[first_idx]
        return seeded.ewm(alpha=1 / period, adjust=False, min_periods=1).mean()

    avg_gain = _wilder_smooth(gain)
    avg_loss = _wilder_smooth(loss)

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.where(~((avg_loss == 0) & (avg_gain > 0)), 100.0)   # no losses at all -> 100
    rsi = rsi.where(~((avg_loss == 0) & (avg_gain == 0)), np.nan)  # perfectly flat -> unavailable, not misleading
    return rsi


def compute_macd(series, fast_period=12, slow_period=26, signal_period=9):
    """
    Standard MACD(fast, slow, signal):
        EMA_fast   = fast-period EMA of `series`
        EMA_slow   = slow-period EMA of `series`
        MACD       = EMA_fast - EMA_slow
        Signal     = signal-period EMA of MACD
        Histogram  = MACD - Signal

    `series` MUST already be sorted chronologically (oldest -> newest)
    for a SINGLE instrument. Every value is NaN until that stage of
    the calculation has enough history (min_periods == the relevant
    span), never fabricated.

    Returns a DataFrame aligned to `series.index` with columns
    EMA_12, EMA_26, MACD, MACD_Signal, MACD_Histogram (column names
    fixed regardless of the periods actually passed in, since 12/26/9
    is the only configuration this report uses).
    """
    s = pd.to_numeric(series, errors="coerce")
    ema_fast = s.ewm(span=fast_period, adjust=False, min_periods=fast_period).mean()
    ema_slow = s.ewm(span=slow_period, adjust=False, min_periods=slow_period).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal_period, adjust=False, min_periods=signal_period).mean()
    hist = macd_line - signal_line
    return pd.DataFrame(
        {
            "EMA_12": ema_fast,
            "EMA_26": ema_slow,
            "MACD": macd_line,
            "MACD_Signal": signal_line,
            "MACD_Histogram": hist,
        },
        index=series.index,
    )


def compute_macd_crossover(macd_line, signal_line):
    """
    Actual crossover detection using the PREVIOUS observation, per the
    "no look-ahead / don't just compare today's MACD vs Signal" rule:

        Bullish Crossover: prev MACD <= prev Signal AND MACD > Signal
        Bearish Crossover: prev MACD >= prev Signal AND MACD < Signal
        No Crossover:      otherwise

    None (not "No Crossover") wherever today's or yesterday's MACD/
    Signal aren't available yet -- a crossover can't be evaluated
    without both observations.
    """
    prev_macd = macd_line.shift(1)
    prev_signal = signal_line.shift(1)
    bullish = (prev_macd <= prev_signal) & (macd_line > signal_line)
    bearish = (prev_macd >= prev_signal) & (macd_line < signal_line)
    out = pd.Series(
        np.where(bullish, "Bullish Crossover", np.where(bearish, "Bearish Crossover", "No Crossover")),
        index=macd_line.index,
        dtype=object,
    )
    missing = macd_line.isna() | signal_line.isna() | prev_macd.isna() | prev_signal.isna()
    out[missing] = None
    return out


def rsi_status(rsi):
    """
    Descriptive RSI classification (a technical classification, NOT a
    trading recommendation):
        >=70            Overbought
        60 - 69.99      Strong
        40 - 59.99      Neutral
        30 - 39.99      Weak
        <=30            Oversold
    None when `rsi` is None/NaN (insufficient history).
    """
    if rsi is None or (isinstance(rsi, float) and np.isnan(rsi)):
        return None
    if rsi >= 70:
        return "Overbought"
    if rsi >= 60:
        return "Strong"
    if rsi >= 40:
        return "Neutral"
    if rsi >= 30:
        return "Weak"
    return "Oversold"


def macd_momentum_state(macd, signal):
    """
    Descriptive MACD momentum label -- deliberately never "Buy"/"Sell":
        MACD > Signal and MACD > 0  -> Bullish Momentum
        MACD < Signal and MACD < 0  -> Bearish Momentum
        MACD > Signal (otherwise)   -> Positive Momentum
        MACD < Signal (otherwise)   -> Negative Momentum
        else                        -> Mixed Momentum
    None when either input is None/NaN.
    """
    if (
        macd is None or signal is None
        or (isinstance(macd, float) and np.isnan(macd))
        or (isinstance(signal, float) and np.isnan(signal))
    ):
        return None
    if macd > signal and macd > 0:
        return "Bullish Momentum"
    if macd < signal and macd < 0:
        return "Bearish Momentum"
    if macd > signal:
        return "Positive Momentum"
    if macd < signal:
        return "Negative Momentum"
    return "Mixed Momentum"


def technical_momentum_state(rsi, macd, signal, prev_macd=None):
    """
    Part 15 combined RSI+MACD descriptive classification -- called
    "Technical Momentum State", never "Buy Signal"/"Sell Signal":
        RSI>50 & MACD>Signal & MACD>0        -> Strong Bullish Momentum
        RSI>=70 & MACD>Signal                -> Bullish but Potentially Extended
        RSI<50 & MACD<Signal & MACD<0        -> Bearish Momentum
        RSI<=30 & MACD>Previous MACD         -> Oversold with Improving Momentum
        otherwise                            -> Mixed
    None when RSI/MACD/Signal aren't available yet.
    """
    def _nan(v):
        return v is None or (isinstance(v, float) and np.isnan(v))

    if _nan(rsi) or _nan(macd) or _nan(signal):
        return None
    if rsi > 50 and macd > signal and macd > 0:
        return "Strong Bullish Momentum"
    if rsi >= 70 and macd > signal:
        return "Bullish but Potentially Extended"
    if rsi < 50 and macd < signal and macd < 0:
        return "Bearish Momentum"
    if rsi <= 30 and not _nan(prev_macd) and macd > prev_macd:
        return "Oversold with Improving Momentum"
    return "Mixed"


def compute_price_technical_indicators(series, period_rsi=14, fast=12, slow=26, signal=9):
    """
    Single reusable pipeline (Part 19): RSI(14) + MACD(12,26,9) +
    crossover + descriptive states for ONE chronologically-sorted
    price series (one instrument only -- NEPSE, one stock, or one
    sector). This is the one place the RSI/MACD math and the derived
    labels are implemented; NEPSE/stock/sector callers all go through
    this function so there is exactly one implementation to keep
    correct and no risk of the formulas drifting apart between levels.

    Returns a DataFrame aligned to `series.index` with:
      RSI_14, EMA_12, EMA_26, MACD, MACD_Signal, MACD_Histogram,
      MACD_Crossover, RSI_Status, MACD_Momentum, Technical_State
    """
    out = compute_macd(series, fast, slow, signal)
    out["RSI_14"] = compute_rsi(series, period_rsi)
    out["MACD_Crossover"] = compute_macd_crossover(out["MACD"], out["MACD_Signal"])

    conditions = [out["RSI_14"] >= 70, out["RSI_14"] >= 60, out["RSI_14"] >= 40, out["RSI_14"] >= 30]
    choices = ["Overbought", "Strong", "Neutral", "Weak"]
    rsi_status_vals = pd.Series(np.select(conditions, choices, default="Oversold"), index=out.index, dtype=object)
    out["RSI_Status"] = rsi_status_vals.where(out["RSI_14"].notna(), None)

    cond_bull = (out["MACD"] > out["MACD_Signal"]) & (out["MACD"] > 0)
    cond_bear = (out["MACD"] < out["MACD_Signal"]) & (out["MACD"] < 0)
    cond_pos = out["MACD"] > out["MACD_Signal"]
    cond_neg = out["MACD"] < out["MACD_Signal"]
    momentum_vals = pd.Series(
        np.select(
            [cond_bull, cond_bear, cond_pos, cond_neg],
            ["Bullish Momentum", "Bearish Momentum", "Positive Momentum", "Negative Momentum"],
            default="Mixed Momentum",
        ),
        index=out.index, dtype=object,
    )
    macd_na = out["MACD"].isna() | out["MACD_Signal"].isna()
    out["MACD_Momentum"] = momentum_vals.where(~macd_na, None)

    macd_prev = out["MACD"].shift(1)
    cond_strong_bull = (out["RSI_14"] > 50) & (out["MACD"] > out["MACD_Signal"]) & (out["MACD"] > 0)
    cond_bull_extended = (out["RSI_14"] >= 70) & (out["MACD"] > out["MACD_Signal"])
    cond_bearish = (out["RSI_14"] < 50) & (out["MACD"] < out["MACD_Signal"]) & (out["MACD"] < 0)
    cond_oversold_improving = (out["RSI_14"] <= 30) & (out["MACD"] > macd_prev)
    state_vals = pd.Series(
        np.select(
            [cond_strong_bull, cond_bull_extended, cond_bearish, cond_oversold_improving],
            ["Strong Bullish Momentum", "Bullish but Potentially Extended", "Bearish Momentum", "Oversold with Improving Momentum"],
            default="Mixed",
        ),
        index=out.index, dtype=object,
    )
    state_na = out["RSI_14"].isna() | out["MACD"].isna() | out["MACD_Signal"].isna()
    out["Technical_State"] = state_vals.where(~state_na, None)

    return out


# ============================================================
# 3. JSON-safety helpers
# ============================================================

def _safe_num(value):
    """Convert to a plain JSON-safe float, or None for NaN/invalid."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if f != f:  # NaN check without importing math
        return None
    return f


def _safe_str(value):
    """Convert a (possibly numpy/pandas) scalar to a plain JSON-safe
    str, or None for None/NaN."""
    if value is None:
        return None
    if isinstance(value, float) and value != value:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


def _series_json(vals, digits=None):
    """A pandas Series -> a JSON-safe list (numbers rounded, NaN -> None)."""
    if digits is None:
        return [_safe_num(v) for v in vals]
    return [None if (v is None or (isinstance(v, float) and v != v)) else round(float(v), digits) for v in vals]


def _instrument_payload(kind, key, label, dates, close, tech, sector=None):
    """Build one instrument's payload block: its full chronological
    Close/RSI/MACD series (for the charts) plus the latest scalar
    readings + descriptive labels (for the technical card). `tech` is
    the DataFrame compute_price_technical_indicators() returned for
    this instrument's Close series (same index as `dates`/`close`)."""
    last = tech.iloc[-1] if len(tech) else None
    return {
        "kind": kind,          # "index" | "stock" | "sector"
        "key": key,
        "label": label,
        "sector": sector,
        "dates": [d.strftime("%d %b %Y") for d in dates],
        "close": _series_json(close, 2),
        "rsi_14": _series_json(tech["RSI_14"], 2) if len(tech) else [],
        "macd": _series_json(tech["MACD"], 3) if len(tech) else [],
        "macd_signal": _series_json(tech["MACD_Signal"], 3) if len(tech) else [],
        "macd_histogram": _series_json(tech["MACD_Histogram"], 3) if len(tech) else [],
        "latest": {
            "close": _safe_num(close.iloc[-1]) if len(close) else None,
            "rsi_14": _safe_num(last["RSI_14"]) if last is not None else None,
            "rsi_status": _safe_str(last["RSI_Status"]) if last is not None else None,
            "ema_12": _safe_num(last["EMA_12"]) if last is not None else None,
            "ema_26": _safe_num(last["EMA_26"]) if last is not None else None,
            "macd": _safe_num(last["MACD"]) if last is not None else None,
            "macd_signal": _safe_num(last["MACD_Signal"]) if last is not None else None,
            "macd_histogram": _safe_num(last["MACD_Histogram"]) if last is not None else None,
            "macd_momentum": _safe_str(last["MACD_Momentum"]) if last is not None else None,
            "macd_crossover": _safe_str(last["MACD_Crossover"]) if last is not None else None,
            "technical_state": _safe_str(last["Technical_State"]) if last is not None else None,
        },
        "history_days": len(dates),
        "as_of": dates.iloc[-1].strftime("%d %b %Y") if len(dates) else None,
    }


# ============================================================
# 4. Data loading -- one function per CSV, each independent so a
#    problem with one source (e.g. a missing sector file) doesn't
#    block the other two.
# ============================================================

def load_nepse_instrument():
    """NEPSE (overall market) <- market_summary.csv, NEPSE_Close."""
    if not MARKET_SUMMARY_CSV.exists():
        return None, f"Market summary CSV not found: {MARKET_SUMMARY_CSV}"
    df = pd.read_csv(MARKET_SUMMARY_CSV)
    if "Date" not in df.columns or "NEPSE_Close" not in df.columns:
        return None, "market_summary.csv is missing 'Date' or 'NEPSE_Close'."
    df["Date"] = pd.to_datetime(df["Date"], format="mixed", errors="coerce")
    df = df.dropna(subset=["Date"])
    df["NEPSE_Close"] = pd.to_numeric(df["NEPSE_Close"], errors="coerce")
    df = df.sort_values("Date").drop_duplicates(subset=["Date"], keep="last").reset_index(drop=True)
    df = df.dropna(subset=["NEPSE_Close"])
    if df.empty:
        return None, "No usable NEPSE_Close rows found in market_summary.csv."
    tech = compute_price_technical_indicators(df["NEPSE_Close"])
    counts = df["NEPSE_Close"].notna().cumsum()
    tech.loc[(counts < MIN_HISTORY_FOR["rsi14"]).values, ["RSI_14", "RSI_Status"]] = None
    macd_cols = ["EMA_12", "EMA_26", "MACD", "MACD_Signal", "MACD_Histogram", "MACD_Crossover", "MACD_Momentum"]
    tech.loc[(counts < MIN_HISTORY_FOR["macd"]).values, macd_cols] = None
    payload = _instrument_payload("index", "NEPSE", "NEPSE (Overall Market)", df["Date"], df["NEPSE_Close"], tech)
    return payload, None


def load_stock_instruments():
    """Every stock <- historic_stock_data.csv, LTP as the Close-
    equivalent series (this dataset has no separate 'Close' column --
    'Close - LTP' is a stray unrelated metric, not a price field).
    Computed independently per Symbol: groupby(Symbol) -> sort by
    Date -> RSI(14)/MACD(12,26,9), never mixing symbols."""
    if not STOCK_CSV.exists():
        return {}, [], f"Historic stock CSV not found: {STOCK_CSV}"
    df = pd.read_csv(STOCK_CSV)
    needed = {"Date", "Symbol", "LTP"}
    if not needed.issubset(df.columns):
        return {}, [], f"historic_stock_data.csv is missing one of {sorted(needed)}."
    df["Date"] = pd.to_datetime(df["Date"], format="mixed", errors="coerce")
    df = df.dropna(subset=["Date", "Symbol"])
    df["LTP"] = pd.to_numeric(df["LTP"], errors="coerce")
    df["Symbol"] = df["Symbol"].astype(str).str.strip()
    sector_col = df["sector"].astype(str).str.strip() if "sector" in df.columns else None
    df = df.sort_values(["Symbol", "Date"]).drop_duplicates(subset=["Symbol", "Date"], keep="last")

    instruments = {}
    symbol_list = []
    for symbol, sub in df.groupby("Symbol", sort=True):
        sub = sub.sort_values("Date")
        close = sub["LTP"]
        if close.notna().sum() < 2:
            continue  # not even enough for a price series, let alone RSI/MACD
        tech = compute_price_technical_indicators(close)
        counts = close.notna().cumsum()
        tech.loc[(counts < MIN_HISTORY_FOR["rsi14"]).values, ["RSI_14", "RSI_Status"]] = None
        macd_cols = ["EMA_12", "EMA_26", "MACD", "MACD_Signal", "MACD_Histogram", "MACD_Crossover", "MACD_Momentum"]
        tech.loc[(counts < MIN_HISTORY_FOR["macd"]).values, macd_cols] = None
        sector_name = None
        if sector_col is not None:
            sec_vals = sector_col.loc[sub.index]
            sector_name = sec_vals.iloc[-1] if len(sec_vals) else None
        instruments[symbol] = _instrument_payload(
            "stock", symbol, symbol, sub["Date"], close, tech, sector=sector_name
        )
        symbol_list.append({"symbol": symbol, "sector": sector_name or ""})
    return instruments, symbol_list, None


def load_sector_instruments():
    """Every sector <- sector_data.csv, one '<sector>_Close' column
    per sector. Computed independently per sector -- never one RSI/
    MACD for the whole sector dataset combined."""
    if not SECTOR_CSV.exists():
        return {}, [], f"Sector CSV not found: {SECTOR_CSV}"
    df = pd.read_csv(SECTOR_CSV)
    if "Date" not in df.columns:
        return {}, [], "sector_data.csv is missing 'Date'."
    df["Date"] = pd.to_datetime(df["Date"], format="mixed", errors="coerce")
    df = df.dropna(subset=["Date"]).sort_values("Date").drop_duplicates(subset=["Date"], keep="last")

    sector_names = [c[:-len("_Close")] for c in df.columns if c.endswith("_Close")]
    instruments = {}
    sector_list = []
    for sector in sector_names:
        close = pd.to_numeric(df[f"{sector}_Close"], errors="coerce")
        valid_mask = close.notna()
        dates = df.loc[valid_mask, "Date"]
        close_series = close.loc[valid_mask]
        if len(close_series) < 2:
            continue
        tech = compute_price_technical_indicators(close_series)
        counts = close_series.notna().cumsum()
        tech.loc[(counts < MIN_HISTORY_FOR["rsi14"]).values, ["RSI_14", "RSI_Status"]] = None
        macd_cols = ["EMA_12", "EMA_26", "MACD", "MACD_Signal", "MACD_Histogram", "MACD_Crossover", "MACD_Momentum"]
        tech.loc[(counts < MIN_HISTORY_FOR["macd"]).values, macd_cols] = None
        label = sector.replace("_", " ").strip()
        instruments[sector] = _instrument_payload("sector", sector, label, dates, close_series, tech)
        sector_list.append({"sector": sector, "label": label})
    return instruments, sector_list, None


# ============================================================
# 5. Assemble the payload
# ============================================================

def build_payload():
    warnings = []

    nepse_instrument, err = load_nepse_instrument()
    if err:
        warnings.append(err)

    stock_instruments, symbol_list, err = load_stock_instruments()
    if err:
        warnings.append(err)

    sector_instruments, sector_list, err = load_sector_instruments()
    if err:
        warnings.append(err)

    instruments = {}
    if nepse_instrument:
        instruments["NEPSE"] = nepse_instrument
    for sym, inst in stock_instruments.items():
        instruments[f"STOCK:{sym}"] = inst
    for sec, inst in sector_instruments.items():
        instruments[f"SECTOR:{sec}"] = inst

    # Suggestion list for the single search box: NEPSE first, then
    # every stock symbol, then every sector -- one flat list so typing
    # a stock symbol or a sector name both work from the same field.
    suggestions = []
    if nepse_instrument:
        suggestions.append({"key": "NEPSE", "label": "NEPSE (Overall Market)", "kind": "index"})
    for s in symbol_list:
        suggestions.append({"key": f"STOCK:{s['symbol']}", "label": s["symbol"], "sub": s["sector"], "kind": "stock"})
    for s in sector_list:
        suggestions.append({"key": f"SECTOR:{s['sector']}", "label": s["label"], "sub": "Sector", "kind": "sector"})

    return {
        "meta": {
            "generated_at": pd.Timestamp.now().strftime("%d %b %Y, %I:%M %p"),
            "warnings": warnings,
        },
        "default_key": "NEPSE" if nepse_instrument else None,
        "instruments": instruments,
        "suggestions": suggestions,
    }


# ============================================================
# 6. Single-page HTML/CSS/JS -- ONE unified panel (search box +
#    technical card + charts), no report-style sections/navigation.
# ============================================================

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>NEPSE Technical Signal | Nepal Stock Exchange Live Report</title>
<meta name="description" content="RSI(14) and MACD(12,26,9) technical signal lookup for NEPSE, any stock, or any sector on the Nepal Stock Exchange.">
<meta name="robots" content="index, follow">
<script src="https://cdnjs.cloudflare.com/ajax/libs/plotly.js/2.29.1/plotly.min.js"></script>
<style>
:root{
  --bg:#F5F7FA; --surface:#FFFFFF; --surface-2:#F8FAFC; --border:#E2E8F0;
  --text:#16324F; --text-muted:#667085; --text-faint:#98A2B3;
  --accent:#16324F; --accent-2:#2C5580;
  --green:#198754; --green-bg:#EAF6EF; --red:#C0392B; --red-bg:#FBEDEA;
  --shadow:0 1px 2px rgba(16,24,40,.06),0 1px 3px rgba(16,24,40,.08);
  --radius:10px; --nav-h:60px; --grid:#E2E8F080;
}
[data-theme="dark"]{
  --bg:#0B1220; --surface:#111A2B; --surface-2:#0F1729; --border:#22304A;
  --text:#E7ECF3; --text-muted:#93A1B8; --text-faint:#647089;
  --accent:#5B9BD5; --accent-2:#7FB3E8;
  --green:#3DDC84; --green-bg:#0F2A1E; --red:#FF6B6B; --red-bg:#2C1414;
  --shadow:0 1px 2px rgba(0,0,0,.4); --grid:#22304A80;
}
*{box-sizing:border-box;}
html{scroll-behavior:smooth;}
body{
  margin:0; background:var(--bg); color:var(--text);
  font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
  font-size:14px; line-height:1.5; -webkit-font-smoothing:antialiased;
}
a{color:var(--accent-2);}
.container{max-width:1240px;margin:0 auto;padding:0 20px;}

/* ---------- Top bar / nav (same design as the main report) ---------- */
#topnav{
  position:sticky; top:0; z-index:100; background:var(--surface);
  border-bottom:1px solid var(--border); height:var(--nav-h);
}
#topnav .container{display:flex; align-items:center; justify-content:space-between; height:100%; gap:16px;}
.brand{font-weight:800; font-size:15px; letter-spacing:.02em; white-space:nowrap;}
.brand span{color:var(--text-muted); font-weight:500;}
#navlinks{display:flex; gap:2px;}
#navlinks a{
  white-space:nowrap; padding:8px 12px; border-radius:8px; font-size:12.5px; font-weight:600;
  color:var(--text-muted); text-decoration:none; transition:.15s;
}
#navlinks a:hover, #navlinks a.active{background:var(--surface-2); color:var(--accent);}
.navtools{display:flex; align-items:center; gap:8px;}
.icon-btn{
  border:1px solid var(--border); background:var(--surface-2); color:var(--text);
  width:34px; height:34px; border-radius:8px; display:flex; align-items:center; justify-content:center;
  cursor:pointer; font-size:15px;
}
.icon-btn:hover{border-color:var(--accent-2);}
#menuToggle{display:none;}
@media(max-width:860px){
  #navlinks{
    display:none; position:absolute; top:var(--nav-h); left:0; right:0; background:var(--surface);
    flex-direction:column; border-bottom:1px solid var(--border); padding:8px; max-height:70vh; overflow-y:auto;
  }
  #navlinks.open{display:flex;}
  #menuToggle{display:flex;}
  .brand span{display:none;}
}

/* ---------- Header (same design as the main report) ---------- */
header.report-header{
  background:linear-gradient(180deg,var(--surface) 0%, var(--bg) 100%);
  border-bottom:1px solid var(--border); padding:28px 0 20px;
}
.eyebrow{font-size:12px; font-weight:700; letter-spacing:.08em; color:var(--text-muted); text-transform:uppercase;}
h1.report-title{font-size:30px; margin:4px 0 2px; letter-spacing:-.02em;}
.report-sub{color:var(--text-muted); font-size:14px; margin-bottom:0;}

/* ---------- Technical Signal page content ---------- */
main.container{padding-top:24px; padding-bottom:60px;}
.ts-wrap{max-width:1100px; margin:0 auto;}
.warn-box{background:var(--red-bg); color:var(--red); border-radius:8px; padding:10px 14px; font-size:12.5px; margin-bottom:14px;}
.search-box{position:relative; margin-bottom:18px;}
.search-input{width:100%; padding:12px 14px; font-size:15px; border-radius:var(--radius); border:1px solid var(--border); background:var(--surface); color:var(--text); outline:none;}
.search-input:focus{border-color:var(--accent-2);}
.ac-dropdown{position:absolute; top:calc(100% + 4px); left:0; right:0; background:var(--surface); border:1px solid var(--border); border-radius:var(--radius); max-height:280px; overflow-y:auto; z-index:20; box-shadow:var(--shadow);}
.ac-item{display:flex; justify-content:space-between; align-items:center; padding:9px 14px; cursor:pointer; font-size:13.5px;}
.ac-item:hover, .ac-item.hi{background:var(--surface-2);}
.ac-item .ac-sub{color:var(--text-faint); font-size:11.5px;}
.ac-empty{padding:12px 14px; color:var(--text-faint); font-size:13px;}
.card{background:var(--surface); border:1px solid var(--border); border-radius:var(--radius); box-shadow:var(--shadow);}
.panel-head{display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:10px; padding:16px 18px; border-bottom:1px solid var(--border);}
.panel-head h2{margin:0; font-size:18px; color:var(--text);}
.panel-head .sub{font-size:12.5px; color:var(--text-muted); margin-top:2px;}
.kind-badge{display:inline-block; font-size:10.5px; font-weight:700; text-transform:uppercase; letter-spacing:.05em; padding:2px 9px; border-radius:999px; background:var(--surface-2); color:var(--text-muted); border:1px solid var(--border); margin-right:8px;}
.close-block{text-align:right;}
.close-val{font-size:22px; font-weight:800; color:var(--text);}
.close-note{font-size:11.5px; color:var(--text-faint);}
.tech-card{display:flex; flex-wrap:wrap;}
.tech-col{flex:1 1 220px; padding:14px 18px; border-right:1px solid var(--border);}
.tech-col:last-child{border-right:none;}
.tech-col h5{margin:0 0 10px; font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:.05em; color:var(--text-muted);}
.tech-row{display:flex; justify-content:space-between; padding:4px 0; font-size:13.5px;}
.tech-row span:first-child{color:var(--text-muted);}
.tech-row b{font-size:14.5px; color:var(--text);}
.tech-badge{display:inline-block; padding:2px 10px; border-radius:999px; font-weight:700; font-size:11.5px;}
.tech-badge.tone-pos{background:var(--green-bg); color:var(--green);}
.tech-badge.tone-neg{background:var(--red-bg); color:var(--red);}
.tech-badge.tone-neutral{background:var(--surface-2); color:var(--text-muted); border:1px solid var(--border);}
.na{color:var(--text-faint); font-size:12.5px;}
.tech-disclaimer{font-size:11px; color:var(--text-faint); padding:10px 18px; border-top:1px solid var(--border);}
.chart-section{padding:16px 18px; border-top:1px solid var(--border);}
.chart-section h4{margin:0 0 4px; font-size:13px; color:var(--text);}
.chart-section p{margin:0 0 8px; font-size:12px; color:var(--text-faint);}
.chart-box{width:100%;}
.empty-state{padding:40px 20px; text-align:center; color:var(--text-faint); font-size:14px;}
@media(max-width:640px){.tech-col{border-right:none; border-bottom:1px solid var(--border);} .tech-col:last-child{border-bottom:none;} .close-block{text-align:left;}}
@media print{
  .no-print{display:none!important;}
  body{background:#fff; color:#000;}
  #topnav{position:static;}
}
</style>
</head>
<body>

<nav id="topnav">
  <div class="container">
    <div class="brand">NEPSE MARKET SUMMARY <span>&middot; Daily Intelligence</span></div>
    <div id="navlinks" class="no-print">
      <a href="index.html">Summary</a>
      <a href="broker.html">Broker</a>
      <a href="tech_signal.html" class="active">Technical Signal</a>
    </div>
    <div class="navtools no-print">
      <button class="icon-btn" id="menuToggle" title="Menu">&#9776;</button>
      <button class="icon-btn" id="themeToggle" title="Toggle theme">&#9789;</button>
    </div>
  </div>
</nav>

<header class="report-header">
  <div class="container">
    <div class="eyebrow">NEPSE Market Summary</div>
    <h1 class="report-title">Technical Signal</h1>
    <div class="report-sub" id="metaLine"></div>
  </div>
</header>

<main class="container">
  <div class="ts-wrap">
    <div id="warnBox"></div>

    <div class="search-box">
      <input type="text" id="searchInput" class="search-input" placeholder="Enter a stock symbol or sector name (leave blank for NEPSE)&hellip;" autocomplete="off">
      <div class="ac-dropdown" id="acDropdown" hidden></div>
    </div>

    <div id="panelRoot"></div>
  </div>
</main>

<script type="application/json" id="report-data">__REPORT_DATA_JSON__</script>
<script>
__REPORT_JS__
</script>
</body>
</html>
"""

REPORT_JS = r"""
const DATA = JSON.parse(document.getElementById('report-data').textContent);

function fmtNum(v, d){ d = (d===undefined)?2:d; return (v===null||v===undefined||isNaN(v)) ? '\u2014' : Number(v).toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d}); }
function escapeHtml(s){ return String(s).replace(/[&<>"']/g, c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }

/* ---------------- theme (same pattern/localStorage key as the main report) ---------------- */
function currentTheme(){ return document.documentElement.getAttribute('data-theme') || 'dark'; }
function initTheme(){
  const saved = localStorage.getItem('nepse-theme');
  document.documentElement.setAttribute('data-theme', saved || 'dark');
  document.getElementById('themeToggle').addEventListener('click', ()=>{
    const cur = currentTheme()==='dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', cur);
    localStorage.setItem('nepse-theme', cur);
    renderPanel(currentKey); // redraw charts with the new theme's colors
  });
}

/* ---------------- mobile nav menu ---------------- */
function initNav(){
  const menuToggle = document.getElementById('menuToggle');
  const navlinks = document.getElementById('navlinks');
  menuToggle.addEventListener('click', ()=>navlinks.classList.toggle('open'));
}

/* ---------------- theme-aware chart colors (matches the CSS vars above) ---------------- */
function themeColors(){
  const dark = currentTheme() === 'dark';
  return dark
    ? {bg:'#111A2B', grid:'#22304A80', muted:'#93A1B8', text:'#E7ECF3', accent:'#5B9BD5', green:'#3DDC84', red:'#FF6B6B'}
    : {bg:'#FFFFFF', grid:'#E2E8F080', muted:'#667085', text:'#16324F', accent:'#2C5580', green:'#198754', red:'#C0392B'};
}
const PLOTLY_CONFIG = {responsive:true, displaylogo:false, displayModeBar:false, scrollZoom:false, doubleClick:false, showAxisDragHandles:false, showAxisRangeEntryBoxes:false};
function baseLayout(extra){
  const t = themeColors();
  return Object.assign({
    margin:{l:50,r:16,t:10,b:36},
    paper_bgcolor:'transparent', plot_bgcolor:'transparent',
    font:{color:t.muted, size:12}, showlegend:false,
    dragmode:false,
    xaxis:{gridcolor:t.grid, color:t.muted, zeroline:false, fixedrange:true},
    yaxis:{gridcolor:t.grid, color:t.muted, zeroline:false, fixedrange:true},
    hoverlabel:{bgcolor:t.bg, bordercolor:t.grid, font:{color:t.text}},
  }, extra||{});
}

function drawPriceChart(divId, dates, close){
  const t = themeColors();
  const trace = {
    x:dates, y:close, mode:'lines', type:'scatter', fill:'tozeroy',
    line:{color:t.accent, width:2}, fillcolor:t.accent+'14',
    hovertemplate:'%{x}<br>Close: %{y:,.2f}<extra></extra>', connectgaps:false,
  };
  const valid = close.filter(v=>v!==null && v!==undefined);
  const yMin = Math.min(...valid), yMax = Math.max(...valid);
  const pad = (yMax-yMin)*0.12 || yMax*0.02 || 1;
  Plotly.newPlot(divId, [trace], baseLayout({
    xaxis:{type:'category', gridcolor:t.grid, color:t.muted, tickangle:-45, automargin:true, nticks:8, fixedrange:true},
    yaxis:{gridcolor:t.grid, color:t.muted, range:[yMin-pad, yMax+pad], fixedrange:true},
  }), PLOTLY_CONFIG);
}

function drawRsiChart(divId, dates, rsiValues){
  const t = themeColors();
  const refLine = (y, color, dash) => ({
    x:[dates[0], dates[dates.length-1]], y:[y,y], mode:'lines', type:'scatter',
    line:{color:color, width:1, dash:dash||'dot'}, hoverinfo:'skip', showlegend:false,
  });
  const trace = {
    x:dates, y:rsiValues, mode:'lines', type:'scatter', name:'RSI(14)',
    line:{color:t.accent, width:2}, hovertemplate:'%{x}<br>RSI(14): %{y:.1f}<extra></extra>', connectgaps:false,
  };
  Plotly.newPlot(divId, [refLine(70,t.red), refLine(50,t.muted,'dash'), refLine(30,t.green), trace], baseLayout({
    xaxis:{type:'category', gridcolor:t.grid, color:t.muted, tickangle:-45, automargin:true, nticks:8, fixedrange:true},
    yaxis:{gridcolor:t.grid, color:t.muted, range:[0,100], fixedrange:true},
  }), PLOTLY_CONFIG);
}

function drawMacdChart(divId, dates, macdValues, signalValues, histValues){
  const t = themeColors();
  const histColors = histValues.map(v => (v===null||v===undefined) ? 'rgba(0,0,0,0)' : (v>=0 ? t.green : t.red));
  const histTrace = {x:dates, y:histValues, type:'bar', name:'Histogram', marker:{color:histColors}, hovertemplate:'%{x}<br>Histogram: %{y:.2f}<extra></extra>'};
  const macdTrace = {x:dates, y:macdValues, mode:'lines', type:'scatter', name:'MACD', line:{color:t.accent, width:2}, hovertemplate:'%{x}<br>MACD: %{y:.2f}<extra></extra>', connectgaps:false};
  const signalTrace = {x:dates, y:signalValues, mode:'lines', type:'scatter', name:'Signal', line:{color:t.muted, width:1.6, dash:'dash'}, hovertemplate:'%{x}<br>Signal: %{y:.2f}<extra></extra>', connectgaps:false};
  const zeroLine = {x:[dates[0], dates[dates.length-1]], y:[0,0], mode:'lines', type:'scatter', line:{color:t.muted, width:1}, hoverinfo:'skip', showlegend:false};
  Plotly.newPlot(divId, [histTrace, zeroLine, macdTrace, signalTrace], baseLayout({
    margin:{l:50,r:16,t:30,b:36},
    xaxis:{type:'category', gridcolor:t.grid, color:t.muted, tickangle:-45, automargin:true, nticks:8, fixedrange:true},
    yaxis:{gridcolor:t.grid, color:t.muted, fixedrange:true},
    showlegend:true, legend:{orientation:'h', y:1.2, font:{size:10,color:t.muted}},
    barmode:'relative',
  }), PLOTLY_CONFIG);
}

/* ---------------- the one unified technical panel ---------------- */
function techBadgeTone(label){
  if(!label) return 'neutral';
  const l = label.toLowerCase();
  if(l.includes('bullish') || l.includes('strong') || l.includes('positive') || l==='improving') return 'pos';
  if(l.includes('bearish') || l.includes('negative') || l.includes('weak') || l.includes('oversold')) return 'neg';
  return 'neutral';
}

function panelHtml(inst){
  const na = '<span class="na">N/A</span>';
  const badge = (label) => label ? `<span class="tech-badge tone-${techBadgeTone(label)}">${escapeHtml(label)}</span>` : na;
  const num = (v, d) => (v===null||v===undefined) ? na : `<b>${fmtNum(v, d===undefined?2:d)}</b>`;
  const L = inst.latest;
  const kindLabel = inst.kind === 'index' ? 'Index' : (inst.kind === 'sector' ? 'Sector' : 'Stock');
  const insufficientNote = (L.rsi_14===null && L.macd===null)
    ? `Insufficient historical data for ${escapeHtml(inst.label)} RSI/MACD yet (need ${inst.history_days} session${inst.history_days===1?'':'s'} on file so far).`
    : '';
  const histClass = (L.macd_histogram===null||L.macd_histogram===undefined) ? '' : (L.macd_histogram>=0?'tone-pos':'tone-neg');

  return `
    <div class="card">
      <div class="panel-head">
        <div>
          <span class="kind-badge">${kindLabel}</span>
          <h2 style="display:inline;">${escapeHtml(inst.label)}</h2>
          ${inst.sector ? `<div class="sub">${escapeHtml(inst.sector)}</div>` : ''}
          <div class="sub">As of ${escapeHtml(inst.as_of || '\u2014')} &middot; ${inst.history_days} session${inst.history_days===1?'':'s'} on file</div>
        </div>
        <div class="close-block">
          <div class="close-val">${fmtNum(L.close)}</div>
          <div class="close-note">Latest Close</div>
        </div>
      </div>

      <div class="tech-card">
        <div class="tech-col">
          <h5>RSI (14)</h5>
          <div class="tech-row"><span>RSI (14)</span>${num(L.rsi_14, 1)}</div>
          <div class="tech-row"><span>RSI Status</span>${badge(L.rsi_status)}</div>
        </div>
        <div class="tech-col">
          <h5>MACD (12, 26, 9)</h5>
          <div class="tech-row"><span>MACD</span>${num(L.macd)}</div>
          <div class="tech-row"><span>Signal</span>${num(L.macd_signal)}</div>
          <div class="tech-row"><span>Histogram</span>${(L.macd_histogram===null||L.macd_histogram===undefined)?na:`<b class="${histClass==='tone-pos'?'':''}" style="color:${histClass==='tone-pos'?'var(--green)':'var(--red)'};">${fmtNum(L.macd_histogram,2)}</b>`}</div>
        </div>
        <div class="tech-col">
          <h5>Momentum</h5>
          <div class="tech-row"><span>Momentum</span>${badge(L.macd_momentum)}</div>
          <div class="tech-row"><span>Crossover</span>${L.macd_crossover ? `<span class="tech-badge tone-${L.macd_crossover==='No Crossover'?'neutral':techBadgeTone(L.macd_crossover)}">${escapeHtml(L.macd_crossover)}</span>` : na}</div>
          ${L.technical_state ? `<div class="tech-row"><span>Technical State</span>${badge(L.technical_state)}</div>` : ''}
        </div>
      </div>
      <div class="tech-disclaimer">Descriptive technical classification only &mdash; not a trading recommendation.${insufficientNote?' '+insufficientNote:''}</div>

      <div class="chart-section">
        <h4>Price</h4>
        <p>Closing price, ${inst.history_days} session${inst.history_days===1?'':'s'} on file.</p>
        <div id="priceChart" class="chart-box" style="height:200px;"></div>
      </div>
      <div class="chart-section" style="border-top:1px solid var(--border);">
        <h4>RSI (14)</h4>
        <p>70 = overbought, 30 = oversold, 50 = midline.</p>
        <div id="rsiChart" class="chart-box" style="height:200px;"></div>
      </div>
      <div class="chart-section" style="border-top:1px solid var(--border);">
        <h4>MACD (12, 26, 9)</h4>
        <p>MACD line, signal line and histogram vs. the zero line.</p>
        <div id="macdChart" class="chart-box" style="height:200px;"></div>
      </div>
    </div>`;
}

let currentKey = DATA.default_key;

function renderPanel(key){
  currentKey = key;
  const root = document.getElementById('panelRoot');
  const inst = DATA.instruments[key];
  if(!inst){
    root.innerHTML = '<div class="card"><div class="empty-state">No data available for this selection.</div></div>';
    return;
  }
  root.innerHTML = panelHtml(inst);
  if(inst.dates && inst.dates.length){
    drawPriceChart('priceChart', inst.dates, inst.close);
    drawRsiChart('rsiChart', inst.dates, inst.rsi_14);
    drawMacdChart('macdChart', inst.dates, inst.macd, inst.macd_signal, inst.macd_histogram);
  }
}

/* ---------------- single search box with suggestions ---------------- */
function initSearch(){
  const input = document.getElementById('searchInput');
  const dropdown = document.getElementById('acDropdown');
  const all = DATA.suggestions || [];

  function closeDropdown(){ dropdown.hidden = true; dropdown.innerHTML = ''; }

  function matchesFor(q){
    if(!q) return all.slice(0, 10);
    const ql = q.toLowerCase();
    return all.filter(s => s.label.toLowerCase().includes(ql) || (s.sub||'').toLowerCase().includes(ql)).slice(0, 12);
  }

  function selectSuggestion(s){
    input.value = s.label;
    closeDropdown();
    renderPanel(s.key);
  }

  input.addEventListener('input', ()=>{
    const q = input.value.trim();
    if(!q){ closeDropdown(); renderPanel(DATA.default_key); return; }
    const matches = matchesFor(q);
    dropdown.hidden = false;
    dropdown.innerHTML = matches.length
      ? matches.map(s=>`<div class="ac-item" data-key="${escapeHtml(s.key)}"><span>${escapeHtml(s.label)}</span>${s.sub?`<span class="ac-sub">${escapeHtml(s.sub)}</span>`:''}</div>`).join('')
      : '<div class="ac-empty">No matching stock or sector</div>';
    // Exact single match -> update the panel live as the user types.
    const exact = all.find(s => s.label.toLowerCase() === q.toLowerCase());
    if(exact){ renderPanel(exact.key); }
  });

  dropdown.addEventListener('mousedown', e=>{
    const item = e.target.closest('.ac-item');
    if(!item) return;
    const key = item.getAttribute('data-key');
    const s = all.find(x=>x.key===key);
    if(s) selectSuggestion(s);
  });

  input.addEventListener('focus', ()=>{
    const q = input.value.trim();
    dropdown.hidden = false;
    const matches = matchesFor(q);
    dropdown.innerHTML = matches.length
      ? matches.map(s=>`<div class="ac-item" data-key="${escapeHtml(s.key)}"><span>${escapeHtml(s.label)}</span>${s.sub?`<span class="ac-sub">${escapeHtml(s.sub)}</span>`:''}</div>`).join('')
      : '<div class="ac-empty">No matching stock or sector</div>';
  });
  input.addEventListener('blur', ()=> setTimeout(closeDropdown, 120));
}

/* ---------------- boot ---------------- */
initTheme();
initNav();
document.getElementById('metaLine').textContent = 'Generated ' + DATA.meta.generated_at;
if(DATA.meta.warnings && DATA.meta.warnings.length){
  document.getElementById('warnBox').innerHTML = DATA.meta.warnings.map(w=>`<div class="warn-box">${escapeHtml(w)}</div>`).join('');
}
initSearch();
if(DATA.default_key){
  renderPanel(DATA.default_key);
} else {
  document.getElementById('panelRoot').innerHTML = '<div class="card"><div class="empty-state">No NEPSE data available. Search for a stock or sector above.</div></div>';
}
"""


def generate_html_report():
    """Build the single-page Technical Signal HTML and write it to
    OUTPUT_HTML."""
    payload = build_payload()
    payload_json = json.dumps(payload, allow_nan=False)

    html = HTML_TEMPLATE.replace("__REPORT_DATA_JSON__", payload_json)
    html = html.replace("__REPORT_JS__", REPORT_JS)

    OUTPUT_HTML.write_text(html, encoding="utf-8")

    if not OUTPUT_HTML.exists():
        raise RuntimeError(f"HTML generation finished but file was not created: {OUTPUT_HTML}")

    n_stocks = sum(1 for k in payload["instruments"] if k.startswith("STOCK:"))
    n_sectors = sum(1 for k in payload["instruments"] if k.startswith("SECTOR:"))
    print(f"Created: {OUTPUT_HTML.resolve()}")
    print(f"  NEPSE: {'ok' if payload['default_key'] else 'MISSING'} | Stocks: {n_stocks} | Sectors: {n_sectors}")
    if payload["meta"]["warnings"]:
        for w in payload["meta"]["warnings"]:
            print(f"  WARNING: {w}")


if __name__ == "__main__":
    generate_html_report()