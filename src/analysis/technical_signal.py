"""
NEPSE Technical Signal
Generates: reports/show/tech_signal.html

A single, UNIFIED technical-analysis lookup page -- not split into
report sections. One search box lets you enter a stock symbol or a
sector name; leaving it blank (or not finding a match) defaults to
NEPSE (the overall market). Whatever is selected, the SAME single
panel updates in place to show that instrument's RSI(14) and
MACD(12,26,9): current readings, descriptive status/momentum/
crossover, and the RSI/MACD history charts.

Output: a STATIC filename, reports/show/tech_signal.html (never
date-stamped, overwritten on every run). It is one of three sibling
pages in reports/show/ -- index.html (Market Summary), broker.html
(Broker Analysis) and tech_signal.html (Technical Analysis) -- that
share one sidebar shell, one theme key ("nepse-theme") and relative
links, but each stays independently executable (no page reads or
depends on another). See OUTPUT_HTML below.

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
from datetime import date, datetime, timedelta, timezone
import json
import math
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

OUTPUT_DIR = PROJECT_ROOT / "reports" / "show"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TODAY = date.today()

# Static filename (not date-stamped) so the sidebar link on every page
# (<a href="tech_signal.html">) always resolves to the latest run --
# same convention as index.html / broker.html. Every execution
# overwrites the previous file.
OUTPUT_HTML = OUTPUT_DIR / "tech_signal.html"


def nepal_now():
    """Current time in Nepal (Asia/Kathmandu, UTC+05:45). Falls back to
    a fixed UTC+5:45 offset if the tz database isn't available (e.g.
    Windows without the `tzdata` package) -- Nepal has no DST, so the
    fixed offset is exact."""
    try:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo("Asia/Kathmandu"))
    except Exception:
        return datetime.now(timezone(timedelta(hours=5, minutes=45)))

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
# 2B. Support & Resistance detection (merged from
#     support_resistance.py) -- Swing High/Low + price clustering +
#     a transparent 0-100 strength score. Deliberately NOT ML, so it
#     is fast enough to run for every NEPSE symbol in this same
#     daily pipeline. Reused identically for stocks, NEPSE, and each
#     sector (see load_nepse_instrument / load_stock_instruments /
#     load_sector_instruments below), by giving whatever single
#     price series is at hand a synthetic Date/Symbol/Close frame.
#
#     Schema note: this project's historic_stock_data.csv has no
#     separate Open/High/Low columns -- only LTP (see the comment on
#     load_stock_instruments below). _resolve_columns() below
#     accepts "LTP" as a Close alias and, when true Open/High/Low
#     aren't present, falls back to Open=High=Low=Close=that price
#     (flagged via `"ohlc_available": False` in the result). Swing
#     detection and zone stats still work in that case, just with
#     same-day-print touches instead of true intraday wicks.
# ============================================================

from dataclasses import dataclass as _sr_dataclass
from typing import Optional as _SROptional


@_sr_dataclass
class SRConfig:
    """All tunable Support/Resistance parameters in one place --
    nothing below is hard-coded inside the calculation functions."""

    lookback_days: int = 365          # calendar days of history to use
    swing_window: int = 2             # candles on each side for a swing point
    cluster_tolerance: float = 0.015  # ~1.5% price distance -> same zone
    max_support_levels: int = 3
    max_resistance_levels: int = 3
    min_touch_gap: int = 3            # trading days between independent touches
    reaction_window: int = 5          # trading days to measure the reaction over
    decay_factor: float = 90.0        # recency exponential decay constant (days)
    volume_lookback: int = 20         # rolling window for "recent average volume"
    require_volume_confirmation: bool = False  # breakout must also show volume > avg
    weight_touch: float = 0.30
    weight_reaction: float = 0.25
    weight_recency: float = 0.20
    weight_volume: float = 0.15
    weight_proximity: float = 0.10
    max_zone_distance_pct: float = 25.0  # ignore zones further than this from price


SR_DEFAULT_CONFIG = SRConfig()

_SR_COLUMN_ALIASES = {
    "date": ["Date"],
    "symbol": ["Symbol"],
    "open": ["Open"],
    "high": ["High"],
    "low": ["Low"],
    "close": ["Close", "LTP"],
    "volume": ["Vol", "Volume", "Qty", "Shares Traded", "Turnover"],
}


def _sr_resolve_columns(df):
    resolved = {}
    for key, aliases in _SR_COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in df.columns:
                resolved[key] = alias
                break
    return resolved


def _sr_prepare_symbol_frame(df, symbol, cols, lookback_days):
    """Slice one symbol out of the raw multi-symbol frame, parse
    dates, coerce numerics, drop invalid rows, and synthesize
    Open/High/Low/Close from a single price column when the real
    OHLC columns aren't present. Never mixes rows from other
    symbols. Returns (clean_df, ohlc_available)."""

    if "date" not in cols or "symbol" not in cols or "close" not in cols:
        raise ValueError(
            "Could not find Date/Symbol/Close(or LTP) columns in the "
            f"input data. Columns seen: {list(df.columns)}"
        )

    sub = df[df[cols["symbol"]].astype(str).str.strip() == str(symbol).strip()].copy()
    if sub.empty:
        return sub, False

    sub["_date"] = pd.to_datetime(sub[cols["date"]], format="mixed", errors="coerce")
    sub = sub.dropna(subset=["_date"])
    sub = sub.sort_values("_date").drop_duplicates(subset=["_date"], keep="last")

    sub["_close"] = pd.to_numeric(sub[cols["close"]], errors="coerce")

    ohlc_available = all(k in cols for k in ("open", "high", "low"))
    if ohlc_available:
        sub["_open"] = pd.to_numeric(sub[cols["open"]], errors="coerce")
        sub["_high"] = pd.to_numeric(sub[cols["high"]], errors="coerce")
        sub["_low"] = pd.to_numeric(sub[cols["low"]], errors="coerce")
        bad = sub["_high"].isna() | sub["_low"].isna() | (sub["_high"] < sub["_low"])
        sub.loc[bad, "_high"] = sub.loc[bad, ["_high", "_close"]].max(axis=1)
        sub.loc[bad, "_low"] = sub.loc[bad, ["_low", "_close"]].min(axis=1)
        sub["_high"] = sub["_high"].fillna(sub["_close"])
        sub["_low"] = sub["_low"].fillna(sub["_close"])
        sub["_open"] = sub["_open"].fillna(sub["_close"])
    else:
        sub["_open"] = sub["_close"]
        sub["_high"] = sub["_close"]
        sub["_low"] = sub["_close"]

    if "volume" in cols:
        sub["_volume"] = pd.to_numeric(sub[cols["volume"]], errors="coerce")
    else:
        sub["_volume"] = np.nan

    sub = sub.dropna(subset=["_close"])
    sub = sub[(sub["_close"] > 0)]

    if lookback_days and len(sub):
        cutoff = sub["_date"].max() - pd.Timedelta(days=lookback_days)
        windowed = sub[sub["_date"] >= cutoff]
        sub = windowed if len(windowed) >= 10 else sub

    sub = sub.reset_index(drop=True)
    return sub, ohlc_available


def detect_swing_points(high, low, window):
    """
    A candle is a swing high when its High is strictly greater than
    the High of the `window` candles before AND after it (and
    symmetrically for swing lows on Low). Confirming a swing at
    index i requires the `window` candles that come after it, so the
    most recent `window` candles can never be confirmed as swing
    points yet -- no look-ahead is used for the current-day signal.
    Implemented with `window` vectorized shift-and-compare passes
    (no per-row Python loop).
    """
    n = len(high)
    is_high = np.ones(n, dtype=bool)
    is_low = np.ones(n, dtype=bool)

    h = high.to_numpy(dtype=float)
    l = low.to_numpy(dtype=float)

    for k in range(1, window + 1):
        prev_h = np.concatenate([np.full(k, -np.inf), h[:-k]]) if k < n else np.full(n, -np.inf)
        next_h = np.concatenate([h[k:], np.full(k, -np.inf)]) if k < n else np.full(n, -np.inf)
        is_high &= (h > prev_h) & (h > next_h)

        prev_l = np.concatenate([np.full(k, np.inf), l[:-k]]) if k < n else np.full(n, np.inf)
        next_l = np.concatenate([l[k:], np.full(k, np.inf)]) if k < n else np.full(n, np.inf)
        is_low &= (l < prev_l) & (l < next_l)

    if window > 0:
        is_high[:window] = False
        is_high[max(n - window, 0):] = False
        is_low[:window] = False
        is_low[max(n - window, 0):] = False

    return pd.Series(is_high, index=high.index), pd.Series(is_low, index=low.index)


def cluster_prices(prices, tolerance):
    """
    Fast 1-D tolerance clustering: sort the prices, then start a new
    cluster whenever the gap to the running cluster reference price
    exceeds `tolerance` (relative, e.g. 0.015 = 1.5%). Gives
    DBSCAN-like variable-sized, density-based groups without
    scikit-learn or a predetermined cluster count (K-Means is
    deliberately avoided). Returns cluster ids aligned to `prices`.
    """
    order = np.argsort(prices)
    sorted_prices = prices[order]
    cluster_ids = np.zeros(len(prices), dtype=int)

    if len(prices) == 0:
        return cluster_ids

    current_id = 0
    cluster_ref = sorted_prices[0]
    cluster_ids[0] = current_id
    for i in range(1, len(sorted_prices)):
        gap = (sorted_prices[i] - cluster_ref) / cluster_ref if cluster_ref else np.inf
        if gap > tolerance:
            current_id += 1
            cluster_ref = sorted_prices[i]
        else:
            members = sorted_prices[:i][cluster_ids[:i] == current_id]
            cluster_ref = (members.sum() + sorted_prices[i]) / (len(members) + 1)
        cluster_ids[i] = current_id

    out = np.empty(len(prices), dtype=int)
    out[order] = cluster_ids
    return out


def _sr_count_touches_and_reactions(dates, high, low, close, volume, zone_low, zone_high, is_support, cfg):
    """Scan the full price history once for interactions with one
    zone: a support touch is `zone_low <= Low <= zone_high`, a
    resistance touch is `zone_low <= High <= zone_high`. Touches
    within `min_touch_gap` trading days of the previous counted
    touch collapse into one reaction rather than independent ones."""

    if is_support:
        hit = (low >= zone_low) & (low <= zone_high)
    else:
        hit = (high >= zone_low) & (high <= zone_high)

    hit_idx = np.where(hit.to_numpy())[0]
    if len(hit_idx) == 0:
        return {
            "touch_count": 0, "first_touch_date": None, "last_touch_date": None,
            "average_reaction": None, "average_volume": None, "recent_touch_idx": None,
        }

    kept = [hit_idx[0]]
    for idx in hit_idx[1:]:
        if idx - kept[-1] >= cfg.min_touch_gap:
            kept.append(idx)
    kept = np.array(kept)

    n = len(close)
    reactions, vols = [], []
    for idx in kept:
        touch_close = close.iloc[idx]
        fut_idx = min(idx + cfg.reaction_window, n - 1)
        if fut_idx > idx and pd.notna(touch_close) and touch_close:
            future_close = close.iloc[fut_idx]
            pct = (future_close - touch_close) / touch_close * 100.0
            reactions.append(pct if is_support else -pct)
        if pd.notna(volume.iloc[idx]):
            vols.append(volume.iloc[idx])

    return {
        "touch_count": int(len(kept)),
        "first_touch_date": dates.iloc[kept[0]],
        "last_touch_date": dates.iloc[kept[-1]],
        "average_reaction": float(np.mean(reactions)) if reactions else None,
        "average_volume": float(np.mean(vols)) if vols else None,
        "recent_touch_idx": int(kept[-1]),
    }


def _sr_minmax_norm(values):
    """Normalize to [0, 1]; a constant or empty series maps to 0.5
    (neutral) rather than an arbitrary 0 or a divide-by-zero."""
    arr = np.array([v for v in values if v is not None], dtype=float)
    if len(arr) == 0:
        return [0.5 for _ in values]
    lo, hi = arr.min(), arr.max()
    if hi - lo < 1e-12:
        return [0.5 for _ in values]
    return [0.5 if v is None else float((v - lo) / (hi - lo)) for v in values]


def calculate_support_resistance(
    df,
    symbol,
    lookback_days=SR_DEFAULT_CONFIG.lookback_days,
    swing_window=SR_DEFAULT_CONFIG.swing_window,
    cluster_tolerance=SR_DEFAULT_CONFIG.cluster_tolerance,
    max_support_levels=SR_DEFAULT_CONFIG.max_support_levels,
    max_resistance_levels=SR_DEFAULT_CONFIG.max_resistance_levels,
    config: _SROptional[SRConfig] = None,
) -> dict:
    """
    Detect support & resistance zones for one symbol from historical
    OHLC(V) data. `df` may contain many symbols -- only `symbol`'s
    rows are used, never mixed with others. Fails gracefully:
    insufficient history / no detected swings / missing volume all
    degrade the output (fewer zones, None fields, a "warnings"
    entry) instead of raising. See the module-level docstring above
    for the return shape.
    """
    cfg = config or SR_DEFAULT_CONFIG
    warnings_out = []

    empty_result = {
        "symbol": symbol, "current_price": None, "as_of": None, "history_days": 0,
        "ohlc_available": False, "support": [], "resistance": [],
        "nearest_support": None, "nearest_resistance": None,
        "distance_to_support_pct": None, "distance_to_resistance_pct": None,
        "potential_support_breakdown": False, "potential_resistance_breakout": False,
        "warnings": warnings_out,
    }

    if df is None or df.empty:
        warnings_out.append("Input dataframe is empty.")
        return empty_result

    cols = _sr_resolve_columns(df)
    try:
        sub, ohlc_available = _sr_prepare_symbol_frame(df, symbol, cols, lookback_days)
    except ValueError as exc:
        warnings_out.append(str(exc))
        return empty_result

    if sub.empty:
        warnings_out.append(f"No usable rows found for symbol '{symbol}'.")
        return empty_result

    if not ohlc_available:
        warnings_out.append(
            "Real Open/High/Low columns were not found; using the single "
            "available price field (LTP/Close) for High=Low=Close. Touch "
            "counts and zone widths are approximate."
        )

    min_rows = 2 * swing_window + 1
    if len(sub) < min_rows:
        warnings_out.append(
            f"Only {len(sub)} rows available (need >= {min_rows} for "
            f"swing_window={swing_window}); cannot detect swing points."
        )
        return {
            **empty_result,
            "current_price": float(sub["_close"].iloc[-1]),
            "as_of": sub["_date"].iloc[-1].strftime("%Y-%m-%d"),
            "history_days": len(sub),
            "ohlc_available": ohlc_available,
            "warnings": warnings_out,
        }

    dates = sub["_date"].reset_index(drop=True)
    high = sub["_high"].reset_index(drop=True)
    low = sub["_low"].reset_index(drop=True)
    close = sub["_close"].reset_index(drop=True)
    volume = sub["_volume"].reset_index(drop=True)

    current_price = float(close.iloc[-1])
    as_of = dates.iloc[-1]
    rolling_avg_volume = volume.rolling(cfg.volume_lookback, min_periods=1).mean()

    is_swing_high, is_swing_low = detect_swing_points(high, low, swing_window)

    if not is_swing_high.any():
        warnings_out.append("No swing highs detected in this window.")
    if not is_swing_low.any():
        warnings_out.append("No swing lows detected in this window.")

    def _build_zones(swing_mask, price_col, is_support, max_levels):
        idx = np.where(swing_mask.to_numpy())[0]
        if len(idx) == 0:
            return []

        prices = price_col.to_numpy()[idx]
        cluster_ids = cluster_prices(prices, cfg.cluster_tolerance)

        zones = []
        for cid in np.unique(cluster_ids):
            members_prices = prices[cluster_ids == cid]
            zone_low = float(members_prices.min())
            zone_high = float(members_prices.max())
            zone_mid = float(members_prices.mean())

            stats = _sr_count_touches_and_reactions(
                dates, high, low, close, volume, zone_low, zone_high, is_support, cfg
            )
            if stats["touch_count"] == 0:
                continue

            days_since_last = (as_of - stats["last_touch_date"]).days
            recency_weight = float(np.exp(-max(days_since_last, 0) / cfg.decay_factor))

            vol_ratio = None
            if stats["average_volume"] is not None and stats["recent_touch_idx"] is not None:
                recent_avg = rolling_avg_volume.iloc[stats["recent_touch_idx"]]
                if pd.notna(recent_avg) and recent_avg > 0:
                    vol_ratio = stats["average_volume"] / recent_avg

            distance_pct = abs(current_price - zone_mid) / current_price * 100.0 if current_price else None

            zones.append({
                "zone_low": zone_low, "zone_high": zone_high, "zone_mid": zone_mid,
                "touch_count": stats["touch_count"],
                "first_touch_date": stats["first_touch_date"],
                "last_touch_date": stats["last_touch_date"],
                "average_reaction": stats["average_reaction"],
                "average_volume": stats["average_volume"],
                "volume_ratio": vol_ratio,
                "recency_weight": recency_weight,
                "distance_pct": distance_pct,
            })

        if not zones:
            return []

        # Reclassify by the CURRENT price rather than by origin alone:
        # a former resistance the price has since broken above
        # behaves as support going forward, and vice versa.
        final_zones = []
        for z in zones:
            below_price = z["zone_mid"] <= current_price
            if is_support and not below_price:
                continue
            if (not is_support) and below_price:
                continue
            if z["distance_pct"] is not None and z["distance_pct"] > cfg.max_zone_distance_pct:
                continue
            final_zones.append(z)

        if not final_zones:
            return []

        touch_scores = _sr_minmax_norm([z["touch_count"] for z in final_zones])
        reaction_scores = _sr_minmax_norm([z["average_reaction"] for z in final_zones])
        recency_scores = _sr_minmax_norm([z["recency_weight"] for z in final_zones])
        volume_scores = _sr_minmax_norm([z["volume_ratio"] for z in final_zones])
        proximity_raw = [-z["distance_pct"] if z["distance_pct"] is not None else None for z in final_zones]
        proximity_scores = _sr_minmax_norm(proximity_raw)

        for z, t, r, rc, v, p in zip(
            final_zones, touch_scores, reaction_scores, recency_scores, volume_scores, proximity_scores
        ):
            score = (
                t * cfg.weight_touch + r * cfg.weight_reaction + rc * cfg.weight_recency
                + v * cfg.weight_volume + p * cfg.weight_proximity
            ) * 100.0
            z["strength_score"] = round(float(score), 1)

        final_zones.sort(key=lambda z: z["strength_score"], reverse=True)
        return final_zones[:max_levels]

    support_zones = _build_zones(is_swing_low, low, is_support=True, max_levels=max_support_levels)
    resistance_zones = _build_zones(is_swing_high, high, is_support=False, max_levels=max_resistance_levels)

    def _fmt(z):
        return {
            "low": round(z["zone_low"], 2), "high": round(z["zone_high"], 2), "mid": round(z["zone_mid"], 2),
            "touches": z["touch_count"],
            "first_touch_date": z["first_touch_date"].strftime("%Y-%m-%d") if z["first_touch_date"] is not None else None,
            "last_touch_date": z["last_touch_date"].strftime("%Y-%m-%d") if z["last_touch_date"] is not None else None,
            "average_reaction_pct": round(z["average_reaction"], 2) if z["average_reaction"] is not None else None,
            "average_volume": round(z["average_volume"], 0) if z["average_volume"] is not None else None,
            "volume_ratio": round(float(z["volume_ratio"]), 2) if z["volume_ratio"] is not None else None,
            "strength_score": z["strength_score"],
            "distance_pct": round(z["distance_pct"], 2) if z["distance_pct"] is not None else None,
        }

    support_out = [_fmt(z) for z in support_zones]
    resistance_out = [_fmt(z) for z in resistance_zones]

    nearest_support = min(support_out, key=lambda z: z["distance_pct"] if z["distance_pct"] is not None else np.inf) if support_out else None
    nearest_resistance = min(resistance_out, key=lambda z: z["distance_pct"] if z["distance_pct"] is not None else np.inf) if resistance_out else None

    potential_resistance_breakout = False
    potential_support_breakdown = False
    if nearest_resistance is not None:
        broke_high = current_price > nearest_resistance["high"]
        if cfg.require_volume_confirmation:
            recent_vol, avg_vol = volume.iloc[-1], rolling_avg_volume.iloc[-1]
            vol_ok = pd.notna(recent_vol) and pd.notna(avg_vol) and recent_vol > avg_vol
            potential_resistance_breakout = bool(broke_high and vol_ok)
        else:
            potential_resistance_breakout = bool(broke_high)
    if nearest_support is not None:
        broke_low = current_price < nearest_support["low"]
        if cfg.require_volume_confirmation:
            recent_vol, avg_vol = volume.iloc[-1], rolling_avg_volume.iloc[-1]
            vol_ok = pd.notna(recent_vol) and pd.notna(avg_vol) and recent_vol > avg_vol
            potential_support_breakdown = bool(broke_low and vol_ok)
        else:
            potential_support_breakdown = bool(broke_low)

    return {
        "symbol": symbol,
        "current_price": round(current_price, 2),
        "as_of": as_of.strftime("%Y-%m-%d"),
        "history_days": len(sub),
        "ohlc_available": ohlc_available,
        "support": support_out,
        "resistance": resistance_out,
        "nearest_support": nearest_support["mid"] if nearest_support else None,
        "nearest_resistance": nearest_resistance["mid"] if nearest_resistance else None,
        "distance_to_support_pct": nearest_support["distance_pct"] if nearest_support else None,
        "distance_to_resistance_pct": nearest_resistance["distance_pct"] if nearest_resistance else None,
        "potential_support_breakdown": potential_support_breakdown,
        "potential_resistance_breakout": potential_resistance_breakout,
        "warnings": warnings_out,
    }


def calculate_support_resistance_batch(df, symbols=None, **kwargs) -> dict:
    """Run `calculate_support_resistance` for many symbols against a
    single already-loaded DataFrame (load the CSV once, compute once
    -- same performance discipline as load_stock_instruments below).
    A single symbol failing never aborts the batch."""
    cols = _sr_resolve_columns(df)
    if "symbol" not in cols:
        raise ValueError(f"No Symbol column found. Columns seen: {list(df.columns)}")

    if symbols is None:
        symbols = sorted(df[cols["symbol"]].astype(str).str.strip().unique())

    results = {}
    for sym in symbols:
        try:
            results[sym] = calculate_support_resistance(df, sym, **kwargs)
        except Exception as exc:
            results[sym] = {
                "symbol": sym, "current_price": None, "support": [], "resistance": [],
                "warnings": [f"Failed to compute: {exc}"],
            }
    return results


def _sr_for_single_series(dates, close, label, config: _SROptional[SRConfig] = None) -> dict:
    """Run Support/Resistance for ONE already-isolated chronological
    price series (used for NEPSE and for each sector, which have no
    Symbol column of their own) by wrapping it in a synthetic
    Date/Symbol/Close frame and reusing calculate_support_resistance
    -- same math, same code path as the per-stock case."""
    tmp = pd.DataFrame({"Date": dates.values, "Symbol": label, "Close": close.values})
    return calculate_support_resistance(tmp, label, config=config)


# ============================================================
# 2b. Fibonacci Retracement -- an ADDITIONAL analytical component
#     layered on top of the Support/Resistance module above. Reuses
#     the SAME swing-point detection (detect_swing_points), the SAME
#     historical window (_sr_prepare_symbol_frame / lookback_days),
#     and the SAME column resolution (_sr_resolve_columns) as
#     Support/Resistance, so both are always reading the same market
#     structure -- but this section never calls or mutates
#     calculate_support_resistance() itself; that function and its
#     output are left exactly as they were. Deliberately simple
#     arithmetic (no ML), so it stays cheap enough to run for every
#     NEPSE symbol in the same daily pipeline.
# ============================================================

# The 5 standard retracement ratios shown in the dedicated Fibonacci
# table, plus the 0%/100% anchors (== the swing extremes themselves)
# kept in the raw "levels" list for completeness/API transparency.
FIB_CORE_RATIOS = [0.236, 0.382, 0.500, 0.618, 0.786]
FIB_ALL_RATIOS = [0.0] + FIB_CORE_RATIOS + [1.0]

# "At/near current price" tolerance -- a Fib level within this
# relative distance of the current price is classified as At/Near
# rather than strictly Above or Below. ~1%, configurable.
FIB_NEAR_TOLERANCE = 0.01

# "Falls inside or very close to" an S/R zone, for confluence
# detection -- reuses the S/R module's own cluster_tolerance so
# "close" means the same relative distance in both places.
FIB_SR_CONFLUENCE_TOLERANCE = SR_DEFAULT_CONFIG.cluster_tolerance


def _fib_select_swing_pair(high, low, is_swing_high, is_swing_low):
    """
    Pick the swing-high/swing-low pair that defines the most recent
    significant price move, using ONLY confirmed swing points from
    the same detect_swing_points() Support/Resistance uses -- never
    the raw absolute min/max of the window.

    Method: starting from the most recently confirmed swing point as
    the candidate end of the move, walk backward through confirmed
    swing points of the OPPOSITE type for a candidate start, and take
    the first (i.e. most recent) pairing where the resulting swing
    high price is actually above the swing low price. A strongly
    trending, noisy series can have an immediately-preceding opposite
    swing that doesn't form a real leg (e.g. an early local "high"
    that's still below a later local "low"); rather than accept a
    degenerate pair or fall back to the window's raw min/max, this
    keeps searching further back -- across earlier candidate ends too
    -- until it finds a genuine alternating high<->low leg.

    Returns (low_idx, high_idx, trend) -- trend is "Upward" for a
    Low -> High move or "Downward" for a High -> Low move -- or None
    if no valid confirmed-swing pair exists at all.
    """
    highs = [(i, "high") for i in np.where(is_swing_high.to_numpy())[0]]
    lows = [(i, "low") for i in np.where(is_swing_low.to_numpy())[0]]
    points = sorted(highs + lows, key=lambda p: p[0])
    if len(points) < 2:
        return None

    for end_pos in range(len(points) - 1, 0, -1):
        end_idx, end_type = points[end_pos]
        for start_pos in range(end_pos - 1, -1, -1):
            start_idx, start_type = points[start_pos]
            if start_type == end_type:
                continue
            if start_type == "low" and end_type == "high":
                lo_idx, hi_idx, trend = start_idx, end_idx, "Upward"
            else:
                lo_idx, hi_idx, trend = end_idx, start_idx, "Downward"
            if float(high.iloc[hi_idx]) > float(low.iloc[lo_idx]):
                return lo_idx, hi_idx, trend
    return None


def _fib_relation(level_price, current_price, tolerance):
    if level_price is None or not current_price:
        return None
    diff_pct = (level_price - current_price) / current_price
    if abs(diff_pct) <= tolerance:
        return "At/Near"
    return "Above" if diff_pct > 0 else "Below"


def _fib_sr_confluence(level_price, sr_result, tolerance):
    """Compare one Fibonacci price against the Support/Resistance
    zones already computed for this same instrument (read-only --
    never recomputed here). "Inside or very close to" a zone means
    within that zone's [low, high] range, widened by `tolerance` on
    each side."""
    if not sr_result or level_price is None:
        return "No"
    for zone in (sr_result.get("support") or []):
        lo, hi = zone["low"], zone["high"]
        pad = max(hi - lo, hi * tolerance, 1e-9)
        if (lo - pad) <= level_price <= (hi + pad):
            return "Support"
    for zone in (sr_result.get("resistance") or []):
        lo, hi = zone["low"], zone["high"]
        pad = max(hi - lo, hi * tolerance, 1e-9)
        if (lo - pad) <= level_price <= (hi + pad):
            return "Resistance"
    return "No"


def calculate_fibonacci_retracement(
    df,
    symbol,
    sr_result=None,
    lookback_days=SR_DEFAULT_CONFIG.lookback_days,
    swing_window=SR_DEFAULT_CONFIG.swing_window,
    near_tolerance=FIB_NEAR_TOLERANCE,
    confluence_tolerance=FIB_SR_CONFLUENCE_TOLERANCE,
) -> dict:
    """
    Fibonacci retracement for one symbol, built on the SAME swing
    detection and SAME historical window as
    calculate_support_resistance() above (same lookback_days, same
    swing_window, same column resolution) so the two stay
    consistent -- but this function does not call or modify
    calculate_support_resistance(); `sr_result` (its already-computed
    output, if available) is only READ here, for the confluence
    check.

    Fails gracefully exactly like Support/Resistance: insufficient
    history / no confirmed swing pair / a degenerate swing all
    degrade the output (empty levels list, None fields, a
    "warnings" entry) instead of raising.
    """
    warnings_out = []
    empty_result = {
        "symbol": symbol, "current_price": None, "as_of": None,
        "swing_high": None, "swing_low": None,
        "swing_high_date": None, "swing_low_date": None,
        "trend": None, "levels": [],
        "nearest_fib_price": None, "nearest_fib_pct": None,
        "nearest_distance_pct": None, "nearest_confluence": None,
        "ohlc_available": False, "warnings": warnings_out,
    }

    if df is None or df.empty:
        warnings_out.append("Input dataframe is empty.")
        return empty_result

    cols = _sr_resolve_columns(df)
    try:
        sub, ohlc_available = _sr_prepare_symbol_frame(df, symbol, cols, lookback_days)
    except ValueError as exc:
        warnings_out.append(str(exc))
        return empty_result

    if sub.empty:
        warnings_out.append(f"No usable rows found for symbol '{symbol}'.")
        return empty_result

    if not ohlc_available:
        warnings_out.append(
            "Real Open/High/Low columns were not found; swing detection "
            "and Fibonacci levels use the single available price field "
            "(LTP/Close) for High=Low=Close, same as Support/Resistance."
        )

    min_rows = 2 * swing_window + 1
    if len(sub) < min_rows:
        warnings_out.append(
            f"Only {len(sub)} rows available (need >= {min_rows} for "
            f"swing_window={swing_window}); cannot detect swing points."
        )
        return {
            **empty_result,
            "current_price": float(sub["_close"].iloc[-1]),
            "as_of": sub["_date"].iloc[-1].strftime("%Y-%m-%d"),
            "ohlc_available": ohlc_available,
            "warnings": warnings_out,
        }

    dates = sub["_date"].reset_index(drop=True)
    high = sub["_high"].reset_index(drop=True)
    low = sub["_low"].reset_index(drop=True)
    close = sub["_close"].reset_index(drop=True)
    current_price = float(close.iloc[-1])
    as_of = dates.iloc[-1]

    # Same swing-point detection used by Support/Resistance (never
    # re-implemented) -- a "swing high"/"swing low" here means
    # exactly what it means in the S/R module.
    is_swing_high, is_swing_low = detect_swing_points(high, low, swing_window)

    pair = _fib_select_swing_pair(high, low, is_swing_high, is_swing_low)
    if pair is None:
        warnings_out.append(
            "No confirmed swing-high/swing-low pair found in this window "
            "(need at least one of each, in alternating order); "
            "Fibonacci levels require a real swing, not the window's "
            "absolute high/low."
        )
        return {
            **empty_result,
            "current_price": round(current_price, 2),
            "as_of": as_of.strftime("%Y-%m-%d"),
            "ohlc_available": ohlc_available,
            "warnings": warnings_out,
        }

    low_idx, high_idx, trend = pair
    swing_low_price = float(low.iloc[low_idx])
    swing_high_price = float(high.iloc[high_idx])
    swing_low_date = dates.iloc[low_idx]
    swing_high_date = dates.iloc[high_idx]

    if swing_high_price <= swing_low_price:
        warnings_out.append("Selected swing high is not above the swing low; skipping Fibonacci levels.")
        return {
            **empty_result,
            "current_price": round(current_price, 2),
            "as_of": as_of.strftime("%Y-%m-%d"),
            "ohlc_available": ohlc_available,
            "warnings": warnings_out,
        }

    price_range = swing_high_price - swing_low_price

    levels = []
    for ratio in FIB_ALL_RATIOS:
        if trend == "Upward":
            # Low -> High move: levels measured DOWN from the high
            # (0% = the high itself, 100% = fully back to the low).
            level_price = swing_high_price - price_range * ratio
        else:
            # High -> Low move: levels measured UP from the low
            # (0% = the low itself, 100% = fully back up to the high).
            level_price = swing_low_price + price_range * ratio

        distance_pct = (abs(current_price - level_price) / current_price * 100.0) if current_price else None
        levels.append({
            "level": f"{ratio * 100:.1f}%",
            "price": round(level_price, 2),
            "distance_pct": round(distance_pct, 2) if distance_pct is not None else None,
            "relation": _fib_relation(level_price, current_price, near_tolerance),
            "confluence": _fib_sr_confluence(level_price, sr_result, confluence_tolerance),
        })

    # "Nearest Fibonacci Level" (section 9) is picked from the 5 core
    # retracement ratios only -- the 0%/100% anchors are just the
    # swing extremes themselves, already reported separately.
    core_levels = [lv for lv in levels if lv["level"] not in ("0.0%", "100.0%")]
    nearest = (
        min(core_levels, key=lambda lv: lv["distance_pct"] if lv["distance_pct"] is not None else np.inf)
        if core_levels else None
    )

    return {
        "symbol": symbol,
        "current_price": round(current_price, 2),
        "as_of": as_of.strftime("%Y-%m-%d"),
        "swing_high": round(swing_high_price, 2),
        "swing_low": round(swing_low_price, 2),
        "swing_high_date": swing_high_date.strftime("%Y-%m-%d"),
        "swing_low_date": swing_low_date.strftime("%Y-%m-%d"),
        "trend": trend,
        "levels": levels,
        "nearest_fib_price": nearest["price"] if nearest else None,
        "nearest_fib_pct": nearest["level"] if nearest else None,
        "nearest_distance_pct": nearest["distance_pct"] if nearest else None,
        "nearest_confluence": nearest["confluence"] if nearest else None,
        "ohlc_available": ohlc_available,
        "warnings": warnings_out,
    }


def calculate_fibonacci_batch(df, sr_by_symbol=None, symbols=None, **kwargs) -> dict:
    """Run calculate_fibonacci_retracement() for many symbols against
    a single already-loaded DataFrame, mirroring
    calculate_support_resistance_batch()'s one-CSV-load discipline.
    A single symbol failing never aborts the batch."""
    cols = _sr_resolve_columns(df)
    if "symbol" not in cols:
        raise ValueError(f"No Symbol column found. Columns seen: {list(df.columns)}")

    if symbols is None:
        symbols = sorted(df[cols["symbol"]].astype(str).str.strip().unique())

    sr_by_symbol = sr_by_symbol or {}
    results = {}
    for sym in symbols:
        try:
            results[sym] = calculate_fibonacci_retracement(df, sym, sr_result=sr_by_symbol.get(sym), **kwargs)
        except Exception as exc:
            results[sym] = {
                "symbol": sym, "current_price": None, "levels": [],
                "warnings": [f"Failed to compute: {exc}"],
            }
    return results


def _fib_for_single_series(dates, close, label, sr_result=None) -> dict:
    """Run Fibonacci retracement for ONE already-isolated chronological
    price series (used for NEPSE and for each sector, which have no
    Symbol column of their own), mirroring _sr_for_single_series --
    same synthetic Date/Symbol/Close frame, same code path (and same
    High=Low=Close fallback) as the per-stock case."""
    tmp = pd.DataFrame({"Date": dates.values, "Symbol": label, "Close": close.values})
    return calculate_fibonacci_retracement(tmp, label, sr_result=sr_result)


# ============================================================
# 2c. Extended metrics -- day/period change, period high/low, moving
#     averages, volume context, and a rule-based composite verdict.
#     Purely ADDITIVE: reuses the same chronological Close (and,
#     where resolvable, Volume) series already loaded for RSI/MACD,
#     the SAME lookback window convention S/R & Fibonacci use, and
#     the same graceful-degradation pattern (None / empty / a
#     "warnings" entry instead of raising or fabricating a value).
#     Never touches RSI/MACD/S-R/Fibonacci themselves.
# ============================================================

EXTENDED_LOOKBACK_DAYS = SR_DEFAULT_CONFIG.lookback_days  # same window as S/R & Fibonacci
MA_WINDOWS = (20, 50, 200)
EXT_VOLUME_LOOKBACK = SR_DEFAULT_CONFIG.volume_lookback  # same rolling window S/R uses for relative volume


def _resolve_volume_series(df):
    """Resolve a Volume/Vol/Qty column using the SAME alias list
    _sr_resolve_columns() already uses, so 'volume context' only
    ever appears where the exact same column S/R relies on for its
    own volume confirmation was actually found. Returns a numeric
    Series or None."""
    if df is None or df.empty:
        return None
    cols = _sr_resolve_columns(df)
    vol_col = cols.get("volume")
    if not vol_col:
        return None
    return pd.to_numeric(df[vol_col], errors="coerce")


def _pct_change_over(close, sessions):
    """% change from `sessions` trading sessions ago to the latest
    close, or None if there isn't enough history yet."""
    if len(close) <= sessions:
        return None
    prev = close.iloc[-1 - sessions]
    last = close.iloc[-1]
    if pd.isna(prev) or pd.isna(last) or not prev:
        return None
    return float((last - prev) / prev * 100.0)


def calculate_extended_metrics(dates, close, volume=None, lookback_days=EXTENDED_LOOKBACK_DAYS):
    """
    Day change, 1W/1M period change, period high/low (over the same
    lookback window S/R & Fibonacci already use) with %-from-high/
    %-from-low, SMA20/50/200 with a Price-vs-MA status and a recent
    Golden/Death Cross flag, and volume context (relative volume,
    only when a `volume` series was resolved). Every field degrades
    to None (never fabricated) when there isn't enough history yet,
    the exact same pattern calculate_support_resistance() and
    calculate_fibonacci_retracement() already use.
    """
    warnings_out = []
    close = pd.to_numeric(close, errors="coerce").reset_index(drop=True)
    dates = pd.to_datetime(pd.Series(dates).reset_index(drop=True))
    n = len(close)

    out = {
        "day_change": {"abs": None, "pct": None},
        "period_change": {"1W": None, "1M": None},
        "period_range": {"high": None, "low": None, "pct_from_high": None, "pct_from_low": None, "window_days": 0},
        "moving_averages": {},
        "golden_cross": None,
        "death_cross": None,
        "volume": None,
        "warnings": warnings_out,
    }
    if n == 0 or close.notna().sum() == 0:
        warnings_out.append("No Close data available for extended metrics.")
        return out

    last_close = close.iloc[-1]

    # ---- day change ----
    if n >= 2 and pd.notna(close.iloc[-2]) and pd.notna(last_close):
        prev_close = close.iloc[-2]
        out["day_change"]["abs"] = round(float(last_close - prev_close), 2)
        out["day_change"]["pct"] = round(float((last_close - prev_close) / prev_close * 100.0), 2) if prev_close else None

    # ---- period change (1W ~ 5 trading sessions, 1M ~ 22) ----
    for label, sessions in (("1W", 5), ("1M", 22)):
        pct = _pct_change_over(close, sessions)
        out["period_change"][label] = round(pct, 2) if pct is not None else None

    # ---- period high/low over the same lookback window S/R & Fibonacci use ----
    if lookback_days and n:
        cutoff = dates.iloc[-1] - pd.Timedelta(days=lookback_days)
        windowed_mask = dates >= cutoff
        window_close = close[windowed_mask] if windowed_mask.sum() >= 10 else close
    else:
        window_close = close
    window_close_valid = window_close.dropna()
    if len(window_close_valid) and pd.notna(last_close):
        p_high = float(window_close_valid.max())
        p_low = float(window_close_valid.min())
        out["period_range"]["high"] = round(p_high, 2)
        out["period_range"]["low"] = round(p_low, 2)
        out["period_range"]["window_days"] = int(len(window_close_valid))
        out["period_range"]["pct_from_high"] = round(float((last_close - p_high) / p_high * 100.0), 2) if p_high else None
        out["period_range"]["pct_from_low"] = round(float((last_close - p_low) / p_low * 100.0), 2) if p_low else None

    # ---- moving averages (SMA, consistent with MACD's own EMA-based math being kept separate) ----
    sma = {}
    for w in MA_WINDOWS:
        sma[w] = close.rolling(w, min_periods=w).mean()
        cur = sma[w].iloc[-1]
        if pd.notna(cur) and pd.notna(last_close):
            status = "Above" if last_close > cur else ("Below" if last_close < cur else "At")
            out["moving_averages"][f"sma_{w}"] = {"value": round(float(cur), 2), "price_vs_ma": status}
        else:
            out["moving_averages"][f"sma_{w}"] = {"value": None, "price_vs_ma": None}

    # Golden Cross / Death Cross: SMA50 crossing SMA200, detected over
    # the trailing 5 sessions -- same no-look-ahead shift-and-compare
    # pattern as compute_macd_crossover(), never a same-day compare.
    if 50 in MA_WINDOWS and 200 in MA_WINDOWS:
        s50, s200 = sma[50], sma[200]
        if (s50.notna() & s200.notna()).sum() >= 2:
            diff = s50 - s200
            prev_diff = diff.shift(1)
            bull_cross = (prev_diff <= 0) & (diff > 0)
            bear_cross = (prev_diff >= 0) & (diff < 0)
            recent = bull_cross.iloc[max(0, n - 5):n]
            recent_bear = bear_cross.iloc[max(0, n - 5):n]
            out["golden_cross"] = bool(recent.fillna(False).any())
            out["death_cross"] = bool(recent_bear.fillna(False).any())

    # ---- volume context (only where a Volume/Vol/Qty column resolved) ----
    if volume is not None:
        vol = pd.to_numeric(pd.Series(volume).reset_index(drop=True), errors="coerce")
        if vol.notna().sum() >= 2:
            avg_vol = vol.rolling(EXT_VOLUME_LOOKBACK, min_periods=1).mean().iloc[-1]
            latest_vol = vol.iloc[-1]
            if pd.notna(avg_vol) and avg_vol and pd.notna(latest_vol):
                out["volume"] = {
                    "latest": round(float(latest_vol), 0),
                    "average": round(float(avg_vol), 0),
                    "relative": round(float(latest_vol / avg_vol), 2),
                }
        else:
            warnings_out.append("Not enough volume history for relative-volume context.")

    return out


def calculate_technical_verdict(rsi_status, macd_momentum, fib_trend, sr_breakout, sr_breakdown):
    """
    Pure rule-based aggregation of signals ALREADY computed elsewhere
    (RSI status, MACD momentum, Fibonacci trend, S/R breakout/
    breakdown flags) -- no new math, no new indicator, just a vote
    count. Returns (verdict, reasons):
        verdict in {"Bullish","Bearish","Neutral","Mixed", None}
        reasons: short list of the inputs that drove the call, for
                 a "why" tooltip/expandable line.
    None (not "Neutral") when every input is unavailable. Descriptive
    classification only, exactly like every other label in this
    module -- never a trading recommendation.
    """
    reasons = []
    bull_votes = 0
    bear_votes = 0
    have_signal = False

    if rsi_status is not None:
        have_signal = True
        if rsi_status in ("Strong", "Overbought"):
            bull_votes += 1
        elif rsi_status in ("Weak", "Oversold"):
            bear_votes += 1
        reasons.append(f"RSI {rsi_status}")

    if macd_momentum is not None:
        have_signal = True
        if "Bullish" in macd_momentum or macd_momentum == "Positive Momentum":
            bull_votes += 1
        elif "Bearish" in macd_momentum or macd_momentum == "Negative Momentum":
            bear_votes += 1
        reasons.append(f"MACD {macd_momentum}")

    if fib_trend is not None:
        have_signal = True
        if fib_trend == "Upward":
            bull_votes += 1
        elif fib_trend == "Downward":
            bear_votes += 1
        reasons.append(f"Fibonacci trend {fib_trend}")

    if sr_breakout:
        have_signal = True
        bull_votes += 1
        reasons.append("Potential Resistance Breakout")
    if sr_breakdown:
        have_signal = True
        bear_votes += 1
        reasons.append("Potential Support Breakdown")

    if not have_signal:
        return None, []
    if bull_votes > 0 and bear_votes == 0:
        return "Bullish", reasons
    if bear_votes > 0 and bull_votes == 0:
        return "Bearish", reasons
    if bull_votes == 0 and bear_votes == 0:
        return "Neutral", reasons
    return "Mixed", reasons


# ============================================================
# 3. JSON-safety helpers
# ============================================================

def _safe_num(value):
    """Convert to a plain JSON-safe float, or None for NaN/invalid."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):  # catches NaN, +inf and -inf
        return None
    return f


def _sanitize_json(obj):
    """Recursively convert anything json.dumps(allow_nan=False) would
    reject (NaN, +/-inf, numpy scalars/arrays, pandas NA/Timestamp) into
    a JSON-safe value. Non-finite floats become None (-> JS null)."""
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_sanitize_json(v) for v in obj.tolist()]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, int):
        return obj
    if obj is pd.NaT:
        return None
    if isinstance(obj, (pd.Timestamp, date)):
        return str(obj)
    try:
        if pd.isna(obj):
            return None
    except (TypeError, ValueError):
        pass
    return str(obj)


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


def _instrument_payload(kind, key, label, dates, close, tech, sector=None, support_resistance=None, fibonacci=None, volume=None):
    """Build one instrument's payload block: its full chronological
    Close/RSI/MACD series (for the charts) plus the latest scalar
    readings + descriptive labels (for the technical card). `tech` is
    the DataFrame compute_price_technical_indicators() returned for
    this instrument's Close series (same index as `dates`/`close`).
    `support_resistance` is the dict calculate_support_resistance()
    returned for this same instrument, or None if it wasn't computed
    (e.g. too little history) -- kept as its own top-level key rather
    than merged into "latest" so the frontend can treat it as
    optional without touching the RSI/MACD fields. `fibonacci` is the
    dict calculate_fibonacci_retracement() returned for this same
    instrument, or None -- same treatment: its own top-level key,
    plus a handful of summary fields folded into "latest" (section 9
    of the Fibonacci spec: nearest level, distance, S/R confluence,
    swing high/low, trend direction) so the main stock-analysis table
    can show them alongside RSI/MACD without a second lookup."""
    last = tech.iloc[-1] if len(tech) else None

    extended = calculate_extended_metrics(dates, close, volume=volume)
    verdict, verdict_reasons = calculate_technical_verdict(
        _safe_str(last["RSI_Status"]) if last is not None else None,
        _safe_str(last["MACD_Momentum"]) if last is not None else None,
        fibonacci.get("trend") if fibonacci else None,
        bool(support_resistance.get("potential_resistance_breakout")) if support_resistance else False,
        bool(support_resistance.get("potential_support_breakdown")) if support_resistance else False,
    )
    extended["technical_verdict"] = verdict
    extended["verdict_reasons"] = verdict_reasons
    ma = extended["moving_averages"]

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
            "nearest_fib_price": _safe_num(fibonacci.get("nearest_fib_price")) if fibonacci else None,
            "nearest_fib_pct": _safe_str(fibonacci.get("nearest_fib_pct")) if fibonacci else None,
            "nearest_fib_distance_pct": _safe_num(fibonacci.get("nearest_distance_pct")) if fibonacci else None,
            "fib_sr_confluence": _safe_str(fibonacci.get("nearest_confluence")) if fibonacci else None,
            "swing_high": _safe_num(fibonacci.get("swing_high")) if fibonacci else None,
            "swing_low": _safe_num(fibonacci.get("swing_low")) if fibonacci else None,
            "trend_direction": _safe_str(fibonacci.get("trend")) if fibonacci else None,
            "day_change_abs": extended["day_change"]["abs"],
            "day_change_pct": extended["day_change"]["pct"],
            "period_change_1w": extended["period_change"]["1W"],
            "period_change_1m": extended["period_change"]["1M"],
            "period_high": extended["period_range"]["high"],
            "period_low": extended["period_range"]["low"],
            "pct_from_high": extended["period_range"]["pct_from_high"],
            "pct_from_low": extended["period_range"]["pct_from_low"],
            "sma_20": ma.get("sma_20", {}).get("value"),
            "sma_50": ma.get("sma_50", {}).get("value"),
            "sma_200": ma.get("sma_200", {}).get("value"),
            "price_vs_sma_20": ma.get("sma_20", {}).get("price_vs_ma"),
            "price_vs_sma_50": ma.get("sma_50", {}).get("price_vs_ma"),
            "price_vs_sma_200": ma.get("sma_200", {}).get("price_vs_ma"),
            "golden_cross": extended["golden_cross"],
            "death_cross": extended["death_cross"],
            "volume_relative": extended["volume"]["relative"] if extended.get("volume") else None,
            "technical_verdict": extended["technical_verdict"],
            "verdict_reasons": extended["verdict_reasons"],
        },
        "history_days": len(dates),
        "as_of": dates.iloc[-1].strftime("%d %b %Y") if len(dates) else None,
        "support_resistance": support_resistance,
        "fibonacci": fibonacci,
        "extended": extended,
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
    sr = _sr_for_single_series(df["Date"], df["NEPSE_Close"], "NEPSE")
    fib = _fib_for_single_series(df["Date"], df["NEPSE_Close"], "NEPSE", sr_result=sr)
    nepse_volume = _resolve_volume_series(df)
    payload = _instrument_payload(
        "index", "NEPSE", "NEPSE (Overall Market)", df["Date"], df["NEPSE_Close"], tech,
        support_resistance=sr, fibonacci=fib, volume=nepse_volume,
    )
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

    # Support/Resistance for every symbol, computed once from this
    # same already-loaded frame (Section 17 performance discipline:
    # one CSV load, grouped once -- calculate_support_resistance_batch
    # re-groups by Symbol internally but never re-reads the CSV).
    sr_by_symbol = calculate_support_resistance_batch(df)

    # Fibonacci retracement for every symbol, same one-CSV-load
    # discipline, reusing the already-computed S/R zones for the
    # confluence check rather than recomputing them.
    fib_by_symbol = calculate_fibonacci_batch(df, sr_by_symbol=sr_by_symbol)

    # Volume column (if any), resolved once from this same already-
    # loaded frame -- same alias list / one-CSV-load discipline as
    # everything above; None (no volume context anywhere) if absent.
    stock_vol_col = _sr_resolve_columns(df).get("volume")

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
        symbol_volume = pd.to_numeric(sub[stock_vol_col], errors="coerce") if stock_vol_col else None
        instruments[symbol] = _instrument_payload(
            "stock", symbol, symbol, sub["Date"], close, tech, sector=sector_name,
            support_resistance=sr_by_symbol.get(symbol),
            fibonacci=fib_by_symbol.get(symbol),
            volume=symbol_volume,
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
        sr = _sr_for_single_series(dates, close_series, sector)
        fib = _fib_for_single_series(dates, close_series, sector, sr_result=sr)
        instruments[sector] = _instrument_payload(
            "sector", sector, label, dates, close_series, tech, support_resistance=sr, fibonacci=fib
        )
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
            "generated_at": nepal_now().strftime("%d %b %Y, %I:%M %p") + " NPT",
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
<title>Technical Analysis | NEPSE Market Intelligence</title>
<meta name="description" content="Technical analysis lookup (RSI, MACD, support/resistance, Fibonacci) for NEPSE, any stock or any sector on the Nepal Stock Exchange.">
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

/* ---------- Common dashboard shell (sidebar) -- same as Broker Analysis ---------- */
#sidebar{
  position:fixed; top:0; left:0; bottom:0; width:260px; z-index:200;
  background:var(--surface); border-right:1px solid var(--border);
  display:flex; flex-direction:column; overflow-y:auto;
}
.sb-brand{padding:22px 20px 18px; border-bottom:1px solid var(--border);}
.sb-title{font-weight:800; font-size:14px; letter-spacing:.06em; color:var(--text); line-height:1.3;}
.sb-sub{font-size:11.5px; color:var(--text-muted); margin-top:4px;}
.sb-group{padding:18px 12px 4px;}
.sb-group-label{font-size:10.5px; font-weight:700; letter-spacing:.09em; color:var(--text-faint); padding:0 10px 8px; text-transform:uppercase;}
.sb-link{
  display:flex; align-items:center; gap:10px; padding:9px 10px; margin-bottom:2px;
  border-radius:8px; border-left:3px solid transparent;
  font-size:13px; font-weight:600; color:var(--text-muted); text-decoration:none; transition:.15s;
}
.sb-link:hover{background:var(--surface-2); color:var(--accent);}
.sb-link.active{background:var(--surface-2); color:var(--accent); border-left-color:var(--accent-2);}
.content{margin-left:260px; min-width:0;}
.container{max-width:1240px; margin:0 auto; padding:0 20px;}
.navtools{display:flex; align-items:center; gap:8px;}
.icon-btn{
  border:1px solid var(--border); background:var(--surface-2); color:var(--text);
  width:34px; height:34px; border-radius:8px; display:flex; align-items:center; justify-content:center;
  cursor:pointer; font-size:15px;
}
.icon-btn:hover{border-color:var(--accent-2);}
#mobilebar{display:none;}
#sbOverlay{display:none;}
@media(max-width:860px){
  #sidebar{transform:translateX(-100%); transition:transform .2s ease; box-shadow:none;}
  #sidebar.open{transform:translateX(0); box-shadow:var(--shadow);}
  #sbOverlay.open{display:block; position:fixed; inset:0; background:rgba(0,0,0,.45); z-index:150;}
  .content{margin-left:0;}
  #mobilebar{
    display:flex; align-items:center; gap:12px; position:sticky; top:0; z-index:100;
    height:var(--nav-h); padding:0 16px; background:var(--surface); border-bottom:1px solid var(--border);
  }
  #mobilebar .mb-brand{font-weight:800; font-size:13px; letter-spacing:.05em;}
}

/* ---------- Header ---------- */
header.report-header{
  background:linear-gradient(180deg,var(--surface) 0%, var(--bg) 100%);
  border-bottom:1px solid var(--border); padding:28px 0 20px;
}
.hdr-row{display:flex; align-items:flex-start; justify-content:space-between; gap:16px;}
.eyebrow{font-size:12px; font-weight:700; letter-spacing:.08em; color:var(--text-muted); text-transform:uppercase;}
h1.report-title{font-size:30px; margin:4px 0 2px; letter-spacing:-.02em;}
.report-sub{color:var(--text-muted); font-size:14px; margin-bottom:0;}

/* ---------- Technical Signal page content ---------- */
main.container{padding-top:24px; padding-bottom:60px;}
.search-label{font-size:11px; font-weight:700; letter-spacing:.07em; text-transform:uppercase; color:var(--text-muted); margin:0 0 6px;}
#lookup{scroll-margin-top:16px;}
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
.tech-col h5{margin:0 0 12px; padding-bottom:8px; border-bottom:1px solid var(--border); font-size:11.5px; font-weight:800; text-transform:uppercase; letter-spacing:.06em; color:var(--text-muted);}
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
.sr-section{padding:16px 18px; border-top:1px solid var(--border);}
.sr-section h4{margin:0 0 10px; font-size:13px; color:var(--text);}
.sr-summary{display:flex; flex-wrap:wrap; gap:10px; margin-bottom:12px;}
.sr-stat{flex:1 1 150px; background:var(--surface-2); border:1px solid var(--border); border-radius:8px; padding:10px 12px;}
.sr-stat .sr-stat-label{font-size:10.5px; text-transform:uppercase; letter-spacing:.04em; color:var(--text-muted); margin-bottom:3px;}
.sr-stat .sr-stat-val{font-size:15px; font-weight:800; color:var(--text);}
.sr-cols{display:flex; flex-wrap:wrap; gap:14px;}
.sr-col{flex:1 1 260px; min-width:240px;}
.sr-col h6{margin:0 0 6px; font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:.05em;}
.sr-col.support h6{color:var(--green);}
.sr-col.resistance h6{color:var(--red);}
.sr-zone{border:1px solid var(--border); border-radius:8px; padding:8px 10px; margin-bottom:6px; font-size:12.5px;}
.sr-zone-range{font-weight:700; color:var(--text);}
.sr-zone-meta{display:flex; justify-content:space-between; color:var(--text-muted); font-size:11.5px; margin-top:3px;}
.sr-zone-score{font-weight:700;}
.sr-col.support .sr-zone{border-left:3px solid var(--green); background:var(--green-bg);}
.sr-col.resistance .sr-zone{border-left:3px solid var(--red); background:var(--red-bg);}
.sr-col.support h6::before, .sr-col.resistance h6::before{content:''; display:inline-block; width:8px; height:8px; border-radius:2px; margin-right:6px;}
.sr-col.support h6::before{background:var(--green);}
.sr-col.resistance h6::before{background:var(--red);}
.sr-empty{color:var(--text-faint); font-size:12.5px; padding:4px 0;}
.sr-flags{display:flex; gap:8px; flex-wrap:wrap; margin-top:10px;}
.fib-table-wrap{overflow-x:auto; margin-top:4px;}
.fib-table{width:100%; border-collapse:collapse; font-size:12.5px;}
.fib-table th{text-align:left; padding:6px 8px; font-size:10.5px; text-transform:uppercase; letter-spacing:.04em; color:var(--text-muted); border-bottom:1px solid var(--border); white-space:nowrap;}
.fib-table td{padding:6px 8px; border-bottom:1px solid var(--border); color:var(--text); white-space:nowrap;}
.fib-table tbody tr:last-child td{border-bottom:none;}
.empty-state{padding:40px 20px; text-align:center; color:var(--text-faint); font-size:14px;}

/* ---------- Summary strip: the "at a glance" takeaway ---------- */
.summary-strip{display:flex; flex-wrap:wrap; align-items:center; gap:18px; padding:16px 18px; border-bottom:1px solid var(--border); background:var(--surface-2);}
.summary-price{display:flex; align-items:baseline; gap:8px;}
.summary-price .sp-val{font-size:26px; font-weight:800; color:var(--text);}
.summary-change{display:flex; align-items:center; gap:5px; font-size:13.5px; font-weight:700;}
.summary-change.pos{color:var(--green);} .summary-change.neg{color:var(--red);} .summary-change.flat{color:var(--text-muted);}
.tri{display:inline-block; font-size:11px; line-height:1;}
.summary-periods{display:flex; gap:14px; font-size:12px; color:var(--text-muted);}
.summary-periods b{color:var(--text); font-weight:700;}
.summary-verdict{margin-left:auto; display:flex; align-items:center; gap:8px;}
.verdict-badge{font-size:12.5px; font-weight:800; padding:5px 14px; border-radius:999px; letter-spacing:.02em;}
.verdict-badge.tone-pos{background:var(--green-bg); color:var(--green);}
.verdict-badge.tone-neg{background:var(--red-bg); color:var(--red);}
.verdict-badge.tone-neutral{background:var(--surface); color:var(--text-muted); border:1px solid var(--border);}
.verdict-why{position:relative;}
.verdict-why summary{list-style:none; cursor:pointer; font-size:11px; color:var(--text-faint); user-select:none;}
.verdict-why summary::-webkit-details-marker{display:none;}
.verdict-why summary::after{content:'why?'; text-decoration:underline dotted;}
.verdict-why[open] summary::after{content:'hide';}
.verdict-why-body{position:absolute; right:0; top:calc(100% + 6px); z-index:15; background:var(--surface); border:1px solid var(--border); border-radius:8px; padding:10px 12px; box-shadow:var(--shadow); width:230px; font-size:11.5px; color:var(--text-muted);}
.verdict-why-body ul{margin:0; padding-left:16px;}
@media(max-width:640px){.summary-strip{padding:14px;} .summary-verdict{margin-left:0; width:100%; justify-content:space-between;} .verdict-why-body{right:auto; left:0;}}

/* ---------- Section headers: colored left border + icon+label ---------- */
.section-head{display:flex; align-items:center; gap:8px; padding:14px 18px 0;}
.section-head .sh-icon{width:3px; height:15px; border-radius:2px; background:var(--accent-2); display:inline-block;}
.section-head h4{margin:0; font-size:13px; color:var(--text); text-transform:uppercase; letter-spacing:.04em; font-weight:700;}
.tech-card{border-left:3px solid var(--accent-2);}
.sr-section{border-left:3px solid var(--green);}
.fib-section{border-left:3px solid var(--accent);}
.chart-section{border-left:3px solid var(--border);}

/* ---------- RSI gauge ---------- */
.rsi-gauge-wrap{display:flex; align-items:center; gap:10px;}
.rsi-gauge-num{font-size:20px; font-weight:800; color:var(--text);}
.zone-dot{display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:5px;}

/* ---------- Price range bar (period low -- marker -- period high) ---------- */
.range-bar-wrap{margin-top:6px;}
.range-bar{position:relative; height:6px; border-radius:4px; background:linear-gradient(90deg, var(--green) 0%, var(--border) 50%, var(--red) 100%); opacity:.55;}
.range-bar-marker{position:absolute; top:-4px; width:2px; height:14px; background:var(--text); border-radius:1px; transform:translateX(-1px);}
.range-bar-labels{display:flex; justify-content:space-between; font-size:10.5px; color:var(--text-faint); margin-top:4px;}

/* ---------- Moving averages grid ---------- */
.ma-grid{display:flex; flex-wrap:wrap; gap:10px; padding:14px 18px; border-top:1px solid var(--border);}
.ma-stat{flex:1 1 150px; background:var(--surface-2); border:1px solid var(--border); border-radius:8px; padding:9px 11px;}
.ma-stat .ma-label{font-size:10.5px; text-transform:uppercase; letter-spacing:.04em; color:var(--text-muted); margin-bottom:3px;}
.ma-stat .ma-val{font-size:14px; font-weight:800; color:var(--text);}
.vol-badge{display:inline-flex; align-items:center; gap:4px; font-size:11.5px; font-weight:700; padding:2px 9px; border-radius:999px; background:var(--surface); border:1px solid var(--border); color:var(--text-muted); margin-top:4px;}

/* ---------- Tabs (mobile) / all-visible (desktop) ---------- */
.tab-nav{display:none; gap:4px; padding:12px 18px 0; overflow-x:auto; border-bottom:1px solid var(--border);}
.tab-nav button{white-space:nowrap; border:none; background:transparent; color:var(--text-muted); font-size:12.5px; font-weight:700; padding:8px 12px; border-radius:8px 8px 0 0; cursor:pointer;}
.tab-nav button.active{color:var(--accent-2); background:var(--surface-2); border-bottom:2px solid var(--accent-2);}
@media(max-width:640px){
  .tab-nav{display:flex;}
  .tab-panel{display:none;}
  .tab-panel.active{display:block;}
  .tech-col{border-right:none; border-bottom:1px solid var(--border);} .tech-col:last-child{border-bottom:none;} .close-block{text-align:left;}
}
@media print{
  .no-print{display:none!important;}
  body{background:#fff; color:#000;}
  #sidebar, #mobilebar, #sbOverlay{display:none!important;}
  .content{margin-left:0;}
}
</style>
</head>
<body>

<aside id="sidebar" class="no-print">
  <div class="sb-brand">
    <div class="sb-title">NEPSE MARKET INTELLIGENCE</div>
    <div class="sb-sub">Integrated Market Research Dashboard</div>
  </div>
  <div class="sb-group">
    <div class="sb-group-label">Main Dashboard</div>
    <a class="sb-link" href="index.html">Market Summary</a>
    <a class="sb-link" href="broker.html">Broker Analysis</a>
    <a class="sb-link active" href="tech_signal.html" aria-current="page">Technical Analysis</a>
  </div>
  <div class="sb-group">
    <div class="sb-group-label">Technical Analysis</div>
    <a class="sb-link" href="#lookup">Instrument Lookup</a>
  </div>
</aside>
<div id="sbOverlay" class="no-print"></div>

<div class="content">
  <div id="mobilebar" class="no-print">
    <button class="icon-btn" id="menuToggle" title="Menu" aria-label="Open navigation">&#9776;</button>
    <span class="mb-brand">NEPSE MARKET INTELLIGENCE</span>
  </div>

  <header class="report-header">
    <div class="container hdr-row">
      <div>
        <div class="eyebrow">NEPSE MARKET INTELLIGENCE</div>
        <h1 class="report-title">Technical Analysis</h1>
        <div class="report-sub" id="metaLine"></div>
      </div>
      <div class="navtools no-print">
        <button class="icon-btn" id="themeToggle" title="Toggle theme" aria-label="Toggle theme">&#9789;</button>
      </div>
    </div>
  </header>

  <main class="container">
    <div class="ts-wrap">
      <div id="warnBox"></div>

      <section id="lookup">
        <div class="search-label">Instrument Lookup</div>
        <div class="search-box">
          <input type="text" id="searchInput" class="search-input" placeholder="Enter a stock symbol or sector name (leave blank for NEPSE)&hellip;" autocomplete="off" role="combobox" aria-expanded="false" aria-controls="acDropdown">
          <div class="ac-dropdown" id="acDropdown" role="listbox" hidden></div>
        </div>
      </section>

      <div id="panelRoot"></div>
    </div>
  </main>
</div>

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
  const sidebar = document.getElementById('sidebar');
  const overlay = document.getElementById('sbOverlay');
  const close = ()=>{ sidebar.classList.remove('open'); overlay.classList.remove('open'); };
  menuToggle.addEventListener('click', ()=>{ sidebar.classList.toggle('open'); overlay.classList.toggle('open'); });
  overlay.addEventListener('click', close);
  sidebar.querySelectorAll('a').forEach(a=>a.addEventListener('click', close));
  document.addEventListener('keydown', e=>{ if(e.key==='Escape') close(); });
}

/* ---------------- theme-aware chart colors (matches the CSS vars above) ---------------- */
function themeColors(){
  const dark = currentTheme() === 'dark';
  return dark
    ? {bg:'#111A2B', grid:'#22304A80', muted:'#93A1B8', text:'#E7ECF3', accent:'#5B9BD5', green:'#3DDC84', red:'#FF6B6B'}
    : {bg:'#FFFFFF', grid:'#E2E8F080', muted:'#667085', text:'#16324F', accent:'#2C5580', green:'#198754', red:'#C0392B'};
}
const PLOTLY_CONFIG = {responsive:true, displaylogo:false, displayModeBar:false, scrollZoom:false, doubleClick:false, showAxisDragHandles:false, showAxisRangeEntryBoxes:false};
/* Mobile breakpoint matches the .tech-col / .close-block CSS rule
   above (max-width:640px). Charts must show at least 25 date labels
   on larger screens and at least 10 on mobile -- nticks is Plotly's
   target tick count, so we floor it at these minimums and only ever
   let it grow with a wider viewport, never shrink below the floor. */
function xNTicks(){
  const mobile = window.innerWidth <= 640;
  const floor = mobile ? 10 : 25;
  return Math.max(floor, Math.round(window.innerWidth / (mobile ? 40 : 55)));
}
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

function drawPriceChart(divId, dates, close, sr){
  const t = themeColors();
  const trace = {
    x:dates, y:close, mode:'lines', type:'scatter', fill:'tozeroy',
    line:{color:t.accent, width:2}, fillcolor:t.accent+'14',
    hovertemplate:'%{x}<br>Close: %{y:,.2f}<extra></extra>', connectgaps:false,
  };
  const valid = close.filter(v=>v!==null && v!==undefined);
  let yMin = Math.min(...valid), yMax = Math.max(...valid);

  // Overlay Support/Resistance zones as shaded horizontal bands, so
  // the widened y-range still needs to account for zones that sit
  // outside the plotted Close history's own min/max.
  const shapes = [];
  const zoneBand = (z, color) => {
    yMin = Math.min(yMin, z.low); yMax = Math.max(yMax, z.high);
    shapes.push({
      type:'rect', xref:'paper', x0:0, x1:1, yref:'y', y0:z.low, y1:z.high,
      fillcolor:color+'22', line:{color:color, width:1, dash:'dot'}, layer:'below',
    });
  };
  if(sr){
    (sr.support||[]).forEach(z => zoneBand(z, t.green));
    (sr.resistance||[]).forEach(z => zoneBand(z, t.red));
  }

  const pad = (yMax-yMin)*0.12 || yMax*0.02 || 1;
  Plotly.newPlot(divId, [trace], baseLayout({
    xaxis:{type:'category', gridcolor:t.grid, color:t.muted, tickangle:-45, automargin:true, nticks:xNTicks(), fixedrange:true},
    yaxis:{gridcolor:t.grid, color:t.muted, range:[yMin-pad, yMax+pad], fixedrange:true},
    shapes:shapes,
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
    xaxis:{type:'category', gridcolor:t.grid, color:t.muted, tickangle:-45, automargin:true, nticks:xNTicks(), fixedrange:true},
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
    xaxis:{type:'category', gridcolor:t.grid, color:t.muted, tickangle:-45, automargin:true, nticks:xNTicks(), fixedrange:true},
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

/* ---------------- Support & Resistance section ---------------- */
function srZoneHtml(z, kind){
  const color = kind==='support' ? 'var(--green)' : 'var(--red)';
  return `
    <div class="sr-zone">
      <div class="sr-zone-range">${fmtNum(z.low)} &ndash; ${fmtNum(z.high)}</div>
      <div class="sr-zone-meta">
        <span>${z.touches} touch${z.touches===1?'':'es'} &middot; ${fmtNum(z.distance_pct,2)}% away</span>
        <span class="sr-zone-score" style="color:${color};">${fmtNum(z.strength_score,1)}</span>
      </div>
    </div>`;
}

function srSectionHtml(sr){
  if(!sr) return '';
  if(sr.current_price===null || sr.current_price===undefined){
    return `<div class="sr-section"><h4>Support &amp; Resistance</h4><div class="sr-empty">Not enough historical data yet to detect support/resistance zones.</div></div>`;
  }
  const supportHtml = (sr.support && sr.support.length)
    ? sr.support.map(z => srZoneHtml(z,'support')).join('')
    : '<div class="sr-empty">No support zone detected.</div>';
  const resistanceHtml = (sr.resistance && sr.resistance.length)
    ? sr.resistance.map(z => srZoneHtml(z,'resistance')).join('')
    : '<div class="sr-empty">No resistance zone detected.</div>';

  const flags = [];
  if(sr.potential_resistance_breakout) flags.push('<span class="tech-badge tone-pos">Potential Resistance Breakout</span>');
  if(sr.potential_support_breakdown) flags.push('<span class="tech-badge tone-neg">Potential Support Breakdown</span>');
  if(sr.ohlc_available === false) flags.push('<span class="tech-badge tone-neutral">Approximate &mdash; no intraday High/Low data</span>');

  return `
    <div class="sr-section">
      <h4>Support &amp; Resistance</h4>
      <div class="sr-summary">
        <div class="sr-stat"><div class="sr-stat-label">Nearest Support</div><div class="sr-stat-val">${sr.nearest_support!==null&&sr.nearest_support!==undefined?fmtNum(sr.nearest_support):'\u2014'}</div></div>
        <div class="sr-stat"><div class="sr-stat-label">Nearest Resistance</div><div class="sr-stat-val">${sr.nearest_resistance!==null&&sr.nearest_resistance!==undefined?fmtNum(sr.nearest_resistance):'\u2014'}</div></div>
        <div class="sr-stat"><div class="sr-stat-label">Distance to Support</div><div class="sr-stat-val">${sr.distance_to_support_pct!==null&&sr.distance_to_support_pct!==undefined?fmtNum(sr.distance_to_support_pct,2)+'%':'\u2014'}</div></div>
        <div class="sr-stat"><div class="sr-stat-label">Distance to Resistance</div><div class="sr-stat-val">${sr.distance_to_resistance_pct!==null&&sr.distance_to_resistance_pct!==undefined?fmtNum(sr.distance_to_resistance_pct,2)+'%':'\u2014'}</div></div>
      </div>
      <div class="sr-cols">
        <div class="sr-col support"><h6>Support Zones</h6>${supportHtml}</div>
        <div class="sr-col resistance"><h6>Resistance Zones</h6>${resistanceHtml}</div>
      </div>
      ${flags.length ? `<div class="sr-flags">${flags.join('')}</div>` : ''}
      <div class="tech-disclaimer" style="padding-left:0; padding-right:0;">Zones &amp; strength scores are a relative technical read (touch count, reaction, recency, volume, proximity) &mdash; not a probability or trading recommendation.</div>
    </div>`;
}

/* ---------------- Fibonacci Retracement section ---------------- */
function fibLevelRowHtml(lv){
  const na = '<span class="na">N/A</span>';
  const relTone = lv.relation==='Above' ? 'pos' : (lv.relation==='Below' ? 'neg' : 'neutral');
  const confTone = lv.confluence==='Support' ? 'pos' : (lv.confluence==='Resistance' ? 'neg' : 'neutral');
  return `
    <tr>
      <td><b>${escapeHtml(lv.level)}</b></td>
      <td>${lv.price!==null&&lv.price!==undefined?fmtNum(lv.price):na}</td>
      <td>${lv.distance_pct!==null&&lv.distance_pct!==undefined?fmtNum(lv.distance_pct,2)+'%':na}</td>
      <td>${lv.relation?`<span class="tech-badge tone-${relTone}">${escapeHtml(lv.relation)}</span>`:na}</td>
      <td>${(lv.confluence && lv.confluence!=='No')?`<span class="tech-badge tone-${confTone}">${escapeHtml(lv.confluence)}</span>`:'<span class="na">No</span>'}</td>
    </tr>`;
}

function fibSectionHtml(fib){
  if(!fib) return '';
  if(fib.current_price===null || fib.current_price===undefined || !fib.levels || !fib.levels.length){
    return `<div class="sr-section fib-section"><h4>Fibonacci Retracement</h4><div class="sr-empty">Not enough confirmed swing structure yet to compute Fibonacci levels.</div></div>`;
  }
  const coreLevels = fib.levels.filter(lv => lv.level!=='0.0%' && lv.level!=='100.0%');
  const rows = coreLevels.map(fibLevelRowHtml).join('');
  const ohlcFlag = fib.ohlc_available===false
    ? `<div class="sr-flags"><span class="tech-badge tone-neutral">Approximate &mdash; no intraday High/Low data</span></div>` : '';
  return `
    <div class="sr-section fib-section">
      <h4>Fibonacci Retracement</h4>
      <div class="sr-summary">
        <div class="sr-stat"><div class="sr-stat-label">Swing Low</div><div class="sr-stat-val">${fmtNum(fib.swing_low)}</div></div>
        <div class="sr-stat"><div class="sr-stat-label">Swing High</div><div class="sr-stat-val">${fmtNum(fib.swing_high)}</div></div>
        <div class="sr-stat"><div class="sr-stat-label">Current Price</div><div class="sr-stat-val">${fmtNum(fib.current_price)}</div></div>
        <div class="sr-stat"><div class="sr-stat-label">Trend</div><div class="sr-stat-val">${escapeHtml(fib.trend||'\u2014')}</div></div>
      </div>
      <div class="fib-table-wrap">
        <table class="fib-table">
          <thead><tr><th>Level</th><th>Price</th><th>Distance</th><th>Relation</th><th>S/R Confluence</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
      ${ohlcFlag}
      <div class="tech-disclaimer" style="padding-left:0; padding-right:0;">Fibonacci levels are derived from the selected swing high/low and are a technical reference only &mdash; confluence with an S/R zone is an observation, not a guarantee of a price reaction, and this is not a trading recommendation.</div>
    </div>`;
}

/* ---------------- RSI gauge (SVG arc, colored zones) ---------------- */
function rsiGaugeSvg(rsi){
  const cx=60, cy=58, r=46;
  const toXY = (deg) => { const rad = deg*Math.PI/180; return {x: cx + r*Math.cos(rad), y: cy - r*Math.sin(rad)}; };
  const arcPath = (startDeg, endDeg) => {
    const s = toXY(startDeg), e = toXY(endDeg);
    const large = (startDeg-endDeg) > 180 ? 1 : 0;
    return `M ${s.x.toFixed(2)} ${s.y.toFixed(2)} A ${r} ${r} 0 ${large} 1 ${e.x.toFixed(2)} ${e.y.toFixed(2)}`;
  };
  const angleFor = (v) => 180 - (Math.max(0,Math.min(100,v))/100)*180;
  const segments = [
    {a0:180, a1:126, color:'var(--green)'},   // 0-30 oversold
    {a0:126, a1:54,  color:'var(--accent)'},  // 30-70 neutral
    {a0:54,  a1:0,   color:'var(--red)'},     // 70-100 overbought
  ];
  const arcs = segments.map(s => `<path d="${arcPath(s.a0,s.a1)}" stroke="${s.color}" stroke-width="9" fill="none" stroke-linecap="round" opacity="0.9"/>`).join('');
  let needle = '';
  const numText = (rsi===null||rsi===undefined) ? '\u2014' : fmtNum(rsi,1);
  if(rsi!==null && rsi!==undefined && !isNaN(rsi)){
    const p = toXY(angleFor(rsi));
    needle = `<line x1="${cx}" y1="${cy}" x2="${p.x.toFixed(2)}" y2="${p.y.toFixed(2)}" stroke="var(--text)" stroke-width="2.5" stroke-linecap="round"/><circle cx="${cx}" cy="${cy}" r="3.5" fill="var(--text)"/>`;
  }
  return `<svg viewBox="0 0 120 68" width="120" height="68" class="rsi-gauge">${arcs}${needle}</svg>
    <div class="rsi-gauge-num">${numText}</div>`;
}

function zoneDotColor(rsi){
  if(rsi===null||rsi===undefined||isNaN(rsi)) return 'var(--text-faint)';
  if(rsi>=70) return 'var(--red)';
  if(rsi<=30) return 'var(--green)';
  return 'var(--accent)';
}

/* ---------------- Summary strip ---------------- */
function summaryStripHtml(inst){
  const L = inst.latest;
  const na = '<span class="na">N/A</span>';
  const chAbs = L.day_change_abs, chPct = L.day_change_pct;
  const tone = (chAbs===null||chAbs===undefined) ? 'flat' : (chAbs>0?'pos':(chAbs<0?'neg':'flat'));
  const tri = tone==='pos' ? '<span class="tri">&#9650;</span>' : (tone==='neg' ? '<span class="tri">&#9660;</span>' : '');
  const changeHtml = (chAbs===null||chAbs===undefined) ? na
    : `${tri} ${fmtNum(Math.abs(chAbs),2)} (${fmtNum(Math.abs(chPct),2)}%)`;

  const periods = [];
  if(L.period_change_1w!==null && L.period_change_1w!==undefined) periods.push(`1W <b style="color:${L.period_change_1w>=0?'var(--green)':'var(--red)'};">${L.period_change_1w>=0?'+':''}${fmtNum(L.period_change_1w,2)}%</b>`);
  if(L.period_change_1m!==null && L.period_change_1m!==undefined) periods.push(`1M <b style="color:${L.period_change_1m>=0?'var(--green)':'var(--red)'};">${L.period_change_1m>=0?'+':''}${fmtNum(L.period_change_1m,2)}%</b>`);

  const verdict = L.technical_verdict;
  const vTone = verdict ? techBadgeTone(verdict==='Mixed' ? 'neutral' : verdict) : 'neutral';
  const reasons = (L.verdict_reasons||[]).map(r=>`<li>${escapeHtml(r)}</li>`).join('');
  const verdictHtml = verdict
    ? `<span class="verdict-badge tone-${vTone}">${escapeHtml(verdict)}</span>
       ${reasons ? `<details class="verdict-why"><summary></summary><div class="verdict-why-body"><ul>${reasons}</ul></div></details>` : ''}`
    : `<span class="verdict-badge tone-neutral">Insufficient Data</span>`;

  return `
    <div class="summary-strip">
      <div class="summary-price">
        <span class="sp-val">${fmtNum(L.close)}</span>
        <span class="summary-change ${tone}">${changeHtml}</span>
      </div>
      ${periods.length ? `<div class="summary-periods">${periods.map(p=>`<span>${p}</span>`).join('')}</div>` : ''}
      <div class="summary-verdict">${verdictHtml}</div>
    </div>`;
}

/* ---------------- Price range bar (period low -- marker -- period high) ---------------- */
function rangeBarHtml(L){
  if(L.period_high===null || L.period_high===undefined || L.period_low===null || L.period_low===undefined) return '';
  const lo = L.period_low, hi = L.period_high, cur = L.close;
  const pct = (hi>lo) ? Math.max(0, Math.min(100, ((cur-lo)/(hi-lo))*100)) : 50;
  return `
    <div class="range-bar-wrap">
      <div class="range-bar"><div class="range-bar-marker" style="left:${pct.toFixed(1)}%;"></div></div>
      <div class="range-bar-labels">
        <span>${fmtNum(lo)} ${L.pct_from_low!==null&&L.pct_from_low!==undefined?`(${L.pct_from_low>=0?'+':''}${fmtNum(L.pct_from_low,1)}%)`:''}</span>
        <span>${fmtNum(hi)} ${L.pct_from_high!==null&&L.pct_from_high!==undefined?`(${L.pct_from_high>=0?'+':''}${fmtNum(L.pct_from_high,1)}%)`:''}</span>
      </div>
    </div>`;
}

/* ---------------- Moving averages + volume context ---------------- */
function maSectionHtml(inst){
  const L = inst.latest;
  const na = '<span class="na">N/A</span>';
  const maStat = (label, val, status) => `
    <div class="ma-stat">
      <div class="ma-label">${label}</div>
      <div class="ma-val">${val===null||val===undefined?na:fmtNum(val)}</div>
      ${status ? `<span class="tech-badge tone-${status==='Above'?'pos':(status==='Below'?'neg':'neutral')}" style="margin-top:4px;">${escapeHtml(status)}</span>` : ''}
    </div>`;
  const crossFlags = [];
  if(L.golden_cross) crossFlags.push('<span class="tech-badge tone-pos">Golden Cross</span>');
  if(L.death_cross) crossFlags.push('<span class="tech-badge tone-neg">Death Cross</span>');
  const volBadge = (L.volume_relative!==null && L.volume_relative!==undefined)
    ? `<span class="vol-badge">${fmtNum(L.volume_relative,2)}x avg volume</span>` : '';
  return `
    <div class="ma-grid">
      ${maStat('SMA 20', L.sma_20, L.price_vs_sma_20)}
      ${maStat('SMA 50', L.sma_50, L.price_vs_sma_50)}
      ${maStat('SMA 200', L.sma_200, L.price_vs_sma_200)}
      <div class="ma-stat">
        <div class="ma-label">Period Range</div>
        ${rangeBarHtml(L)}
      </div>
    </div>
    ${(crossFlags.length || volBadge) ? `<div class="sr-flags" style="padding:0 18px 14px;">${crossFlags.join('')}${volBadge}</div>` : ''}`;
}

/* ---------------- Tabs (mobile accordion / desktop all-visible) ---------------- */
function initTabs(root){
  const nav = root.querySelector('.tab-nav');
  if(!nav) return;
  const buttons = Array.from(nav.querySelectorAll('button'));
  buttons.forEach(btn => btn.addEventListener('click', () => {
    buttons.forEach(b=>b.classList.remove('active'));
    root.querySelectorAll('.tab-panel').forEach(p=>p.classList.remove('active'));
    btn.classList.add('active');
    root.querySelector('#'+btn.getAttribute('data-tab')).classList.add('active');
  }));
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
      <div class="section-head"><span class="sh-icon"></span><h4>Instrument Overview</h4></div>
      <div class="panel-head">
        <div>
          <span class="kind-badge">${kindLabel}</span>
          <h2 style="display:inline;">${escapeHtml(inst.label)}</h2>
          ${inst.sector ? `<div class="sub">${escapeHtml(inst.sector)}</div>` : ''}
          <div class="sub">As of ${escapeHtml(inst.as_of || '\u2014')} &middot; ${inst.history_days} session${inst.history_days===1?'':'s'} on file</div>
        </div>
      </div>

      ${summaryStripHtml(inst)}

      <div class="tab-nav">
        <button class="active" data-tab="tabOverview">Overview</button>
        <button data-tab="tabSR">S&amp;R</button>
        <button data-tab="tabFib">Fibonacci</button>
        <button data-tab="tabCharts">Charts</button>
      </div>

      <div id="tabOverview" class="tab-panel active">
        <div class="section-head"><span class="sh-icon"></span><h4>Technical Overview</h4></div>
        <div class="tech-card">
          <div class="tech-col">
            <h5>RSI (14)</h5>
            <div class="rsi-gauge-wrap">
              ${rsiGaugeSvg(L.rsi_14)}
            </div>
            <div class="tech-row"><span><span class="zone-dot" style="background:${zoneDotColor(L.rsi_14)};"></span>RSI Status</span>${badge(L.rsi_status)}</div>
          </div>
          <div class="tech-col">
            <h5>MACD (12, 26, 9)</h5>
            <div class="tech-row"><span>MACD</span>${num(L.macd)}</div>
            <div class="tech-row"><span>Signal</span>${num(L.macd_signal)}</div>
            <div class="tech-row"><span>Histogram</span>${(L.macd_histogram===null||L.macd_histogram===undefined)?na:`<b style="color:${histClass==='tone-pos'?'var(--green)':'var(--red)'};">${fmtNum(L.macd_histogram,2)}</b>`}</div>
          </div>
          <div class="tech-col">
            <h5>Momentum</h5>
            <div class="tech-row"><span>Momentum</span>${badge(L.macd_momentum)}</div>
            <div class="tech-row"><span>Crossover</span>${L.macd_crossover ? `<span class="tech-badge tone-${L.macd_crossover==='No Crossover'?'neutral':techBadgeTone(L.macd_crossover)}">${escapeHtml(L.macd_crossover)}</span>` : na}</div>
            ${L.technical_state ? `<div class="tech-row"><span>Technical State</span>${badge(L.technical_state)}</div>` : ''}
          </div>
          <div class="tech-col">
            <h5>Fibonacci <span style="text-transform:none; font-weight:400;">${L.trend_direction==='Upward'?'&#8599;':(L.trend_direction==='Downward'?'&#8600;':'')}</span></h5>
            <div class="tech-row"><span>Trend</span>${L.trend_direction ? badge(L.trend_direction) : na}</div>
            <div class="tech-row"><span>Nearest Level</span>${L.nearest_fib_pct ? `<b>${escapeHtml(L.nearest_fib_pct)}</b> (${num(L.nearest_fib_price)})` : na}</div>
            <div class="tech-row"><span>Distance</span>${L.nearest_fib_distance_pct!==null&&L.nearest_fib_distance_pct!==undefined?fmtNum(L.nearest_fib_distance_pct,2)+'%':na}</div>
          </div>
        </div>
        <div class="tech-disclaimer">Descriptive technical classification only &mdash; not a trading recommendation.${insufficientNote?' '+insufficientNote:''}</div>
        <div class="section-head"><span class="sh-icon" style="background:var(--accent-2);"></span><h4>Moving Averages &amp; Volume</h4></div>
        ${maSectionHtml(inst)}
      </div>

      <div id="tabSR" class="tab-panel">
        ${srSectionHtml(inst.support_resistance)}
      </div>

      <div id="tabFib" class="tab-panel">
        ${fibSectionHtml(inst.fibonacci)}
      </div>

      <div id="tabCharts" class="tab-panel">
        <div class="chart-section">
          <div class="section-head" style="padding:0 0 4px;"><h4 style="text-transform:none; letter-spacing:0;">Price</h4></div>
          <p>Closing price, ${inst.history_days} session${inst.history_days===1?'':'s'} on file.</p>
          <div id="priceChart" class="chart-box" style="height:200px;"></div>
        </div>
        <div class="chart-section" style="border-top:1px solid var(--border);">
          <div class="section-head" style="padding:0 0 4px;"><h4 style="text-transform:none; letter-spacing:0;">RSI (14)</h4></div>
          <p>70 = overbought, 30 = oversold, 50 = midline.</p>
          <div id="rsiChart" class="chart-box" style="height:200px;"></div>
        </div>
        <div class="chart-section" style="border-top:1px solid var(--border);">
          <div class="section-head" style="padding:0 0 4px;"><h4 style="text-transform:none; letter-spacing:0;">MACD (12, 26, 9)</h4></div>
          <p>MACD line, signal line and histogram vs. the zero line.</p>
          <div id="macdChart" class="chart-box" style="height:200px;"></div>
        </div>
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
  initTabs(root);
  if(inst.dates && inst.dates.length){
    drawPriceChart('priceChart', inst.dates, inst.close, inst.support_resistance);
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
  /* Keyboard support: Arrow Up/Down to move through suggestions,
     Enter to select (empty box + Enter -> NEPSE), Escape to close. */
  let hiIdx = -1;
  const acItems = ()=>Array.from(dropdown.querySelectorAll('.ac-item'));
  function setHi(i){
    const its = acItems();
    its.forEach(e=>e.classList.remove('hi'));
    if(!its.length){ hiIdx = -1; return; }
    hiIdx = (i + its.length) % its.length;
    its[hiIdx].classList.add('hi');
    its[hiIdx].scrollIntoView({block:'nearest'});
  }
  input.addEventListener('input', ()=>{ hiIdx = -1; });
  input.addEventListener('focus', ()=>{ hiIdx = -1; });
  input.addEventListener('keydown', e=>{
    if(e.key === 'ArrowDown' || e.key === 'ArrowUp'){
      e.preventDefault();
      if(dropdown.hidden){ input.dispatchEvent(new Event('focus')); }
      setHi(hiIdx + (e.key === 'ArrowDown' ? 1 : -1));
    } else if(e.key === 'Enter'){
      e.preventDefault();
      const q = input.value.trim();
      const its = acItems();
      if(hiIdx >= 0 && its[hiIdx]){
        const s = all.find(x=>x.key===its[hiIdx].getAttribute('data-key'));
        if(s) selectSuggestion(s);
      } else if(!q){
        closeDropdown(); renderPanel(DATA.default_key);
      } else {
        const m = matchesFor(q);
        if(m.length) selectSuggestion(m[0]);
      }
    } else if(e.key === 'Escape'){
      closeDropdown();
    }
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

/* Re-render the charts on viewport changes (e.g. rotating a phone,
   resizing a browser window) so the mobile/desktop tick-count floor
   in xNTicks() is re-applied rather than staying fixed at whatever
   size the panel first drew at. Debounced to avoid redrawing on
   every intermediate resize event. */
let _resizeTimer;
window.addEventListener('resize', ()=>{
  clearTimeout(_resizeTimer);
  _resizeTimer = setTimeout(()=>{ if(currentKey) renderPanel(currentKey); }, 250);
});
"""


def validate_output(payload):
    """Post-generation sanity checks on the written HTML. Hard failures
    (missing/empty file, unresolved placeholders, invalid JSON payload)
    raise; softer findings are returned as a list of warning strings.
    Browser-side behaviour (search, charts, theme, mobile menu) can't be
    exercised from Python, so those are covered by static checks that the
    required markup/JS hooks are present, plus `node --check` on the
    page script when Node.js is installed."""
    import re
    import shutil
    import subprocess
    import tempfile

    if not OUTPUT_HTML.exists():
        raise RuntimeError(f"Output file missing: {OUTPUT_HTML}")
    if OUTPUT_HTML.stat().st_size == 0:
        raise RuntimeError(f"Output file is empty: {OUTPUT_HTML}")

    html = OUTPUT_HTML.read_text(encoding="utf-8")
    if "__REPORT_DATA_JSON__" in html or "__REPORT_JS__" in html:
        raise RuntimeError("Unresolved template placeholder left in the output HTML.")

    problems = []

    # JSON payload must parse back cleanly
    m = re.search(r'<script type="application/json" id="report-data">(.*?)</script>', html, re.S)
    if not m:
        raise RuntimeError("Embedded JSON payload <script> block not found.")
    try:
        parsed = json.loads(m.group(1))
    except ValueError as exc:
        raise RuntimeError(f"Embedded JSON payload is invalid: {exc}")
    if parsed.get("default_key") != payload.get("default_key"):
        problems.append("default_key in the written HTML differs from the built payload.")
    if payload.get("default_key") != "NEPSE":
        problems.append("NEPSE is not available as the default instrument (check market_summary.csv).")

    # Navigation links + active page
    for href in ("index.html", "broker.html", "tech_signal.html"):
        if f'href="{href}"' not in html:
            problems.append(f"Sidebar link to {href} not found.")
    if not re.search(r'class="sb-link active" href="tech_signal.html"', html):
        problems.append("Technical Analysis is not marked as the active sidebar page.")

    # Shared theme key and required JS hooks
    if "nepse-theme" not in html:
        problems.append("Shared theme key 'nepse-theme' not found.")
    for hook in ("searchInput", "acDropdown", "panelRoot", "themeToggle", "menuToggle", "sidebar", "sbOverlay",
                 "priceChart", "rsiChart", "macdChart"):
        if f'id="{hook}"' not in html and f"'{hook}'" not in html:
            problems.append(f"Expected element/hook '{hook}' not found.")

    # Per-instrument integrity: parallel series must line up
    for key, inst in payload["instruments"].items():
        n = len(inst["dates"])
        for series in ("close", "rsi_14", "macd", "macd_signal", "macd_histogram"):
            if len(inst[series]) != n:
                problems.append(f"{key}: '{series}' length {len(inst[series])} != dates length {n}.")
                break

    # JS syntax check (only when Node.js is available)
    node = shutil.which("node")
    if node:
        js_blocks = re.findall(r"<script>(.*?)</script>", html, re.S)
        if js_blocks:
            with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tmp:
                tmp.write(js_blocks[-1])
                tmp_path = tmp.name
            try:
                res = subprocess.run([node, "--check", tmp_path], capture_output=True, text=True, timeout=30)
                if res.returncode != 0:
                    problems.append("JavaScript syntax check failed: " + res.stderr.strip().splitlines()[-1])
            except Exception as exc:  # pragma: no cover
                problems.append(f"Could not run JavaScript syntax check: {exc}")
            finally:
                Path(tmp_path).unlink(missing_ok=True)

    return problems


def generate_html_report():
    """Build the single-page Technical Signal HTML and write it to
    OUTPUT_HTML."""
    payload = build_payload()
    # "</" is escaped as "<\/" (a valid JSON escape) so no string inside
    # the payload can ever terminate the <script type="application/json"> tag.
    payload_json = json.dumps(_sanitize_json(payload), allow_nan=False).replace("</", "<\\/")

    html = HTML_TEMPLATE.replace("__REPORT_DATA_JSON__", payload_json)
    html = html.replace("__REPORT_JS__", REPORT_JS)

    OUTPUT_HTML.write_text(html, encoding="utf-8")

    if not OUTPUT_HTML.exists():
        raise RuntimeError(f"HTML generation finished but file was not created: {OUTPUT_HTML}")

    n_stocks = sum(1 for k in payload["instruments"] if k.startswith("STOCK:"))
    n_sectors = sum(1 for k in payload["instruments"] if k.startswith("SECTOR:"))
    problems = validate_output(payload)

    print(f"Created: {OUTPUT_HTML.resolve()}")
    print(f"  File size: {OUTPUT_HTML.stat().st_size:,} bytes ({OUTPUT_HTML.stat().st_size / 1024:.1f} KB)")
    print(f"  Instruments: {len(payload['instruments'])} "
          f"(NEPSE: {'ok' if payload['default_key'] else 'MISSING'} | Stocks: {n_stocks} | Sectors: {n_sectors})")
    if payload["meta"]["warnings"]:
        for w in payload["meta"]["warnings"]:
            print(f"  WARNING: {w}")
    if problems:
        for p in problems:
            print(f"  VALIDATION WARNING: {p}")
    else:
        print("  Validation: all checks passed")


if __name__ == "__main__":
    generate_html_report()