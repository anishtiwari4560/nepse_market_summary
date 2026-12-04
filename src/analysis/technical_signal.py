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

# ---- NMI shared design system -----------------------------------------------------------------
# Copied VERBATIM from broker_analysis (REPORT_CSS = tokens + layout + components + tables/charts +
# responsive + terminal blocks). Do not edit here: change the Broker Analysis stylesheet and re-copy,
# so all three reports keep one look. Page-specific adaptations live in the page's own <style> block.
NMI_SHARED_CSS = r"""
:root {
  color-scheme: light;
  --bg: #f5f7fb; --surface: #ffffff; --surface-2: #f8fafc; --surface-3: #eef2f7;
  --border: #e2e8f0; --border-strong: #cbd5e1;
  --text: #1e293b; --heading: #0f172a; --muted: #64748b;
  --accent: #2563eb; --accent-soft: #e8f0fe; --accent-ink: #1d4ed8;
  --pos: #059669; --pos-bg: #dcfce7; --neg: #dc2626; --neg-bg: #fee2e2;
  --warn: #92580a; --warn-bg: #fff4dc; --warn-border: #efc46f;
  --shadow: none;
  --radius: 12px; --sb-w: 272px; --top-h: 64px;
  --fs-xs: 12.5px; --fs-sm: 13.5px; --fs-base: 15px; --fs-md: 16px; --fs-lg: 18px; --fs-xl: 26px; --fs-kpi: 26px;
  --font: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --bg: #0a0f1e; --surface: #0f172a; --surface-2: #0c1426; --surface-3: #16213a;
  --border: #1e2a44; --border-strong: #2c3b5c;
  --text: #e2e8f0; --heading: #f8fafc; --muted: #94a3b8;
  --accent: #3b82f6; --accent-soft: #12233f; --accent-ink: #7db3ff;
  --pos: #34d399; --pos-bg: #0d2a22; --neg: #f87171; --neg-bg: #2d1519;
  --warn: #fbbf24; --warn-bg: #2b2210; --warn-border: #5b4414;
  --shadow: none;
}
* { box-sizing: border-box; }
html { -webkit-text-size-adjust: 100%; }
body {
  margin: 0; background: var(--bg); color: var(--text); font: var(--fs-base)/1.55 var(--font);
  transition: background .15s, color .15s;
}
[hidden] { display: none !important; }
.sr-only { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }
a { color: var(--accent-ink); }
button { font-family: inherit; }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }

.sidebar {
  position: fixed; inset: 0 auto 0 0; width: var(--sb-w); z-index: 120;
  background: var(--surface); border-right: 1px solid var(--border);
  display: flex; flex-direction: column; overflow-y: auto; padding: 14px 12px 18px;
}
.sb-brand { display: flex; align-items: center; gap: 10px; padding: 6px 8px 16px; }
.sb-logo {
  width: 34px; height: 34px; border-radius: 9px; background: var(--accent); color: #fff;
  display: grid; place-items: center; font-weight: 800; font-size: 13px; letter-spacing: .5px; flex: none;
}
.sb-title { font-weight: 800; font-size: 15px; letter-spacing: .02em; color: var(--heading); line-height: 1.2; }
.sb-sub { font-size: 12.5px; color: var(--muted); }
.sb-nav { display: flex; flex-direction: column; gap: 2px; }
.nav-item {
  display: flex; align-items: center; gap: 11px; padding: 9px 10px; border-radius: 8px;
  color: var(--muted); text-decoration: none; font-weight: 600; font-size: 14px; line-height: 1.3;
  border-left: 3px solid transparent;
}
.nav-item:hover { background: var(--surface-3); color: var(--heading); }
.nav-item.active { background: var(--accent-soft); color: var(--accent-ink); border-left-color: var(--accent); }
.ni-icon { width: 18px; height: 18px; flex: none; }
.sb-section {
  margin: 20px 10px 6px; font-size: 11.5px; text-transform: uppercase; letter-spacing: .08em;
  color: var(--muted); font-weight: 700;
}
.sb-section-first { margin-top: 4px; }
.sb-pages { padding-bottom: 2px; }
.nav-item.active { font-weight: 700; }
.sb-links { display: flex; flex-direction: column; gap: 2px; }
.sb-links a { padding: 7px 10px; border-radius: 8px; font-size: 13.5px; font-weight: 600; color: var(--muted); text-decoration: none; }
.sb-links a:hover { background: var(--surface-3); color: var(--heading); }

.main { margin-left: var(--sb-w); min-width: 0; }
.topbar {
  position: sticky; top: 0; z-index: 100; height: var(--top-h); display: flex; align-items: center; gap: 14px;
  padding: 0 24px; background: var(--surface); border-bottom: 1px solid var(--border);
}
.tb-title { display: flex; flex-direction: column; min-width: 0; line-height: 1.2; flex: 1 1 auto; }
.tb-app { display: none; font-size: 11.5px; text-transform: uppercase; letter-spacing: .07em; color: var(--accent-ink); font-weight: 700; }
.tb-page { font-size: var(--fs-lg); font-weight: 700; color: var(--heading); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.tb-meta { display: flex; gap: 8px; flex: none; }
.chip {
  display: inline-flex; flex-direction: column; padding: 4px 12px; border: 1px solid var(--border); border-radius: 8px;
  background: var(--surface-2); line-height: 1.3; font-size: var(--fs-sm); color: var(--heading); font-weight: 600;
}
.chip b { font-size: 11.5px; text-transform: uppercase; letter-spacing: .06em; color: var(--muted); font-weight: 700; }
.chip-soft { font-weight: 500; }
.icon-btn {
  width: 36px; height: 36px; flex: none; border: 1px solid var(--border); background: var(--surface-2);
  color: var(--heading); border-radius: 8px; display: inline-flex; align-items: center; justify-content: center;
  cursor: pointer; font-size: 16px;
}
.icon-btn:hover { border-color: var(--accent); }
.btn-icon { width: 20px; height: 20px; }
#menuToggle { display: none; }
.scrim { display: none; position: fixed; inset: 0; background: rgba(5, 10, 20, .55); z-index: 110; }

.content { padding: 24px 28px 64px; max-width: 1500px; margin: 0 auto; }
.view-head h1 { margin: 0 0 16px; font-size: var(--fs-xl); color: var(--heading); letter-spacing: -.01em; }
.view-head p { margin: 0 0 18px; color: var(--muted); font-size: 13.5px; max-width: 860px; }
.report-footer { text-align: center; color: var(--muted); font-size: var(--fs-xs); padding: 26px 0 0; }
.card {
  background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
  padding: 20px 22px; margin-bottom: 18px; min-width: 0;
}
.card-head { display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; margin-bottom: 12px; }
.card-head h2 { margin: 0; font-size: var(--fs-lg); color: var(--heading); }
.card-head h2 small, .card-head small { font-size: var(--fs-xs); font-weight: 600; color: var(--muted); }
.section-note { color: var(--muted); font-size: var(--fs-sm); margin: 0 0 14px; max-width: 880px; }
.lead { font-size: var(--fs-md); line-height: 1.65; margin: 0; }
.grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 18px; margin-bottom: 18px; align-items: stretch; }
.grid-2 > .card, .grid-2 > .stack > .card { margin-bottom: 0; }
.grid-2 > .card { height: 100%; }
.grid-2.grid-lean { grid-template-columns: minmax(0, 5fr) minmax(0, 7fr); }
.grid-2.grid-lean-r { grid-template-columns: minmax(0, 7fr) minmax(0, 5fr); }
.grid-2 table.data-table { min-width: 0; }
.grid-2 table.data-table th, .grid-2 table.data-table td { padding-left: 10px; padding-right: 10px; }
.stack-gap { margin-bottom: 18px; }
.stack { display: flex; flex-direction: column; gap: 18px; min-width: 0; }

.kpi-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: 14px; margin-bottom: 18px; }
.kpi-grid.kpi-board { grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); }
.kpi-card {
  background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
  padding: 16px 18px; min-width: 0;
}
.kpi-card.tone-pos { border-left: 3px solid var(--pos); }
.kpi-card.tone-neg { border-left: 3px solid var(--neg); }
.kpi-card.tone-pos .kpi-value { color: var(--pos); }
.kpi-card.tone-neg .kpi-value { color: var(--neg); }
.kpi-label { font-size: var(--fs-xs); text-transform: uppercase; letter-spacing: .06em; color: var(--muted); font-weight: 700; margin-bottom: 6px; }
.kpi-value { font-size: var(--fs-kpi); line-height: 1.2; font-weight: 700; color: var(--heading); overflow-wrap: anywhere; font-variant-numeric: tabular-nums; }
.kpi-sub { font-size: var(--fs-sm); color: var(--muted); margin-top: 3px; overflow-wrap: anywhere; }
.mini-kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin-bottom: 14px; }
.mini-kpi { background: var(--surface-2); border: 1px solid var(--border); border-radius: 8px; padding: 11px 14px; min-width: 0; }
.mk-label { font-size: var(--fs-xs); text-transform: uppercase; letter-spacing: .05em; color: var(--muted); font-weight: 700; }
.mini-kpi .badge, .kpi-card .badge { white-space: normal; max-width: 100%; }
.mk-value { font-size: var(--fs-md); font-weight: 700; color: var(--heading); margin-top: 2px; overflow-wrap: anywhere; font-variant-numeric: tabular-nums; }
.inline-stat { display: flex; align-items: baseline; gap: 12px; flex-wrap: wrap; margin-bottom: 12px; }
.is-label { font-size: var(--fs-sm); color: var(--muted); text-transform: uppercase; letter-spacing: .05em; font-weight: 700; }
.is-value { font-size: var(--fs-xl); font-weight: 800; color: var(--accent-ink); }

.badge { display: inline-block; padding: 2px 9px; border-radius: 12px; font-weight: 700; font-size: var(--fs-sm); white-space: nowrap; }
.badge.pos { background: var(--pos-bg); color: var(--pos); }
.badge.neg { background: var(--neg-bg); color: var(--neg); }
.badge.neutral { background: var(--surface-3); color: var(--muted); }
.badge.warn { background: var(--warn-bg); color: var(--warn); }
.pos { --tone: var(--pos); }
.neg { --tone: var(--neg); }

.notice { border: 1px solid var(--border); border-left-width: 4px; border-radius: 8px; padding: 12px 16px; margin: 0 0 18px; font-size: var(--fs-sm); background: var(--surface); color: var(--muted); }
.notice.info { border-left-color: var(--accent); }
.notice.warn { border-color: var(--warn-border); border-left-color: var(--warn); background: var(--warn-bg); color: var(--warn); }
.notice strong { color: inherit; }

.tabs { display: flex; flex-wrap: wrap; gap: 4px; border-bottom: 1px solid var(--border); margin: 0 0 14px; }
.tab {
  background: none; border: 0; border-bottom: 2px solid transparent; padding: 10px 16px; margin-bottom: -1px;
  font-size: 14.5px; font-weight: 600; color: var(--muted); cursor: pointer; border-radius: 6px 6px 0 0;
}
.tab:hover { color: var(--heading); background: var(--surface-3); }
.tab.active { color: var(--accent-ink); border-bottom-color: var(--accent); }
.tabs-pill { border-bottom: 0; margin: 0; gap: 6px; }
.tabs-pill .tab { border: 1px solid var(--border); border-radius: 20px; padding: 7px 18px; margin: 0; }
.tabs-pill .tab.active { background: var(--accent-soft); border-color: var(--accent); color: var(--accent-ink); }

.control-row { display: flex; flex-wrap: wrap; align-items: center; gap: 10px 12px; margin-bottom: 8px; }
.control-row label, .control-label { font-weight: 700; font-size: 14px; color: var(--muted); }
.control-hint { font-size: var(--fs-sm); color: var(--muted); }
.control-row input[type="text"], .search-box input.row-filter {
  padding: 9px 12px; border: 1px solid var(--border-strong); border-radius: 8px; font-size: 14.5px;
  background: var(--surface-2); color: var(--text); min-width: 220px; font-family: inherit;
}
.control-row input[type="text"]:focus, .search-box input.row-filter:focus { border-color: var(--accent); outline: none; box-shadow: 0 0 0 3px var(--accent-soft); }
.search-box { margin-bottom: 12px; }
.search-box input.row-filter { width: 100%; max-width: 380px; }
.btn-link { font-size: var(--fs-sm); font-weight: 700; color: var(--accent-ink); text-decoration: none; padding: 4px 10px; border: 1px solid var(--border-strong); border-radius: 16px; }
.btn-link:hover { background: var(--accent-soft); }
.view-all-wrap { text-align: center; padding: 10px 0 0; }
.view-all-btn {
  background: transparent; border: 1px solid var(--accent); color: var(--accent-ink); border-radius: 18px;
  padding: 6px 18px; font-size: var(--fs-sm); font-weight: 700; cursor: pointer;
}
.view-all-btn:hover { background: var(--accent-soft); }

.insight-list { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 10px; }
.insight { display: grid; grid-template-columns: 10px 1fr; gap: 10px; font-size: var(--fs-base); line-height: 1.55; }
.insight-dot { width: 8px; height: 8px; border-radius: 50%; margin-top: 7px; background: var(--accent); }
.insight.pos .insight-dot { background: var(--pos); }
.insight.neg .insight-dot { background: var(--neg); }
.insight-card.pos { border-top: 3px solid var(--pos); }
.insight-card.neg { border-top: 3px solid var(--neg); }
.insight-card.info { border-top: 3px solid var(--accent); }

.methodology-list { margin: 0; padding-left: 19px; }
.methodology-list li { margin-bottom: 8px; font-size: 14.5px; color: var(--muted); line-height: 1.55; }
.methodology-list strong { color: var(--text); }

.pdefs { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 10px; }
.pdef { display: grid; grid-template-columns: auto 1fr; gap: 2px 10px; padding: 10px 12px; border: 1px solid var(--border); border-radius: 8px; background: var(--surface-2); }
.pdef-label { grid-row: span 2; font-size: 20px; font-weight: 800; color: var(--accent-ink); align-self: center; }
.pdef-text { font-size: var(--fs-sm); color: var(--muted); }
.pdef-range { font-size: var(--fs-sm); font-weight: 600; color: var(--heading); font-variant-numeric: tabular-nums; }
.pdef-warn { grid-column: 1 / -1; font-size: var(--fs-xs); color: var(--warn); font-weight: 700; }
.pdef.is-capped { border-color: var(--warn-border); background: var(--warn-bg); }
.history-panels > div { min-width: 0; }
.table-wrap { overflow: auto; -webkit-overflow-scrolling: touch; border: 1px solid var(--border); border-radius: 8px; background: var(--surface); }
.table-wrap:focus-visible { outline-offset: 0; }
table.data-table { width: 100%; border-collapse: separate; border-spacing: 0; font-size: 14px; min-width: 520px; }
table.data-table th {
  position: sticky; top: 0; z-index: 1; background: var(--surface-3); color: var(--muted); text-align: left;
  padding: 11px 14px; font-size: var(--fs-xs); font-weight: 700; text-transform: uppercase; letter-spacing: .05em;
  white-space: nowrap; border-bottom: 1px solid var(--border-strong);
}
table.data-table td { padding: 10px 14px; border-bottom: 1px solid var(--border); white-space: nowrap; color: var(--text); }
table.data-table tbody tr:last-child td { border-bottom: 0; }
table.data-table tbody tr:hover td { background: var(--surface-2); }
table.data-table .num { text-align: right; font-variant-numeric: tabular-nums; }
table.sortable-table th.sortable { cursor: pointer; user-select: none; }
table.sortable-table th.sortable:hover { color: var(--accent-ink); }
.sort-arrow { display: inline-block; margin-left: 4px; font-size: 10px; }
table.matrix-table th, table.matrix-table td { text-align: center; }
.matrix-wrap { max-height: 440px; }
table.kv-table { min-width: 0; }
table.kv-table td.kv-key { font-weight: 600; color: var(--muted); width: 55%; }

.chart { display: flex; flex-direction: column; gap: 9px; }
.legend { display: flex; gap: 16px; margin-bottom: 10px; font-size: var(--fs-sm); color: var(--muted); }
.lg { display: inline-flex; align-items: center; gap: 6px; }
.sw { width: 10px; height: 10px; border-radius: 3px; display: inline-block; }
.sw.pos { background: var(--pos); } .sw.neg { background: var(--neg); }
.dbar, .sbar { display: grid; grid-template-columns: 96px minmax(0, 1fr) 92px; align-items: center; gap: 12px; font-size: 14px; }
.pbar { display: grid; grid-template-columns: 96px minmax(0, 1fr); align-items: center; gap: 12px; font-size: 14px; }
.b-label { color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; font-weight: 600; }
.b-val { text-align: right; font-weight: 700; font-variant-numeric: tabular-nums; color: var(--heading); }
.b-val.pos { color: var(--pos); } .b-val.neg { color: var(--neg); }
.b-track { height: 14px; background: var(--surface-3); border-radius: 6px; overflow: hidden; display: block; }
.dbar .b-track { display: grid; grid-template-columns: 1fr 1fr; }
.b-half { display: flex; height: 100%; align-items: stretch; }
.b-left { justify-content: flex-end; border-right: 1px solid var(--border-strong); }
.b-fill { display: block; height: 100%; min-width: 2px; }
.b-fill.pos { background: var(--pos); } .b-fill.neg { background: var(--neg); } .b-fill.accent { background: var(--accent); }
.b-left .b-fill { border-radius: 6px 0 0 6px; } .b-right .b-fill { border-radius: 0 6px 6px 0; }
.sbar .b-fill, .p-row .b-fill { border-radius: 6px; }
.p-bars { display: flex; flex-direction: column; gap: 3px; min-width: 0; }
.p-row { display: grid; grid-template-columns: minmax(0, 1fr) 72px; align-items: center; gap: 8px; }
.p-row .b-track { height: 8px; }
.p-row em { font-style: normal; font-size: var(--fs-xs); color: var(--muted); text-align: right; font-variant-numeric: tabular-nums; }
.score { display: inline-flex; align-items: center; gap: 8px; }
.score-track { width: 56px; height: 6px; background: var(--surface-3); border-radius: 4px; overflow: hidden; display: inline-block; }
.score-track i { display: block; height: 100%; background: var(--accent); }
@media (max-width: 1280px) { .grid-2.grid-lean, .grid-2.grid-lean-r { grid-template-columns: minmax(0, 1fr); } }
@media (max-width: 1200px) { .grid-2.grid-wide { grid-template-columns: minmax(0, 1fr); } }
@media (max-width: 1100px) { .grid-2, .grid-2.grid-lean, .grid-2.grid-lean-r { grid-template-columns: minmax(0, 1fr); } .grid-2 > .card { height: auto; } }
@media (max-width: 900px) {
  .main { margin-left: 0; }
  #menuToggle { display: inline-flex; }
  .sidebar {
    transform: translateX(-102%); visibility: hidden; box-shadow: none;
    transition: transform .2s ease, visibility 0s linear .2s; width: min(86vw, 300px);
  }
  body.nav-open .sidebar { transform: none; visibility: visible; transition: transform .2s ease; box-shadow: 6px 0 28px rgba(0, 0, 0, .35); }
  body.nav-open .scrim { display: block; }
  body.nav-open { overflow: hidden; }
  .content { padding: 18px 16px 56px; }
  .topbar { padding: 0 14px; gap: 10px; }
  .tb-app { display: block; }
  .tb-title { gap: 1px; }
}
@media (max-width: 560px) {
  .tb-app { font-size: 10.5px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .topbar { height: auto; min-height: var(--top-h); flex-wrap: wrap; padding-top: 8px; padding-bottom: 8px; }
  .tb-meta { order: 3; width: 100%; gap: 6px; }
  .tb-meta .chip { flex: 1 1 0; }
  .chip b { font-size: 10.5px; }
  .kpi-grid, .kpi-grid.kpi-board { grid-template-columns: 1fr 1fr; gap: 10px; }
  .kpi-value { font-size: 21px; }
  .card { padding: 16px 15px; }
  .view-head h1 { font-size: 22px; }
  .control-row input[type="text"], .search-box input.row-filter { min-width: 0; width: 100%; max-width: none; }
  .tab { padding: 9px 11px; font-size: 13.5px; }
  .dbar, .sbar { grid-template-columns: 72px minmax(0, 1fr) 78px; gap: 8px; font-size: 13.5px; }
  .pbar { grid-template-columns: 72px minmax(0, 1fr); gap: 8px; }
}
@media (max-width: 380px) { .kpi-grid, .kpi-grid.kpi-board { grid-template-columns: 1fr; } }
@media (prefers-reduced-motion: reduce) { .sidebar { transition: none !important; } }
@media print {
  .sidebar, .topbar, .scrim, .no-print { display: none !important; }
  .main { margin-left: 0; }
}
/* ---- Overview stat strip: the six market KPIs read as one hairline-divided band ---- */
.kpi-grid.kpi-metrics { grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 0; background: var(--surface);
  border: 1px solid var(--border); border-radius: var(--radius); overflow: hidden; }
.kpi-metrics .kpi-card { background: transparent; border: 0; border-radius: 0; padding: 18px 22px;
  border-right: 1px solid var(--border); border-bottom: 1px solid var(--border); }
.kpi-metrics .kpi-card:nth-child(3n) { border-right: 0; }
.kpi-metrics .kpi-card:nth-child(n+4) { border-bottom: 0; }
.kpi-metrics .kpi-value { font-size: 24px; }
.kpi-board .kpi-card { border-radius: var(--radius); }
.badge { border-radius: 6px; padding: 2px 8px; }

/* ---- Tables: sticky header + sticky first column, divider, calm hover ---- */
.table-wrap table.data-table th:first-child, .table-wrap table.data-table td:first-child {
  position: sticky; left: 0; background: var(--surface); border-right: 1px solid var(--border); z-index: 2; }
.table-wrap table.data-table th:first-child { z-index: 4; background: var(--surface-3); }
.table-wrap table.data-table tbody tr:hover td:first-child { background: var(--surface-2); }
table.data-table td, table.data-table th { font-variant-numeric: tabular-nums; }
.b-track { height: 16px; border-radius: 5px; }

/* ---- Terminal search field + suggestion dropdown ---- */
.search-field { position: relative; display: inline-flex; align-items: center; flex: 1 1 300px; max-width: 440px; min-width: 220px; }
.search-field input[type="text"] { width: 100%; max-width: none; height: 44px; padding: 0 40px 0 42px; border-radius: 10px;
  background: var(--surface-2); border: 1px solid var(--border-strong); color: var(--heading);
  font-size: var(--fs-md); font-weight: 600; letter-spacing: .01em; }
.search-field input[type="text"]::placeholder { color: var(--muted); font-weight: 500; }
.search-field .sf-icon { position: absolute; left: 14px; width: 18px; height: 18px; color: var(--muted); pointer-events: none; }
.search-field .sf-clear { position: absolute; right: 8px; width: 28px; height: 28px; border: 0; border-radius: 6px;
  background: transparent; color: var(--muted); font-size: 20px; line-height: 1; cursor: pointer; }
.search-field .sf-clear:hover { background: var(--surface-3); color: var(--heading); }
.combo-list { position: absolute; top: calc(100% + 6px); left: 0; right: 0; z-index: 60; max-height: 320px; overflow: auto;
  background: var(--surface); border: 1px solid var(--border-strong); border-radius: 10px; padding: 6px;
  box-shadow: 0 14px 34px rgba(2, 6, 23, .38); }
.combo-item { display: flex; align-items: center; justify-content: space-between; gap: 12px; padding: 9px 11px;
  border-radius: 7px; cursor: pointer; font-size: 14.5px; color: var(--text); }
.combo-item .ci-main { font-weight: 700; color: var(--heading); }
.combo-item .ci-main mark { background: transparent; color: var(--accent-ink); }
.combo-item .ci-meta { font-size: var(--fs-xs); color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 55%; }
.combo-item.active, .combo-item:hover { background: var(--accent-soft); }
.combo-empty { padding: 14px 11px; color: var(--muted); font-size: 14px; }
.combo-foot { margin-top: 4px; padding: 7px 11px 3px; border-top: 1px solid var(--border); font-size: var(--fs-xs); color: var(--muted); }
.search-box input.row-filter { padding-left: 38px; background-repeat: no-repeat; background-position: 12px center; background-size: 16px;
  background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%2394a3b8' stroke-width='2' stroke-linecap='round'%3E%3Ccircle cx='11' cy='11' r='7'/%3E%3Cpath d='m20 20-3.5-3.5'/%3E%3C/svg%3E"); }

/* ---- Selected-entity bar (broker / stock identity above results) ---- */
.entity-bar { flex: 1 1 100%; display: flex; align-items: center; gap: 12px; flex-wrap: wrap; margin-top: 8px; padding: 12px 16px;
  border: 1px solid var(--border); border-left: 3px solid var(--accent); border-radius: 10px; background: var(--surface-2); }
.entity-bar[hidden] { display: none; }
.entity-bar .eb-name { font-size: 20px; font-weight: 800; color: var(--heading); letter-spacing: .01em; }
.entity-bar .eb-tag { display: inline-block; padding: 2px 10px; border-radius: 6px; font-size: var(--fs-sm); font-weight: 700;
  background: var(--accent-soft); color: var(--accent-ink); }

/* ---- Empty / no-result / loading states ---- */
.empty-note { color: var(--muted); font-size: var(--fs-sm); padding: 16px 18px; margin: 0; text-align: center;
  border: 1px dashed var(--border-strong); border-radius: 10px; background: var(--surface-2); }
p.empty-note[id$="Hint"] { text-align: left; border-style: solid; border-color: var(--warn-border); background: var(--warn-bg); color: var(--warn); font-weight: 600; }
p.empty-note[id$="Hint"][data-state="idle"] { border-color: var(--border-strong); background: var(--surface-2); color: var(--muted); font-weight: 500; }
.skeleton { grid-column: 1 / -1; height: 64px; border-radius: 10px; background: var(--surface-3); animation: nmi-pulse 1.3s ease-in-out infinite; }
@keyframes nmi-pulse { 0%, 100% { opacity: .55; } 50% { opacity: 1; } }
@media (prefers-reduced-motion: reduce) { .skeleton { animation: none; } }

/* ---- Mini KPI tiles: keep currency values on one line on wide screens ---- */
@media (min-width: 701px) {
  .mini-kpis { grid-template-columns: repeat(auto-fill, minmax(190px, 1fr)); }
  .mini-kpi .mk-value { white-space: nowrap; }
}

/* ---- Responsive ---- */
@media (max-width: 1100px) {
  .kpi-grid.kpi-metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .kpi-metrics .kpi-card { border-right: 1px solid var(--border); border-bottom: 1px solid var(--border); }
  .kpi-metrics .kpi-card:nth-child(2n) { border-right: 0; }
  .kpi-metrics .kpi-card:nth-child(n+5) { border-bottom: 0; }
}
@media (max-width: 700px) {
  .tabs { flex-wrap: nowrap; overflow-x: auto; -webkit-overflow-scrolling: touch; scrollbar-width: none; }
  .tabs::-webkit-scrollbar { display: none; }
  .tab { white-space: nowrap; flex: none; }
  .search-field { flex: 1 1 100%; max-width: none; }
  .control-row label, .control-label { flex: 1 1 100%; }
}
@media (max-width: 560px) {
  .kpi-grid.kpi-metrics { grid-template-columns: 1fr; }
  .kpi-metrics .kpi-card, .kpi-metrics .kpi-card:nth-child(2n) { border-right: 0; border-bottom: 1px solid var(--border); }
  .kpi-metrics .kpi-card:last-child { border-bottom: 0; }
  .kpi-metrics .kpi-card:nth-child(n+5) { border-bottom: 1px solid var(--border); }
  .kpi-metrics .kpi-card:last-child { border-bottom: 0; }
}
"""

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Technical Analysis | NEPSE Market Intelligence</title>
<meta name="description" content="Technical analysis lookup (RSI, MACD, support/resistance, Fibonacci) for NEPSE, any stock or any sector on the Nepal Stock Exchange.">
<meta name="robots" content="index, follow">
<meta name="color-scheme" content="dark light">
<script>
/* Apply the shared theme before first paint (same key on all three pages). */
(function(){try{var t=localStorage.getItem('nepse-theme');if(t==='light'||t==='dark'){document.documentElement.setAttribute('data-theme',t);}}catch(e){}})();
</script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/plotly.js/2.29.1/plotly.min.js"></script>
<style>
__NMI_SHARED_CSS__
/* ---- this page's own variable names, mapped onto the shared NMI tokens ---- */
:root{
  --text-muted:var(--muted); --text-faint:var(--muted);
  --accent-2:var(--accent-ink); --accent-bg:var(--accent-soft);
  --blue:var(--accent); --blue-bg:var(--accent-soft);
  --green:var(--pos); --green-bg:var(--pos-bg); --red:var(--neg); --red-bg:var(--neg-bg);
  --float:0 14px 34px rgba(2,6,23,.38); --nav-h:var(--top-h);
}
.pos{color:var(--pos);} .neg{color:var(--neg);}

/* ===== Shared components ===== */
.ts-wrap{max-width:1180px; margin:0 auto;}
.card{background:var(--surface); border:1px solid var(--border); border-radius:var(--radius); padding:22px;}
.sec-title{margin:0 0 14px; font-size:17px; font-weight:700; color:var(--text); letter-spacing:-.005em;}
.lbl{font-size:12.5px; font-weight:700; text-transform:uppercase; letter-spacing:.06em; color:var(--text-muted);}
.na{color:var(--text-faint); font-size:14px;}
.pos{color:var(--green);} .neg{color:var(--red);} .flat{color:var(--text-muted);}
.warn-box{background:var(--red-bg); color:var(--red); border-radius:10px; padding:12px 16px; font-size:14px; margin-bottom:14px;}
.note{border:1px dashed var(--border); border-radius:10px; padding:12px 16px; font-size:14px; color:var(--text-muted);}
.foot-note{font-size:13px; color:var(--text-faint); padding:2px 4px 0; line-height:1.55;}
.stack{display:flex; flex-direction:column; gap:16px;}
.tech-badge{display:inline-block; padding:3px 12px; border-radius:999px; font-weight:700; font-size:13px; white-space:nowrap;}
.tech-badge.tone-pos{background:var(--green-bg); color:var(--green);}
.tech-badge.tone-neg{background:var(--red-bg); color:var(--red);}
.tech-badge.tone-neutral{background:var(--blue-bg); color:var(--blue);}
.kind-badge{display:inline-block; font-size:12.5px; font-weight:700; text-transform:uppercase; letter-spacing:.05em; padding:3px 10px; border-radius:999px; background:var(--blue-bg); color:var(--blue);}
.tech-row{display:flex; justify-content:space-between; align-items:center; gap:10px; padding:7px 0; font-size:15px;}
.tech-row > span:first-child{color:var(--text-muted);}
.tech-row b{font-size:16px; color:var(--text);}
.legend{display:flex; flex-wrap:wrap; gap:6px 16px; font-size:13px; color:var(--text-muted);}
.legend i{display:inline-block; width:10px; height:10px; border-radius:3px; margin-right:6px; vertical-align:-1px;}

/* ===== Tables (shared) ===== */
.tbl-wrap{overflow-x:auto;}
.tbl{width:100%; border-collapse:collapse; font-size:14.5px;}
.tbl th{text-align:left; padding:9px 10px; font-size:12.5px; text-transform:uppercase; letter-spacing:.05em; color:var(--text-muted); border-bottom:1px solid var(--border); white-space:nowrap; font-weight:600;}
.tbl td{padding:11px 10px; border-bottom:1px solid var(--border); color:var(--text); white-space:nowrap;}
.tbl tbody tr:last-child td{border-bottom:none;}
.tbl .num{text-align:right;}

/* ===== Instrument search ===== */
.search-box{position:relative; margin:8px 0 0;}
.search-ic{position:absolute; left:16px; top:50%; transform:translateY(-50%); width:20px; height:20px; color:var(--text-faint); pointer-events:none;}
.search-input{width:100%; padding:16px 50px 16px 48px; font-family:inherit; font-size:16px; border-radius:var(--radius); border:1px solid var(--border); background:var(--surface); color:var(--text); outline:none; transition:border-color .15s, box-shadow .15s;}
.search-input::placeholder{color:var(--text-faint);}
.search-input:focus{border-color:var(--accent); box-shadow:0 0 0 3px var(--accent-bg);}
.search-clear{position:absolute; right:10px; top:50%; transform:translateY(-50%); width:32px; height:32px; border:none; border-radius:8px; background:transparent; color:var(--text-muted); cursor:pointer; display:flex; align-items:center; justify-content:center;}
.search-clear:hover{background:var(--surface-2); color:var(--text);}
.search-clear[hidden]{display:none;}
.search-clear svg{width:16px; height:16px;}
.ac-dropdown{position:absolute; top:calc(100% + 6px); left:0; right:0; background:var(--surface); border:1px solid var(--border); border-radius:var(--radius); max-height:380px; overflow-y:auto; z-index:20; box-shadow:var(--float); padding:6px 0;}
.ac-group{padding:10px 18px 4px; font-size:12.5px; font-weight:700; letter-spacing:.08em; text-transform:uppercase; color:var(--text-faint);}
.ac-item{display:flex; justify-content:space-between; align-items:center; gap:12px; padding:10px 18px; cursor:pointer; font-size:15px;}
.ac-item:hover, .ac-item.hi{background:var(--accent-bg);}
.ac-main{font-weight:600; color:var(--text);}
.ac-main mark{background:transparent; color:var(--accent-2); font-weight:800;}
.ac-right{display:flex; align-items:center; gap:10px; min-width:0;}
.ac-sub{color:var(--text-faint); font-size:13.5px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
.ac-kind{font-size:12.5px; font-weight:700; padding:2px 9px; border-radius:999px; background:var(--blue-bg); color:var(--blue);}
.ac-foot{padding:10px 18px 6px; margin-top:6px; border-top:1px solid var(--border); font-size:13px; color:var(--text-faint);}
.ac-empty{padding:24px 18px; text-align:center; color:var(--text-muted); font-size:14.5px;}
.ac-empty b{display:block; color:var(--text); font-size:15.5px; margin-bottom:4px;}
.sel-bar{display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px 16px; margin:12px 2px 20px; font-size:14px; color:var(--text-muted);}
.sel-info{display:flex; align-items:center; flex-wrap:wrap; gap:8px 10px;}
.sel-info b{color:var(--text); font-size:15px;}
.sel-hint{display:flex; align-items:center; gap:6px; font-size:13px; color:var(--text-faint);}
.kbd{display:inline-block; min-width:22px; padding:1px 6px; text-align:center; border:1px solid var(--border); border-bottom-width:2px; border-radius:6px; background:var(--surface); font-size:12.5px; color:var(--text-muted);}

/* ===== Instrument overview + KPI cards ===== */
.inst-head{display:flex; justify-content:space-between; align-items:flex-end; flex-wrap:wrap; gap:6px 16px; margin-bottom:2px;}
.inst-title{display:flex; align-items:center; flex-wrap:wrap; gap:10px 12px;}
.inst-title h2{margin:0; font-size:28px; line-height:1.2; font-weight:800; letter-spacing:-.015em;}
.sector-chip{font-size:14px; color:var(--text-muted);}
.inst-sub{font-size:14px; color:var(--text-muted);}
.kpi-grid{display:grid; grid-template-columns:repeat(5,minmax(0,1fr)); gap:16px;}
.kpi{padding:18px 20px;}
.kpi .lbl{margin-bottom:8px;}
.kpi-val{font-size:28px; font-weight:800; line-height:1.15; letter-spacing:-.01em; color:var(--text);}
.kpi-val.pos{color:var(--green);} .kpi-val.neg{color:var(--red);}
.kpi-sub{font-size:14px; color:var(--text-muted); margin-top:6px;}
.tri{display:inline-block; font-size:14px; line-height:1; margin-right:2px;}
.verdict-badge{display:inline-block; font-size:14px; font-weight:800; padding:6px 16px; border-radius:999px;}
.verdict-badge.tone-pos{background:var(--green-bg); color:var(--green);}
.verdict-badge.tone-neg{background:var(--red-bg); color:var(--red);}
.verdict-badge.tone-neutral{background:var(--blue-bg); color:var(--blue);}
.kpi-dir .dir-row{display:flex; align-items:center; gap:12px; flex-wrap:wrap; min-height:32px;}
.verdict-why{position:relative;}
.verdict-why summary{list-style:none; cursor:pointer; font-size:13px; color:var(--text-faint); user-select:none;}
.verdict-why summary::-webkit-details-marker{display:none;}
.verdict-why summary::after{content:'why?'; text-decoration:underline dotted;}
.verdict-why[open] summary::after{content:'hide';}
.verdict-why-body{position:absolute; right:0; top:calc(100% + 8px); z-index:15; background:var(--surface); border:1px solid var(--border); border-radius:10px; padding:12px 14px; box-shadow:var(--float); width:270px; font-size:13.5px; color:var(--text-muted);}
.verdict-why-body ul{margin:0; padding-left:18px;}

/* ===== Charts ===== */
.chart-head{display:flex; justify-content:space-between; align-items:baseline; flex-wrap:wrap; gap:6px 16px; margin-bottom:8px;}
.chart-head .sec-title{margin:0;}
.chart-box{width:100%;}

/* ===== Technical momentum state ===== */
.mm-top{display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:18px 32px; margin-bottom:18px;}
.mm-state{font-size:26px; font-weight:800; letter-spacing:-.01em; margin:6px 0 6px; line-height:1.2;}
.mm-state.tone-pos{color:var(--green);} .mm-state.tone-neg{color:var(--red);} .mm-state.tone-neutral{color:var(--blue);} .mm-state.tone-off{color:var(--text-faint);}
.mm-desc{margin:0; font-size:15px; color:var(--text-muted); max-width:62ch;}
.mm-inputs{min-width:260px; flex:0 1 320px;}
.mm-scale{display:grid; grid-template-columns:repeat(5,minmax(0,1fr)); gap:8px;}
.mm-seg{border:1px solid var(--border); border-top:3px solid var(--border); border-radius:10px; padding:10px 8px; font-size:13.5px; line-height:1.3; color:var(--text-faint); text-align:center; display:flex; align-items:center; justify-content:center; min-height:52px;}
.mm-seg.on{font-weight:800;}
.mm-seg.on.tone-pos{border-color:var(--green); background:var(--green-bg); color:var(--green);}
.mm-seg.on.tone-neg{border-color:var(--red); background:var(--red-bg); color:var(--red);}
.mm-seg.on.tone-neutral{border-color:var(--blue); background:var(--blue-bg); color:var(--blue);}

/* ===== RSI / MACD analysis panels ===== */
.an-card{display:grid; grid-template-columns:320px minmax(0,1fr); gap:24px; align-items:start;}
.an-side{display:flex; flex-direction:column; gap:16px; min-width:0;}
.an-side .sec-title{margin:0;}
.an-main{min-width:0;}
.rsi-gauge-wrap{display:flex; flex-direction:column; align-items:center; gap:0;}
.rsi-gauge-num{font-size:30px; line-height:1.1; font-weight:800; color:var(--text);}
.scale{display:flex; flex-direction:column; gap:4px;}
.scale-row{display:flex; align-items:center; gap:10px; padding:7px 10px; border-radius:8px; font-size:14px; color:var(--text-muted); border:1px solid transparent;}
.scale-row .dot{width:9px; height:9px; border-radius:50%; background:var(--border); flex:none;}
.scale-row .rng{margin-left:auto; font-size:13px; color:var(--text-faint);}
.scale-row.on{color:var(--text); font-weight:700; background:var(--surface-2); border-color:var(--border);}
.scale-row.on.tone-pos .dot{background:var(--green);}
.scale-row.on.tone-neg .dot{background:var(--red);}
.scale-row.on.tone-neutral .dot{background:var(--blue);}
.mini-stats{display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:8px;}
.mini-stat{background:var(--surface-2); border:1px solid var(--border); border-radius:10px; padding:10px 12px;}
.mini-stat .lbl{font-size:12.5px; letter-spacing:.04em; margin-bottom:4px;}
.mini-stat .v{font-size:19px; font-weight:800; color:var(--text);}
.cross-desc{margin:4px 0 0; font-size:14px; color:var(--text-muted); line-height:1.5;}

/* ===== Moving averages & volume ===== */
.ma-grid{display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:12px;}
.ma-stat{background:var(--surface-2); border:1px solid var(--border); border-radius:10px; padding:14px 16px;}
.ma-stat .ma-label{font-size:12.5px; text-transform:uppercase; letter-spacing:.05em; color:var(--text-muted); margin-bottom:6px; font-weight:600;}
.ma-stat .ma-val{font-size:20px; font-weight:800; color:var(--text);}
.ma-flags{display:flex; flex-wrap:wrap; gap:8px; margin-top:14px;}
.range-bar-wrap{margin-top:12px;}
.range-bar{position:relative; height:6px; border-radius:4px; background:var(--border);}
.range-bar-marker{position:absolute; top:-5px; width:3px; height:16px; background:var(--accent); border-radius:2px; transform:translateX(-1px);}
.range-bar-labels{display:flex; justify-content:space-between; gap:8px; font-size:13px; color:var(--text-muted); margin-top:8px;}

/* ===== Support & resistance / Fibonacci ===== */
.lv-stats{display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:10px; margin-bottom:18px;}
.lv-stat{background:var(--surface-2); border:1px solid var(--border); border-radius:10px; padding:12px 14px;}
.lv-stat .lbl{font-size:12.5px; letter-spacing:.04em; margin-bottom:4px;}
.lv-stat .v{font-size:18px; font-weight:800; color:var(--text);}
.lv-stat .s{font-size:13.5px; color:var(--text-muted); margin-top:2px;}
.sr-cols{display:grid; grid-template-columns:minmax(0,1fr); gap:24px;}
.sr-col h5{margin:0 0 6px; font-size:13px; font-weight:700; text-transform:uppercase; letter-spacing:.06em; display:flex; align-items:center; gap:8px;}
.sr-col h5::before{content:''; width:10px; height:10px; border-radius:3px; background:currentColor;}
.sr-col.support h5{color:var(--green);}
.sr-col.resistance h5{color:var(--red);}
.sr-empty{color:var(--text-faint); font-size:14px; padding:10px 0;}
.str{display:flex; align-items:center; justify-content:flex-end; gap:8px;}
.str-bar{width:54px; height:6px; border-radius:3px; background:var(--border); overflow:hidden;}
.str-bar i{display:block; height:100%; border-radius:3px;}
.support .str-bar i{background:var(--green);} .resistance .str-bar i{background:var(--red);}
.str b{min-width:34px; text-align:right;}
.nearest-tag{display:inline-block; margin-left:8px; font-size:12.5px; font-weight:700; padding:1px 8px; border-radius:999px; background:var(--blue-bg); color:var(--blue);}
.sr-flags{display:flex; gap:8px; flex-wrap:wrap; margin-top:16px;}
.empty-state{padding:48px 20px; text-align:center; color:var(--text-faint); font-size:15px;}

/* ===== Tabs: all sections visible on desktop, tabbed on phones ===== */
.tab-panel{display:flex; flex-direction:column; gap:16px;}
.tab-panel:empty{display:none;}
.tab-nav{display:none; gap:6px; overflow-x:auto; border-bottom:1px solid var(--border);}
.tab-nav button{white-space:nowrap; border:none; background:transparent; color:var(--text-muted); font-family:inherit; font-size:15px; font-weight:700; padding:10px 14px; cursor:pointer; border-bottom:2px solid transparent;}
.tab-nav button.active{color:var(--accent-2); border-bottom-color:var(--accent);}

@media(max-width:1180px){
  .kpi-grid{grid-template-columns:repeat(3,minmax(0,1fr));}
  .kpi-dir{grid-column:span 2;}
  .an-card{grid-template-columns:minmax(0,1fr);}
}
@media(max-width:820px){
  .mm-scale{grid-template-columns:minmax(0,1fr);}
  .mm-seg{min-height:0; justify-content:flex-start; text-align:left; padding:10px 14px;}
}
@media(max-width:640px){
  h1.report-title{font-size:26px;}
  .inst-title h2{font-size:24px;}
  .kpi-grid{grid-template-columns:repeat(2,minmax(0,1fr)); gap:12px;}
  .kpi{padding:16px;}
  .kpi-val{font-size:24px;}
  .tab-nav{display:flex; gap:2px;}
  .tab-nav button{padding:10px 11px; font-size:14.5px;}
  .tab-panel{display:none;}
  .tab-panel.active{display:flex;}
  .card{padding:18px;}
  .sel-hint{display:none;}
  .mini-stats{grid-template-columns:repeat(3,minmax(0,1fr));}
  .verdict-why-body{right:auto; left:0;}
  .kpi-dir{grid-column:1 / -1;}
}

/* ---- Technical Analysis: components restyled to the shared NMI look ---- */
.ts-wrap{max-width:none; margin:0;}
.card{margin-bottom:0; padding:20px 22px;}
.sec-title{margin:0 0 12px; font-size:var(--fs-lg); font-weight:700; color:var(--heading); letter-spacing:0;}
.lbl{font-size:var(--fs-xs); letter-spacing:.06em;}
.na{color:var(--muted);}
.warn-box{background:var(--warn-bg); color:var(--warn); border:1px solid var(--warn-border); border-left:4px solid var(--warn); border-radius:8px; padding:12px 16px; font-size:var(--fs-sm);}
.note{border:1px dashed var(--border-strong); border-radius:10px; background:var(--surface-2); color:var(--muted); font-size:var(--fs-sm);}
.foot-note{color:var(--muted); font-size:var(--fs-sm);}
.tech-badge,.kind-badge,.nearest-tag,.ac-kind{border-radius:6px;}
.tech-badge{padding:2px 9px; font-size:var(--fs-sm);}
.tech-badge.tone-neutral,.verdict-badge.tone-neutral{background:var(--surface-3); color:var(--muted);}
.kind-badge,.ac-kind,.nearest-tag{background:var(--accent-soft); color:var(--accent-ink);}
.verdict-badge{border-radius:8px; padding:6px 14px;}
.tech-row b{color:var(--heading);}
.kpi-grid{gap:14px;}
.kpi{padding:16px 18px;}
.kpi .lbl{margin-bottom:6px;}
.kpi-val{font-size:var(--fs-kpi); font-weight:700; letter-spacing:0; color:var(--heading); font-variant-numeric:tabular-nums;}
.kpi-val.pos{color:var(--pos);} .kpi-val.neg{color:var(--neg);}
.kpi-sub{font-size:var(--fs-sm); margin-top:3px;}
.inst-title h2{font-size:var(--fs-xl); font-weight:800; color:var(--heading); letter-spacing:-.01em;}
.mini-stat,.ma-stat,.lv-stat{background:var(--surface-2); border:1px solid var(--border); border-radius:8px;}
.mini-stat .v,.ma-stat .ma-val,.lv-stat .v{color:var(--heading); font-weight:700;}
.mm-state{font-weight:700;}
.mm-seg,.scale-row{border-radius:8px;}
.verdict-why-body{border-color:var(--border-strong); border-radius:10px;}

/* tables: bordered wrap, sticky tinted header, calm hover (same as .data-table) */
.tbl-wrap{overflow:auto; -webkit-overflow-scrolling:touch; border:1px solid var(--border); border-radius:8px; background:var(--surface);}
.tbl{border-collapse:separate; border-spacing:0; font-size:14px;}
.tbl th{background:var(--surface-3); color:var(--muted); padding:11px 14px; font-size:var(--fs-xs); font-weight:700; letter-spacing:.05em; border-bottom:1px solid var(--border-strong);}
.tbl td{padding:10px 14px; font-variant-numeric:tabular-nums;}
.tbl tbody tr:hover td{background:var(--surface-2);}

/* search field + suggestion list (same as the terminal search field / combo list) */
.search-box{max-width:520px; margin:0;}
.search-ic{left:14px; width:18px; height:18px; color:var(--muted);}
.search-input{height:44px; padding:0 44px 0 42px; border-radius:10px; background:var(--surface-2); border:1px solid var(--border-strong); color:var(--heading); font-size:var(--fs-md); font-weight:600; letter-spacing:.01em;}
.search-input::placeholder{color:var(--muted); font-weight:500;}
.search-input:focus{border-color:var(--accent); box-shadow:0 0 0 3px var(--accent-soft);}
.search-clear{right:8px; width:28px; height:28px; border-radius:6px;}
.search-clear:hover{background:var(--surface-3); color:var(--heading);}
.ac-dropdown{top:calc(100% + 6px); border:1px solid var(--border-strong); border-radius:10px; padding:6px; box-shadow:var(--float); max-height:320px;}
.ac-group{padding:8px 11px 4px; font-size:var(--fs-xs); letter-spacing:.08em;}
.ac-item{padding:9px 11px; border-radius:7px; font-size:14.5px;}
.ac-item:hover,.ac-item.hi{background:var(--accent-soft);}
.ac-main{color:var(--heading); font-weight:700;}
.ac-main mark{color:var(--accent-ink); font-weight:700;}
.ac-foot{padding:7px 11px 3px; font-size:var(--fs-xs);}
.sel-bar{margin:12px 0 18px;}

/* phone tabs: same underline tabs as the Broker report */
.tab-nav{gap:4px;}
.tab-nav button{font-size:14.5px; font-weight:600; padding:10px 16px; margin-bottom:-1px; border-radius:6px 6px 0 0;}
.tab-nav button:hover{color:var(--heading); background:var(--surface-3);}
.tab-nav button.active{color:var(--accent-ink); border-bottom-color:var(--accent);}
@media(max-width:640px){
  .card{padding:16px 15px;}
  .kpi{padding:14px 16px;}
  .kpi-val{font-size:21px;}
  .tab-nav button{padding:9px 11px; font-size:13.5px;}
  .search-box{max-width:none;}
}
</style>
</head>
<body>

<aside class="sidebar no-print" id="sidebar" aria-label="Primary navigation">
  <div class="sb-brand">
    <span class="sb-logo" aria-hidden="true">NMI</span>
    <div><div class="sb-title">NEPSE MARKET INTELLIGENCE</div><div class="sb-sub">Integrated Market Research Dashboard</div></div>
  </div>
  <div class="sb-section sb-section-first">Reports</div>
  <nav class="sb-nav sb-pages" aria-label="Reports">
    <a class="nav-item sb-link site-link" href="index.html"><svg class="ni-icon" viewBox="0 0 24 24" aria-hidden="true" focusable="false" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M3 3v18h18"/><polyline points="7 14 11 10 14 13 20 7"/></svg><span class="nav-label">Market Summary</span></a>
    <a class="nav-item sb-link site-link" href="broker.html"><svg class="ni-icon" viewBox="0 0 24 24" aria-hidden="true" focusable="false" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M3 21h18"/><path d="M5 21V10"/><path d="M12 21V4"/><path d="M19 21v-8"/></svg><span class="nav-label">Broker Analysis</span></a>
    <a class="nav-item sb-link site-link active" href="tech_signal.html" aria-current="page"><svg class="ni-icon" viewBox="0 0 24 24" aria-hidden="true" focusable="false" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 17 8 11 12 14 17 7 21 10"/><line x1="3" y1="21" x2="21" y2="21"/></svg><span class="nav-label">Technical Analysis</span></a>
  </nav>
  <div class="sb-section">Technical Analysis views</div>
  <nav class="sb-nav" aria-label="Technical Analysis views">
    <a class="nav-item sb-link" href="#lookup"><svg class="ni-icon" viewBox="0 0 24 24" aria-hidden="true" focusable="false" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="7"/><line x1="21" y1="21" x2="16.5" y2="16.5"/></svg><span class="nav-label">Instrument Lookup</span></a>
  </nav>
</aside>
<div id="sbOverlay" class="scrim no-print"></div>

<div class="main">
  <header class="topbar no-print">
    <button type="button" class="icon-btn" id="menuToggle" aria-controls="sidebar" aria-expanded="false" aria-label="Open navigation menu" title="Menu"><svg class="btn-icon" viewBox="0 0 24 24" aria-hidden="true" focusable="false" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><line x1="4" y1="7" x2="20" y2="7"/><line x1="4" y1="12" x2="20" y2="12"/><line x1="4" y1="17" x2="20" y2="17"/></svg></button>
    <div class="tb-title">
      <span class="tb-app">NEPSE MARKET INTELLIGENCE</span>
      <span class="tb-page" id="pageTitle">Technical Analysis</span>
    </div>
    <div class="tb-meta">
      <span class="chip"><b>Trading date</b><span id="chipDate">&mdash;</span></span>
      <span class="chip"><b>Generated</b><span id="chipGenerated">&mdash;</span></span>
    </div>
    <button type="button" class="icon-btn" id="themeToggle" title="Toggle dark / light mode" aria-label="Toggle dark / light mode">&#9790;</button>
  </header>
  <main class="content" id="content">
    <div class="view-head"><h1>Technical Analysis</h1></div>
    <div class="ts-wrap">
      <div id="warnBox"></div>

      <section id="lookup">
        <div class="search-box">
          <svg class="search-ic" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="11" cy="11" r="7"/><path d="M21 21l-4.3-4.3"/></svg>
          <input type="text" id="searchInput" class="search-input" placeholder="Search stock or sector&hellip;" autocomplete="off" spellcheck="false" role="combobox" aria-expanded="false" aria-controls="acDropdown" aria-autocomplete="list">
          <button type="button" id="searchClear" class="search-clear" aria-label="Clear search" hidden><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18"/></svg></button>
          <div class="ac-dropdown" id="acDropdown" role="listbox" hidden></div>
        </div>
        <div class="sel-bar" id="selBar"></div>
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
/* Minimum-history thresholds are injected from the Python config (MIN_HISTORY_FOR) at build time. */
const MIN_HISTORY = {rsi14: __MIN_HISTORY_RSI__, macd: __MIN_HISTORY_MACD__};
const NA = '<span class="na">N/A</span>';
const FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif";

function fmtNum(v, d){ d = (d===undefined)?2:d; return (v===null||v===undefined||isNaN(v)) ? '\u2014' : Number(v).toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d}); }
function escapeHtml(s){ return String(s).replace(/[&<>"']/g, c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }
function isNum(v){ return v!==null && v!==undefined && !isNaN(v); }
function fmtDate(iso){
  if(!iso) return '\u2014';
  const p = String(iso).split('-');
  if(p.length!==3) return escapeHtml(iso);
  const mon = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'][parseInt(p[1],10)-1];
  return p[2] + ' ' + (mon||p[1]) + ' ' + p[0];
}
function lsGet(k){ try{ return localStorage.getItem(k); }catch(e){ return null; } }
function lsSet(k,v){ try{ localStorage.setItem(k,v); }catch(e){} }

/* ---------------- theme (shared localStorage key across all three pages) ---------------- */
function currentTheme(){ return document.documentElement.getAttribute('data-theme') || 'dark'; }
function initTheme(){
  const root = document.documentElement;
  const btn = document.getElementById('themeToggle');
  function themeNow(){ return root.getAttribute('data-theme') === 'light' ? 'light' : 'dark'; }
  function applyIcon(t){
    btn.innerHTML = t === 'dark' ? '&#9790;' : '&#9728;';
    const label = t === 'dark' ? 'Switch to light mode' : 'Switch to dark mode';
    btn.title = label; btn.setAttribute('aria-label', label);
  }
  root.setAttribute('data-theme', lsGet('nepse-theme') === 'light' ? 'light' : 'dark');
  applyIcon(themeNow());
  btn.addEventListener('click', ()=>{
    const next = themeNow() === 'dark' ? 'light' : 'dark';
    root.setAttribute('data-theme', next);
    lsSet('nepse-theme', next);
    applyIcon(next);
    drawCharts(currentInst());
  });
  // Another NEPSE page (same origin) changed the shared theme: follow it.
  window.addEventListener('storage', e=>{
    if(e.key === 'nepse-theme' && (e.newValue === 'light' || e.newValue === 'dark')){
      root.setAttribute('data-theme', e.newValue); applyIcon(e.newValue); drawCharts(currentInst());
    }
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

/* ---------------- chart system (one layout/axis/tooltip definition for all three charts) ---------------- */
function themeColors(){
  const dark = currentTheme() === 'dark';
  return dark
    ? {bg:'#0f172a', grid:'#1e2a44', muted:'#94a3b8', text:'#e2e8f0', accent:'#3b82f6', green:'#34d399', red:'#f87171'}
    : {bg:'#ffffff', grid:'#e2e8f0', muted:'#64748b', text:'#1e293b', accent:'#2563eb', green:'#059669', red:'#dc2626'};
}
const PLOTLY_CONFIG = {responsive:true, displaylogo:false, displayModeBar:false, scrollZoom:false, doubleClick:false, showAxisDragHandles:false, showAxisRangeEntryBoxes:false};
/* Charts show at least 25 date labels on larger screens and at least 10 on
   mobile; nticks only grows with a wider viewport, never below the floor. */
function xNTicks(){
  const mobile = window.innerWidth <= 640;
  const floor = mobile ? 10 : 25;
  return Math.max(floor, Math.round(window.innerWidth / (mobile ? 40 : 55)));
}
function catAxis(t){
  return {type:'category', gridcolor:t.grid, color:t.muted, tickangle:-45, automargin:true, nticks:xNTicks(), fixedrange:true,
          tickfont:{size:12, family:FONT}, showline:false, zeroline:false,
          showspikes:true, spikemode:'across', spikecolor:t.muted, spikethickness:1, spikedash:'dot'};
}
function valAxis(t, extra){
  return Object.assign({gridcolor:t.grid, color:t.muted, zeroline:false, fixedrange:true, tickfont:{size:12, family:FONT}}, extra||{});
}
function baseLayout(extra, opts){
  const t = themeColors();
  opts = opts || {};
  return Object.assign({
    margin:{l:60, r:20, t:opts.legend?36:14, b:46},
    paper_bgcolor:'rgba(0,0,0,0)', plot_bgcolor:'rgba(0,0,0,0)',
    font:{family:FONT, color:t.muted, size:13}, showlegend:false,
    dragmode:false, hovermode:'x unified',
    hoverlabel:{bgcolor:t.bg, bordercolor:t.grid, font:{family:FONT, color:t.text, size:13}},
    xaxis:catAxis(t),
    yaxis:valAxis(t, opts.y),
  }, extra||{});
}

function drawPriceChart(divId, dates, close, sr){
  const t = themeColors();
  const trace = {
    x:dates, y:close, mode:'lines', type:'scatter', name:'Close', fill:'tozeroy',
    line:{color:t.accent, width:2}, fillcolor:t.accent+'14',
    hovertemplate:'Close: %{y:,.2f}<extra></extra>', connectgaps:false,
  };
  const valid = close.filter(isNum);
  let yMin = Math.min(...valid), yMax = Math.max(...valid);

  // Support/Resistance zones as shaded horizontal bands; the y-range
  // widens to include zones outside the plotted Close history's own min/max.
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
  // Marker on the latest available close
  const traces = [trace];
  let li = close.length - 1;
  while(li >= 0 && !isNum(close[li])) li--;
  if(li >= 0){
    traces.push({x:[dates[li]], y:[close[li]], mode:'markers', type:'scatter', hoverinfo:'skip', showlegend:false,
                 marker:{color:t.accent, size:9, line:{color:t.bg, width:2}}});
  }
  const pad = (yMax-yMin)*0.12 || yMax*0.02 || 1;
  Plotly.newPlot(divId, traces, baseLayout({shapes:shapes}, {y:{range:[yMin-pad, yMax+pad]}}), PLOTLY_CONFIG);
}

function drawRsiChart(divId, dates, rsiValues){
  const t = themeColors();
  const refLine = (y, color, dash) => ({
    x:[dates[0], dates[dates.length-1]], y:[y,y], mode:'lines', type:'scatter',
    line:{color:color, width:1, dash:dash||'dot'}, hoverinfo:'skip', showlegend:false,
  });
  const trace = {
    x:dates, y:rsiValues, mode:'lines', type:'scatter', name:'RSI(14)',
    line:{color:t.accent, width:2}, hovertemplate:'RSI (14): %{y:.1f}<extra></extra>', connectgaps:false,
  };
  const band = (y0, y1, color) => ({type:'rect', xref:'paper', x0:0, x1:1, yref:'y', y0:y0, y1:y1, fillcolor:color+'1A', line:{width:0}, layer:'below'});
  const tag = (y, text, color, anchor) => ({xref:'paper', x:0.995, xanchor:'right', yref:'y', y:y, yanchor:anchor, text:text, showarrow:false, font:{size:12, color:color, family:FONT}});
  Plotly.newPlot(divId, [refLine(70,t.red), refLine(50,t.muted,'dash'), refLine(30,t.green), trace], baseLayout({
    shapes:[band(70,100,t.red), band(0,30,t.green)],
    annotations:[tag(70,'Overbought 70',t.red,'bottom'), tag(30,'Oversold 30',t.green,'top')],
  }, {y:{range:[0,100], tickvals:[0,30,50,70,100]}}), PLOTLY_CONFIG);
}

function drawMacdChart(divId, dates, macdValues, signalValues, histValues){
  const t = themeColors();
  const histColors = histValues.map(v => (v===null||v===undefined) ? 'rgba(0,0,0,0)' : (v>=0 ? t.green : t.red));
  const histTrace = {x:dates, y:histValues, type:'bar', name:'Histogram', marker:{color:histColors}, hovertemplate:'Histogram: %{y:.2f}<extra></extra>'};
  const macdTrace = {x:dates, y:macdValues, mode:'lines', type:'scatter', name:'MACD', line:{color:t.accent, width:2}, hovertemplate:'MACD: %{y:.2f}<extra></extra>', connectgaps:false};
  const signalTrace = {x:dates, y:signalValues, mode:'lines', type:'scatter', name:'Signal', line:{color:t.muted, width:1.6, dash:'dash'}, hovertemplate:'Signal: %{y:.2f}<extra></extra>', connectgaps:false};
  const zeroLine = {x:[dates[0], dates[dates.length-1]], y:[0,0], mode:'lines', type:'scatter', line:{color:t.muted, width:1}, hoverinfo:'skip', showlegend:false};
  Plotly.newPlot(divId, [histTrace, zeroLine, macdTrace, signalTrace], baseLayout({
    showlegend:true, legend:{orientation:'h', x:0, y:1.14, font:{size:13, color:t.muted, family:FONT}},
    barmode:'relative',
  }, {legend:true}), PLOTLY_CONFIG);
}

/* Draw (or redraw) the three charts for an instrument. Charts whose
   container is currently hidden (inactive mobile tab) are skipped -- they
   are drawn when the tab is shown, so Plotly never measures a 0px width. */
function currentInst(){ return DATA.instruments[currentKey]; }
function drawCharts(inst){
  if(!inst || !inst.dates || !inst.dates.length) return;
  const vis = id => { const e = document.getElementById(id); return !!e && e.offsetWidth > 0; };
  if(vis('priceChart')) drawPriceChart('priceChart', inst.dates, inst.close, inst.support_resistance);
  if(vis('rsiChart')) drawRsiChart('rsiChart', inst.dates, inst.rsi_14);
  if(vis('macdChart')) drawMacdChart('macdChart', inst.dates, inst.macd, inst.macd_signal, inst.macd_histogram);
}

/* ---------------- shared helpers ---------------- */
function techBadgeTone(label){
  if(!label) return 'neutral';
  const l = label.toLowerCase();
  if(l.includes('bullish') || l.includes('strong') || l.includes('positive') || l==='improving') return 'pos';
  if(l.includes('bearish') || l.includes('negative') || l.includes('weak') || l.includes('oversold')) return 'neg';
  return 'neutral';
}
function badge(label){ return label ? `<span class="tech-badge tone-${techBadgeTone(label)}">${escapeHtml(label)}</span>` : NA; }
function kindLabel(kind){ return kind==='index' ? 'Index' : (kind==='sector' ? 'Sector' : 'Stock'); }
function signedPct(v, d){ return isNum(v) ? (v>=0?'+':'') + fmtNum(v, d===undefined?2:d) + '%' : null; }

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
    {a0:126, a1:54,  color:'var(--blue)'},    // 30-70 neutral
    {a0:54,  a1:0,   color:'var(--red)'},     // 70-100 overbought
  ];
  const arcs = segments.map(s => `<path d="${arcPath(s.a0,s.a1)}" stroke="${s.color}" stroke-width="9" fill="none" stroke-linecap="round" opacity="0.9"/>`).join('');
  let needle = '';
  const numText = isNum(rsi) ? fmtNum(rsi,1) : '\u2014';
  if(isNum(rsi)){
    const p = toXY(angleFor(rsi));
    needle = `<line x1="${cx}" y1="${cy}" x2="${p.x.toFixed(2)}" y2="${p.y.toFixed(2)}" stroke="var(--text)" stroke-width="2.5" stroke-linecap="round"/><circle cx="${cx}" cy="${cy}" r="3.5" fill="var(--text)"/>`;
  }
  return `<svg viewBox="0 0 120 68" width="176" height="100" class="rsi-gauge" role="img" aria-label="RSI ${numText}">${arcs}${needle}</svg>
    <div class="rsi-gauge-num">${numText}</div>`;
}

/* ---------------- Price range bar (period low -- marker -- period high) ---------------- */
function rangeBarHtml(L){
  if(!isNum(L.period_high) || !isNum(L.period_low)) return NA;
  const lo = L.period_low, hi = L.period_high, cur = L.close;
  const pct = (hi>lo) ? Math.max(0, Math.min(100, ((cur-lo)/(hi-lo))*100)) : 50;
  return `
    <div class="range-bar-wrap">
      <div class="range-bar"><div class="range-bar-marker" style="left:${pct.toFixed(1)}%;"></div></div>
      <div class="range-bar-labels">
        <span>${fmtNum(lo)} ${isNum(L.pct_from_low)?`(${L.pct_from_low>=0?'+':''}${fmtNum(L.pct_from_low,1)}%)`:''}</span>
        <span>${fmtNum(hi)} ${isNum(L.pct_from_high)?`(${L.pct_from_high>=0?'+':''}${fmtNum(L.pct_from_high,1)}%)`:''}</span>
      </div>
    </div>`;
}

/* ---------------- Instrument overview + KPI cards ---------------- */
function kpiHtml(label, valHtml, subHtml, extraCls){
  return `<div class="card kpi ${extraCls||''}"><div class="lbl">${label}</div>${valHtml}${subHtml ? `<div class="kpi-sub">${subHtml}</div>` : ''}</div>`;
}
function overviewHtml(inst){
  const L = inst.latest;
  const chAbs = L.day_change_abs, chPct = L.day_change_pct;
  const tone = !isNum(chAbs) ? 'flat' : (chAbs>0?'pos':(chAbs<0?'neg':'flat'));
  const tri = tone==='pos' ? '<span class="tri">&#9650;</span>' : (tone==='neg' ? '<span class="tri">&#9660;</span>' : '');
  const periodKpi = (label, v, sessions) => {
    const s = signedPct(v);
    return kpiHtml(label, s ? `<div class="kpi-val ${v>=0?'pos':'neg'}">${s}</div>` : `<div class="kpi-val">${NA}</div>`, `~${sessions} trading sessions`);
  };
  const verdict = L.technical_verdict;
  const vTone = verdict ? techBadgeTone(verdict==='Mixed' ? 'neutral' : verdict) : 'neutral';
  const reasons = (L.verdict_reasons||[]).map(r=>`<li>${escapeHtml(r)}</li>`).join('');
  const verdictHtml = verdict
    ? `<span class="verdict-badge tone-${vTone}">${escapeHtml(verdict)}</span>
       ${reasons ? `<details class="verdict-why"><summary></summary><div class="verdict-why-body"><ul>${reasons}</ul></div></details>` : ''}`
    : `<span class="verdict-badge tone-neutral">Insufficient Data</span>`;

  return `
    <div>
      <div class="inst-head">
        <div class="inst-title"><h2>${escapeHtml(inst.label)}</h2><span class="kind-badge">${kindLabel(inst.kind)}</span>${inst.sector ? `<span class="sector-chip">${escapeHtml(inst.sector)}</span>` : ''}</div>
        <div class="inst-sub">As of ${escapeHtml(inst.as_of || '\u2014')} &middot; ${inst.history_days} session${inst.history_days===1?'':'s'} on file</div>
      </div>
    </div>
    <div class="kpi-grid">
      ${kpiHtml('Latest Price', `<div class="kpi-val">${fmtNum(L.close)}</div>`, `As of ${escapeHtml(inst.as_of || '\u2014')}`)}
      ${kpiHtml('Day Change', isNum(chAbs) ? `<div class="kpi-val ${tone}">${tri}${fmtNum(Math.abs(chAbs),2)}</div>` : `<div class="kpi-val">${NA}</div>`, isNum(chPct) ? `<span class="${tone}">${chAbs>0?'+':(chAbs<0?'-':'')}${fmtNum(Math.abs(chPct),2)}%</span> vs previous close` : '')}
      ${periodKpi('1 Week', L.period_change_1w, 5)}
      ${periodKpi('1 Month', L.period_change_1m, 22)}
      ${kpiHtml('Technical Direction', `<div class="dir-row">${verdictHtml}</div>`, '', 'kpi-dir')}
    </div>`;
}

/* ---------------- Technical momentum state ---------------- */
const MOMENTUM_STATES = [
  ['Bearish Momentum', 'RSI is below 50 and MACD is below both its signal line and zero.'],
  ['Oversold with Improving Momentum', 'RSI is oversold (30 or below) while MACD is improving versus the prior session.'],
  ['Mixed', 'RSI and MACD readings do not align into a single directional state.'],
  ['Bullish but Potentially Extended', 'RSI is at or above 70 while MACD is above its signal line, so the reading is positive but stretched.'],
  ['Strong Bullish Momentum', 'RSI is above 50 and MACD is above both its signal line and zero.'],
];
function momentumHtml(inst){
  const L = inst.latest;
  const state = L.technical_state;
  const found = MOMENTUM_STATES.find(s => s[0]===state);
  const tone = state ? techBadgeTone(state==='Mixed' ? 'neutral' : state) : 'off';
  const desc = state
    ? (found ? found[1] : 'Combined reading of the RSI and MACD classifications.')
    : 'The combined state needs both an RSI and a MACD reading, which are not yet available for this instrument.';
  const segs = MOMENTUM_STATES.map(s => {
    const on = s[0]===state;
    return `<div class="mm-seg${on?` on tone-${techBadgeTone(s[0]==='Mixed'?'neutral':s[0])}`:''}"${on?' aria-current="true"':''}>${escapeHtml(s[0])}</div>`;
  }).join('');
  return `
    <section class="card">
      <h4 class="sec-title">Technical Momentum State</h4>
      <div class="mm-top">
        <div>
          <div class="mm-state tone-${tone}">${state ? escapeHtml(state) : 'Unavailable'}</div>
          <p class="mm-desc">${escapeHtml(desc)}</p>
        </div>
        <div class="mm-inputs">
          <div class="tech-row"><span>RSI (14)</span>${badge(L.rsi_status)}</div>
          <div class="tech-row"><span>MACD momentum</span>${badge(L.macd_momentum)}</div>
          <div class="tech-row"><span>MACD crossover</span>${L.macd_crossover ? `<span class="tech-badge tone-${L.macd_crossover==='No Crossover'?'neutral':techBadgeTone(L.macd_crossover)}">${escapeHtml(L.macd_crossover)}</span>` : NA}</div>
        </div>
      </div>
      <div class="mm-scale">${segs}</div>
    </section>`;
}

/* ---------------- RSI analysis ---------------- */
const RSI_SCALE = [['Oversold','<30'],['Weak','30\u201340'],['Neutral','40\u201360'],['Strong','60\u201370'],['Overbought','\u226570']];
function rsiAnalysisHtml(inst){
  const L = inst.latest;
  const rows = RSI_SCALE.map(r => {
    const on = L.rsi_status===r[0];
    return `<div class="scale-row${on?` on tone-${techBadgeTone(r[0])}`:''}"><span class="dot"></span><span>${r[0]}</span><span class="rng">${r[1]}</span></div>`;
  }).join('');
  return `
    <section class="card an-card">
      <div class="an-side">
        <h4 class="sec-title">RSI (14)</h4>
        <div class="rsi-gauge-wrap">${rsiGaugeSvg(L.rsi_14)}</div>
        <div class="tech-row"><span>Classification</span>${badge(L.rsi_status)}</div>
        <div class="scale">${rows}</div>
      </div>
      <div class="an-main">
        <div class="chart-head"><span class="lbl">History</span><div class="legend"><span><i style="background:var(--red)"></i>Overbought zone</span><span><i style="background:var(--green)"></i>Oversold zone</span></div></div>
        <div id="rsiChart" class="chart-box" style="height:300px;"></div>
      </div>
    </section>`;
}

/* ---------------- MACD analysis ---------------- */
function crossoverDescription(L){
  if(L.macd_crossover==='Bullish Crossover') return 'MACD crossed above its signal line in the latest session.';
  if(L.macd_crossover==='Bearish Crossover') return 'MACD crossed below its signal line in the latest session.';
  if(L.macd_crossover==='No Crossover'){
    if(isNum(L.macd) && isNum(L.macd_signal)){
      if(L.macd > L.macd_signal) return 'No crossover in the latest session; MACD remains above its signal line.';
      if(L.macd < L.macd_signal) return 'No crossover in the latest session; MACD remains below its signal line.';
    }
    return 'No crossover in the latest session.';
  }
  return 'Not enough history to evaluate a crossover yet.';
}
function macdAnalysisHtml(inst){
  const L = inst.latest;
  const hist = isNum(L.macd_histogram) ? `<span class="${L.macd_histogram>=0?'pos':'neg'}">${fmtNum(L.macd_histogram,2)}</span>` : NA;
  const stat = (label, v) => `<div class="mini-stat"><div class="lbl">${label}</div><div class="v">${v}</div></div>`;
  return `
    <section class="card an-card">
      <div class="an-side">
        <h4 class="sec-title">MACD (12, 26, 9)</h4>
        <div class="mini-stats">
          ${stat('MACD', isNum(L.macd) ? fmtNum(L.macd,2) : NA)}
          ${stat('Signal', isNum(L.macd_signal) ? fmtNum(L.macd_signal,2) : NA)}
          ${stat('Histogram', hist)}
        </div>
        <div>
          <div class="tech-row"><span>Momentum</span>${badge(L.macd_momentum)}</div>
          <div class="tech-row"><span>Crossover</span>${L.macd_crossover ? `<span class="tech-badge tone-${L.macd_crossover==='No Crossover'?'neutral':techBadgeTone(L.macd_crossover)}">${escapeHtml(L.macd_crossover)}</span>` : NA}</div>
          <p class="cross-desc">${escapeHtml(crossoverDescription(L))}</p>
        </div>
      </div>
      <div class="an-main">
        <div class="chart-head"><span class="lbl">History</span><div class="legend"><span><i style="background:var(--green)"></i>Histogram &ge; 0</span><span><i style="background:var(--red)"></i>Histogram &lt; 0</span></div></div>
        <div id="macdChart" class="chart-box" style="height:320px;"></div>
      </div>
    </section>`;
}

/* ---------------- Moving averages + volume ---------------- */
function maSectionHtml(inst){
  const L = inst.latest;
  const maStat = (label, val, status) => `
    <div class="ma-stat">
      <div class="ma-label">${label}</div>
      <div class="ma-val">${isNum(val)?fmtNum(val):NA}</div>
      ${status ? `<span class="tech-badge tone-${status==='Above'?'pos':(status==='Below'?'neg':'neutral')}" style="margin-top:8px;">${escapeHtml(status)}</span>` : ''}
    </div>`;
  const crossFlags = [];
  if(L.golden_cross) crossFlags.push('<span class="tech-badge tone-pos">Golden Cross</span>');
  if(L.death_cross) crossFlags.push('<span class="tech-badge tone-neg">Death Cross</span>');
  const volStat = isNum(L.volume_relative)
    ? `<div class="ma-stat"><div class="ma-label">Volume</div><div class="ma-val">${fmtNum(L.volume_relative,2)}x</div><div class="inst-sub" style="margin-top:4px;">vs average volume</div></div>` : '';
  return `
    <section class="card">
      <h4 class="sec-title">Moving Averages &amp; Volume</h4>
      <div class="ma-grid">
        ${maStat('SMA 20', L.sma_20, L.price_vs_sma_20)}
        ${maStat('SMA 50', L.sma_50, L.price_vs_sma_50)}
        ${maStat('SMA 200', L.sma_200, L.price_vs_sma_200)}
        <div class="ma-stat"><div class="ma-label">Period Range</div>${rangeBarHtml(L)}</div>
        ${volStat}
      </div>
      ${crossFlags.length ? `<div class="ma-flags">${crossFlags.join('')}</div>` : ''}
    </section>`;
}

/* ---------------- Support & Resistance ---------------- */
function srTableHtml(zones, kind, nearestMid){
  if(!zones || !zones.length) return `<div class="sr-empty">No ${kind} zone detected.</div>`;
  const maxScore = Math.max(...zones.map(z => z.strength_score||0), 100);
  const rows = zones.map(z => {
    const react = isNum(z.average_reaction_pct) ? `<span class="${z.average_reaction_pct>=0?'pos':'neg'}">${z.average_reaction_pct>=0?'+':''}${fmtNum(z.average_reaction_pct,2)}%</span>` : '<span class="na">\u2014</span>';
    const w = Math.max(0, Math.min(100, ((z.strength_score||0)/maxScore)*100));
    return `<tr>
      <td><b>${fmtNum(z.low)} &ndash; ${fmtNum(z.high)}</b>${(nearestMid!==null && nearestMid!==undefined && z.mid===nearestMid) ? '<span class="nearest-tag">Nearest</span>' : ''}</td>
      <td class="num">${z.touches}</td>
      <td>${fmtDate(z.last_touch_date)}</td>
      <td class="num">${react}</td>
      <td class="num">${isNum(z.distance_pct) ? fmtNum(z.distance_pct,2)+'%' : '<span class="na">\u2014</span>'}</td>
      <td class="num"><div class="str"><div class="str-bar"><i style="width:${w.toFixed(0)}%"></i></div><b>${fmtNum(z.strength_score,1)}</b></div></td>
    </tr>`;
  }).join('');
  return `<div class="tbl-wrap"><table class="tbl"><thead><tr><th>Zone</th><th class="num">Touches</th><th>Last Touch</th><th class="num">Reaction</th><th class="num">Distance</th><th class="num">Strength</th></tr></thead><tbody>${rows}</tbody></table></div>`;
}
function srSectionHtml(sr){
  if(!sr) return '';
  if(sr.current_price===null || sr.current_price===undefined){
    return `<section class="card"><h4 class="sec-title">Support &amp; Resistance</h4><div class="sr-empty">Not enough historical data yet to detect support/resistance zones.</div></section>`;
  }
  const dash = '\u2014';
  const stat = (label, v, sub) => `<div class="lv-stat"><div class="lbl">${label}</div><div class="v">${v}</div>${sub?`<div class="s">${sub}</div>`:''}</div>`;
  const flags = [];
  if(sr.potential_resistance_breakout) flags.push('<span class="tech-badge tone-pos">Potential Resistance Breakout</span>');
  if(sr.potential_support_breakdown) flags.push('<span class="tech-badge tone-neg">Potential Support Breakdown</span>');
  if(sr.ohlc_available === false) flags.push('<span class="tech-badge tone-neutral">Approximate &mdash; no intraday High/Low data</span>');
  return `
    <section class="card">
      <h4 class="sec-title">Support &amp; Resistance</h4>
      <div class="lv-stats">
        ${stat('Nearest Support', isNum(sr.nearest_support)?fmtNum(sr.nearest_support):dash, isNum(sr.distance_to_support_pct)?fmtNum(sr.distance_to_support_pct,2)+'% below':'')}
        ${stat('Nearest Resistance', isNum(sr.nearest_resistance)?fmtNum(sr.nearest_resistance):dash, isNum(sr.distance_to_resistance_pct)?fmtNum(sr.distance_to_resistance_pct,2)+'% above':'')}
      </div>
      <div class="sr-cols">
        <div class="sr-col support"><h5>Support Zones</h5>${srTableHtml(sr.support,'support',sr.nearest_support)}</div>
        <div class="sr-col resistance"><h5>Resistance Zones</h5>${srTableHtml(sr.resistance,'resistance',sr.nearest_resistance)}</div>
      </div>
      ${flags.length ? `<div class="sr-flags">${flags.join('')}</div>` : ''}
    </section>`;
}

/* ---------------- Fibonacci retracement ---------------- */
function fibLevelRowHtml(lv){
  const relTone = lv.relation==='Above' ? 'pos' : (lv.relation==='Below' ? 'neg' : 'neutral');
  const confTone = lv.confluence==='Support' ? 'pos' : (lv.confluence==='Resistance' ? 'neg' : 'neutral');
  return `
    <tr>
      <td><b>${escapeHtml(lv.level)}</b></td>
      <td class="num">${isNum(lv.price)?fmtNum(lv.price):NA}</td>
      <td class="num">${isNum(lv.distance_pct)?fmtNum(lv.distance_pct,2)+'%':NA}</td>
      <td>${lv.relation?`<span class="tech-badge tone-${relTone}">${escapeHtml(lv.relation)}</span>`:NA}</td>
      <td>${(lv.confluence && lv.confluence!=='No')?`<span class="tech-badge tone-${confTone}">${escapeHtml(lv.confluence)}</span>`:'<span class="na">No</span>'}</td>
    </tr>`;
}
function fibSectionHtml(fib){
  if(!fib) return '';
  if(fib.current_price===null || fib.current_price===undefined || !fib.levels || !fib.levels.length){
    return `<section class="card"><h4 class="sec-title">Fibonacci Retracement</h4><div class="sr-empty">Not enough confirmed swing structure yet to compute Fibonacci levels.</div></section>`;
  }
  const coreLevels = fib.levels.filter(lv => lv.level!=='0.0%' && lv.level!=='100.0%');
  const rows = coreLevels.map(fibLevelRowHtml).join('');
  const ohlcFlag = fib.ohlc_available===false
    ? `<div class="sr-flags"><span class="tech-badge tone-neutral">Approximate &mdash; no intraday High/Low data</span></div>` : '';
  const stat = (label, v, sub) => `<div class="lv-stat"><div class="lbl">${label}</div><div class="v">${v}</div>${sub?`<div class="s">${sub}</div>`:''}</div>`;
  const nearest = fib.nearest_fib_pct
    ? stat('Nearest Level', `${escapeHtml(fib.nearest_fib_pct)}${isNum(fib.nearest_fib_price)?' &middot; '+fmtNum(fib.nearest_fib_price):''}`,
           (isNum(fib.nearest_distance_pct)?fmtNum(fib.nearest_distance_pct,2)+'% away':'') + ((fib.nearest_confluence && fib.nearest_confluence!=='No')?' &middot; '+escapeHtml(fib.nearest_confluence)+' confluence':''))
    : '';
  const trendTone = fib.trend==='Upward' ? 'pos' : (fib.trend==='Downward' ? 'neg' : 'flat');
  return `
    <section class="card">
      <h4 class="sec-title">Fibonacci Retracement</h4>
      <div class="lv-stats">
        ${stat('Swing Low', fmtNum(fib.swing_low))}
        ${stat('Swing High', fmtNum(fib.swing_high))}
        ${stat('Current Price', fmtNum(fib.current_price))}
        ${stat('Trend', `<span class="${trendTone}">${escapeHtml(fib.trend||'\u2014')}</span>`)}
        ${nearest}
      </div>
      <div class="tbl-wrap">
        <table class="tbl">
          <thead><tr><th>Level</th><th class="num">Price</th><th class="num">Distance</th><th>Relation</th><th>S/R Confluence</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
      ${ohlcFlag}
    </section>`;
}

/* ---------------- Panel assembly ---------------- */
function historyNote(inst){
  const L = inst.latest, n = inst.history_days, need = [];
  if(!isNum(L.rsi_14) && n < MIN_HISTORY.rsi14) need.push(`RSI needs ${MIN_HISTORY.rsi14} sessions`);
  if(!isNum(L.macd) && n < MIN_HISTORY.macd) need.push(`MACD needs ${MIN_HISTORY.macd} sessions`);
  return need.length ? `Limited history for ${escapeHtml(inst.label)}: ${need.join(' and ')} (${n} on file).` : '';
}
function panelHtml(inst){
  const L = inst.latest;
  const note = historyNote(inst);
  return `
    <div class="stack">
      ${overviewHtml(inst)}
      ${note ? `<div class="note">${note}</div>` : ''}

      <div class="tab-nav">
        <button class="active" data-tab="tabOverview">Overview</button>
        <button data-tab="tabIndicators">Indicators</button>
        <button data-tab="tabAverages">Averages</button>
        <button data-tab="tabLevels">Levels</button>
      </div>

      <div id="tabOverview" class="tab-panel active">
        <section class="card">
          <div class="chart-head">
            <h4 class="sec-title">Price</h4>
            <div class="legend"><span><i style="background:var(--accent)"></i>Close</span><span><i style="background:var(--green)"></i>Support zone</span><span><i style="background:var(--red)"></i>Resistance zone</span></div>
          </div>
          <div id="priceChart" class="chart-box" style="height:340px;"></div>
        </section>
        ${momentumHtml(inst)}
      </div>

      <div id="tabIndicators" class="tab-panel">
        ${rsiAnalysisHtml(inst)}
        ${macdAnalysisHtml(inst)}
      </div>

      <div id="tabAverages" class="tab-panel">${maSectionHtml(inst)}</div>

      <div id="tabLevels" class="tab-panel">
        ${srSectionHtml(inst.support_resistance)}
        ${fibSectionHtml(inst.fibonacci)}
      </div>

      <div class="foot-note">Descriptive technical classification only &mdash; not a trading recommendation. Support/resistance strength scores (touches, reaction, recency, volume, proximity) and Fibonacci levels are relative technical references, not probabilities.</div>
    </div>`;
}

function initTabs(root){
  const nav = root.querySelector('.tab-nav');
  if(!nav) return;
  const buttons = Array.from(nav.querySelectorAll('button'));
  buttons.forEach(btn => btn.addEventListener('click', () => {
    buttons.forEach(b=>b.classList.remove('active'));
    root.querySelectorAll('.tab-panel').forEach(p=>p.classList.remove('active'));
    btn.classList.add('active');
    root.querySelector('#'+btn.getAttribute('data-tab')).classList.add('active');
    drawCharts(currentInst()); // charts in a newly shown tab are drawn at their real width
  }));
}

let currentKey = DATA.default_key;

function updateSelBar(){
  /* The instrument header below already names the selection, so this bar
     shows what can be searched plus the keyboard shortcuts (no repetition). */
  const bar = document.getElementById('selBar');
  const sug = DATA.suggestions || [];
  const n = k => sug.filter(s => s.kind===k).length;
  const parts = [];
  if(n('index')) parts.push(n('index') + ' index');
  if(n('stock')) parts.push(n('stock') + ' stock' + (n('stock')===1?'':'s'));
  if(n('sector')) parts.push(n('sector') + ' sector' + (n('sector')===1?'':'s'));
  bar.innerHTML = `
    <div class="sel-info"><span>Searchable: ${parts.join(' &middot; ') || 'no instruments'}</span></div>
    <div class="sel-hint no-print"><span class="kbd">&uarr;</span><span class="kbd">&darr;</span> navigate <span class="kbd">Enter</span> select <span class="kbd">Esc</span> close</div>`;
}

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
  drawCharts(inst);
}

/* ---------------- single search box with suggestions ---------------- */
function initSearch(){
  const input = document.getElementById('searchInput');
  const dropdown = document.getElementById('acDropdown');
  const clearBtn = document.getElementById('searchClear');
  const all = DATA.suggestions || [];
  const GROUP = {index:'Index', stock:'Stocks', sector:'Sectors'};
  let hiIdx = -1;

  function updateClear(){ clearBtn.hidden = !input.value; }
  function closeDropdown(){
    dropdown.hidden = true; dropdown.innerHTML = ''; hiIdx = -1;
    input.setAttribute('aria-expanded','false'); input.removeAttribute('aria-activedescendant');
  }
  function allMatches(q){
    if(!q) return all.slice(0, 10);
    const ql = q.toLowerCase();
    return all.filter(s => s.label.toLowerCase().includes(ql) || (s.sub||'').toLowerCase().includes(ql));
  }
  function matchesFor(q){ return q ? allMatches(q).slice(0, 12) : allMatches(q); }
  function hl(text, q){
    if(!q) return escapeHtml(text);
    const i = text.toLowerCase().indexOf(q.toLowerCase());
    if(i < 0) return escapeHtml(text);
    return escapeHtml(text.slice(0,i)) + '<mark>' + escapeHtml(text.slice(i, i+q.length)) + '</mark>' + escapeHtml(text.slice(i+q.length));
  }
  function renderDropdown(q){
    const matches = matchesFor(q);
    dropdown.hidden = false; hiIdx = -1;
    input.setAttribute('aria-expanded','true');
    if(!matches.length){
      const eg = all.find(s => s.kind==='stock');
      dropdown.innerHTML = `<div class="ac-empty"><b>No matching stock or sector</b>Try a stock symbol${eg ? ' such as ' + escapeHtml(eg.label) : ''} or a sector name.</div>`;
      return;
    }
    let html = '', lastKind = null;
    matches.forEach((s, i) => {
      if(s.kind !== lastKind){ html += `<div class="ac-group" role="presentation">${GROUP[s.kind]||'Other'}</div>`; lastKind = s.kind; }
      html += `<div class="ac-item" role="option" id="ac-opt-${i}" data-key="${escapeHtml(s.key)}">
        <span class="ac-main">${hl(s.label, q)}</span>
        <span class="ac-right">${s.sub && s.kind==='stock' ? `<span class="ac-sub">${hl(s.sub, q)}</span>` : ''}<span class="ac-kind">${kindLabel(s.kind)}</span></span>
      </div>`;
    });
    const total = allMatches(q).length;
    const foot = q ? (total > matches.length ? `Showing ${matches.length} of ${total} matches \u2014 keep typing to narrow` : `${total} match${total===1?'':'es'}`) : 'Suggestions \u2014 start typing to search';
    dropdown.innerHTML = html + `<div class="ac-foot">${foot}</div>`;
  }
  function selectSuggestion(s){
    input.value = s.label;
    updateClear();
    closeDropdown();
    renderPanel(s.key);
  }

  input.addEventListener('input', ()=>{
    updateClear();
    const q = input.value.trim();
    if(!q){ closeDropdown(); renderPanel(DATA.default_key); return; }
    renderDropdown(q);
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
    e.preventDefault();
  });

  input.addEventListener('focus', ()=> renderDropdown(input.value.trim()));
  input.addEventListener('blur', ()=> setTimeout(closeDropdown, 120));

  clearBtn.addEventListener('click', ()=>{
    input.value = ''; updateClear(); closeDropdown();
    renderPanel(DATA.default_key);
    input.focus();
  });

  /* Keyboard: Arrow Up/Down to move, Enter to select (empty box + Enter -> NEPSE), Esc to close. */
  const acItems = ()=>Array.from(dropdown.querySelectorAll('.ac-item'));
  function setHi(i){
    const its = acItems();
    its.forEach(e=>e.classList.remove('hi'));
    if(!its.length){ hiIdx = -1; return; }
    hiIdx = (i + its.length) % its.length;
    its[hiIdx].classList.add('hi');
    input.setAttribute('aria-activedescendant', its[hiIdx].id);
    its[hiIdx].scrollIntoView({block:'nearest'});
  }
  input.addEventListener('keydown', e=>{
    if(e.key === 'ArrowDown' || e.key === 'ArrowUp'){
      e.preventDefault();
      if(dropdown.hidden){ renderDropdown(input.value.trim()); }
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
}

/* ---------------- boot ---------------- */
initTheme();
initNav();
(function(){
  const base = DATA.default_key ? DATA.instruments[DATA.default_key] : null;
  const tradingDate = base && base.as_of ? base.as_of : null;
  const chipDate = document.getElementById('chipDate');
  if(chipDate) chipDate.textContent = tradingDate || '\u2014';
  const chipGen = document.getElementById('chipGenerated');
  if(chipGen) chipGen.textContent = DATA.meta.generated_at;
})();
if(DATA.meta.warnings && DATA.meta.warnings.length){
  document.getElementById('warnBox').innerHTML = DATA.meta.warnings.map(w=>`<div class="warn-box">${escapeHtml(w)}</div>`).join('');
}
updateSelBar();
initSearch();
if(DATA.default_key){
  renderPanel(DATA.default_key);
} else {
  document.getElementById('panelRoot').innerHTML = '<div class="card"><div class="empty-state">No NEPSE data available. Search for a stock or sector above.</div></div>';
}

/* Redraw ONLY the charts on viewport changes (so the tick-count floor in
   xNTicks() is re-applied) without rebuilding the panel -- the active
   tab, scroll position and any open details are preserved. Debounced. */
let _resizeTimer;
window.addEventListener('resize', ()=>{
  clearTimeout(_resizeTimer);
  _resizeTimer = setTimeout(()=>{ drawCharts(currentInst()); }, 250);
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
    if any(ph in html for ph in ("__REPORT_DATA_JSON__", "__REPORT_JS__", "__NMI_SHARED_CSS__", "__MIN_HISTORY_RSI__", "__MIN_HISTORY_MACD__")):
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
    if not re.search(r'<a class="[^"]*\bactive\b[^"]*" href="tech_signal.html"', html):
        problems.append("Technical Analysis is not marked as the active sidebar page.")

    # Shared theme key and required JS hooks
    if "nepse-theme" not in html:
        problems.append("Shared theme key 'nepse-theme' not found.")
    for hook in ("searchInput", "acDropdown", "panelRoot", "themeToggle", "menuToggle", "sidebar", "sbOverlay",
                 "priceChart", "rsiChart", "macdChart", "searchClear", "selBar"):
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
    html = html.replace("__NMI_SHARED_CSS__", NMI_SHARED_CSS)
    html = (html.replace("__MIN_HISTORY_RSI__", str(MIN_HISTORY_FOR["rsi14"]))
                .replace("__MIN_HISTORY_MACD__", str(MIN_HISTORY_FOR["macd"])))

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