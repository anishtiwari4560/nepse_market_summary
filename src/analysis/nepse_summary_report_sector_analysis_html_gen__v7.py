"""
NEPSE Market Intelligence - Market Summary (landing page)
Generates: <PROJECT_ROOT>/reports/show/index.html  (overwritten on every run)
"""

from pathlib import Path
from datetime import date, datetime
import re
import json
import math
import difflib
import numpy as np
import pandas as pd

# ============================================================
# 1. Configuration
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]

CSV_PATH = PROJECT_ROOT / "data" / "raw" / "market_summary" / "market_summary.csv"

OUTPUT_DIR = PROJECT_ROOT / "reports" / "show"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TODAY = date.today()
# Fixed filename (no date stamp): every run overwrites the landing page.
OUTPUT_HTML = OUTPUT_DIR / "index.html"

# ============================================================
# ADDITIONAL SECTOR ANALYSIS
# ------------------------------------------------------------
# This section is added from sector_analysis.ipynb.
# The original NEPSE summary-report logic above remains unchanged.
# Each sector is reported separately; index level and % change are combined in one chart.
# ============================================================
SECTOR_CSV_PATH = PROJECT_ROOT / "data" / "raw" / "sector_summary" / "sector_data.csv"
SECTOR_RECENT_DAYS = 7

# ============================================================
# TOP GAINERS / LOSERS ANALYSIS — from top_least.py
# ------------------------------------------------------------
# Uses the same historic stock-data source and logic as
# top_least.py, but renders the results directly in the PDF.
# ============================================================
HISTORIC_STOCK_CSV_PATH = (
    PROJECT_ROOT / "data" / "raw" / "historic_stock_data" / "historic_stock_data.csv"
)
TOP_ANALYSIS_DATES = 1

# Market Performance chart / daily table: show at least this many of
# the most recent trading sessions. If the dataset has more than this
# many sessions available, all of it is still loaded into memory
# (nepse_full) for the longer-horizon Market Intelligence averages
# (5D/20D/60D) and technical indicators, but the chart/day-table
# window itself is trimmed to the most recent MIN_CHART_DAYS sessions
# so the chart stays readable. If fewer than MIN_CHART_DAYS sessions
# exist, every available session is shown -- nothing is fabricated.
MIN_CHART_DAYS = 20

# The Market Scanner's Top Gainers/Losers/Volume/Turnover and Near
# 52-Week High/Low tabs list every stock (not just a capped top-N) --
# extract_gainers_losers/extract_top_ranked/extract_week52 all take an
# optional row-limit "n" that defaults to None (no cap, full list).
# The tabs paginate client-side instead, 8 rows per page.

# Minimum look-back (trading days) needed before a given technical
# indicator is considered reliable enough to compute/display.
MIN_HISTORY_FOR = {
    "sma20": 20, "sma50": 50, "rsi14": 15, "macd": 35,
    "atr14": 15, "bbands": 20, "vol_avg20": 5,
}

# ============================================================
# 2. Load data — same source used by the notebook
# ============================================================
if not CSV_PATH.exists():
    raise FileNotFoundError(
        f"CSV file not found: {CSV_PATH}\n"
        "Expected: data\\raw\\market_summary\\market_summary.csv"
    )

df = pd.read_csv(CSV_PATH)
# Division-by-zero rows in the source CSV can carry +/-inf; treat as missing.
df = df.replace([np.inf, -np.inf], np.nan)
df["Date"] = pd.to_datetime(df["Date"], format="mixed")
df = df.sort_values("Date").drop_duplicates(subset=["Date"], keep="last")

# Keep every session up to today -- this is the full history, used for
# longer-horizon averages (5D/20D/60D) in Market Intelligence.
nepse_full_df = df[df["Date"].dt.normalize() <= pd.Timestamp(TODAY)].copy()

if nepse_full_df.empty:
    raise ValueError("No NEPSE records found for the selected period.")

# Market Performance chart / daily table window: the most recent
# MIN_CHART_DAYS *trading* days actually present in the data (not a
# calendar-day window, which silently drops sessions around holidays).
# If fewer than MIN_CHART_DAYS sessions exist in the whole dataset,
# every available session is used instead -- never fabricated.
filtered_df = nepse_full_df.tail(MIN_CHART_DAYS).copy()

nepse_full = nepse_full_df[
    [
        "Date",
        "NEPSE_Open",
        "NEPSE_High",
        "NEPSE_Low",
        "NEPSE_Turnover",
        "NEPSE_Close",
        "NEPSE_Pct Change",
    ]
].copy()

nepse = filtered_df[
    [
        "Date",
        "NEPSE_Open",
        "NEPSE_High",
        "NEPSE_Low",
        "NEPSE_Turnover",
        "NEPSE_Close",
        "NEPSE_Pct Change",
    ]
].copy()

nepse["Intraday_Range_%"] = (
    (nepse["NEPSE_High"] - nepse["NEPSE_Low"])
    / nepse["NEPSE_Open"]
) * 100

nepse["Intraday_Range_Points"] = (
    nepse["NEPSE_High"] - nepse["NEPSE_Low"]
)

# Same derived columns on the full (untrimmed) history, needed for the
# 5D/20D/60D comparisons and trend/regime read in Market Intelligence.
nepse_full["Intraday_Range_%"] = (
    (nepse_full["NEPSE_High"] - nepse_full["NEPSE_Low"]) / nepse_full["NEPSE_Open"]
) * 100

# Point change is the actual index movement reported by NEPSE: today's
# close vs. the *previous session's* close (not Close - Open, which is
# only the intraday move and understates/misstates the real point change,
# e.g. showing 1.85 when the actual reported change was 18.8).
# Computed on the full, ascending-sorted history first so the diff() is
# correct even for the first row of the trimmed `nepse` window, then
# copied across by Date -- never recomputed from Open on the trimmed slice.
nepse_full["NEPSE_Point_Change"] = nepse_full["NEPSE_Close"].diff()

nepse = nepse.merge(
    nepse_full[["Date", "NEPSE_Point_Change"]],
    on="Date",
    how="left",
)
# Guard against an edge case where the very first available session in the
# entire dataset falls inside the trimmed window (no prior close exists at
# all) -- fall back to 0.0 rather than leaving/propagating a NaN into KPIs.
nepse["NEPSE_Point_Change"] = nepse["NEPSE_Point_Change"].fillna(0.0)
nepse_full["NEPSE_SMA5"] = nepse_full["NEPSE_Close"].rolling(5, min_periods=5).mean()
nepse_full["NEPSE_SMA20"] = nepse_full["NEPSE_Close"].rolling(20, min_periods=20).mean()
nepse_full["NEPSE_SMA60"] = nepse_full["NEPSE_Close"].rolling(60, min_periods=60).mean()
nepse_full["NEPSE_Turnover_SMA5"] = nepse_full["NEPSE_Turnover"].rolling(5, min_periods=5).mean()
nepse_full["NEPSE_Turnover_SMA20"] = nepse_full["NEPSE_Turnover"].rolling(20, min_periods=20).mean()
nepse_full["NEPSE_Turnover_SMA60"] = nepse_full["NEPSE_Turnover"].rolling(60, min_periods=60).mean()
nepse_full["NEPSE_Vol20"] = nepse_full["NEPSE_Pct Change"].rolling(20, min_periods=10).std()

# Derived ratios above can still produce inf (e.g. zero Open); clean again.
nepse = nepse.replace([np.inf, -np.inf], np.nan)
nepse_full = nepse_full.replace([np.inf, -np.inf], np.nan)

latest = nepse.iloc[-1]

daily_volatility = nepse["NEPSE_Pct Change"].std()
average_return = nepse["NEPSE_Pct Change"].mean()
average_intraday_range = nepse["Intraday_Range_%"].mean()

# ============================================================
# 2.5 Chart rendering helpers (shared by NEPSE + sector charts)
# ------------------------------------------------------------
# Fixes:
#   - trailing "Index"/"SubIndex" doubling in sector chart titles
#   - first annotation overlapping the chart title (top margin)
#   - consecutive annotations overlapping each other (auto-stagger)
#   - directional shaded fill under the trend line
# ============================================================

_TRAILING_INDEX_RE = re.compile(r"\s*(sub\s*index|subindex|index)\s*$", re.IGNORECASE)


def clean_index_title(name):
    """Turn a raw sector/column name into a display title with any
    trailing 'Index' / 'SubIndex' qualifier stripped, so callers can
    safely append their own ' — ...' suffix without doubling the word
    (e.g. avoids 'Development Bank Index Index')."""
    display = str(name).replace("_", " ").strip()
    display = _TRAILING_INDEX_RE.sub("", display).strip()
    return display

def money_bn(v):
    return f"NPR {v / 1e9:.2f}B"


# ============================================================
# ADDITIONAL SECTOR ANALYSIS — from sector_analysis.ipynb
# ============================================================

def format_sector_turnover(value):
    """Same compact turnover formatting used in sector_analysis.ipynb."""
    if pd.isna(value):
        return "-"
    value = float(value)
    if abs(value) >= 1_000_000_000:
        return f"{value / 1_000_000_000:.2f}B"
    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if abs(value) >= 1_000:
        return f"{value / 1_000:.2f}K"
    return f"{value:.2f}"


def load_sector_analysis_data():
    """
    Load the same sector source used by sector_analysis.ipynb.

    This is intentionally separate from the existing market-summary
    data-loading logic so the original report logic is not changed.
    """
    if not SECTOR_CSV_PATH.exists():
        raise FileNotFoundError(
            f"Sector CSV file not found: {SECTOR_CSV_PATH}\n"
            "Expected: data\\raw\\sector_summary\\sector_data.csv"
        )

    sector_df = pd.read_csv(SECTOR_CSV_PATH)
    sector_df = sector_df.replace([np.inf, -np.inf], np.nan)
    sector_df["Date"] = pd.to_datetime(
        sector_df["Date"],
        format="mixed"
    )
    sector_df = sector_df.sort_values("Date").reset_index(drop=True)

    sector_names = [
        col.replace("_Open", "")
        for col in sector_df.columns
        if col.endswith("_Open")
    ]

    # Same idea as sector_analysis.ipynb: use the latest available
    # market rows rather than combining sectors.
    sector_df = sector_df.tail(SECTOR_RECENT_DAYS).copy()

    return sector_df, sector_names


def compute_sector_breadth(sector_data, sector_names):
    """
    Item 7/8 helper: latest-session % change per sector, plus overall
    advancers/decliners/unchanged counts across all sectors — used for
    the page-1 market-breadth summary and the sector heatmap/ranked
    list at the start of the Sector Analysis section.
    """
    if sector_data.empty:
        return {"advancers": 0, "decliners": 0, "unchanged": 0, "ranked": []}

    latest_row = sector_data.iloc[-1]
    ranked = []
    for sector in sector_names:
        col = f"{sector}_Pct_Change"
        if col not in sector_data.columns:
            continue
        val = pd.to_numeric(latest_row.get(col), errors="coerce")
        if pd.notna(val) and np.isfinite(val):
            ranked.append((sector, float(val)))

    advancers = sum(1 for _, v in ranked if v > 0)
    decliners = sum(1 for _, v in ranked if v < 0)
    unchanged = sum(1 for _, v in ranked if v == 0)
    ranked.sort(key=lambda item: item[1], reverse=True)

    return {
        "advancers": advancers,
        "decliners": decliners,
        "unchanged": unchanged,
        "ranked": ranked,
    }
# ============================================================
# STOCK-LEVEL MARKET BREADTH
# ------------------------------------------------------------
# Advancers / decliners / unchanged counts among the individual
# stocks on the latest trading date — distinct from the sector-index
# breadth on page 1 (which counts how many of the 13 sector indices
# rose/fell). Shown as a stat card directly above every Top Gainers &
# Losers section, market-wide and per sector, with the leading
# advancing/declining script (symbol) called out in each chip. A
# styled "no data" card (same footprint) is used instead when a
# sector has no matching stock-level rows, so every sector page keeps
# the same look rather than only some sectors showing a card.
# ============================================================
def compute_stock_breadth(day_df, pct_col="Pct Change", symbol_col="Symbol"):
    """Advancing / declining / unchanged stock counts for one
    trading day's stock-level rows, plus the top-moving script (symbol)
    on each side."""
    df = day_df.copy()
    df[pct_col] = pd.to_numeric(df[pct_col], errors="coerce")
    df = df.dropna(subset=[pct_col])

    gainers = df[df[pct_col] > 0]
    losers = df[df[pct_col] < 0]
    unchanged = df[df[pct_col] == 0]

    top_advancer = None
    if not gainers.empty and symbol_col in gainers.columns:
        row = gainers.loc[gainers[pct_col].idxmax()]
        top_advancer = (str(row[symbol_col]), float(row[pct_col]))

    top_decliner = None
    if not losers.empty and symbol_col in losers.columns:
        row = losers.loc[losers[pct_col].idxmin()]
        top_decliner = (str(row[symbol_col]), float(row[pct_col]))

    return {
        "advancers": len(gainers),
        "decliners": len(losers),
        "unchanged": len(unchanged),
        "total": len(df),
        "top_advancer": top_advancer,
        "top_decliner": top_decliner,
    }


# ============================================================
# TOP GAINERS / LOSERS — PDF TABLE FUNCTIONS
# ------------------------------------------------------------
# Column handling fix:
# The previous version dropped LTP, VWAP, Trans., Range %, and
# 52 Weeks High/Low at load time -- before any of the report's
# analytical sections could use them. Nothing downstream ever
# referenced those columns after the drop, so this was silent data
# loss. Only genuinely low-value columns are dropped now (S.No,
# Conf. -- confirmed to be an unrelated confidence score, Close -
# LTP / Close - LTP %, 120/180 Days, Range, a stray lowercase
# "date" duplicate). LTP/VWAP/Trans./Range %/52-week fields are
# kept in the working DataFrame; whether they're *displayed* is a
# per-table decision made in the table-building functions below,
# not at load time.
#
# Volume Ratio fix:
# Volume Ratio (today's volume vs. a 20-day average) needs more
# than the 7-day display window to mean anything. This version
# computes the rolling 20-day average volume per symbol from the
# FULL historic file first, and only trims to the display window
# afterward -- so it's a genuine 20-session average, not an
# artifact of whatever window the report happens to display.
# ============================================================

_STOCK_COLUMNS_TO_DROP = [
    "S.No", "Conf.", "Close - LTP", "Close - LTP %",
    "120 Days", "180 Days", "date",
]
# "Range" (intraday High-Low, when the source file has it) is kept --
# it's the input ATR needs. It is a per-table display decision, same
# as the other columns kept here.


def _compute_stock_derived_metrics(stock_df):
    """Add LTP vs VWAP %, Volume Ratio (20-day), 52W Position %, and
    a non-advisory Activity Signal to the full (untrimmed) stock
    history. Must run before the frame is trimmed to the display
    window so Volume Ratio has real history to average over."""
    df = stock_df.sort_values(["Symbol", "Date"]).copy()

    ltp = pd.to_numeric(df.get("LTP"), errors="coerce")
    vwap = pd.to_numeric(df.get("VWAP"), errors="coerce")
    vol = pd.to_numeric(df.get("Vol"), errors="coerce")
    wk_high = pd.to_numeric(df.get("52 Weeks High"), errors="coerce")
    wk_low = pd.to_numeric(df.get("52 Weeks Low"), errors="coerce")

    # LTP vs VWAP % -- guard against zero/NaN VWAP.
    df["LTP_vs_VWAP_Pct"] = np.where(
        vwap.notna() & (vwap != 0) & ltp.notna(),
        (ltp - vwap) / vwap * 100,
        np.nan,
    )

    # 20-day average volume per symbol, computed on full history so
    # it's a genuine trailing 20-session window, not an artifact of
    # whatever display window the caller later trims to.
    if "Vol" in df.columns:
        df["Avg_Volume_20D"] = (
            pd.to_numeric(df["Vol"], errors="coerce")
            .groupby(df["Symbol"])
            .transform(lambda s: s.rolling(20, min_periods=5).mean())
        )
        df["Volume_Ratio"] = np.where(
            df["Avg_Volume_20D"].notna() & (df["Avg_Volume_20D"] != 0) & vol.notna(),
            vol / df["Avg_Volume_20D"],
            np.nan,
        )
    else:
        df["Avg_Volume_20D"] = np.nan
        df["Volume_Ratio"] = np.nan

    # 52W Position % -- guard against a zero/NaN 52-week range.
    wk_range = wk_high - wk_low
    df["Week52_Position_Pct"] = np.where(
        wk_high.notna() & wk_low.notna() & (wk_range != 0) & ltp.notna(),
        (ltp - wk_low) / wk_range * 100,
        np.nan,
    )

    # Distance from 52W High/Low % -- how far the current price sits
    # below the 52-week high, and above the 52-week low. Used directly
    # (as raw %, folded with the actual price) in the dedicated
    # 52-Week Distance Analysis section and shown as raw price levels
    # in the sector Top Movers table.
    df["Distance_From_High_Pct"] = np.where(
        wk_high.notna() & (wk_high != 0) & ltp.notna(),
        (wk_high - ltp) / wk_high * 100,
        np.nan,
    )
    df["Distance_From_Low_Pct"] = np.where(
        wk_low.notna() & (wk_low != 0) & ltp.notna(),
        (ltp - wk_low) / wk_low * 100,
        np.nan,
    )

    def _position_label(row):
        pos = row["Week52_Position_Pct"]
        if pd.isna(pos):
            return "—"
        if pos >= 80:
            dist = row["Distance_From_High_Pct"]
            return f"Near High (-{dist:.0f}%)" if pd.notna(dist) else "Near High"
        if pos <= 20:
            dist = row["Distance_From_Low_Pct"]
            return f"Near Low (+{dist:.0f}%)" if pd.notna(dist) else "Near Low"
        return f"Mid ({pos:.0f}%)"

    df["Week52_Position_Label"] = df.apply(_position_label, axis=1)

    # ------------------------------------------------------------
    # Rule-based Activity Signal (Market Scanner improvements, #3).
    # Analytical labels only -- never "Buy"/"Sell".
    #
    # A pure price move is NOT enough for a "Strong Up/Down" label:
    # it also needs (a) genuine liquidity on the day (turnover and
    # transaction count clear the market-wide session median -- so
    # the bar moves with how active the market was that day, not a
    # fixed number that's meaningless across very different trading
    # days) and (b) volume confirmation (today's volume is
    # meaningfully above its own 20-day average). Without both, a
    # big % move on a handful of trades is labeled a softer
    # "Up (Unconfirmed)"/"Down (Unconfirmed)" instead.
    # "High Volume" is volume relative to the stock's OWN 20-day
    # average (Volume_Ratio), never an absolute share count.
    # ------------------------------------------------------------
    pct_change = pd.to_numeric(df.get("Diff %"), errors="coerce")
    turnover = pd.to_numeric(df.get("Turnover"), errors="coerce")
    trans = pd.to_numeric(df.get("Trans."), errors="coerce")
    vwap_dev = df["LTP_vs_VWAP_Pct"]

    # Liquidity floor is data-driven (session median), computed once
    # per trading date so it adapts to that day's overall activity
    # rather than a hard-coded NPR figure that would go stale.
    med_turnover_by_date = turnover.groupby(df["Date"]).transform("median")
    med_trans_by_date = trans.groupby(df["Date"]).transform("median")

    signal_input = pd.DataFrame({
        "_pct": pct_change,
        "Volume_Ratio": df["Volume_Ratio"],
        "Week52_Position_Pct": df["Week52_Position_Pct"],
        "_turnover": turnover,
        "_trans": trans,
        "_med_turnover": med_turnover_by_date,
        "_med_trans": med_trans_by_date,
        "_vwap_dev": vwap_dev,
    })

    def _signal(row):
        pct = row["_pct"]
        vr = row["Volume_Ratio"]
        wk_pos = row["Week52_Position_Pct"]

        has_liquidity = (
            pd.notna(row["_turnover"]) and pd.notna(row["_med_turnover"])
            and pd.notna(row["_trans"]) and pd.notna(row["_med_trans"])
            and row["_turnover"] >= row["_med_turnover"]
            and row["_trans"] >= row["_med_trans"]
        )
        has_volume_confirmation = pd.notna(vr) and vr >= 1.5

        if pd.notna(wk_pos) and wk_pos >= 95:
            return "Near 52 Week High"
        if pd.notna(wk_pos) and wk_pos <= 5:
            return "Near 52 Week Low"
        if pd.notna(vr) and vr >= 2.0 and has_liquidity:
            return "High Volume"
        if pd.notna(pct) and pct >= 4:
            if has_liquidity and has_volume_confirmation:
                return "Strong Up"
            return "Up (Unconfirmed)"
        if pd.notna(pct) and pct <= -4:
            if has_liquidity and has_volume_confirmation:
                return "Strong Down"
            return "Down (Unconfirmed)"
        if pd.notna(pct) and pct > 0:
            return "Up"
        if pd.notna(pct) and pct < 0:
            return "Down"
        return "Neutral"

    df["Activity_Signal"] = signal_input.apply(_signal, axis=1)

    return df
# ============================================================
# DATA QUALITY
# ------------------------------------------------------------
# - _clean_numeric_nonneg: volume/turnover/transaction counts can
#   never legitimately be negative; a negative value is bad data,
#   not a real observation, so it's converted to NaN (unavailable)
#   rather than displayed or fed into rankings/averages.
# - _validate_stock_consistency: cross-checks Turnover against
#   Vol * VWAP (the two are definitionally related -- turnover is
#   money traded, volume*price is money traded) and flags rows where
#   they diverge far beyond what rounding/multi-price-level trading
#   would explain. Flagged rows are kept (so the stock still shows
#   up everywhere) but marked so the UI can note the figures are
#   unverified rather than silently trusting them.
# - _standardize_sector_label: collapses spelling/case/whitespace
#   variants of the same sector into one canonical label (using the
#   same order/stopword/plural-insensitive matching as the
#   sector_data.csv <-> historic_stock_data.csv matcher below), and
#   normalizes every flavor of "no sector on file" to a single
#   "Unknown" bucket instead of leaving it fragmented.
# ============================================================
def _clean_numeric_nonneg(series):
    s = pd.to_numeric(series, errors="coerce")
    return s.mask(s < 0)


_UNKNOWN_SECTOR_TOKENS = {"", "unknown", "na", "n a", "none", "nan", "-", "null"}


def _standardize_sector_label(raw_value, canonical_labels):
    """Map a raw sector string to a canonical label using the same
    normalized-token matching used for the sector_data.csv <->
    historic_stock_data.csv matcher, so 'baking', 'Banking ', and
    'BANKING' all collapse to one canonical 'Banking' bucket instead
    of appearing as separate/",Unknown" sectors."""
    text = str(raw_value).strip()
    if _normalize_sector_name(text) in {_normalize_sector_name(t) for t in _UNKNOWN_SECTOR_TOKENS if t}:
        return "Unknown"
    if not text or text.lower() in _UNKNOWN_SECTOR_TOKENS:
        return "Unknown"

    target_norm = _normalize_sector_name(text)
    for label in canonical_labels:
        if _normalize_sector_name(label) == target_norm:
            return label

    target_tokens = set(_sector_tokens(text))
    best_label, best_score = None, 0.0
    for label in canonical_labels:
        cand_tokens = set(_sector_tokens(label))
        if not _containment_match(target_tokens, cand_tokens):
            continue
        union = target_tokens | cand_tokens
        score = len(target_tokens & cand_tokens) / len(union) if union else 0.0
        if score > best_score:
            best_label, best_score = label, score
    if best_label is not None and best_score >= 0.4:
        return best_label

    # Conservative character-level fallback for near-miss spellings
    # (e.g. "Baking" -> "Banking") that the token-based tiers above
    # can't catch because there's only one token to compare. A high
    # cutoff plus the same negation-word guard keeps this from ever
    # merging genuinely different sectors like "Life Insurance" and
    # "Non-Life Insurance".
    close = difflib.get_close_matches(target_norm, [
        _normalize_sector_name(l) for l in canonical_labels
    ], n=1, cutoff=0.82)
    if close:
        for label in canonical_labels:
            if _normalize_sector_name(label) == close[0]:
                cand_tokens = set(_sector_tokens(label))
                if not ((target_tokens - cand_tokens) | (cand_tokens - target_tokens)) & _SECTOR_NEGATION_WORDS:
                    return label

    # No confident canonical match -- keep the original text, just
    # title-cased/trimmed for display consistency, rather than
    # forcing it into "Unknown" or an unrelated sector.
    return text.title()


def _validate_stock_consistency(df):
    """Flag (not drop) rows where Turnover is wildly inconsistent
    with Vol * VWAP. A generous 35% tolerance accounts for
    intraday multi-price-level trading; anything beyond that is
    more likely a data-entry problem than genuine market activity."""
    vol = pd.to_numeric(df.get("Vol"), errors="coerce")
    vwap = pd.to_numeric(df.get("VWAP"), errors="coerce")
    turnover = pd.to_numeric(df.get("Turnover"), errors="coerce")
    implied = vol * vwap
    with np.errstate(divide="ignore", invalid="ignore"):
        rel_diff = np.where(
            (implied.notna()) & (implied != 0) & turnover.notna(),
            np.abs(turnover - implied) / implied,
            np.nan,
        )
    df["Data_Suspect"] = pd.Series(rel_diff, index=df.index) > 0.35
    return df


def load_top_gainer_loser_data(canonical_sector_labels=None):
    """Load and prepare stock-level data for the Top Gainers/Losers,
    Top Volume, Top Turnover, and stock-breadth sections."""
    if not HISTORIC_STOCK_CSV_PATH.exists():
        raise FileNotFoundError(
            f"Historic stock CSV file not found: {HISTORIC_STOCK_CSV_PATH}\n"
            "Expected: data\\raw\\historic_stock_data\\historic_stock_data.csv"
        )

    stock_df = pd.read_csv(HISTORIC_STOCK_CSV_PATH)
    # Division-by-zero rows in the source can carry +/-inf; treat as missing.
    stock_df = stock_df.replace([np.inf, -np.inf], np.nan)

    stock_df["Date"] = pd.to_datetime(
        stock_df["Date"],
        format="mixed",
        errors="coerce",
    )
    stock_df = stock_df.dropna(subset=["Date"])

    today = pd.Timestamp.today().normalize()

    stock_df = stock_df[
        stock_df["Date"].dt.normalize() <= today
    ].copy()

    stock_df = stock_df.drop(columns=_STOCK_COLUMNS_TO_DROP, errors="ignore")

    # Data-quality pass: negative volume/turnover/transaction counts
    # are not valid observations -- treat as unavailable, not zero.
    for col in ("Vol", "Turnover", "Trans."):
        if col in stock_df.columns:
            stock_df[col] = _clean_numeric_nonneg(stock_df[col])
    if "52 Weeks High" in stock_df.columns and "52 Weeks Low" in stock_df.columns:
        hi = pd.to_numeric(stock_df["52 Weeks High"], errors="coerce")
        lo = pd.to_numeric(stock_df["52 Weeks Low"], errors="coerce")
        swapped = hi < lo
        stock_df.loc[swapped, ["52 Weeks High", "52 Weeks Low"]] = stock_df.loc[
            swapped, ["52 Weeks Low", "52 Weeks High"]
        ].values

    stock_df = _validate_stock_consistency(stock_df)

    # Sector-label standardization: collapse spelling/case variants
    # and fold every "no sector on file" spelling into one "Unknown".
    if "sector" in stock_df.columns:
        canonical = canonical_sector_labels or []
        raw_values = stock_df["sector"].astype(str).str.strip().unique().tolist()
        label_map = {v: _standardize_sector_label(v, canonical) for v in raw_values}
        stock_df["sector"] = stock_df["sector"].astype(str).str.strip().map(label_map)

    # Derived metrics need real trailing volume/52-week history, so
    # they're computed on the FULL loaded history before the frame
    # is trimmed to the display window below.
    stock_df = _compute_stock_derived_metrics(stock_df)

    # Derived ratios can still yield inf; make sure none survive.
    stock_df = stock_df.replace([np.inf, -np.inf], np.nan)

    latest_7_dates = (
        stock_df["Date"]
        .dt.normalize()
        .drop_duplicates()
        .nlargest(7)
    )

    filtered_stock_df = stock_df[
        stock_df["Date"].dt.normalize().isin(latest_7_dates)
    ].copy()

    filtered_stock_df = filtered_stock_df.sort_values(
        by="Date",
        ascending=False,
    )

    # Same calculation as top_least.py.
    filtered_stock_df["Pct Change"] = filtered_stock_df["Diff %"]

    latest_dates = sorted(filtered_stock_df["Date"].unique())[-TOP_ANALYSIS_DATES:]

    # Full (untrimmed, but sector-standardized/validated) history is
    # also returned -- needed for per-symbol technical indicators
    # (SMA/RSI/MACD/ATR/Bollinger Bands), which require more lookback
    # than the 7-day display window keeps.
    return filtered_stock_df, latest_dates, stock_df


# Column configs for the single full-width Top Volume / Top Turnover
# tables. Each entry: (header, cell-formatter). "value" is always the
# ranking metric itself (Volume or Turnover); the other columns give
# context (price move, price level, transaction count) without
# excluding non-mover stocks the way an old gainer/loser-only split
# used to.
_RANKED_TABLE_COLUMNS = {
    "volume": {
        "sort_col": "Vol",
        "ascending": False,
        "heading_value": "Volume",
        "columns": [
            ("Symbol", "Symbol", lambda v: str(v)),
            ("Volume", "Vol", lambda v: f"{float(v):,.0f}" if pd.notna(v) else "—"),
            ("% Chg.", "Pct Change", lambda v: f"{float(v):+.2f}%" if pd.notna(v) else "—"),
            ("LTP", "LTP", lambda v: f"{float(v):,.2f}" if pd.notna(v) else "—"),
            ("Turnover", "Turnover", lambda v: format_sector_turnover(v)),
            ("Trans.", "Trans.", lambda v: f"{int(v):,}" if pd.notna(v) else "—"),
        ],
        "widths": [10, 24, 30, 24, 24, 30, 26],
    },
    "turnover": {
        "sort_col": "Turnover",
        "ascending": False,
        "heading_value": "Turnover",
        "columns": [
            ("Symbol", "Symbol", lambda v: str(v)),
            ("Turnover", "Turnover", lambda v: format_sector_turnover(v)),
            ("% Chg.", "Pct Change", lambda v: f"{float(v):+.2f}%" if pd.notna(v) else "—"),
            ("Volume", "Vol", lambda v: f"{float(v):,.0f}" if pd.notna(v) else "—"),
            ("Trans.", "Trans.", lambda v: f"{int(v):,}" if pd.notna(v) else "—"),
        ],
        "widths": [10, 24, 34, 24, 34, 30],
    },
}


def build_stock_observations(stock_df, latest_dates):
    """
    Data-driven, factual bullets for the latest trading date, drawn
    from historic_stock_data.csv's derived metrics (Volume Ratio,
    52W Position %). Market-wide only -- not repeated per sector, to
    avoid bloating all 13 sector pages with the same kind of note.
    Purely descriptive; no investment advice.
    """
    if not latest_dates:
        return []

    latest_day_df = stock_df[stock_df["Date"] == latest_dates[-1]].copy()
    if latest_day_df.empty:
        return []

    bullets = []

    vol_df = latest_day_df.dropna(subset=["Vol"])
    if not vol_df.empty:
        top_vol = vol_df.loc[pd.to_numeric(vol_df["Vol"], errors="coerce").idxmax()]
        bullets.append(
            f"The highest-volume stock was {top_vol['Symbol']} with "
            f"{float(top_vol['Vol']):,.0f} shares traded."
        )

    turnover_df = latest_day_df.dropna(subset=["Turnover"])
    if not turnover_df.empty:
        top_turnover = turnover_df.loc[pd.to_numeric(turnover_df["Turnover"], errors="coerce").idxmax()]
        bullets.append(
            f"The highest-turnover stock was {top_turnover['Symbol']} at "
            f"{format_sector_turnover(top_turnover['Turnover'])}."
        )

    if "Volume_Ratio" in latest_day_df.columns:
        unusual = latest_day_df[pd.to_numeric(latest_day_df["Volume_Ratio"], errors="coerce") >= 2.0]
        if not unusual.empty:
            symbols = ", ".join(sorted(unusual["Symbol"].astype(str).unique())[:8])
            more = "" if len(unusual["Symbol"].unique()) <= 8 else ", among others"
            bullets.append(
                f"Unusually high volume (2x+ the 20-day average) was observed in "
                f"{symbols}{more}."
            )

    # Near-52-week-high/low stocks are NOT repeated here as a bullet
    # list -- they get their own dedicated, compact "52-Week Distance
    # Analysis" section (build_52week_distance_section) right after
    # this Key Observations block, so the same information isn't
    # shown twice in two different formats.

    return bullets


# ============================================================
# SECTOR NAME MATCHING
# ------------------------------------------------------------
# sector_data.csv column names (e.g. "Non_Life_Insurance",
# "Development_Bank") and the free-text "sector" column in
# historic_stock_data.csv (e.g. "Non-Life Insurance",
# "Development Bank", "Other", "Hotel and Tourism") are two
# independently-maintained naming schemes. sector_data.csv columns
# tend to carry the full official sub-index name (word order,
# "and"/"&", a trailing "Index" qualifier — e.g. "Banking Index",
# "Manufacturing And Processing"), while historic_stock_data.csv's
# "sector" column uses the short form ("Banking", "Manufacturing").
# The old logic only stripped non-alphanumeric characters, which
# fails on any of that: word order, stopwords, a boilerplate
# "Index" suffix, a plural ("Other" vs "Others"), or one side
# simply having an extra qualifying word. This block replaces that
# logic with normalization that is order/stopword/plural-insensitive,
# plus a token-containment tier for one-sided extra words, plus a
# fuzzy fallback — and a printed diagnostic any time a sector still
# can't be resolved, so a genuine data gap stays visible instead of
# silently producing an empty table.
# ============================================================
_SECTOR_STOPWORDS = {"and", "the", "of", "&", "index", "subindex", "sub"}

# Words whose presence on only one side must NOT be waved through by
# the containment tier below — "Life Insurance" and "Non-Life
# Insurance" differ by exactly one word ("non") and are genuinely
# different sectors, so containment matching must never bridge them.
_SECTOR_NEGATION_WORDS = {"non", "not"}

# Manual overrides: map a sector_data.csv-side name (as it will
# appear once the "_Open" suffix is stripped) directly to the
# exact label used in historic_stock_data.csv's "sector" column.
# Add an entry here if a sector still fails to match after the
# normalized/containment/fuzzy passes below — this always wins
# immediately.
SECTOR_NAME_ALIASES = {
    # "Non_Life_Insurance": "Non-Life Insurance",
    # "Others": "Other",
    # "Hotels_Tourism": "Hotel and Tourism",
}


def _sector_tokens(name):
    """Lowercase, drop punctuation/stopwords, fold simple plurals.
    Returns the list of remaining words (unsorted)."""
    name = str(name).strip().lower()
    name = name.replace("&", " and ")
    name = re.sub(r"[_\-]+", " ", name)
    name = re.sub(r"[^a-z0-9\s]", "", name)
    words = [w for w in name.split() if w not in _SECTOR_STOPWORDS]
    words = [w[:-1] if w.endswith("s") and len(w) > 3 else w for w in words]
    return words


def _normalize_sector_name(name):
    """Word-order-independent normalized form, for exact comparison
    after tokenizing (see _sector_tokens)."""
    return " ".join(sorted(_sector_tokens(name)))


def _containment_match(target_words, candidate_words):
    """True if the smaller token set is fully contained in the
    larger one and the two sets don't differ by a negation word
    (so 'Manufacturing' <-> 'Manufacturing Processing' is allowed,
    but 'Life Insurance' <-> 'Non-Life Insurance' is not)."""
    if not target_words or not candidate_words:
        return False
    smaller, larger = (
        (target_words, candidate_words)
        if len(target_words) <= len(candidate_words)
        else (candidate_words, target_words)
    )
    if not smaller.issubset(larger):
        return False
    if (larger - smaller) & _SECTOR_NEGATION_WORDS:
        return False
    return True


def match_sector_name(sector_name, available_sector_values):
    """
    Resolve a sector_data.csv-side sector name to the matching raw
    label used in historic_stock_data.csv's 'sector' column.

    Tries, in order: manual alias, exact match, normalized
    (order/stopword/plural-insensitive) match, then a fuzzy
    fallback. Returns the matched raw label, or None with a
    printed diagnostic if nothing clears the fuzzy-match bar.
    """
    sector_name_clean = str(sector_name).strip()
    available_sector_values = [str(v).strip() for v in available_sector_values]

    if sector_name_clean in SECTOR_NAME_ALIASES:
        alias = SECTOR_NAME_ALIASES[sector_name_clean]
        if alias in available_sector_values:
            return alias

    for val in available_sector_values:
        if val == sector_name_clean:
            return val

    target_norm = _normalize_sector_name(sector_name_clean)
    normalized_map = {val: _normalize_sector_name(val) for val in available_sector_values}

    for val, norm in normalized_map.items():
        if norm == target_norm:
            return val

    # Containment tier: handles one side having an extra qualifying
    # word, e.g. "Manufacturing And Processing" (sector_data.csv) vs
    # "Manufacturing" (historic_stock_data.csv). Among all candidates
    # where one token set contains the other (and they don't differ
    # by a negation word), keep the one with the highest word overlap.
    target_tokens = set(_sector_tokens(sector_name_clean))
    best_val, best_score = None, 0.0
    for val in available_sector_values:
        candidate_tokens = set(_sector_tokens(val))
        if not _containment_match(target_tokens, candidate_tokens):
            continue
        union = target_tokens | candidate_tokens
        score = len(target_tokens & candidate_tokens) / len(union) if union else 0.0
        if score > best_score:
            best_val, best_score = val, score
    if best_val is not None and best_score >= 0.4:
        return best_val

    close = difflib.get_close_matches(
        target_norm, list(normalized_map.values()), n=1, cutoff=0.72
    )
    if close:
        for val, norm in normalized_map.items():
            if norm == close[0]:
                print(
                    f"[sector-match] '{sector_name_clean}' fuzzy-matched to "
                    f"'{val}' (normalized '{target_norm}' ~ '{close[0]}')"
                )
                return val

    print(
        f"[sector-match] WARNING: no match found for sector "
        f"'{sector_name_clean}'. Available stock sectors: "
        f"{sorted(set(available_sector_values))}"
    )
    return None


# ============================================================
# 5. Prepare report data
# ------------------------------------------------------------
# HTML-only report: no PDF is generated. This section just loads
# the sector + stock-level data and computes the module-level
# variables the HTML payload below depends on (sector_data,
# sector_names, sector_breadth, latest_date, direction,
# top_stock_df, top_latest_dates, observations).
# ============================================================
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sector_data, sector_names = load_sector_analysis_data()
sector_breadth = compute_sector_breadth(sector_data, sector_names)

latest_date = latest["Date"].strftime("%d %b %Y")
direction = "declined" if latest["NEPSE_Pct Change"] < 0 else "advanced"

_canonical_sector_labels = [clean_index_title(s) for s in sector_names]
top_stock_df, top_latest_dates, full_stock_history = load_top_gainer_loser_data(
    _canonical_sector_labels
)

# Session-date consistency check (Data Quality #4): the NEPSE index
# session and the stock-level session should be the same trading day.
# When they diverge (e.g. one file synced later than the other) this
# is surfaced in the UI rather than silently presenting two different
# "latest" dates as if they were one session.
_session_dates_consistent = (
    pd.Timestamp(top_latest_dates[-1]).normalize() == pd.Timestamp(latest["Date"]).normalize()
    if top_latest_dates else False
)

observations = [
    f"The latest available trading session is {latest_date}.",
    f"NEPSE closed at {latest['NEPSE_Close']:,.2f}, with a {latest['NEPSE_Pct Change']:+.2f}% session move.",
    f"Turnover was {money_bn(latest['NEPSE_Turnover'])}.",
    f"Average daily return was {average_return:+.2f}% and daily volatility was {daily_volatility:.2f}%.",
]
observations += build_stock_observations(top_stock_df, top_latest_dates)

# ============================================================
# TECHNICAL ANALYSIS (per-symbol)
# ------------------------------------------------------------
# Computed on full_stock_history (the untrimmed, sector-standardized,
# validated history) so each indicator gets a genuine trailing
# window rather than whatever the 7-day display slice happens to
# hold. Every indicator is only computed for a symbol once it has at
# least MIN_HISTORY_FOR[...] trading days on file; short-history
# symbols simply get None for that field rather than an unreliable
# number, per the "do not calculate indicators when insufficient
# history exists" requirement.
# ============================================================
_RANGE_COL = next(
    (c for c in ("Range", "High", "Day High") if c in full_stock_history.columns),
    None,
)


def _rsi(close, period=14):
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.where(avg_loss != 0, 100.0)
    return rsi


def compute_technical_indicators(full_df):
    """Latest-session technical indicators per symbol. Returns a
    DataFrame indexed by Symbol with one row per symbol (its most
    recent trading date), columns set to None/NaN wherever history
    is insufficient for that indicator."""
    if full_df.empty:
        return pd.DataFrame()

    g = full_df.sort_values(["Symbol", "Date"]).copy()
    g["LTP"] = pd.to_numeric(g["LTP"], errors="coerce")
    grp = g.groupby("Symbol", group_keys=False)

    counts = grp["LTP"].transform(lambda s: s.notna().cumsum())

    g["SMA20"] = grp["LTP"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    g["SMA50"] = grp["LTP"].transform(lambda s: s.rolling(50, min_periods=50).mean())

    g["RSI14"] = grp["LTP"].apply(lambda s: _rsi(s, 14))

    ema12 = grp["LTP"].transform(lambda s: s.ewm(span=12, min_periods=12, adjust=False).mean())
    ema26 = grp["LTP"].transform(lambda s: s.ewm(span=26, min_periods=26, adjust=False).mean())
    macd_line = ema12 - ema26
    g["MACD"] = macd_line.where(counts >= MIN_HISTORY_FOR["macd"])
    g["MACD_Signal"] = pd.Series(macd_line, index=g.index).groupby(g["Symbol"]).transform(
        lambda s: s.ewm(span=9, min_periods=9, adjust=False).mean()
    ).where(counts >= MIN_HISTORY_FOR["macd"])
    g["MACD_Hist"] = g["MACD"] - g["MACD_Signal"]

    bb_mid = grp["LTP"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    bb_std = grp["LTP"].transform(lambda s: s.rolling(20, min_periods=20).std())
    g["BB_Mid"] = bb_mid
    g["BB_Upper"] = bb_mid + 2 * bb_std
    g["BB_Lower"] = bb_mid - 2 * bb_std

    if _RANGE_COL is not None:
        rng = pd.to_numeric(g[_RANGE_COL], errors="coerce")
        g["ATR14"] = rng.groupby(g["Symbol"]).transform(
            lambda s: s.rolling(14, min_periods=14).mean()
        )
    else:
        g["ATR14"] = np.nan

    g["SMA20"] = g["SMA20"].where(counts >= MIN_HISTORY_FOR["sma20"])
    g["SMA50"] = g["SMA50"].where(counts >= MIN_HISTORY_FOR["sma50"])
    g["RSI14"] = g["RSI14"].where(counts >= MIN_HISTORY_FOR["rsi14"])
    g["BB_Mid"] = g["BB_Mid"].where(counts >= MIN_HISTORY_FOR["bbands"])
    g["BB_Upper"] = g["BB_Upper"].where(counts >= MIN_HISTORY_FOR["bbands"])
    g["BB_Lower"] = g["BB_Lower"].where(counts >= MIN_HISTORY_FOR["bbands"])
    g["ATR14"] = g["ATR14"].where(counts >= MIN_HISTORY_FOR["atr14"])

    latest_rows = g.sort_values("Date").groupby("Symbol").tail(1).set_index("Symbol")
    return latest_rows[
        ["SMA20", "SMA50", "RSI14", "MACD", "MACD_Signal", "MACD_Hist",
         "BB_Mid", "BB_Upper", "BB_Lower", "ATR14"]
    ]


technical_indicators = compute_technical_indicators(full_stock_history)

# ============================================================
# STOCK RANKING -- OPPORTUNITY SCORE (#7)
# ------------------------------------------------------------
# A 0-100 composite of six measurable, interpretable factors. Each
# factor is normalized to its own 0-100 scale (50 = neutral) and the
# final score is the weighted average of only the factors that could
# actually be computed for that symbol -- weights are renormalized
# over whatever is available rather than defaulting a missing factor
# to "neutral", so a short-history stock's score reflects genuine
# uncertainty (fewer contributing factors) rather than a fabricated
# midpoint. This is a descriptive ranking, not investment advice.
# ============================================================
_SCORE_WEIGHTS = {
    "momentum": 0.25, "volume_confirmation": 0.15, "trend": 0.20,
    "vwap_position": 0.15, "week52_position": 0.15, "liquidity": 0.10,
}


def _clip_scale(value, lo, hi):
    """Map value in [lo, hi] linearly onto [0, 100]; None if value is
    NaN/inf/None (factor stays unavailable, never defaulted)."""
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    v = max(lo, min(hi, value))
    return (v - lo) / (hi - lo) * 100


def compute_opportunity_scores(latest_day_df, technical_df, date_col_available=True):
    """One row of factors + composite score per symbol on the latest
    trading date."""
    df = latest_day_df.copy()
    turnover = pd.to_numeric(df.get("Turnover"), errors="coerce")
    med_turnover = turnover.median()

    out = {}
    for _, r in df.iterrows():
        sym = str(r["Symbol"])
        tech = technical_df.loc[sym] if (technical_df is not None and sym in technical_df.index) else {}

        pct = pd.to_numeric(r.get("Diff %"), errors="coerce")
        vr = pd.to_numeric(r.get("Volume_Ratio"), errors="coerce")
        vwap_dev = pd.to_numeric(r.get("LTP_vs_VWAP_Pct"), errors="coerce")
        wk_pos = pd.to_numeric(r.get("Week52_Position_Pct"), errors="coerce")
        ltp = pd.to_numeric(r.get("LTP"), errors="coerce")
        sma20 = tech.get("SMA20") if hasattr(tech, "get") else None
        rturnover = turnover.get(r.name) if r.name in turnover.index else None

        trend_pct = None
        if pd.notna(ltp) and sma20 is not None and pd.notna(sma20) and sma20 != 0:
            trend_pct = (ltp - sma20) / sma20 * 100

        liq_ratio = None
        if pd.notna(rturnover) and pd.notna(med_turnover) and med_turnover:
            liq_ratio = rturnover / med_turnover

        factors_raw = {
            "momentum": pct if pd.notna(pct) else None,
            "volume_confirmation": vr if pd.notna(vr) else None,
            "trend": trend_pct,
            "vwap_position": vwap_dev if pd.notna(vwap_dev) else None,
            "week52_position": wk_pos if pd.notna(wk_pos) else None,
            "liquidity": liq_ratio,
        }
        factors_scaled = {
            "momentum": _clip_scale(factors_raw["momentum"], -8, 8),
            "volume_confirmation": _clip_scale(factors_raw["volume_confirmation"], 0, 3),
            "trend": _clip_scale(factors_raw["trend"], -10, 10),
            "vwap_position": _clip_scale(factors_raw["vwap_position"], -5, 5),
            # 52-week position is already on a 0-100 scale, but still
            # needs the finite check (inf would otherwise leak through).
            "week52_position": _clip_scale(factors_raw["week52_position"], 0, 100),
            "liquidity": _clip_scale(factors_raw["liquidity"], 0, 3),
        }

        available = {k: v for k, v in factors_scaled.items() if v is not None}
        if not available:
            score = None
        else:
            weight_sum = sum(_SCORE_WEIGHTS[k] for k in available)
            score = sum(_SCORE_WEIGHTS[k] * v for k, v in available.items()) / weight_sum

        out[sym] = {
            "score": None if score is None else round(score, 1),
            "factors": factors_scaled,
            "factors_raw": factors_raw,
            "factor_count": len(available),
        }
    return out


opportunity_scores = compute_opportunity_scores(
    top_stock_df[top_stock_df["Date"] == top_latest_dates[-1]], technical_indicators
) if top_latest_dates else {}

# ============================================================
# 6. HTML REPORT GENERATION
# ------------------------------------------------------------
# Everything below reuses the DataFrames, module-level variables and
# helper functions computed above (nepse, latest, daily_volatility,
# average_return, average_intraday_range, sector_data, sector_names,
# sector_breadth, top_stock_df, top_latest_dates, observations,
# money_bn, clean_index_title, format_sector_turnover,
# match_sector_name, compute_stock_breadth, _RANKED_TABLE_COLUMNS)
# and returns plain Python dicts/lists (JSON-serializable) that back
# the interactive HTML report.
# ============================================================


def _safe_num(value):
    """Convert to a plain JSON-safe float, or None for NaN/inf/invalid."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _sanitize(obj, path="payload", bad=None):
    """Recursively make a payload JSON-safe: replace NaN/+-inf floats
    with None and convert numpy scalars to plain Python types. The path
    of every replaced non-finite value is appended to `bad` (if given)
    so the underlying data problem stays visible instead of hidden."""
    if isinstance(obj, dict):
        return {k: _sanitize(v, f"{path}.{k}", bad) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v, f"{path}[{i}]", bad) for i, v in enumerate(obj)]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        if bad is not None:
            bad.append(path)
        return None
    return obj


def extract_gainers_losers(stock_df, latest_date, n=None):
    """Same ranking as _build_gainer_loser_table, as plain rows.
    n=None (default) returns every gainer/loser for the date -- the
    Market Scanner's Top Gainers/Losers tabs paginate the full list
    client-side rather than being capped here."""
    date_df = stock_df[stock_df["Date"] == latest_date].copy()
    date_df["Pct Change"] = pd.to_numeric(date_df["Pct Change"], errors="coerce")

    gainers = date_df[date_df["Pct Change"] > 0].sort_values(
        "Pct Change", ascending=False
    )
    losers = date_df[date_df["Pct Change"] < 0].sort_values(
        "Pct Change", ascending=True
    )
    if n is not None:
        gainers = gainers.head(n)
        losers = losers.head(n)

    def _row(r, rank):
        return {
            "rank": rank,
            "symbol": str(r["Symbol"]),
            "sector": str(r.get("sector", "")).strip(),
            "ltp": _safe_num(r.get("LTP")),
            "pct": _safe_num(r.get("Pct Change")),
            "volume": _safe_num(r.get("Vol")),
            "turnover": _safe_num(r.get("Turnover")),
            "trans": _safe_num(r.get("Trans.")),
        }

    gainer_rows = [_row(r, i + 1) for i, (_, r) in enumerate(gainers.iterrows())]
    loser_rows = [_row(r, i + 1) for i, (_, r) in enumerate(losers.iterrows())]
    return gainer_rows, loser_rows


def extract_top_ranked(stock_df, latest_date, metric, n=None):
    """Same ranking as _build_top_ranked_table (volume/turnover), as
    plain rows. n=None (default) returns every stock for the date --
    the Scanner's Top Volume/Turnover tabs paginate client-side."""
    config = _RANKED_TABLE_COLUMNS[metric]
    date_df = stock_df[stock_df["Date"] == latest_date].copy()
    date_df[config["sort_col"]] = pd.to_numeric(date_df[config["sort_col"]], errors="coerce")
    top_df = date_df.dropna(subset=[config["sort_col"]]).sort_values(
        config["sort_col"], ascending=config["ascending"]
    )
    if n is not None:
        top_df = top_df.head(n)

    rows = []
    for i, (_, r) in enumerate(top_df.iterrows()):
        rows.append({
            "rank": i + 1,
            "symbol": str(r["Symbol"]),
            "sector": str(r.get("sector", "")).strip(),
            "value": _safe_num(r.get(config["sort_col"])),
            "pct": _safe_num(r.get("Pct Change")),
            "ltp": _safe_num(r.get("LTP")),
            "volume": _safe_num(r.get("Vol")),
            "turnover": _safe_num(r.get("Turnover")),
            "trans": _safe_num(r.get("Trans.")),
        })
    return rows


def extract_week52(stock_df, latest_date, n=None):
    """Same ranking as build_52week_distance_section, as plain rows.
    n=None (default) returns every stock with valid distance data --
    the Scanner's Near 52-Week High/Low tabs paginate client-side."""
    latest_day_df = stock_df[stock_df["Date"] == latest_date].copy()

    def _watchlist(distance_col, price_col):
        sub = latest_day_df.dropna(subset=[distance_col]).copy()
        sub[distance_col] = pd.to_numeric(sub[distance_col], errors="coerce")
        sub = sub.sort_values(distance_col, ascending=True)
        if n is not None:
            sub = sub.head(n)
        rows = []
        for _, r in sub.iterrows():
            rows.append({
                "symbol": str(r["Symbol"]),
                "sector": str(r.get("sector", "")).strip(),
                "ltp": _safe_num(r.get("LTP")),
                "pct": _safe_num(r.get("Pct Change")),
                "price": _safe_num(r.get(price_col)),
                "distance": _safe_num(r.get(distance_col)),
                "wk_high": _safe_num(r.get("52 Weeks High")),
                "wk_low": _safe_num(r.get("52 Weeks Low")),
            })
        return rows

    return {
        "high": _watchlist("Distance_From_High_Pct", "52 Weeks High"),
        "low": _watchlist("Distance_From_Low_Pct", "52 Weeks Low"),
    }


def extract_sector_details(sector_df, sector_names_list, stock_df, latest_stock_date, ranked_breadth,
                            market_pct_change=None, total_market_turnover=None):
    """Per-sector payload: same summary/chart source (sector_data.csv)
    and same stock-level matching (match_sector_name) used throughout
    this module. The `movers` list intentionally includes every stock
    in the sector (sorted by absolute % change) rather than a top-N
    slice, so the sector's "Top Movers" table can page through the
    top 8 by default while still letting the user search/find any
    stock in the sector."""
    rank_map = {name: i + 1 for i, (name, _) in enumerate(ranked_breadth)}
    stock_sector_series = stock_df["sector"].astype(str).str.strip()
    unique_stock_sectors = stock_sector_series.unique().tolist()

    sectors_out = []
    for sector in sector_names_list:
        close_col = f"{sector}_Close"
        pct_col = f"{sector}_Pct_Change"
        turnover_col = f"{sector}_Turnover"

        dates = sector_df["Date"]
        close_values = pd.to_numeric(sector_df.get(close_col), errors="coerce")
        pct_values = pd.to_numeric(sector_df.get(pct_col), errors="coerce")
        turnover_values = pd.to_numeric(sector_df.get(turnover_col), errors="coerce")

        latest_close = _safe_num(close_values.iloc[-1]) if len(close_values) else None
        latest_pct = _safe_num(pct_values.iloc[-1]) if len(pct_values) else None
        latest_turnover = _safe_num(turnover_values.iloc[-1]) if len(turnover_values) else None

        matched_label = match_sector_name(str(sector).strip(), unique_stock_sectors)

        adv = dec = unch = 0
        movers = []
        leader_volume = None
        leader_turnover = None

        if matched_label is not None:
            day_df = stock_df[
                stock_sector_series.eq(matched_label)
                & (stock_df["Date"].dt.normalize() == pd.Timestamp(latest_stock_date).normalize())
            ].copy()

            if not day_df.empty:
                breadth = compute_stock_breadth(day_df)
                adv, dec, unch = breadth["advancers"], breadth["decliners"], breadth["unchanged"]

                vol_df = day_df.dropna(subset=["Vol"]) if "Vol" in day_df else pd.DataFrame()
                turn_df = day_df.dropna(subset=["Turnover"]) if "Turnover" in day_df else pd.DataFrame()

                if not vol_df.empty:
                    top_vol = vol_df.loc[pd.to_numeric(vol_df["Vol"], errors="coerce").idxmax()]
                    leader_volume = {"symbol": str(top_vol["Symbol"]), "volume": _safe_num(top_vol["Vol"])}
                if not turn_df.empty:
                    top_turn = turn_df.loc[pd.to_numeric(turn_df["Turnover"], errors="coerce").idxmax()]
                    leader_turnover = {"symbol": str(top_turn["Symbol"]), "turnover": _safe_num(top_turn["Turnover"])}

                movers_df = day_df.copy()
                movers_df["Pct Change"] = pd.to_numeric(movers_df["Pct Change"], errors="coerce")
                movers_df = movers_df.dropna(subset=["Pct Change"])
                movers_df["_abs_pct"] = movers_df["Pct Change"].abs()
                movers_df = movers_df.sort_values("_abs_pct", ascending=False)

                for _, r in movers_df.iterrows():
                    movers.append({
                        "symbol": str(r["Symbol"]),
                        "ltp": _safe_num(r.get("LTP")),
                        "pct": _safe_num(r.get("Pct Change")),
                        "volume": _safe_num(r.get("Vol")),
                        "turnover": _safe_num(r.get("Turnover")),
                        "wk_high": _safe_num(r.get("52 Weeks High")),
                        "wk_low": _safe_num(r.get("52 Weeks Low")),
                    })

        relative_strength = (
            _safe_num(latest_pct - market_pct_change)
            if latest_pct is not None and market_pct_change is not None else None
        )
        turnover_concentration = (
            _safe_num(latest_turnover / total_market_turnover * 100)
            if latest_turnover is not None and total_market_turnover
            else None
        )

        sectors_out.append({
            "key": re.sub(r"[^a-zA-Z0-9]+", "_", str(sector)).strip("_").lower(),
            "raw": str(sector),
            "name": clean_index_title(sector),
            "index_level": latest_close,
            "pct_change": latest_pct,
            "turnover": latest_turnover,
            "rank": rank_map.get(sector),
            "relative_strength": relative_strength,
            "turnover_concentration_pct": turnover_concentration,
            "advancers": adv,
            "decliners": dec,
            "unchanged": unch,
            "chart": {
                "dates": [d.strftime("%d %b") for d in dates],
                "close": [_safe_num(v) for v in close_values],
                "pct": [_safe_num(v) for v in pct_values],
            },
            "movers": movers,
            "leader_volume": leader_volume,
            "leader_turnover": leader_turnover,
        })

    return sectors_out


def _avg_note(current, avg, label):
    """'vs 20D avg: +3.20%'-style comparison string, or None if the
    average itself isn't available (insufficient history)."""
    if current is None or avg is None or (isinstance(avg, float) and np.isnan(avg)) or avg == 0:
        return None
    diff = (current - avg) / abs(avg) * 100
    return {"label": label, "avg_value": _safe_num(avg), "vs_avg_pct": _safe_num(diff)}


def build_market_intelligence(nepse_full_df, latest_day_stock_df, sector_breadth_dict):
    """Item 5: breadth + regime analytics beyond plain descriptive
    stats, with 5D/20D/60D comparisons wherever the longer NEPSE
    history actually supports them (never fabricated for a shorter
    dataset)."""
    stock_breadth = compute_stock_breadth(latest_day_stock_df)
    adv, dec, unch, total = (
        stock_breadth["advancers"], stock_breadth["decliners"],
        stock_breadth["unchanged"], stock_breadth["total"],
    )
    ad_ratio = (adv / dec) if dec else None
    breadth_pct = (adv / total * 100) if total else None

    turnover = pd.to_numeric(latest_day_stock_df.get("Turnover"), errors="coerce")
    total_turnover = turnover.sum(skipna=True)
    top5_turnover = turnover.dropna().sort_values(ascending=False).head(5).sum()
    turnover_concentration = (top5_turnover / total_turnover * 100) if total_turnover else None

    wk_pos = pd.to_numeric(latest_day_stock_df.get("Week52_Position_Pct"), errors="coerce")
    ltp = pd.to_numeric(latest_day_stock_df.get("LTP"), errors="coerce")
    wk_high = pd.to_numeric(latest_day_stock_df.get("52 Weeks High"), errors="coerce")
    wk_low = pd.to_numeric(latest_day_stock_df.get("52 Weeks Low"), errors="coerce")
    new_highs = int(((ltp.notna()) & (wk_high.notna()) & (ltp >= wk_high)).sum())
    new_lows = int(((ltp.notna()) & (wk_low.notna()) & (ltp <= wk_low)).sum())

    row = nepse_full_df.iloc[-1]
    close_now = _safe_num(row["NEPSE_Close"])
    sma5, sma20, sma60 = row.get("NEPSE_SMA5"), row.get("NEPSE_SMA20"), row.get("NEPSE_SMA60")
    turn5, turn20, turn60 = (
        row.get("NEPSE_Turnover_SMA5"), row.get("NEPSE_Turnover_SMA20"), row.get("NEPSE_Turnover_SMA60"),
    )
    vol20 = row.get("NEPSE_Vol20")

    # Trend/regime: simple, interpretable rule based on price vs its
    # own 20D/60D averages -- only stated when both averages actually
    # exist (i.e. >=60 sessions on file); otherwise "Not enough
    # history" rather than a guessed regime.
    if pd.notna(sma20) and pd.notna(sma60):
        if close_now > sma20 > sma60:
            trend_regime = "Uptrend"
        elif close_now < sma20 < sma60:
            trend_regime = "Downtrend"
        else:
            trend_regime = "Sideways / Mixed"
    else:
        trend_regime = "Not enough history yet"

    return {
        "advancers": adv, "decliners": dec, "unchanged": unch, "total": total,
        "ad_ratio": _safe_num(ad_ratio),
        "breadth_pct": _safe_num(breadth_pct),
        "turnover_concentration_top5_pct": _safe_num(turnover_concentration),
        "new_52w_highs": new_highs, "new_52w_lows": new_lows,
        "trend_regime": trend_regime,
        "volatility_20d_pct": _safe_num(vol20),
        "nepse_vs_5d": _avg_note(close_now, _safe_num(sma5), "NEPSE vs 5D avg"),
        "nepse_vs_20d": _avg_note(close_now, _safe_num(sma20), "NEPSE vs 20D avg"),
        "nepse_vs_60d": _avg_note(close_now, _safe_num(sma60), "NEPSE vs 60D avg"),
        "turnover_vs_5d": _avg_note(_safe_num(row["NEPSE_Turnover"]), _safe_num(turn5), "Turnover vs 5D avg"),
        "turnover_vs_20d": _avg_note(_safe_num(row["NEPSE_Turnover"]), _safe_num(turn20), "Turnover vs 20D avg"),
        "turnover_vs_60d": _avg_note(_safe_num(row["NEPSE_Turnover"]), _safe_num(turn60), "Turnover vs 60D avg"),
        "sector_advancers": sector_breadth_dict["advancers"],
        "sector_decliners": sector_breadth_dict["decliners"],
        "sector_unchanged": sector_breadth_dict["unchanged"],
    }


def extract_stock_ranking(latest_day_df, scores_by_symbol, top_n=25):
    """Item 7: top symbols by Opportunity Score, with the factor
    breakdown that produced each score so it stays interpretable."""
    rows = []
    for _, r in latest_day_df.iterrows():
        sym = str(r["Symbol"])
        s = scores_by_symbol.get(sym)
        if not s or s["score"] is None:
            continue
        rows.append({
            "symbol": sym,
            "sector": str(r.get("sector", "")).strip(),
            "ltp": _safe_num(r.get("LTP")),
            "pct": _safe_num(r.get("Pct Change")),
            "score": s["score"],
            "factor_count": s["factor_count"],
            "factors": {k: (None if v is None else round(v, 1)) for k, v in s["factors"].items()},
        })
    rows.sort(key=lambda x: x["score"], reverse=True)
    return rows[:top_n]


def extract_technicals(latest_day_df, technical_df):
    """Item 6: per-symbol technical snapshot for the latest session,
    None wherever history was insufficient for that indicator."""
    out = {}
    for _, r in latest_day_df.iterrows():
        sym = str(r["Symbol"])
        if technical_df is None or sym not in technical_df.index:
            continue
        t = technical_df.loc[sym]
        ltp = _safe_num(r.get("LTP"))
        sma20 = _safe_num(t.get("SMA20"))
        out[sym] = {
            "sma20": sma20,
            "sma50": _safe_num(t.get("SMA50")),
            "rsi14": _safe_num(t.get("RSI14")),
            "macd": _safe_num(t.get("MACD")),
            "macd_signal": _safe_num(t.get("MACD_Signal")),
            "macd_hist": _safe_num(t.get("MACD_Hist")),
            "bb_upper": _safe_num(t.get("BB_Upper")),
            "bb_lower": _safe_num(t.get("BB_Lower")),
            "atr14": _safe_num(t.get("ATR14")),
            "vwap_dev_pct": _safe_num(r.get("LTP_vs_VWAP_Pct")),
            "week52_position_pct": _safe_num(r.get("Week52_Position_Pct")),
            "price_vs_sma20_pct": (
                _safe_num((ltp - sma20) / sma20 * 100) if ltp is not None and sma20 not in (None,) and sma20 != 0 else None
            ),
        }
    return out


def extract_scanner_stocks(stock_df, latest_date, technicals=None, scores=None):
    """Full stock universe for the latest date -- backs the Market
    Scanner (Activity_Signal filters)."""
    technicals = technicals or {}
    scores = scores or {}
    day_df = stock_df[stock_df["Date"] == latest_date].copy()
    out = []
    for _, r in day_df.iterrows():
        sym = str(r["Symbol"])
        tech = technicals.get(sym, {})
        score = scores.get(sym, {})
        out.append({
            "symbol": sym,
            "sector": str(r.get("sector", "")).strip(),
            "ltp": _safe_num(r.get("LTP")),
            "pct": _safe_num(r.get("Pct Change")),
            "volume": _safe_num(r.get("Vol")),
            "turnover": _safe_num(r.get("Turnover")),
            "trans": _safe_num(r.get("Trans.")),
            "vwap": _safe_num(r.get("VWAP")),
            "wk_high": _safe_num(r.get("52 Weeks High")),
            "wk_low": _safe_num(r.get("52 Weeks Low")),
            "volume_ratio": _safe_num(r.get("Volume_Ratio")),
            "signal": str(r.get("Activity_Signal", "Neutral")),
            "data_suspect": bool(r.get("Data_Suspect", False)),
            "rsi14": tech.get("rsi14"),
            "sma20": tech.get("sma20"),
            "opportunity_score": score.get("score"),
        })
    return out

def build_report_payload():
    """Assemble the single JSON payload consumed by the HTML/JS layer.
    Every figure here traces back to the same DataFrames loaded above
    -- nothing is invented and nothing is recomputed with
    different logic."""

    latest_stock_date = top_latest_dates[-1]
    latest_day_stock_df = top_stock_df[top_stock_df["Date"] == latest_stock_date]

    nepse_sorted = nepse.sort_values("Date")

    kpis = [
        {
            "label": "NEPSE Index",
            "value": f"{latest['NEPSE_Close']:,.2f}",
            "note": latest_date,
            "positive": None,
        },
        {
            "label": "Point Change",
            "value": f"{latest['NEPSE_Point_Change']:+,.2f}",
            "note": f"{latest['NEPSE_Pct Change']:+.2f}%",
            "positive": bool(latest["NEPSE_Point_Change"] >= 0),
        },
        {
            "label": "Percentage Change",
            "value": f"{latest['NEPSE_Pct Change']:+.2f}%",
            "note": f"{latest['NEPSE_Point_Change']:+,.2f} pts",
            "positive": bool(latest["NEPSE_Pct Change"] >= 0),
        },
        {
            "label": "Turnover",
            "value": money_bn(latest["NEPSE_Turnover"]),
            "note": latest_date,
            "positive": None,
        },
        {
            "label": "Intraday Range",
            "value": f"{latest['Intraday_Range_%']:.2f}%",
            "note": f"{latest['Intraday_Range_Points']:.2f} pts",
            "positive": None,
        },
        {
            "label": "Daily Volatility",
            "value": f"{daily_volatility:.2f}%",
            "note": "Std. deviation of daily % change",
            "positive": None,
        },
        {
            "label": "Average Daily Return",
            "value": f"{average_return:+.2f}%",
            "note": "Mean daily NEPSE % change",
            "positive": bool(average_return >= 0),
        },
        {
            "label": "Avg. Intraday Range",
            "value": f"{average_intraday_range:.2f}%",
            "note": "Average high-low range vs. open",
            "positive": None,
        },
    ]

    daily_rows = []
    for _, r in nepse.sort_values("Date", ascending=False).iterrows():
        daily_rows.append({
            "date": r["Date"].strftime("%d %b %Y"),
            "date_sort": r["Date"].strftime("%Y-%m-%d"),
            "open": _safe_num(r["NEPSE_Open"]),
            "high": _safe_num(r["NEPSE_High"]),
            "low": _safe_num(r["NEPSE_Low"]),
            "close": _safe_num(r["NEPSE_Close"]),
            "point_chg": _safe_num(r["NEPSE_Point_Change"]),
            "pct_chg": _safe_num(r["NEPSE_Pct Change"]),
            "turnover": _safe_num(r["NEPSE_Turnover"]),
        })

    nepse_chart = {
        # Full real date (with year) so it's never ambiguous. Format is
        # controlled purely by the Python string here; the chart forces
        # xaxis.type='category' in JS so Plotly displays this string
        # verbatim and never re-parses/guesses a date from it.
        "dates": [d.strftime("%d %b %Y") for d in nepse_sorted["Date"]],
        "close": [_safe_num(v) for v in nepse_sorted["NEPSE_Close"]],
        "pct": [_safe_num(v) for v in nepse_sorted["NEPSE_Pct Change"]],
        "open": [_safe_num(v) for v in nepse_sorted["NEPSE_Open"]],
        "high": [_safe_num(v) for v in nepse_sorted["NEPSE_High"]],
        "low": [_safe_num(v) for v in nepse_sorted["NEPSE_Low"]],
        "turnover": [_safe_num(v) for v in nepse_sorted["NEPSE_Turnover"]],
    }

    sector_breadth_json = {
        "advancers": sector_breadth["advancers"],
        "decliners": sector_breadth["decliners"],
        "unchanged": sector_breadth["unchanged"],
        "ranked": [
            {"sector": clean_index_title(s), "pct": _safe_num(v)}
            for s, v in sector_breadth["ranked"]
        ],
    }

    # Feeds the Market Scanner's curated tabs only (Top Gainers/Losers,
    # Top Volume/Turnover, Near 52-Week High/Low) -- the old standalone
    # sections were merged into Scanner. n=None (default) here means
    # every stock is returned, ranked; the tabs paginate 8 rows/page
    # client-side rather than the data being pre-capped.
    scanner_gainers, scanner_losers = extract_gainers_losers(top_stock_df, latest_stock_date)
    scanner_top_volume = extract_top_ranked(top_stock_df, latest_stock_date, "volume")
    scanner_top_turnover = extract_top_ranked(top_stock_df, latest_stock_date, "turnover")
    scanner_week52 = extract_week52(top_stock_df, latest_stock_date)

    market_intelligence = build_market_intelligence(
        nepse_full, latest_day_stock_df, sector_breadth
    )
    total_market_turnover = pd.to_numeric(
        latest_day_stock_df.get("Turnover"), errors="coerce"
    ).sum(skipna=True)

    sectors_json = extract_sector_details(
        sector_data, sector_names, top_stock_df, latest_stock_date, sector_breadth["ranked"],
        market_pct_change=_safe_num(latest["NEPSE_Pct Change"]),
        total_market_turnover=_safe_num(total_market_turnover),
    )
    # The dashboard's Sector Overview view only uses sector-level summary fields.
    # The per-sector chart, mover tables and leader lines belonged to the removed
    # "Detailed Sector Analysis" cards, so they are no longer sent to the browser
    # (extract_sector_details() itself is unchanged).
    _SECTOR_DETAIL_ONLY_FIELDS = ("chart", "movers", "leader_volume", "leader_turnover")
    sectors_json = [
        {k: v for k, v in s.items() if k not in _SECTOR_DETAIL_ONLY_FIELDS}
        for s in sectors_json
    ]
    technicals = extract_technicals(latest_day_stock_df, technical_indicators)
    stock_ranking = extract_stock_ranking(latest_day_stock_df, opportunity_scores)
    scanner_stocks = extract_scanner_stocks(
        top_stock_df, latest_stock_date, technicals=technicals, scores=opportunity_scores
    )

    payload = {
        "meta": {
            "title": "NEPSE Market Summary",
            "subtitle": f"Daily Market Intelligence",
            "report_date": f"{TODAY:%d %B %Y}",
            "report_date_long": f"{TODAY:%A, %d %B %Y}",
            "prepared_by": "Anish Tiwari",
            "latest_session": latest_date,
            "stock_session": pd.Timestamp(latest_stock_date).strftime("%d %b %Y"),
            # datetime.now() is naive server time — on the GitHub Actions runner that's
            # UTC, not Nepal time — so capture it explicitly in Asia/Kathmandu (NPT,
            # UTC+5:45) and show it 12-hour with AM/PM.
            "generated_at": pd.Timestamp.now(tz="Asia/Kathmandu").strftime("%d %b %Y, %I:%M %p") + " NPT",
            "sessions_covered": (
                f"{nepse['Date'].min():%d %b %Y} - {nepse['Date'].max():%d %b %Y}"
            ),
            "chart_days_shown": int(len(nepse)),
            "session_dates_consistent": bool(_session_dates_consistent),
        },
        "kpis": kpis,
        "market_read": {
            "direction": direction,
            "close": _safe_num(latest["NEPSE_Close"]),
            "pct_change": _safe_num(latest["NEPSE_Pct Change"]),
            "point_change": _safe_num(latest["NEPSE_Point_Change"]),
            "turnover": _safe_num(latest["NEPSE_Turnover"]),
            "turnover_display": money_bn(latest["NEPSE_Turnover"]),
        },
        "indicators": {
            "daily_volatility": _safe_num(daily_volatility),
            "average_return": _safe_num(average_return),
            "average_intraday_range": _safe_num(average_intraday_range),
        },
        "nepse_chart": nepse_chart,
        "daily_table": daily_rows,
        "sector_breadth": sector_breadth_json,
        "scanner_gainers": scanner_gainers,
        "scanner_losers": scanner_losers,
        "scanner_top_volume": scanner_top_volume,
        "scanner_top_turnover": scanner_top_turnover,
        "scanner_week52": scanner_week52,
        "sectors": sectors_json,
        "scanner_stocks": scanner_stocks,
        "technicals": technicals,
        "stock_ranking": stock_ranking,
        "market_intelligence": market_intelligence,
        "observations": observations,
    }
    return payload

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
<title>NEPSE Market Intelligence | Market Summary</title>
<meta name="description" content="Daily NEPSE market summary with sector analysis, top gainers and losers, NEPSE index performance, technical indicators, and stock opportunity scores for the Nepal Stock Exchange.">
<meta name="keywords" content="NEPSE, Nepal Stock Exchange, NEPSE index today, NEPSE market summary, Nepal share market, NEPSE sector analysis, NEPSE gainers losers, NEPSE floorsheet, share price Nepal, NEPSE live report, sharesansar, NEPSE today price">
<meta name="robots" content="index, follow">
<meta name="author" content="NEPSE Market Report">
<script>
/* Apply the shared theme before first paint (same key on all three pages). */
(function(){try{var t=localStorage.getItem('nepse-theme');document.documentElement.setAttribute('data-theme',t==='light'?'light':'dark');}catch(e){document.documentElement.setAttribute('data-theme','dark');}})();
</script>
<meta property="og:type" content="website">
<meta property="og:title" content="NEPSE Market Intelligence | Market Summary">
<meta property="og:description" content="Daily NEPSE market summary with sector analysis, top gainers and losers, NEPSE index performance, and technical indicators for the Nepal Stock Exchange.">
<meta name="twitter:card" content="summary">
<meta name="twitter:title" content="NEPSE Market Intelligence | Market Summary">
<meta name="twitter:description" content="Daily NEPSE market summary with sector analysis, top gainers and losers, and technical indicators for the Nepal Stock Exchange.">
<!-- Google tag (gtag.js) -->
<script async src="https://www.googletagmanager.com/gtag/js?id=G-DGF6FTHJL6"></script>
<script>
  window.dataLayer = window.dataLayer || [];
  function gtag(){dataLayer.push(arguments);}
  gtag('js', new Date());
  gtag('config', 'G-DGF6FTHJL6');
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

/* ---------- Shared small components ---------- */
.mt{margin-top:14px;}
.muted{color:var(--text-muted);}
.card-title{
  display:flex; justify-content:space-between; align-items:baseline; gap:10px; flex-wrap:wrap;
  font-size:13px; font-weight:700; margin:0 0 10px;
}
.card-title .muted{font-weight:500; font-size:12px;}
.link-more{font-size:12px; font-weight:600; text-decoration:none;}
.link-more:hover{text-decoration:underline;}
.grid-2-1{grid-template-columns:minmax(0,2fr) minmax(0,1fr);}
.chart-box-sm{height:260px;}
.bg-pos{background:var(--green);} .bg-neg{background:var(--red);}
.snap-row{display:flex; justify-content:space-between; gap:10px; font-size:12.5px; padding:4px 0;}
.snap-row span:first-child{color:var(--text-muted);}
.split-bar{display:flex; height:6px; border-radius:3px; overflow:hidden; background:var(--border); margin:2px 0 8px;}
.split-bar i{display:block; height:100%;}
.snap-sub{font-size:10.5px; font-weight:700; text-transform:uppercase; letter-spacing:.06em; color:var(--text-faint); margin:12px 0 2px;}
.rank-list{list-style:none; margin:0; padding:0;}
.rank-list li{display:flex; justify-content:space-between; align-items:baseline; gap:10px; padding:7px 0; border-bottom:1px solid var(--border); font-size:13px;}
.rank-list li:last-child{border-bottom:none;}
.rank-list .nm{font-weight:600; min-width:0; overflow-wrap:anywhere;}
.rank-list .sub{display:block; font-size:11.5px; font-weight:400; color:var(--text-faint);}
.rank-list .pc{font-weight:700; font-variant-numeric:tabular-nums; white-space:nowrap;}

/* ---------- Sector overview ---------- */
.sector-summary p{margin:0 0 8px; font-size:13.5px; line-height:1.6;}
.sector-summary p:last-child{margin-bottom:0;}
.heat-grid{display:grid; grid-template-columns:repeat(auto-fill,minmax(128px,1fr)); gap:6px;}
.heat-tile{
  border-radius:var(--radius); padding:9px 10px; border:1px solid var(--border); min-height:56px; min-width:0;
  display:flex; flex-direction:column; justify-content:space-between; gap:4px;
}
.heat-tile .hn{font-size:12px; font-weight:600; line-height:1.25; overflow-wrap:anywhere;}
.heat-tile .hp{font-size:14px; font-weight:800; font-variant-numeric:tabular-nums;}
.mv-track{display:block; width:90px; height:6px; background:var(--border); border-radius:3px; overflow:hidden;}
.mv-track i{display:block; height:100%;}

/* ---------- Sections / cards ---------- */
.view-head{margin-bottom:14px;}
.view-head h2{font-size:18px; margin:0 0 2px; letter-spacing:-.01em; font-weight:700;}
.section-desc{color:var(--text-muted); font-size:13px; margin:0;}
.card{
  background:var(--surface); border:1px solid var(--border); border-radius:var(--radius);
  box-shadow:var(--shadow); padding:16px;
}
.chart-box{width:100%;}
.chart-box-lg{height:420px;}
@media(max-width:640px){.chart-box-lg{height:300px;}}
.no-zoom-chart .modebar-container{display:none!important;}
.grid{display:grid; gap:14px;}
.grid-4{grid-template-columns:repeat(4,1fr);}
.grid-3{grid-template-columns:repeat(3,1fr);}
.grid-2{grid-template-columns:repeat(2,1fr);}
@media(max-width:1024px){.grid-4{grid-template-columns:repeat(2,1fr);} .grid-3{grid-template-columns:repeat(2,1fr);}}
@media(max-width:640px){.grid-4,.grid-3,.grid-2{grid-template-columns:1fr;}}
/* Market Summary KPI cards stay 2-up even on narrow phones */
@media(max-width:640px){#kpiGrid.grid-4,#miGrid.grid-4,#perfIndicatorsGrid.grid-3{grid-template-columns:repeat(2,1fr);}}

/* ---------- KPI cards ---------- */
.kpi{position:relative; overflow:hidden;}
.kpi .lbl{font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:.05em; color:var(--text-muted);}
.kpi .val{font-size:22px; font-weight:800; margin:6px 0 4px; letter-spacing:-.02em;}
.kpi .note{font-size:12px; color:var(--text-faint);}

/* exec summary */
.exec-card{display:flex; gap:18px; align-items:flex-start; flex-wrap:wrap;}
.exec-badge{
  flex-shrink:0; width:44px; height:44px; border-radius:8px; display:flex; align-items:center; justify-content:center;
  font-size:24px; font-weight:800;
}
.exec-text{flex:1; min-width:240px; font-size:15px; line-height:1.6;}
.exec-text b{font-weight:800;}

/* ---------- Tables ---------- */
.table-tools{display:flex; gap:10px; margin-bottom:10px; flex-wrap:wrap; align-items:center;}
.search-input{
  flex:1; min-width:160px; padding:8px 12px; border-radius:8px; border:1px solid var(--border);
  background:var(--surface-2); color:var(--text); font-size:13px;
}
.table-wrap{overflow-x:auto; border:1px solid var(--border); border-radius:var(--radius);}
table.data-table{width:100%; border-collapse:collapse; font-size:12.5px; min-width:520px;}
table.data-table thead th{
  position:sticky; top:0; background:var(--accent); color:#fff; text-align:left;
  padding:10px 12px; font-weight:700; white-space:nowrap; cursor:pointer; user-select:none; font-size:11.5px;
  text-transform:uppercase; letter-spacing:.03em;
}
table.data-table thead th .arrow{opacity:.55; margin-left:4px; font-size:10px;}
table.data-table td{padding:8px 12px; border-bottom:1px solid var(--border); white-space:nowrap;}
table.data-table td.num, table.data-table th.num{text-align:right; font-variant-numeric:tabular-nums;}
table.data-table tbody tr:hover{background:var(--surface-2);}
table.data-table tbody tr:nth-child(even){background:color-mix(in srgb, var(--surface-2) 45%, transparent);}
.pagination{display:flex; gap:6px; justify-content:flex-end; margin-top:10px; align-items:center; font-size:12px; color:var(--text-muted);}
.pagination button{
  border:1px solid var(--border); background:var(--surface); color:var(--text); border-radius:6px;
  width:28px; height:28px; cursor:pointer;
}
.pagination button:disabled{opacity:.35; cursor:default;}
.empty-note{padding:14px; text-align:center; color:var(--text-faint); font-style:italic; font-size:12.5px;}
.symbol-autocomplete{position:relative; margin-bottom:10px; max-width:320px;}
.symbol-autocomplete .search-input{width:100%;}
.ac-dropdown{
  position:absolute; top:calc(100% + 4px); left:0; right:0; z-index:20;
  background:var(--surface); border:1px solid var(--border); border-radius:8px;
  box-shadow:0 6px 18px rgba(0,0,0,.12); max-height:220px; overflow-y:auto;
}
.ac-item{
  display:flex; justify-content:space-between; gap:10px; padding:8px 12px;
  font-size:12.5px; cursor:pointer; white-space:nowrap;
}
.ac-item:hover, .ac-item.ac-active{background:var(--surface-2);}
.ac-item b{font-weight:700;}
/* Market Scanner: single-script "Stock Details" table (search Mode 2) --
   same .data-table look as the rest of the report, just narrower (2 cols,
   key/value) with its symbol title spanning both columns. */
table.stock-details-table{min-width:0; max-width:420px;}
table.stock-details-table thead tr:first-child th{background:var(--surface-2); font-size:13px; text-align:left;}
table.stock-details-table td:first-child{color:var(--text-faint); white-space:nowrap;}
.ac-sector{color:var(--text-muted); font-size:11px; overflow:hidden; text-overflow:ellipsis;}
.ac-empty{padding:8px 12px; font-size:12px; color:var(--text-faint); font-style:italic;}


/* ---------- filter chips (Market Scanner tabs) ---------- */
.chip-btn{
  border:1px solid var(--border); background:var(--surface); color:var(--text-muted); font-size:12.5px;
  font-weight:600; padding:7px 14px; border-radius:var(--radius); cursor:pointer;
}
.chip-btn:hover{border-color:var(--accent-2);}
.chip-btn.active{background:var(--accent); border-color:var(--accent); color:#fff;}

/* 52w position bar */
.pos-bar{position:relative; height:6px; background:var(--border); border-radius:3px; margin:4px 0; min-width:80px;}
.pos-bar i{position:absolute; top:-3px; width:2px; height:12px; background:var(--accent); border-radius:1px;}

/* scanner */
#scannerFilterBar{display:flex; gap:8px; flex-wrap:wrap; margin-bottom:10px;}
#scannerSectorFilterBar{margin-bottom:12px; max-width:320px;}
#scannerSectorFilterBar .search-input{width:100%;}

/* warning banner */
.warning-banner{
  display:flex; align-items:center; gap:10px; padding:12px 14px; border-radius:var(--radius);
  background:var(--red-bg); color:var(--red); border:1px solid var(--red); font-size:13px; font-weight:600;
  margin-bottom:14px;
}

/* market intelligence stat cards */
.mi-stat .val{font-size:20px;}
.avg-table{width:100%; border-collapse:collapse; font-size:13px;}
.avg-table th{text-align:left; color:var(--text-muted); font-size:11px; text-transform:uppercase; letter-spacing:.03em; padding:6px 10px; border-bottom:1px solid var(--border);}
.avg-table td{padding:8px 10px; border-bottom:1px solid var(--border);}

/* score factor breakdown */
.score-pill{
  display:inline-block; padding:3px 10px; border-radius:4px; font-weight:800; font-size:12.5px; cursor:pointer;
}
.factor-row{display:flex; justify-content:space-between; gap:10px; font-size:12px; padding:2px 0;}
.factor-bar-wrap{flex:1; background:var(--border); border-radius:4px; height:6px; margin:0 8px; position:relative; top:4px;}
.factor-bar{height:6px; border-radius:4px; background:var(--accent-2);}
.factor-detail{display:none; margin-top:8px; padding-top:8px; border-top:1px dashed var(--border);}
.factor-detail.open{display:block;}
.data-suspect-flag{color:var(--red); font-size:11px; margin-left:4px;}

/* observations */
.obs-list{list-style:none; margin:0; padding:0; display:flex; flex-direction:column; gap:10px;}
.obs-list li{
  padding:12px 14px; border-radius:8px; background:var(--surface-2); border:1px solid var(--border);
  font-size:13px; position:relative; padding-left:30px;
}
.obs-list li:before{content:"\\2022"; position:absolute; left:12px; color:var(--accent-2); font-weight:900;}

/* footer / back to top */
footer{padding:26px 0 50px; text-align:center; color:var(--text-faint); font-size:12px; border-top:1px solid var(--border); margin-top:20px;}
#backToTop{
  position:fixed; right:20px; bottom:20px; width:42px; height:42px; border-radius:50%;
  background:var(--accent); color:#fff; border:none; cursor:pointer; font-size:16px; box-shadow:var(--shadow);
  display:none; z-index:90;
}


/* ---- Market Summary: components restyled to the shared NMI look ---- */
html{scroll-padding-top:calc(var(--top-h) + 12px);}
body{overflow-x:clip;}
.pos{color:var(--pos)!important;} .neg{color:var(--neg)!important;}
.chip-pos{background:var(--pos-bg); color:var(--pos);} .chip-neg{background:var(--neg-bg); color:var(--neg);}
.mono{font-variant-numeric:tabular-nums;}
a:focus-visible, button:focus-visible, input:focus-visible, .score-pill:focus-visible{outline:2px solid var(--accent); outline-offset:2px;}
#main:focus{outline:none;}
.view[hidden]{display:none;}
.grid > *{min-width:0;}
.chip.warn{border-color:var(--warn-border); background:var(--warn-bg);}
.chip.warn span{color:var(--warn);}

.view-head{margin-bottom:0;}
.view-head h2{margin:0 0 8px; font-size:var(--fs-xl); font-weight:700; color:var(--heading); letter-spacing:-.01em;}
.view-head h2:last-child{margin-bottom:16px;}
.view-head .section-desc{margin:0 0 18px; color:var(--muted); font-size:var(--fs-sm); max-width:860px;}
.card{margin-bottom:0; padding:20px 22px; border-radius:var(--radius); box-shadow:none;}
.grid{gap:18px;} .mt{margin-top:18px;}
.grid.grid-2, .grid.grid-3, .grid.grid-4{margin-bottom:0;}
.grid-2 > .card{height:auto;}
.card-title{margin:0 0 12px; font-size:var(--fs-lg); font-weight:700; color:var(--heading);}
.card-title .muted{font-size:var(--fs-xs); font-weight:600;}
.link-more{font-size:var(--fs-sm); font-weight:700; color:var(--accent-ink);}
.empty-note{font-style:normal;}

.kpi{border-top:0; padding:16px 18px;}
.kpi .lbl{font-size:var(--fs-xs); letter-spacing:.06em; margin-bottom:6px; color:var(--muted);}
.kpi .val, #view-overview .kpi .val, .mi-stat .val{font-size:var(--fs-kpi); font-weight:700; line-height:1.2; margin:0; letter-spacing:0; color:var(--heading); font-variant-numeric:tabular-nums;}
.kpi .note{font-size:var(--fs-sm); color:var(--muted); margin-top:3px;}
.exec-card{border-left:3px solid var(--accent);}
.exec-badge{border-radius:8px;}
.exec-text{font-size:var(--fs-md); line-height:1.6;}

/* tables: bordered wrap, sticky tinted header, calm hover (identical to the Broker report) */
.table-wrap{overflow:auto; -webkit-overflow-scrolling:touch; border:1px solid var(--border); border-radius:8px; background:var(--surface);}
table.data-table{border-collapse:separate; border-spacing:0; font-size:14px;}
table.data-table thead th{position:sticky; top:0; z-index:1; background:var(--surface-3); color:var(--muted); padding:11px 14px; font-size:var(--fs-xs); font-weight:700; letter-spacing:.05em; border-bottom:1px solid var(--border-strong);}
table.data-table thead th:hover{color:var(--accent-ink);}
table.data-table td{padding:10px 14px; color:var(--text);}
table.data-table tbody tr:last-child td{border-bottom:0;}
table.data-table tbody tr:nth-child(even), table.data-table tbody tr:hover{background:none;}
table.data-table tbody tr:hover td{background:var(--surface-2);}
.pagination button{border-color:var(--border-strong); border-radius:8px; width:30px; height:30px; background:var(--surface-2);}
.pagination button:hover:not(:disabled){border-color:var(--accent);}
table.stock-details-table thead tr:first-child th{background:var(--surface-3); font-size:var(--fs-xs);}

/* inputs + suggestion lists */
.search-input{padding:9px 12px; border:1px solid var(--border-strong); border-radius:8px; font-size:14.5px; background:var(--surface-2); color:var(--text); font-family:inherit;}
.search-input:focus{border-color:var(--accent); outline:none; box-shadow:0 0 0 3px var(--accent-soft);}
.ac-dropdown{top:calc(100% + 6px); border-color:var(--border-strong); border-radius:10px; padding:6px; box-shadow:var(--float); max-height:320px;}
.ac-item{padding:9px 11px; border-radius:7px; font-size:14.5px;}
.ac-item:hover, .ac-item.ac-active{background:var(--accent-soft);}
.ac-sector{font-size:var(--fs-xs);}
.ac-empty{font-size:var(--fs-sm);}

/* filter chips = the Broker report's pill tabs */
.chip-btn{border:1px solid var(--border); background:transparent; color:var(--muted); font-size:14px; font-weight:600; padding:7px 18px; border-radius:20px;}
.chip-btn:hover{border-color:var(--accent); color:var(--heading);}
.chip-btn.active{background:var(--accent-soft); border-color:var(--accent); color:var(--accent-ink);}

.warning-banner{background:var(--warn-bg); color:var(--warn); border:1px solid var(--warn-border); border-left:4px solid var(--warn); border-radius:8px; font-size:var(--fs-sm);}
.score-pill{border-radius:6px;}
.heat-tile{border-radius:8px;}
.obs-list li{border-radius:8px; font-size:var(--fs-base);}
footer{border-top:0; padding:26px 0 0; font-size:var(--fs-xs); color:var(--muted); margin-top:0;}

.chart-box-sm{height:300px;} .chart-box-lg{height:440px;}
@media(max-width:1180px){ .chip-opt{display:none;} .chip-opt.warn{display:inline-flex;} }
@media(max-width:1024px){ .grid-2-1{grid-template-columns:minmax(0,1fr);} }
@media(max-width:900px){
  body.drawer-open .sidebar{transform:none; visibility:visible; transition:transform .2s ease; box-shadow:6px 0 28px rgba(0, 0, 0, .35);}
  body.drawer-open .scrim{display:block;}
  body.drawer-open{overflow:hidden;}
  .chart-box-sm{height:240px;} .chart-box-lg{height:320px;}
}
@media(max-width:640px){ .chart-box-lg{height:300px;} .card{padding:16px 15px;} .kpi{padding:14px 16px;} }
@media(max-width:560px){ .kpi .val, #view-overview .kpi .val, .mi-stat .val{font-size:21px;} }
@media(max-width:480px){ .heat-grid{grid-template-columns:repeat(2,minmax(0,1fr));} }
@media print{
  .content{padding:0;}
  .view[hidden]{display:block!important;}
  .view{padding:10px 0; break-inside:avoid-page;}
  .card{border:1px solid #ccc;}
  a{color:#000; text-decoration:none;}
}
</style>
</head>
<body>

<aside class="sidebar no-print" id="sidebar" aria-label="Report navigation">
  <div class="sb-brand">
    <span class="sb-logo" aria-hidden="true">NMI</span>
    <div><div class="sb-title">NEPSE MARKET INTELLIGENCE</div><div class="sb-sub">Integrated Market Research Dashboard</div></div>
  </div>
  <div class="sb-section sb-section-first">Reports</div>
  <nav class="sb-nav sb-pages" id="sbPages" aria-label="Reports">
    <a class="nav-item sb-link site-link active" href="index.html" aria-current="page"><svg class="ni-icon" viewBox="0 0 24 24" aria-hidden="true" focusable="false" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M3 3v18h18"/><polyline points="7 14 11 10 14 13 20 7"/></svg><span class="nav-label">Market Summary</span></a>
    <a class="nav-item sb-link site-link" href="broker.html"><svg class="ni-icon" viewBox="0 0 24 24" aria-hidden="true" focusable="false" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M3 21h18"/><path d="M5 21V10"/><path d="M12 21V4"/><path d="M19 21v-8"/></svg><span class="nav-label">Broker Analysis</span></a>
    <a class="nav-item sb-link site-link" href="tech_signal.html"><svg class="ni-icon" viewBox="0 0 24 24" aria-hidden="true" focusable="false" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 17 8 11 12 14 17 7 21 10"/><line x1="3" y1="21" x2="21" y2="21"/></svg><span class="nav-label">Technical Analysis</span></a>
  </nav>
  <div class="sb-section">Market Summary views</div>
  <nav class="sb-nav" id="sbViews" aria-label="Market Summary views">
    <a class="nav-item sb-link" href="#overview" data-view="overview"><svg class="ni-icon" viewBox="0 0 24 24" aria-hidden="true" focusable="false" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/></svg><span class="nav-label">Overview</span></a>
    <a class="nav-item sb-link" href="#market-performance" data-view="market-performance"><svg class="ni-icon" viewBox="0 0 24 24" aria-hidden="true" focusable="false" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 12 7 12 10 4 14 20 17 12 21 12"/></svg><span class="nav-label">Market Performance</span></a>
    <a class="nav-item sb-link" href="#market-intelligence" data-view="market-intelligence"><svg class="ni-icon" viewBox="0 0 24 24" aria-hidden="true" focusable="false" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M9 18h6"/><path d="M10 21h4"/><path d="M12 3a6 6 0 0 0-4 10.5c.7.7 1 1.5 1 2.5h6c0-1 .3-1.8 1-2.5A6 6 0 0 0 12 3z"/></svg><span class="nav-label">Market Intelligence</span></a>
    <a class="nav-item sb-link" href="#sector-overview" data-view="sector-overview"><svg class="ni-icon" viewBox="0 0 24 24" aria-hidden="true" focusable="false" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12A9 9 0 1 1 12 3v9z"/><path d="M15 3.5A9 9 0 0 1 20.5 9H15z"/></svg><span class="nav-label">Sector Overview</span></a>
    <a class="nav-item sb-link" href="#stock-rankings" data-view="stock-rankings"><svg class="ni-icon" viewBox="0 0 24 24" aria-hidden="true" focusable="false" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M3 21h18"/><path d="M5 21V10"/><path d="M12 21V4"/><path d="M19 21v-8"/></svg><span class="nav-label">Stock Rankings</span></a>
    <a class="nav-item sb-link" href="#market-scanner" data-view="market-scanner"><svg class="ni-icon" viewBox="0 0 24 24" aria-hidden="true" focusable="false" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="7"/><line x1="21" y1="21" x2="16.5" y2="16.5"/></svg><span class="nav-label">Market Scanner</span></a>
    <a class="nav-item sb-link" href="#observations" data-view="observations"><svg class="ni-icon" viewBox="0 0 24 24" aria-hidden="true" focusable="false" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M6 3h9l4 4v14H6z"/><polyline points="15 3 15 7 19 7"/><line x1="9" y1="12" x2="16" y2="12"/><line x1="9" y1="16" x2="16" y2="16"/></svg><span class="nav-label">Observations</span></a>
  </nav>
</aside>
<div id="scrim" class="scrim no-print"></div>

<div class="main">
  <header class="topbar no-print">
    <button type="button" class="icon-btn" id="menuToggle" aria-controls="sidebar" aria-expanded="false" aria-label="Open navigation menu" title="Menu"><svg class="btn-icon" viewBox="0 0 24 24" aria-hidden="true" focusable="false" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><line x1="4" y1="7" x2="20" y2="7"/><line x1="4" y1="12" x2="20" y2="12"/><line x1="4" y1="17" x2="20" y2="17"/></svg></button>
    <div class="tb-title">
      <span class="tb-app">NEPSE MARKET INTELLIGENCE</span>
      <span class="tb-page" id="pageTitle">Market Summary</span>
    </div>
    <div class="tb-meta">
      <span class="chip chip-opt"><b>Report date</b><span id="hdrDate">-</span></span>
      <span class="chip"><b>Latest session</b><span id="hdrSession">-</span></span>
      <span class="chip chip-opt" id="hdrStockWrap"><b>Stock data</b><span id="hdrStockSession">-</span></span>
      <span class="chip"><b>Generated (NPT)</b><span id="hdrUpdated">-</span></span>
    </div>
    <span id="hdrPrep" hidden>-</span><span id="hdrSubtitle" hidden></span>
    <button type="button" class="icon-btn" id="themeToggle" title="Toggle dark / light mode" aria-label="Toggle dark / light mode">&#9790;</button>
  </header>
  <main id="main" class="content" tabindex="-1">
    <h1 class="sr-only">Market Summary</h1>

    <section class="view" id="view-overview" data-view="overview" aria-labelledby="h-overview">
      <div class="view-head"><h2 id="h-overview">Overview</h2><p class="section-desc">The day's market at a glance.</p></div>
      <div id="overviewWarning"></div>
      <div class="card exec-card" id="execCard"></div>
      <div class="grid grid-4 mt" id="kpiGrid"></div>
      <div class="grid grid-2-1 mt">
        <div class="card">
          <div class="card-title">NEPSE index &mdash; recent sessions <a class="link-more" href="#market-performance">Full performance</a></div>
          <div id="overviewChart" class="chart-box chart-box-sm no-zoom-chart"></div>
        </div>
        <div class="card" id="overviewSnapshot"></div>
      </div>
      <div class="card mt">
        <div class="card-title">Key observations <a class="link-more" href="#observations">All observations</a></div>
        <ul class="obs-list" id="overviewObs"></ul>
      </div>
    </section>

    <section class="view" id="view-market-performance" data-view="market-performance" aria-labelledby="h-market-performance" hidden>
      <div class="view-head"><h2 id="h-market-performance">Market Performance</h2>
        <p class="section-desc" id="chartDaysDesc">NEPSE index over recent trading sessions. Hover any point for the index level and daily % change.</p></div>
      <div class="card"><div id="nepseChart" class="chart-box chart-box-lg no-zoom-chart"></div></div>
      <div class="card mt">
        <h3 class="card-title">NEPSE Daily Market Table</h3>
        <div id="dailyTableRoot"></div>
      </div>
    </section>

    <section class="view" id="view-market-intelligence" data-view="market-intelligence" aria-labelledby="h-market-intelligence" hidden>
      <div class="view-head"><h2 id="h-market-intelligence">Market Intelligence</h2>
        <p class="section-desc">Breadth, concentration, volatility and regime analytics beyond plain descriptive stats.</p></div>
      <div class="grid grid-4" id="miGrid"></div>
    <div class="grid grid-3 mt" id="perfIndicatorsGrid">
      <div class="card"><div class="lbl" style="font-size:11px;font-weight:700;color:var(--text-muted);text-transform:uppercase;">Daily Volatility</div><div class="val" id="indVol" style="font-size:20px;font-weight:800;margin-top:6px;">-</div><div class="note" style="font-size:12px;color:var(--text-faint);">Std. deviation of daily % change</div></div>
      <div class="card"><div class="lbl" style="font-size:11px;font-weight:700;color:var(--text-muted);text-transform:uppercase;">Average Daily Return</div><div class="val" id="indRet" style="font-size:20px;font-weight:800;margin-top:6px;">-</div><div class="note" style="font-size:12px;color:var(--text-faint);">Mean daily NEPSE % change</div></div>
      <div class="card"><div class="lbl" style="font-size:11px;font-weight:700;color:var(--text-muted);text-transform:uppercase;">Average Intraday Range</div><div class="val" id="indRange" style="font-size:20px;font-weight:800;margin-top:6px;">-</div><div class="note" style="font-size:12px;color:var(--text-faint);">Average high-low range vs. open</div></div>
    </div>
      <div class="card mt">
        <h3 class="card-title">NEPSE vs. Moving Averages</h3>
        <div id="miAveragesRoot"></div>
      </div>
    </section>

    <section class="view" id="view-sector-overview" data-view="sector-overview" aria-labelledby="h-sector-overview" hidden>
      <div class="view-head"><h2 id="h-sector-overview">Sector Overview</h2>
        <p class="section-desc">Sector index performance for the latest session. Relative Strength is the sector's % change minus the market (NEPSE) % change; Turnover Share is the sector's share of total market turnover.</p></div>
      <div class="card sector-summary" id="sectorSummary"></div>
      <div class="card mt">
        <div class="card-title">Sector heatmap <span class="muted">% change, latest session</span></div>
        <div id="sectorHeatmap" class="heat-grid"></div>
      </div>
      <div class="grid grid-2 mt" id="sectorMovers"></div>
      <div class="card mt">
        <div class="card-title">Sector comparison &amp; ranking <span class="muted">Click a column header to sort</span></div>
        <div id="sectorTableRoot"></div>
      </div>
    </section>

    <section class="view" id="view-stock-rankings" data-view="stock-rankings" aria-labelledby="h-stock-rankings" hidden>
      <div class="view-head"><h2 id="h-stock-rankings">Stock Rankings &mdash; Opportunity Score</h2>
        <p class="section-desc">A 0-100 composite of momentum, volume confirmation, trend, VWAP position, 52-week position and liquidity. Descriptive ranking only &mdash; not investment advice. Click a row's score to see its factor breakdown.</p></div>
      <div class="card"><div id="rankingTableRoot"></div></div>
    </section>

    <section class="view" id="view-market-scanner" data-view="market-scanner" aria-labelledby="h-market-scanner" hidden>
      <div class="view-head"><h2 id="h-market-scanner">Market Scanner</h2></div>
    <div id="scannerFilterBar" class="no-print"></div>
    <div id="scannerSectorFilterBar" class="no-print">
      <div class="symbol-autocomplete" data-role="sector-ac-wrap">
        <input type="text" id="scannerSectorInput" class="search-input" placeholder="Filter by sector&hellip;" autocomplete="off">
        <div class="ac-dropdown" id="scannerSectorDropdown" hidden></div>
      </div>
    </div>
    <div class="card"><div id="scannerTableRoot"></div></div>
    </section>

    <section class="view" id="view-observations" data-view="observations" aria-labelledby="h-observations" hidden>
      <div class="view-head"><h2 id="h-observations">Observations</h2>
        <p class="section-desc">Key observations from the latest session. Descriptive only &mdash; not investment advice.</p></div>
      <div id="sessionWarning"></div>
      <div class="card"><ul class="obs-list" id="obsList"></ul></div>
    </section>

    <footer class="no-print">
      <div id="footerText"></div>
    </footer>
  </main>
</div>

<button id="backToTop" class="no-print" type="button" title="Back to top" aria-label="Back to top">&#8593;</button>

<script type="application/json" id="report-data">__REPORT_DATA_JSON__</script>
<script>
__REPORT_JS__
</script>
</body>
</html>
"""

REPORT_JS = r"""
const DATA = JSON.parse(document.getElementById('report-data').textContent);

/* ---------------- formatting helpers ---------------- */
function fmtNum(v, d){ d = (d===undefined)?2:d; return (v===null||v===undefined||isNaN(v)) ? '\u2014' : Number(v).toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d}); }
function fmtInt(v){ return (v===null||v===undefined||isNaN(v)) ? '\u2014' : Math.round(v).toLocaleString('en-US'); }
function fmtPct(v){ return (v===null||v===undefined||isNaN(v)) ? '\u2014' : (v>=0?'+':'') + Number(v).toFixed(2)+'%'; }
function fmtMoney(v){
  if(v===null||v===undefined||isNaN(v)) return '\u2014';
  const av = Math.abs(v);
  if(av>=1e9) return (v/1e9).toFixed(2)+'B';
  if(av>=1e6) return (v/1e6).toFixed(2)+'M';
  if(av>=1e3) return (v/1e3).toFixed(2)+'K';
  return v.toFixed(2);
}
function pctClass(v){ if(v===null||v===undefined||isNaN(v)) return ''; return v>=0?'pos':'neg'; }
function escapeHtml(s){ return String(s).replace(/[&<>"']/g, c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }

/* ---------------- generic sortable/searchable table ---------------- */
function DataTable(root, opts){
  const columns = opts.columns, rows = opts.rows, pageSize = opts.pageSize || 10, search = opts.search !== false;
  const state = { page:0, sortKey: opts.defaultSortKey || null, sortDir: opts.defaultSortDir || -1, query:'' };
  // Only re-focus the search box on a render that was triggered by typing
  // in that same box (see the 'input' listener below). Renders triggered
  // by something else -- e.g. clicking a Market Scanner filter chip, which
  // calls refreshScanner() -> a brand-new DataTable() -- must NOT steal
  // focus into the search input; that was yanking the cursor into the
  // search box whenever a user just clicked a filter/signal chip.
  let focusSearchOnRender = false;

  function filteredRows(){
    let r = rows;
    if(state.query){
      const q = state.query.toLowerCase();
      r = r.filter(row => columns.some(c => String(c.text(row)).toLowerCase().includes(q)));
    }
    if(state.sortKey){
      const col = columns.find(c=>c.key===state.sortKey);
      r = r.slice().sort((a,b)=>{
        let av = col.sort ? col.sort(a) : col.text(a);
        let bv = col.sort ? col.sort(b) : col.text(b);
        if(av===null||av===undefined||Number.isNaN(av)) av = -Infinity;
        if(bv===null||bv===undefined||Number.isNaN(bv)) bv = -Infinity;
        if(av<bv) return -1*state.sortDir;
        if(av>bv) return 1*state.sortDir;
        return 0;
      });
    }
    return r;
  }

  function render(){
    const all = filteredRows();
    const totalPages = Math.max(1, Math.ceil(all.length/pageSize));
    state.page = Math.min(state.page, totalPages-1);
    const pageRows = all.slice(state.page*pageSize, state.page*pageSize+pageSize);

    let html = '';
    if(search){
      html += `<div class="table-tools"><input class="search-input" placeholder="Search ${rows.length} rows..." value="${escapeHtml(state.query)}" data-role="search"></div>`;
    }
    const wrapStyle = opts.scrollY ? ` style="max-height:${opts.scrollY};overflow-y:auto;"` : '';
    html += `<div class="table-wrap"${wrapStyle}><table class="data-table"><thead><tr>`;
    columns.forEach(c=>{
      let arrow = '';
      if(state.sortKey===c.key) arrow = `<span class="arrow">${state.sortDir===1?'\u25B2':'\u25BC'}</span>`;
      html += `<th class="${c.num?'num':''}" data-key="${c.key}">${c.label}${arrow}</th>`;
    });
    html += '</tr></thead><tbody>';
    if(pageRows.length===0){
      html += `<tr><td colspan="${columns.length}"><div class="empty-note">No data available.</div></td></tr>`;
    }
    pageRows.forEach(row=>{
      html += '<tr>';
      columns.forEach(c=>{
        const cls = (c.num?'num ':'') + (c.cellClass ? c.cellClass(row) : '');
        html += `<td class="${cls}">${c.text(row)}</td>`;
      });
      html += '</tr>';
    });
    html += '</tbody></table></div>';
    if(totalPages>1){
      html += `<div class="pagination"><span>Page ${state.page+1} of ${totalPages} &middot; ${all.length} rows</span>
        <button data-act="prev" ${state.page===0?'disabled':''}>&lsaquo;</button>
        <button data-act="next" ${state.page===totalPages-1?'disabled':''}>&rsaquo;</button></div>`;
    }
    root.innerHTML = html;

    const searchInput = root.querySelector('[data-role="search"]');
    if(searchInput){
      searchInput.addEventListener('input', e=>{
        state.query = e.target.value; state.page = 0;
        focusSearchOnRender = true;
        render();
      });
      if(focusSearchOnRender){
        searchInput.focus(); searchInput.setSelectionRange(state.query.length, state.query.length);
      }
    }
    root.querySelectorAll('thead th').forEach(th=>{
      th.addEventListener('click', ()=>{
        const key = th.getAttribute('data-key');
        if(state.sortKey===key){ state.sortDir *= -1; } else { state.sortKey = key; state.sortDir = 1; }
        render();
      });
    });
    const prevBtn = root.querySelector('[data-act="prev"]');
    const nextBtn = root.querySelector('[data-act="next"]');
    if(prevBtn) prevBtn.addEventListener('click', ()=>{ state.page--; render(); });
    if(nextBtn) nextBtn.addEventListener('click', ()=>{ state.page++; render(); });
  }
  render();
}

/* ---------------- chart theme + registry ---------------- */
const THEME_COLORS = {
  light:{bg:'#ffffff', grid:'#e2e8f0', text:'#1e293b', muted:'#64748b', green:'#059669', red:'#dc2626', accent:'#2563eb'},
  dark:{bg:'#0f172a', grid:'#1e2a44', text:'#e2e8f0', muted:'#94a3b8', green:'#34d399', red:'#f87171', accent:'#3b82f6'}
};
function currentTheme(){ return document.documentElement.getAttribute('data-theme')||'light'; }
const chartRegistry = new Map();
function isVisible(el){ return !!el && el.getClientRects().length > 0; }
function chartKey(el){ return currentTheme() + '|' + Math.round(el.clientWidth); }
/* A chart inside a hidden view has no size, so Plotly would lay it out at the
   wrong width. Hidden charts are skipped here and drawn by redrawChartsIn()
   when their view is shown. force=false skips a redraw when theme and width
   are unchanged since the last successful draw. */
function safeDraw(id, fn, force){
  const el = document.getElementById(id);
  if(el && !isVisible(el)) return;
  if(el && !force && el.dataset.drawn === chartKey(el)) return;
  try { fn(); if(el) el.dataset.drawn = chartKey(el); }
  catch(e){
    console.error('Chart render failed for ' + id, e);
    if(el) el.innerHTML = '<div class="empty-note">Chart unavailable (charting library did not load - check your internet connection).</div>';
  }
}
function registerChart(id, drawFn){ chartRegistry.set(id, drawFn); safeDraw(id, drawFn, true); }
function redrawAllCharts(){ chartRegistry.forEach((fn,id)=>safeDraw(id, fn, true)); }
function redrawChartsIn(root){
  chartRegistry.forEach((fn,id)=>{
    const el = document.getElementById(id);
    if(el && root && root.contains(el)) safeDraw(id, fn, false);
  });
}
let _resizeTimer = null;
window.addEventListener('resize', ()=>{
  clearTimeout(_resizeTimer);
  _resizeTimer = setTimeout(redrawAllCharts, 200);
});

function isMobileViewport(){ return window.innerWidth <= 640; }
function baseLayout(extra){
  const t = THEME_COLORS[currentTheme()];
  const mobile = isMobileViewport();
  return Object.assign({
    margin: mobile ? {l:42,r:10,t:10,b:36} : {l:55,r:20,t:10,b:40},
    paper_bgcolor:'transparent', plot_bgcolor:'transparent',
    font:{color:t.muted, size: mobile ? 11 : 13}, showlegend:false,
    xaxis:{gridcolor:t.grid, color:t.muted, zeroline:false},
    yaxis:{gridcolor:t.grid, color:t.muted, zeroline:false},
    hoverlabel:{bgcolor:t.bg,bordercolor:t.grid,font:{color:t.text}}
  }, extra||{});
}
const PLOTLY_CONFIG = {responsive:true, displaylogo:false, modeBarButtonsToRemove:['lasso2d','select2d']};

function drawLineChart(divId, dates, values, pct, opts){
  opts = opts || {};
  registerChart(divId, ()=>{
    const t = THEME_COLORS[currentTheme()];
    // responsiveDays lets the number of sessions shown depend on the
    // current viewport, re-evaluated on every draw (including resize) --
    // fewer, larger points on narrow mobile screens, more on wide screens.
    let d = dates, values_ = values, pct_ = pct;
    if(opts.responsiveDays){
      const n = isMobileViewport() ? opts.responsiveDays.mobile : opts.responsiveDays.desktop;
      d = dates.slice(-n); values_ = values.slice(-n); pct_ = pct.slice(-n);
      if(opts.onDaysChange) opts.onDaysChange(d.length);
    }
    const dates_ = d;
    const netUp = values_.filter(v=>v!==null).length>1 ? (values_[values_.length-1] >= values_.find(v=>v!==null)) : true;
    const lineColor = t.accent;
    const fillColor = netUp ? t.green : t.red;
    const trace = {
      x:dates_, y:values_, mode:'lines+markers', type:'scatter', fill:'tozeroy',
      line:{color:lineColor,width:2.5, shape:'spline'}, marker:{size:6, color:lineColor},
      fillcolor: fillColor + '18',
      customdata:pct_, hovertemplate:'%{x}<br>NEPSE Index: %{y:,.2f}<br>Daily Change: %{customdata:+.2f}%<extra></extra>'
    };
    const yVals = values_.filter(v=>v!==null && v!==undefined);
    const yMin = Math.min(...yVals), yMax = Math.max(...yVals);
    const pad = (yMax-yMin)*0.15 || yMax*0.02 || 1;
    const mobile = isMobileViewport();
    const xAxis = {
      // type:'category' forces Plotly to show dates_ verbatim as labels
      // instead of auto-detecting/parsing them as a date axis (which is
      // what was silently inventing wrong years before).
      type:'category',
      gridcolor:t.grid, color:t.muted, tickangle:-45, automargin:true,
      nticks: mobile ? 6 : undefined
    };
    const yAxis = {gridcolor:t.grid, color:t.muted, range:[yMin-pad, yMax+pad*1.6]};
    let config = PLOTLY_CONFIG;
    if(opts.disableZoom){
      xAxis.fixedrange = true; yAxis.fixedrange = true;
      config = Object.assign({}, PLOTLY_CONFIG, {displayModeBar:false, scrollZoom:false, doubleClick:false});
    }
    Plotly.newPlot(divId, [trace], baseLayout({dragmode:opts.disableZoom?false:undefined, xaxis:xAxis, yaxis:yAxis}), config).then(gd=>{
      if(opts.disableZoom){
        // Belt-and-suspenders: some Plotly builds re-inject the modebar on
        // hover even with displayModeBar:false, so strip it after render too.
        const mb = gd.querySelector('.modebar-container');
        if(mb) mb.remove();
      }
    });
  });
}


/* ---------------- header / meta ---------------- */
function renderHeader(){
  document.title = 'NEPSE Market Intelligence | Market Summary - ' + DATA.meta.report_date;
  document.getElementById('hdrSubtitle').textContent = '';
  document.getElementById('hdrDate').textContent = DATA.meta.report_date;
  document.getElementById('hdrPrep').textContent = DATA.meta.prepared_by;
  document.getElementById('hdrSession').textContent = DATA.meta.latest_session;
  document.getElementById('hdrStockSession').textContent = DATA.meta.stock_session || '-';
  if(DATA.meta.session_dates_consistent === false) document.getElementById('hdrStockWrap').classList.add('warn');
  document.getElementById('hdrUpdated').textContent = DATA.meta.generated_at;
  document.getElementById('footerText').innerHTML =
    `NEPSE Market Intelligence &middot; Prepared by ${escapeHtml(DATA.meta.prepared_by)}`;
}

/* ---------------- KPI cards ---------------- */
function renderKPIs(){
  const grid = document.getElementById('kpiGrid');
  grid.innerHTML = DATA.kpis.map(k=>{
    const cls = k.positive===null ? '' : (k.positive ? 'pos' : 'neg');
    return `<div class="card kpi">
      <div class="lbl">${escapeHtml(k.label)}</div>
      <div class="val ${cls}">${escapeHtml(k.value)}</div>
      <div class="note">${escapeHtml(k.note)}</div>
    </div>`;
  }).join('');
}

/* ---------------- executive summary ---------------- */
function renderExec(){
  const m = DATA.market_read;
  const up = m.direction === 'advanced';
  document.getElementById('execCard').innerHTML = `
    <div class="exec-badge" style="background:${up?'var(--green-bg)':'var(--red-bg)'};color:${up?'var(--green)':'var(--red)'};">${up?'\u25B2':'\u25BC'}</div>
    <div class="exec-text">
      NEPSE <b>${m.direction}</b> to <b>${fmtNum(m.close)}</b>, recording a
      <b class="${pctClass(m.pct_change)}">${fmtPct(m.pct_change)}</b> move
      (<b class="${pctClass(m.point_change)}">${fmtNum(m.point_change,2)}</b> points).
      Turnover stood at <b>${escapeHtml(m.turnover_display)}</b> on the session of
      <b>${escapeHtml(DATA.meta.latest_session)}</b>.
    </div>`;
}

/* ---------------- NEPSE chart + indicators + daily table ---------------- */
function renderMarketChart(){
  const c = DATA.nepse_chart;
  // Show fewer sessions on narrow/mobile screens and more on wide screens
  // so points stay readable either way; re-evaluated on every redraw
  // (including on resize) inside drawLineChart via responsiveDays.
  drawLineChart('nepseChart', c.dates, c.close, c.pct, {
    disableZoom:true,
    responsiveDays:{ mobile:7, desktop:15 },
    onDaysChange: n => {
      document.getElementById('chartDaysDesc').textContent =
        `NEPSE index over the last ${n} trading session${n===1?'':'s'}. Hover any point for the index level and daily % change.`;
    }
  });
  document.getElementById('indVol').textContent = fmtNum(DATA.indicators.daily_volatility)+'%';
  document.getElementById('indRet').textContent = fmtPct(DATA.indicators.average_return);
  document.getElementById('indRet').className = 'val ' + pctClass(DATA.indicators.average_return);
  document.getElementById('indRange').textContent = fmtNum(DATA.indicators.average_intraday_range)+'%';

  DataTable(document.getElementById('dailyTableRoot'), {
    pageSize: 10, search:false,
    defaultSortKey:'date_sort', defaultSortDir:-1,
    columns:[
      {key:'date_sort', label:'Date', text:r=>r.date, sort:r=>r.date_sort},
      {key:'open', label:'Open', num:true, text:r=>fmtNum(r.open), sort:r=>r.open},
      {key:'high', label:'High', num:true, text:r=>fmtNum(r.high), sort:r=>r.high},
      {key:'low', label:'Low', num:true, text:r=>fmtNum(r.low), sort:r=>r.low},
      {key:'close', label:'Close', num:true, text:r=>fmtNum(r.close), sort:r=>r.close},
      {key:'point_chg', label:'Point Chg.', num:true, text:r=>fmtNum(r.point_chg), sort:r=>r.point_chg, cellClass:r=>pctClass(r.point_chg)},
      {key:'pct_chg', label:'% Chg.', num:true, text:r=>fmtPct(r.pct_chg), sort:r=>r.pct_chg, cellClass:r=>pctClass(r.pct_chg)},
      {key:'turnover', label:'Turnover', num:true, text:r=>fmtMoney(r.turnover), sort:r=>r.turnover},
    ],
    rows: DATA.daily_table
  });
}

/* ---------------- scanner: shared rank-table column/row helpers ----
   (Top Gainers/Losers/Volume/Turnover/52-Week used to be their own
   sections; they now live as tabs inside the Market Scanner, so the
   report doesn't carry the same data twice. All go through DataTable
   with a pageSize below their row count so the Page X of Y / prev-next
   footer shows, same as the Scanner's signal tables. -------------- */
const SCANNER_CURATED_PAGE_SIZE = 8;

function stockCols(){
  return [
    {key:'rank', label:'#', num:true, text:r=>r.rank, sort:r=>r.rank},
    {key:'symbol', label:'Symbol', text:r=>`<b>${escapeHtml(r.symbol)}</b>`, sort:r=>r.symbol},
    {key:'ltp', label:'LTP', num:true, text:r=>fmtNum(r.ltp), sort:r=>r.ltp},
    {key:'pct', label:'% Chg.', num:true, text:r=>fmtPct(r.pct), sort:r=>r.pct, cellClass:r=>pctClass(r.pct)},
    {key:'volume', label:'Volume', num:true, text:r=>fmtInt(r.volume), sort:r=>r.volume},
    {key:'turnover', label:'Turnover', num:true, text:r=>fmtMoney(r.turnover), sort:r=>r.turnover},
    {key:'trans', label:'Trans.', num:true, text:r=>fmtInt(r.trans), sort:r=>r.trans},
  ];
}
function renderRankTable(root, rows){
  DataTable(root, { pageSize: SCANNER_CURATED_PAGE_SIZE, search:false, columns: stockCols(), rows: rows });
}
function rankedValueCols(kind){
  return [
    {key:'rank', label:'#', num:true, text:r=>r.rank, sort:r=>r.rank},
    {key:'symbol', label:'Symbol', text:r=>`<b>${escapeHtml(r.symbol)}</b>`, sort:r=>r.symbol},
    {key:'value', label: kind==='volume'?'Volume':'Turnover', num:true, text:r=> kind==='volume' ? fmtInt(r.value) : fmtMoney(r.value), sort:r=>r.value},
    {key:'pct', label:'% Chg.', num:true, text:r=>fmtPct(r.pct), sort:r=>r.pct, cellClass:r=>pctClass(r.pct)},
    {key:'ltp', label:'LTP', num:true, text:r=>fmtNum(r.ltp), sort:r=>r.ltp},
    {key: kind==='volume'?'turnover':'volume', label: kind==='volume'?'Turnover':'Volume', num:true,
      text:r=> kind==='volume' ? fmtMoney(r.turnover) : fmtInt(r.volume), sort:r=> kind==='volume'?r.turnover:r.volume},
    {key:'trans', label:'Trans.', num:true, text:r=>fmtInt(r.trans), sort:r=>r.trans},
  ];
}
function renderRankedValueTable(root, rows, kind){
  DataTable(root, { pageSize: SCANNER_CURATED_PAGE_SIZE, search:false, columns: rankedValueCols(kind), rows: rows });
}
// kind: 'high' or 'low' -- controls both the column label and, importantly,
// the +/- sign on the price-vs-52W column. A stock's distance from its
// 52W HIGH is naturally positive when it's *below* the high (so that
// reads as "-X%"); a stock's distance from its 52W LOW is naturally
// positive when it's *above* the low (so that must read as "+X%").
// Previously both tables used the same "-" for a positive distance,
// which was correct for the High table but showed the wrong sign
// (backwards) on the Low table.
function week52Cols(kind){
  const label = kind==='high' ? '52W High' : '52W Low';
  function position(r){
    if(r.wk_high!==null && r.wk_low!==null && r.wk_high>r.wk_low && r.ltp!==null){
      return Math.max(0, Math.min(100, (r.ltp - r.wk_low) / (r.wk_high - r.wk_low) * 100));
    }
    return null;
  }
  return [
    {key:'symbol', label:'Symbol', text:r=>`<b>${escapeHtml(r.symbol)}</b>`, sort:r=>r.symbol},
    {key:'ltp', label:'LTP', num:true, text:r=>fmtNum(r.ltp), sort:r=>r.ltp},
    {key:'price', label:label, num:true, text:r=>{
        if(r.distance===null || r.distance===undefined) return '\u2014';
        const sign = kind==='high' ? (r.distance>=0?'-':'+') : (r.distance>=0?'+':'-');
        return `${fmtNum(r.price)} (${sign}${fmtNum(Math.abs(r.distance),1)}%)`;
      }, sort:r=>r.distance},
    {key:'pct', label:'% Chg.', num:true, text:r=>fmtPct(r.pct), sort:r=>r.pct, cellClass:r=>pctClass(r.pct)},
    {key:'position', label:'Position', text:r=>{
        const pos = position(r);
        return pos===null ? '\u2014' : `<div class="pos-bar"><i style="left:calc(${pos}% - 1px);"></i></div>`;
      }, sort:r=>position(r)},
  ];
}
// Shared symbol-autocomplete search box, used everywhere in the Scanner
// so every tab (All, signal filters, Near 52-Week High/Low) has the same
// look and behavior instead of some tabs using the plain DataTable search
// box and others using a dropdown. Suggestions narrow as you type; picking
// one (or typing an exact match) filters the table down to that stock, and
// clearing the box restores the full list. `renderTable(tableRoot, rows)`
// is called to (re)draw the table itself for the current filtered set.
function renderSymbolAutocomplete(root, rows, renderTable){
  root.innerHTML = `
    <div class="symbol-autocomplete" data-role="ac-wrap">
      <input type="text" class="search-input" placeholder="Search symbol&hellip;" autocomplete="off" data-role="ac-input">
      <div class="ac-dropdown" data-role="ac-dropdown" hidden></div>
    </div>
    <div data-role="ac-table-inner"></div>`;

  const input = root.querySelector('[data-role="ac-input"]');
  const dropdown = root.querySelector('[data-role="ac-dropdown"]');
  const tableRoot = root.querySelector('[data-role="ac-table-inner"]');

  function draw(filtered){ renderTable(tableRoot, filtered); }
  function closeDropdown(){ dropdown.hidden = true; dropdown.innerHTML = ''; }
  function matchesFor(q){ return rows.filter(r=>r.symbol.toLowerCase().includes(q)); }

  draw(rows);

  input.addEventListener('input', ()=>{
    const q = input.value.trim().toLowerCase();
    if(!q){ closeDropdown(); draw(rows); return; }
    const matches = matchesFor(q);
    const suggestions = matches.slice(0, 8);
    dropdown.hidden = false;
    dropdown.innerHTML = suggestions.length
      ? suggestions.map(m=>`<div class="ac-item" data-symbol="${escapeHtml(m.symbol)}"><b>${escapeHtml(m.symbol)}</b><span class="ac-sector">${escapeHtml(m.sector||'')}</span></div>`).join('')
      : `<div class="ac-empty">No matching symbol</div>`;
    draw(matches);
  });

  dropdown.addEventListener('mousedown', e=>{
    // mousedown (not click) so this fires before the input's blur handler closes the dropdown
    const item = e.target.closest('.ac-item');
    if(!item) return;
    const sym = item.getAttribute('data-symbol');
    input.value = sym;
    closeDropdown();
    draw(rows.filter(r=>r.symbol===sym));
  });

  input.addEventListener('focus', ()=>{ if(input.value.trim()) input.dispatchEvent(new Event('input')); });
  input.addEventListener('blur', ()=> closeDropdown());
}
function renderWeek52Table(root, rows, kind){
  if(!rows.length){ root.innerHTML = '<div class="empty-note">No 52-week data available.</div>'; return; }
  renderSymbolAutocomplete(root, rows, (tableRoot, filtered)=>{
    DataTable(tableRoot, { pageSize: SCANNER_CURATED_PAGE_SIZE, search:false, columns: week52Cols(kind), rows: filtered });
  });
}


/* ---------------- overview view ---------------- */
function renderOverview(){
  const c = DATA.nepse_chart;
  drawLineChart('overviewChart', c.dates, c.close, c.pct, {
    disableZoom:true, responsiveDays:{ mobile:7, desktop:10 }
  });

  const mi = DATA.market_intelligence;
  const rows = sectorRows();
  let h = '<div class="card-title">Market snapshot</div>';
  if(mi){
    const tot = (mi.advancers + mi.decliners + mi.unchanged) || 1;
    h += `<div class="snap-row"><span>Stock breadth</span><span><b class="pos">${fmtInt(mi.advancers)}</b> / <b class="neg">${fmtInt(mi.decliners)}</b> / ${fmtInt(mi.unchanged)}</span></div>
      <div class="split-bar" role="img" aria-label="${mi.advancers} advancing, ${mi.decliners} declining, ${mi.unchanged} unchanged stocks">
        <i class="bg-pos" style="width:${mi.advancers/tot*100}%"></i><i class="bg-neg" style="width:${mi.decliners/tot*100}%"></i></div>
      <div class="snap-row"><span>Advance/Decline ratio</span><b>${mi.ad_ratio===null?'\u2014':fmtNum(mi.ad_ratio,2)}</b></div>
      <div class="snap-row"><span>Trend regime</span><b>${escapeHtml(mi.trend_regime)}</b></div>`;
  }
  const li = r => `<li><span class="nm">${escapeHtml(r.name)}</span><span class="pc ${pctClass(r.pct)}">${fmtPct(r.pct)}</span></li>`;
  const lead = rows.filter(r=>r.pct>0).slice(0,3);
  const lag = rows.filter(r=>r.pct<0).slice(-3).reverse();
  if(lead.length) h += `<div class="snap-sub">Leading sectors</div><ul class="rank-list">${lead.map(li).join('')}</ul>`;
  if(lag.length) h += `<div class="snap-sub">Lagging sectors</div><ul class="rank-list">${lag.map(li).join('')}</ul>`;
  document.getElementById('overviewSnapshot').innerHTML = h;

  const obs = (DATA.observations || []).slice(0,3);
  document.getElementById('overviewObs').innerHTML = obs.length
    ? obs.map(o=>`<li>${escapeHtml(o)}</li>`).join('')
    : '<li>No observations available for this session.</li>';
}

/* ---------------- sector overview (simplified) ----------------
   Sector-level summary data only: DATA.sector_breadth (ranked % change plus
   advancer/decliner counts) joined with the summary fields of DATA.sectors
   (index level, rank, relative strength, turnover share, A/D/U counts). */
let _sectorRows = null;
function sectorRows(){
  if(_sectorRows) return _sectorRows;
  const sb = DATA.sector_breadth || {};
  const detail = new Map((DATA.sectors || []).map(s=>[String(s.name).trim().toLowerCase(), s]));
  const nz = v => (v===undefined ? null : v);
  _sectorRows = (sb.ranked || [])
    .filter(r=>r && r.pct!==null && r.pct!==undefined)
    .slice().sort((a,b)=>b.pct-a.pct)
    .map((r,i)=>{
      const s = detail.get(String(r.sector).trim().toLowerCase()) || {};
      return {
        name:r.sector, pct:r.pct, rank:(nz(s.rank) || i+1), index:nz(s.index_level),
        rs:nz(s.relative_strength), share:nz(s.turnover_concentration_pct),
        adv:nz(s.advancers), dec:nz(s.decliners), unch:nz(s.unchanged)
      };
    });
  return _sectorRows;
}

function renderSectorSummary(rows){
  const root = document.getElementById('sectorSummary');
  if(!rows.length){ root.innerHTML = '<div class="empty-note">Sector data is not available for this session.</div>'; return; }
  const sb = DATA.sector_breadth;
  const best = rows[0], worst = rows[rows.length-1];
  let p1 = `<b>${sb.advancers}</b> of <b>${rows.length}</b> sectors advanced, <b>${sb.decliners}</b> declined and <b>${sb.unchanged}</b> were unchanged. `
    + `<b>${escapeHtml(best.name)}</b> was the strongest sector at <b class="${pctClass(best.pct)}">${fmtPct(best.pct)}</b>`;
  if(rows.length>1){
    p1 += `, while <b>${escapeHtml(worst.name)}</b> was the weakest at <b class="${pctClass(worst.pct)}">${fmtPct(worst.pct)}</b>, a spread of ${fmtNum(best.pct-worst.pct,2)} percentage points`;
  }
  p1 += '.';
  const parts = [];
  const withRs = rows.filter(r=>r.rs!==null);
  if(withRs.length){
    const out = withRs.filter(r=>r.rs>0).length;
    parts.push(`${out} of ${withRs.length} sectors outperformed NEPSE (<span class="${pctClass(DATA.market_read.pct_change)}">${fmtPct(DATA.market_read.pct_change)}</span>).`);
  }
  const withShare = rows.filter(r=>r.share!==null);
  if(withShare.length){
    const top = withShare.reduce((a,b)=>b.share>a.share?b:a);
    parts.push(`<b>${escapeHtml(top.name)}</b> accounted for the largest share of market turnover (${fmtNum(top.share,1)}%).`);
  }
  root.innerHTML = `<p>${p1}</p>` + (parts.length ? `<p>${parts.join(' ')}</p>` : '');
}

function renderSectorHeatmapTiles(rows){
  const root = document.getElementById('sectorHeatmap');
  if(!rows.length){ root.innerHTML = '<div class="empty-note">No sector data available.</div>'; return; }
  const maxAbs = Math.max(...rows.map(r=>Math.abs(r.pct)), 0.01);
  root.innerHTML = rows.map(r=>{
    const strength = Math.min(1, Math.abs(r.pct)/maxAbs);
    const mix = r.pct===0 ? 0 : Math.round(12 + 40*strength);
    const base = r.pct>0 ? 'var(--green)' : 'var(--red)';
    const bg = r.pct===0 ? 'var(--surface-2)' : `color-mix(in srgb, ${base} ${mix}%, var(--surface))`;
    return `<div class="heat-tile" style="background:${bg};" title="${escapeHtml(r.name)}: ${fmtPct(r.pct)}">
      <span class="hn">${escapeHtml(r.name)}</span><span class="hp">${fmtPct(r.pct)}</span></div>`;
  }).join('');
}

function renderSectorMovers(rows){
  const root = document.getElementById('sectorMovers');
  const item = r => {
    const sub = [];
    if(r.rs!==null) sub.push('vs NEPSE ' + fmtPct(r.rs));
    if(r.share!==null) sub.push('turnover share ' + fmtNum(r.share,1) + '%');
    return `<li><span class="nm">${escapeHtml(r.name)}${sub.length?`<span class="sub">${sub.join(' &middot; ')}</span>`:''}</span>`
      + `<span class="pc ${pctClass(r.pct)}">${fmtPct(r.pct)}</span></li>`;
  };
  const card = (title, list, emptyMsg) =>
    `<div class="card"><div class="card-title">${title}</div>` +
    (list.length ? `<ul class="rank-list">${list.map(item).join('')}</ul>` : `<div class="empty-note">${emptyMsg}</div>`) + '</div>';
  root.innerHTML =
    card('Strongest sectors', rows.filter(r=>r.pct>0).slice(0,3), 'No sectors advanced in this session.') +
    card('Weakest sectors', rows.filter(r=>r.pct<0).slice(-3).reverse(), 'No sectors declined in this session.');
}

function renderSectorTable(rows){
  const root = document.getElementById('sectorTableRoot');
  if(!rows.length){ root.innerHTML = '<div class="empty-note">No sector data available.</div>'; return; }
  const maxAbs = Math.max(...rows.map(r=>Math.abs(r.pct)), 0.01);
  DataTable(root, {
    pageSize: 25, search:false, defaultSortKey:'rank', defaultSortDir:1,
    columns:[
      {key:'rank', label:'Rank', num:true, text:r=>r.rank, sort:r=>r.rank},
      {key:'name', label:'Sector', text:r=>`<b>${escapeHtml(r.name)}</b>`, sort:r=>r.name},
      {key:'pct', label:'% Chg.', num:true, text:r=>fmtPct(r.pct), sort:r=>r.pct, cellClass:r=>pctClass(r.pct)},
      {key:'rs', label:'vs NEPSE', num:true, text:r=>fmtPct(r.rs), sort:r=>r.rs, cellClass:r=>pctClass(r.rs)},
      {key:'share', label:'Turnover Share', num:true, text:r=>r.share===null?'\u2014':fmtNum(r.share,1)+'%', sort:r=>r.share},
      {key:'index', label:'Index', num:true, text:r=>fmtNum(r.index), sort:r=>r.index},
      {key:'adv', label:'Adv / Dec / Unch', num:true, text:r=>r.adv===null?'\u2014':`${r.adv} / ${r.dec} / ${r.unch}`, sort:r=>r.adv},
      {key:'move', label:'Move', text:r=>`<span class="mv-track"><i class="${r.pct>=0?'bg-pos':'bg-neg'}" style="width:${Math.abs(r.pct)/maxAbs*100}%"></i></span>`, sort:r=>r.pct},
    ],
    rows: rows
  });
}

function renderSectorOverview(){
  const rows = sectorRows();
  renderSectorSummary(rows);
  renderSectorHeatmapTiles(rows);
  renderSectorMovers(rows);
  renderSectorTable(rows);
}

/* ---------------- market scanner ----------------
   Two kinds of tabs share one table area:
   - SCANNER_CURATED_TABS: every stock ranked by Gainers, Losers,
     Volume, Turnover, or Near 52-Week High/Low, paginated 8 rows per
     page -- these replace the old standalone sections and the raw
     "Up"/"Down"/"Near 52W High/Low" full-list filters.
   - everything else: the remaining Activity_Signal values (Strong Up,
     Strong Down, Up/Down (Unconfirmed), High Volume, Neutral), which
     still filter the full stock universe as before.
------------------------------------------------------------------ */
const SCANNER_CURATED_TABS = ['Top Gainers', 'Top Losers', 'Top Volume', 'Top Turnover', 'Near 52 Week High', 'Near 52 Week Low'];
// Raw signals folded into the curated tabs above -- no longer shown
// as their own full-list filter chip.
const SCANNER_SIGNALS_HIDDEN = new Set(['Up', 'Down', 'Near 52 Week High', 'Near 52 Week Low']);

let scannerTab = 'All';
// Free-text sector filter, applied on top of whichever tab is active --
// ranked tabs, signal tabs, and the 52-week watchlists all carry a
// `sector` field on every row, so one substring check covers all of them.
let scannerSectorQuery = '';
function bySector(rows){
  return scannerSectorQuery ? rows.filter(r => (r.sector||'').toLowerCase().includes(scannerSectorQuery)) : rows;
}

function refreshScanner(){
  const root = document.getElementById('scannerTableRoot');
  if(scannerTab === 'Top Gainers') return renderRankTable(root, bySector(DATA.scanner_gainers));
  if(scannerTab === 'Top Losers') return renderRankTable(root, bySector(DATA.scanner_losers));
  if(scannerTab === 'Top Volume') return renderRankedValueTable(root, bySector(DATA.scanner_top_volume), 'volume');
  if(scannerTab === 'Top Turnover') return renderRankedValueTable(root, bySector(DATA.scanner_top_turnover), 'turnover');
  if(scannerTab === 'Near 52 Week High') return renderWeek52Table(root, bySector(DATA.scanner_week52.high), 'high');
  if(scannerTab === 'Near 52 Week Low') return renderWeek52Table(root, bySector(DATA.scanner_week52.low), 'low');

  const rows = bySector(scannerTab==='All' ? DATA.scanner_stocks : DATA.scanner_stocks.filter(r=>r.signal===scannerTab));
  renderScannerAutocomplete(root, rows);
}

// Mode 1 of the Market Scanner search: the normal paginated, sortable,
// multi-stock table (unchanged design/columns) -- shown whenever the
// search box is empty.
function renderScannerTable(root, rows){
  DataTable(root, {
    pageSize: SCANNER_CURATED_PAGE_SIZE, search:false,
    columns:[
      {key:'symbol', label:'Symbol', text:r=>`<b>${escapeHtml(r.symbol)}</b>${r.data_suspect?'<span class="data-suspect-flag" title="Turnover is inconsistent with Volume \u00d7 VWAP for this row">&#9888;</span>':''}`, sort:r=>r.symbol},
      {key:'sector', label:'Sector', text:r=>escapeHtml(r.sector), sort:r=>r.sector},
      {key:'ltp', label:'LTP', num:true, text:r=>fmtNum(r.ltp), sort:r=>r.ltp},
      {key:'pct', label:'% Chg.', num:true, text:r=>fmtPct(r.pct), sort:r=>r.pct, cellClass:r=>pctClass(r.pct)},
      {key:'volume', label:'Volume', num:true, text:r=>fmtInt(r.volume), sort:r=>r.volume},
      {key:'turnover', label:'Turnover', num:true, text:r=>fmtMoney(r.turnover), sort:r=>r.turnover},
      {key:'volume_ratio', label:'Vol. Ratio', num:true, text:r=>r.volume_ratio!==null?fmtNum(r.volume_ratio,2)+'x':'\u2014', sort:r=>r.volume_ratio},
      {key:'rsi14', label:'RSI(14)', num:true, text:r=>r.rsi14!==null&&r.rsi14!==undefined?fmtNum(r.rsi14,1):'\u2014', sort:r=>r.rsi14},
      {key:'opportunity_score', label:'Score', num:true, text:r=>r.opportunity_score!==null&&r.opportunity_score!==undefined?fmtNum(r.opportunity_score,1):'\u2014', sort:r=>r.opportunity_score},
      {key:'signal', label:'Signal', text:r=>`<span style="font-size:11px;font-weight:700;">${escapeHtml(r.signal)}</span>`, sort:r=>r.signal},
    ],
    rows: rows
  });
}

// Where the current LTP sits between the 52-week low (0%) and high (100%),
// clamped to that range. Returns null when either bound is missing/invalid.
function stockDetailsPosition(stock){
  if(stock.wk_high===null||stock.wk_high===undefined||stock.wk_low===null||stock.wk_low===undefined||
     stock.ltp===null||stock.ltp===undefined||stock.wk_high<=stock.wk_low){
    return null;
  }
  const pos = (stock.ltp - stock.wk_low) / (stock.wk_high - stock.wk_low) * 100;
  return Math.max(0, Math.min(100, pos));
}
function stockPositionLabel(pos){
  if(pos===null) return '\u2014';
  if(pos<=20) return 'Near 52-Week Low';
  if(pos<=40) return 'Lower Range';
  if(pos<=60) return 'Mid Range';
  if(pos<=80) return 'Upper Range';
  return 'Near 52-Week High';
}
// Mode 2 of the Market Scanner search: a single-script "Stock Details"
// Key | Value table, shown once the search box resolves to exactly one
// symbol. Built only from fields the Scanner already computes elsewhere
// (same as its own columns, plus 52-week high/low and the derived
// position) -- no new financial metrics are introduced.
function renderStockDetails(root, stock){
  const pos = stockDetailsPosition(stock);
  const kv = [
    ['Symbol', `<b>${escapeHtml(stock.symbol)}</b>`],
    ['Sector', escapeHtml(stock.sector||'\u2014')],
    ['LTP', fmtNum(stock.ltp)],
    ['% Change', `<span class="${pctClass(stock.pct)}">${fmtPct(stock.pct)}</span>`],
    ['Volume', fmtInt(stock.volume)],
    ['Turnover', fmtMoney(stock.turnover)],
    ['Vol. Ratio', (stock.volume_ratio!==null&&stock.volume_ratio!==undefined)?fmtNum(stock.volume_ratio,2)+'x':'\u2014'],
    ['RSI(14)', (stock.rsi14!==null&&stock.rsi14!==undefined)?fmtNum(stock.rsi14,1):'\u2014'],
    ['Score', (stock.opportunity_score!==null&&stock.opportunity_score!==undefined)?fmtNum(stock.opportunity_score,1):'\u2014'],
    ['Signal', `<span style="font-size:11px;font-weight:700;">${escapeHtml(stock.signal)}</span>`],
    ['52-Week High', fmtNum(stock.wk_high)],
    ['52-Week Low', fmtNum(stock.wk_low)],
    ['Current Stock Position', pos===null?'\u2014':`${fmtNum(pos,0)}% &mdash; ${stockPositionLabel(pos)}`],
  ];
  let html = `<div class="table-wrap"><table class="data-table stock-details-table">
    <thead>
      <tr><th colspan="2">Stock Details &mdash; ${escapeHtml(stock.symbol)}</th></tr>
      <tr><th>Key</th><th>Value</th></tr>
    </thead><tbody>`;
  kv.forEach(([k,v])=>{ html += `<tr><td>${k}</td><td>${v}</td></tr>`; });
  html += '</tbody></table></div>';
  root.innerHTML = html;
}
// Market Scanner's own search box: doubles as a script lookup. An empty
// query keeps the normal paginated multi-stock table (Mode 1); a query
// that resolves to exactly one symbol (exact match, or a unique partial
// match) swaps it for the single-script Stock Details table (Mode 2); a
// query matching nothing shows "Script not found" -- unrelated stocks are
// never shown while a specific symbol is being searched. Mirrors
// renderSymbolAutocomplete's dropdown UI, but the two render targets
// differ enough (table vs. key/value) that it isn't reused as-is.
function renderScannerAutocomplete(root, rows){
  root.innerHTML = `
    <div class="symbol-autocomplete" data-role="ac-wrap">
      <input type="text" class="search-input" placeholder="Search symbol&hellip;" autocomplete="off" data-role="ac-input">
      <div class="ac-dropdown" data-role="ac-dropdown" hidden></div>
    </div>
    <div data-role="ac-table-inner"></div>`;

  const input = root.querySelector('[data-role="ac-input"]');
  const dropdown = root.querySelector('[data-role="ac-dropdown"]');
  const tableRoot = root.querySelector('[data-role="ac-table-inner"]');

  function closeDropdown(){ dropdown.hidden = true; dropdown.innerHTML = ''; }
  function matchesFor(q){ return rows.filter(r=>r.symbol.toLowerCase().includes(q)); }

  function draw(){
    const q = input.value.trim().toLowerCase();
    if(!q){ renderScannerTable(tableRoot, rows); return; }
    const exact = rows.find(r=>r.symbol.toLowerCase()===q);
    if(exact){ renderStockDetails(tableRoot, exact); return; }
    const matches = matchesFor(q);
    if(matches.length===1){ renderStockDetails(tableRoot, matches[0]); return; }
    if(matches.length===0){ tableRoot.innerHTML = '<div class="empty-note">Script not found.</div>'; return; }
    tableRoot.innerHTML = '<div class="empty-note">Multiple symbols match &mdash; keep typing or pick one below.</div>';
  }

  draw();

  input.addEventListener('input', ()=>{
    const q = input.value.trim().toLowerCase();
    if(!q){ closeDropdown(); draw(); return; }
    const matches = matchesFor(q);
    const suggestions = matches.slice(0, 8);
    dropdown.hidden = false;
    dropdown.innerHTML = suggestions.length
      ? suggestions.map(m=>`<div class="ac-item" data-symbol="${escapeHtml(m.symbol)}"><b>${escapeHtml(m.symbol)}</b><span class="ac-sector">${escapeHtml(m.sector||'')}</span></div>`).join('')
      : `<div class="ac-empty">No matching symbol</div>`;
    draw();
  });

  dropdown.addEventListener('mousedown', e=>{
    // mousedown (not click) so this fires before the input's blur handler closes the dropdown
    const item = e.target.closest('.ac-item');
    if(!item) return;
    const sym = item.getAttribute('data-symbol');
    input.value = sym;
    closeDropdown();
    draw();
  });

  input.addEventListener('focus', ()=>{ if(input.value.trim()) input.dispatchEvent(new Event('input')); });
  input.addEventListener('blur', ()=> closeDropdown());
}
function renderScanner(){
  const remainingSignals = [...new Set(DATA.scanner_stocks.map(r=>r.signal))].filter(s=>!SCANNER_SIGNALS_HIDDEN.has(s));
  const tabs = ['All', ...SCANNER_CURATED_TABS, ...remainingSignals];
  const bar = document.getElementById('scannerFilterBar');
  bar.innerHTML = tabs.map(s=>`<button class="chip-btn ${s==='All'?'active':''}" data-sig="${escapeHtml(s)}">${escapeHtml(s)}</button>`).join('');
  bar.querySelectorAll('.chip-btn').forEach(btn=>{
    btn.addEventListener('click', ()=>{
      bar.querySelectorAll('.chip-btn').forEach(b=>b.classList.remove('active'));
      btn.classList.add('active');
      scannerTab = btn.getAttribute('data-sig');
      refreshScanner();
    });
  });
  const sectorInput = document.getElementById('scannerSectorInput');
  const sectorDropdown = document.getElementById('scannerSectorDropdown');
  const allSectors = [...new Set(DATA.scanner_stocks.map(r=>r.sector).filter(Boolean))].sort();

  function closeSectorDropdown(){ sectorDropdown.hidden = true; sectorDropdown.innerHTML = ''; }

  sectorInput.addEventListener('input', ()=>{
    const q = sectorInput.value.trim().toLowerCase();
    scannerSectorQuery = q;
    if(!q){ closeSectorDropdown(); refreshScanner(); return; }
    const suggestions = allSectors.filter(s=>s.toLowerCase().includes(q)).slice(0, 8);
    sectorDropdown.hidden = false;
    sectorDropdown.innerHTML = suggestions.length
      ? suggestions.map(s=>`<div class="ac-item" data-sector="${escapeHtml(s)}"><b>${escapeHtml(s)}</b></div>`).join('')
      : `<div class="ac-empty">No matching sector</div>`;
    refreshScanner();
  });
  sectorDropdown.addEventListener('mousedown', e=>{
    // mousedown (not click) so this fires before the input's blur handler closes the dropdown
    const item = e.target.closest('.ac-item');
    if(!item) return;
    const sec = item.getAttribute('data-sector');
    sectorInput.value = sec;
    scannerSectorQuery = sec.toLowerCase();
    closeSectorDropdown();
    refreshScanner();
  });
  sectorInput.addEventListener('focus', ()=>{ if(sectorInput.value.trim()) sectorInput.dispatchEvent(new Event('input')); });
  sectorInput.addEventListener('blur', ()=> closeSectorDropdown());
  refreshScanner();
}

/* ---------------- observations ---------------- */
function renderObservations(){
  document.getElementById('obsList').innerHTML = DATA.observations.map(o=>`<li>${escapeHtml(o)}</li>`).join('');
  const warnRoot = document.getElementById('sessionWarning');
  if(DATA.meta.session_dates_consistent === false){
    warnRoot.innerHTML = `<div class="warning-banner">&#9888;&nbsp; The NEPSE index session (${escapeHtml(DATA.meta.latest_session)}) and the stock-level session (${escapeHtml(DATA.meta.stock_session)}) do not match &mdash; figures drawn from each source refer to different trading days.</div>`;
  } else {
    warnRoot.innerHTML = '';
  }
  const ow = document.getElementById('overviewWarning');
  if(ow) ow.innerHTML = warnRoot.innerHTML;
}

/* ---------------- market intelligence ---------------- */
function miStatCard(label, value, note){
  return `<div class="card kpi mi-stat"><div class="lbl">${escapeHtml(label)}</div><div class="val">${value}</div>${note?`<div class="note">${note}</div>`:''}</div>`;
}
function renderMarketIntelligence(){
  const mi = DATA.market_intelligence;
  if(!mi){ return; }
  const grid = document.getElementById('miGrid');
  const adRatio = mi.ad_ratio===null ? '\u2014' : fmtNum(mi.ad_ratio,2);
  const breadthPct = mi.breadth_pct===null ? '\u2014' : fmtNum(mi.breadth_pct,1)+'%';
  const conc = mi.turnover_concentration_top5_pct===null ? '\u2014' : fmtNum(mi.turnover_concentration_top5_pct,1)+'%';
  const vol20 = mi.volatility_20d_pct===null ? '\u2014' : fmtNum(mi.volatility_20d_pct,2)+'%';
  grid.innerHTML = [
    miStatCard('Advance/Decline Ratio', adRatio, `${mi.advancers} advancing vs ${mi.decliners} declining`),
    miStatCard('Breadth', breadthPct, `${mi.advancers} of ${mi.total} stocks advancing`),
    miStatCard('Turnover Concentration', conc, 'Share of turnover in top 5 stocks'),
    miStatCard('Market Trend/Regime', mi.trend_regime, 'Close vs. 20D &amp; 60D averages'),
    miStatCard('New 52W Highs', fmtInt(mi.new_52w_highs), 'Stocks at/above 52-week high'),
    miStatCard('New 52W Lows', fmtInt(mi.new_52w_lows), 'Stocks at/below 52-week low'),
    miStatCard('20D Volatility', vol20, 'Std. dev. of daily NEPSE % change'),
    miStatCard('Sector Breadth', `${mi.sector_advancers}/${mi.sector_decliners}/${mi.sector_unchanged}`, 'Sectors advancing/declining/unchanged'),
  ].join('');

  const rows = [
    ['NEPSE Index', mi.nepse_vs_5d, mi.nepse_vs_20d, mi.nepse_vs_60d],
    ['Turnover', mi.turnover_vs_5d, mi.turnover_vs_20d, mi.turnover_vs_60d],
  ];
  let html = '<table class="avg-table"><thead><tr><th>Metric</th><th>vs 5D Avg</th><th>vs 20D Avg</th><th>vs 60D Avg</th></tr></thead><tbody>';
  rows.forEach(([label, d5, d20, d60])=>{
    const cell = d => d ? `<span class="${pctClass(d.vs_avg_pct)}">${fmtPct(d.vs_avg_pct)}</span>` : '<span class="empty-note" style="padding:0;">Not enough history</span>';
    html += `<tr><td><b>${label}</b></td><td>${cell(d5)}</td><td>${cell(d20)}</td><td>${cell(d60)}</td></tr>`;
  });
  html += '</tbody></table>';
  document.getElementById('miAveragesRoot').innerHTML = html;
}

/* ---------------- stock ranking ---------------- */
const FACTOR_LABELS = {
  momentum:'Momentum', volume_confirmation:'Volume Confirmation', trend:'Trend',
  vwap_position:'VWAP Position', week52_position:'52-Week Position', liquidity:'Liquidity'
};
function scoreColor(score){
  if(score>=70) return 'var(--green)';
  if(score>=45) return 'var(--accent-2)';
  return 'var(--red)';
}
function renderStockRanking(){
  const rows = DATA.stock_ranking || [];
  const root = document.getElementById('rankingTableRoot');
  if(!rows.length){ root.innerHTML = '<div class="empty-note">Not enough data to compute Opportunity Scores.</div>'; return; }

  DataTable(root, {
    pageSize:15, search:true, defaultSortKey:'score', defaultSortDir:-1, scrollY:'520px',
    columns:[
      {key:'symbol', label:'Symbol', text:r=>`<b>${escapeHtml(r.symbol)}</b>`, sort:r=>r.symbol},
      {key:'sector', label:'Sector', text:r=>escapeHtml(r.sector), sort:r=>r.sector},
      {key:'ltp', label:'LTP', num:true, text:r=>fmtNum(r.ltp), sort:r=>r.ltp},
      {key:'pct', label:'% Chg.', num:true, text:r=>fmtPct(r.pct), sort:r=>r.pct, cellClass:r=>pctClass(r.pct)},
      {key:'score', label:'Opportunity Score', num:true, sort:r=>r.score,
        text:r=>`<span class="score-pill" style="background:${scoreColor(r.score)}22;color:${scoreColor(r.score)};" data-symbol="${escapeHtml(r.symbol)}">${fmtNum(r.score,1)}</span>`},
      {key:'factor_count', label:'Factors Used', num:true, text:r=>`${r.factor_count}/6`, sort:r=>r.factor_count},
    ],
    rows: rows
  });

  root.querySelectorAll('.score-pill').forEach(pill=>{
    pill.addEventListener('click', ()=>{
      const sym = pill.getAttribute('data-symbol');
      const row = rows.find(r=>r.symbol===sym);
      if(!row) return;
      let existing = document.getElementById('factorDetailPanel');
      if(existing) existing.remove();
      const panel = document.createElement('div');
      panel.id = 'factorDetailPanel';
      panel.className = 'card factor-detail open';
      panel.style.marginTop = '10px';
      panel.innerHTML = `<h4 style="margin:0 0 8px;font-size:13px;">${escapeHtml(sym)} &mdash; factor breakdown</h4>` +
        Object.keys(FACTOR_LABELS).map(k=>{
          const v = row.factors[k];
          const pct = v===null ? 0 : v;
          return `<div class="factor-row"><span>${FACTOR_LABELS[k]}</span><span class="factor-bar-wrap"><span class="factor-bar" style="width:${pct}%;"></span></span><span>${v===null?'\u2014 (insufficient data)':fmtNum(v,1)}</span></div>`;
        }).join('');
      root.parentElement.appendChild(panel);
    });
  });
}

/* ---------------- theme ---------------- */
function initTheme(){
  const root = document.documentElement;
  const btn = document.getElementById('themeToggle');
  function themeNow(){ return root.getAttribute('data-theme') === 'light' ? 'light' : 'dark'; }
  function applyIcon(t){
    btn.innerHTML = t === 'dark' ? '&#9790;' : '&#9728;';
    const label = t === 'dark' ? 'Switch to light mode' : 'Switch to dark mode';
    btn.title = label; btn.setAttribute('aria-label', label);
  }
  root.setAttribute('data-theme', localStorage.getItem('nepse-theme') === 'light' ? 'light' : 'dark');
  applyIcon(themeNow());
  btn.addEventListener('click', ()=>{
    const next = themeNow() === 'dark' ? 'light' : 'dark';
    root.setAttribute('data-theme', next);
    localStorage.setItem('nepse-theme', next);
    applyIcon(next);
    redrawAllCharts();
  });
  // Another NEPSE page (same origin) changed the shared theme: follow it.
  window.addEventListener('storage', e=>{
    if(e.key === 'nepse-theme' && (e.newValue === 'light' || e.newValue === 'dark')){
      root.setAttribute('data-theme', e.newValue); applyIcon(e.newValue); redrawAllCharts();
    }
  });
}

/* ---------------- navigation: views, hash routing, mobile drawer ----------------
   One router drives everything: the sidebar links (and any in-page link such as
   href="#observations") are plain hash links, so the browser's back/forward
   buttons work and a refreshed or shared URL opens the same view. Listeners are
   attached once, in initNav(); switching views only toggles [hidden] and
   aria-current and never re-renders content. */
const VIEW_IDS = ['overview','market-performance','market-intelligence','sector-overview','stock-rankings','market-scanner','observations'];
function viewFromHash(){
  let h = '';
  try { h = decodeURIComponent((location.hash || '').replace(/^#/, '')); } catch(e){ h = ''; }
  return VIEW_IDS.includes(h) ? h : 'overview';
}
function showView(id){
  if(!VIEW_IDS.includes(id)) id = 'overview';
  document.querySelectorAll('.view').forEach(el=>{ el.hidden = el.getAttribute('data-view') !== id; });
  document.querySelectorAll('#sbViews .sb-link').forEach(a=>{
    if(a.getAttribute('data-view') === id) a.setAttribute('aria-current', 'page');
    else a.removeAttribute('aria-current');
  });
  redrawChartsIn(document.getElementById('view-' + id));
}
function setDrawer(open){
  const toggle = document.getElementById('menuToggle');
  document.body.classList.toggle('drawer-open', open);
  toggle.setAttribute('aria-expanded', open ? 'true' : 'false');
  toggle.setAttribute('aria-label', open ? 'Close report navigation' : 'Open report navigation');
}
function initNav(){
  const main = document.getElementById('main');
  const toggle = document.getElementById('menuToggle');
  const sidebar = document.getElementById('sidebar');
  const viewLinks = Array.from(document.querySelectorAll('#sbViews .sb-link'));

  function route(fromUser){
    showView(viewFromHash());
    setDrawer(false);
    if(fromUser){ window.scrollTo(0, 0); main.focus({preventScroll:true}); }
  }
  window.addEventListener('hashchange', ()=>route(true));
  route(false);

  // Clicking the link of the view that is already open does not fire hashchange, so close the drawer here too.
  viewLinks.forEach(a=>a.addEventListener('click', ()=>{ setDrawer(false); main.focus({preventScroll:true}); }));

  toggle.addEventListener('click', ()=>{
    const open = !document.body.classList.contains('drawer-open');
    setDrawer(open);
    if(open){ const cur = sidebar.querySelector('#sbViews [aria-current="page"]') || viewLinks[0]; if(cur) cur.focus(); }
  });
  document.getElementById('scrim').addEventListener('click', ()=>setDrawer(false));
  document.addEventListener('keydown', e=>{
    if(e.key === 'Escape' && document.body.classList.contains('drawer-open')){ setDrawer(false); toggle.focus(); }
  });
  // Arrow / Home / End move between the view links; Tab and Enter work as usual.
  document.getElementById('sbViews').addEventListener('keydown', e=>{
    const i = viewLinks.indexOf(document.activeElement);
    if(i < 0) return;
    let n = null;
    if(e.key === 'ArrowDown') n = (i + 1) % viewLinks.length;
    else if(e.key === 'ArrowUp') n = (i - 1 + viewLinks.length) % viewLinks.length;
    else if(e.key === 'Home') n = 0;
    else if(e.key === 'End') n = viewLinks.length - 1;
    if(n !== null){ e.preventDefault(); viewLinks[n].focus(); }
  });
  // Leaving the mobile layout while the drawer is open must not leave the page scroll-locked.
  window.matchMedia('(min-width: 901px)').addEventListener('change', e=>{ if(e.matches) setDrawer(false); });

  // Printing shows every view; charts in views that were hidden are drawn first.
  window.addEventListener('beforeprint', ()=>{
    document.querySelectorAll('.view').forEach(el=>{ el.hidden = false; });
    redrawAllCharts();
  });
  window.addEventListener('afterprint', ()=>showView(viewFromHash()));

  const backBtn = document.getElementById('backToTop');
  window.addEventListener('scroll', ()=>{ backBtn.style.display = window.scrollY>400 ? 'block' : 'none'; });
  backBtn.addEventListener('click', ()=>window.scrollTo({top:0, behavior:'smooth'}));
}

/* ---------------- boot ---------------- */
function safeCall(fn, label){
  try { fn(); }
  catch(e){ console.error(label + ' failed', e); }
}
function boot(){
  safeCall(renderHeader, 'renderHeader');
  safeCall(renderKPIs, 'renderKPIs');
  safeCall(renderExec, 'renderExec');
  safeCall(renderOverview, 'renderOverview');
  safeCall(renderMarketChart, 'renderMarketChart');
  safeCall(renderMarketIntelligence, 'renderMarketIntelligence');
  safeCall(renderStockRanking, 'renderStockRanking');
  safeCall(renderSectorOverview, 'renderSectorOverview');
  safeCall(renderScanner, 'renderScanner');
  safeCall(renderObservations, 'renderObservations');
  safeCall(initTheme, 'initTheme');
  safeCall(initNav, 'initNav');
}
document.addEventListener('DOMContentLoaded', boot);
"""

def generate_html_report():
    """Build the interactive HTML report from the processed
    DataFrames above, and write it to OUTPUT_HTML."""
    payload = build_report_payload()

    # Safety net: replace any NaN/inf that slipped past _safe_num (and
    # convert numpy scalars) so json.dumps(allow_nan=False) cannot fail.
    # Every replaced path is printed so bad source data stays visible.
    bad_paths = []
    payload = _sanitize(payload, bad=bad_paths)
    if bad_paths:
        print(f"[warn] {len(bad_paths)} non-finite value(s) replaced with null, e.g.:")
        for p in bad_paths[:15]:
            print("   ", p)

    payload_json = json.dumps(payload, allow_nan=False)
    # Prevent a literal "</script>" inside the data from closing the tag early.
    payload_json = payload_json.replace("</", "<\\/")

    html = HTML_TEMPLATE.replace("__REPORT_DATA_JSON__", payload_json)
    html = html.replace("__REPORT_JS__", REPORT_JS)
    html = html.replace("__NMI_SHARED_CSS__", NMI_SHARED_CSS)

    OUTPUT_HTML.write_text(html, encoding="utf-8")

    if not OUTPUT_HTML.exists():
        raise RuntimeError(f"HTML generation finished but file was not created: {OUTPUT_HTML}")

    print(f"Created: {OUTPUT_HTML.resolve()}")


generate_html_report()