#!/usr/bin/env python
# coding: utf-8

# =====================================================================
# NEPSE Broker Analysis
# Auto-converted from broker_analysis_v5.ipynb (Parts 1-5, combined)
# Does not depend on __file__ at any point.
# =====================================================================


# # NEPSE Broker Analysis — Data Preparation
# This notebook builds the broker-level analysis dataset for the **latest available trading date** in the floorsheet. It is written in a modular, function-based style so it can be converted into a standalone `.py` module later.
#
# **Scope of this part:**
# 1. Load & clean the floorsheet
# 2. Auto-detect the latest trading date
# 3. Build `cleaned_latest_floorsheet`
# 4. Compute `broker_summary`
# 5. Build top-10 leaderboards
# 6. Validation summary
#
# No HTML report is generated here — only reusable DataFrames and variables.


# ## 1. Imports & Configuration


# In[1]:

import pandas as pd
import numpy as np
import sys
from pathlib import Path

try:
    # display() is an IPython/Jupyter builtin used throughout this script for
    # inline DataFrame previews. Outside a notebook it doesn't exist, so fall
    # back to print() when running as a plain .py script.
    from IPython.display import display
except ImportError:
    def display(obj):
        print(obj)

pd.set_option("display.float_format", lambda x: f"{x:,.2f}")
pd.set_option("display.max_columns", None)

# Columns that must be numeric
NUMERIC_COLS = ["quantity", "rate", "amount"]

# Columns that are mandatory for a row to be considered a valid transaction
CRITICAL_COLS = ["transaction_no", "symbol", "buyer", "seller", "quantity", "date"]


# ## 2. Load Raw Floorsheet Data
# This mirrors the existing import step. The raw `floorsheet` DataFrame is treated as **read-only** from this point forward — all cleaning happens on copies.


# In[2]:

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CSV_PATH = PROJECT_ROOT / "data" / "raw" / "historic_stock_data" / "historic_floorsheet_data.csv"

floorsheet = pd.read_csv(CSV_PATH, low_memory=False)

print("Raw shape:", floorsheet.shape)
print("\nColumns:", floorsheet.columns.tolist())
floorsheet.head()


# ## 3. Cleaning & Validation
# `clean_floorsheet()` returns a **new** DataFrame plus a small report dict describing what was fixed or removed. The original `floorsheet` object is never mutated.


# In[4]:

def clean_floorsheet(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Clean and validate the raw floorsheet.

    Steps:
      - Work on a copy (never touch the original df)
      - Normalize text fields (symbol, sector)
      - Coerce numeric fields (quantity, rate, amount)
      - Coerce date field to datetime
      - Re-derive missing rate/amount where possible
      - Flag (not drop) rows that fail critical validation via an "is_valid_row" column

    Returns
    -------
    (clean_df, report) : cleaned DataFrame and a dict describing the cleaning actions taken
    """
    report = {"input_rows": len(df)}
    clean = df.copy(deep=True)

    # ---- normalize text fields -------------------------------------------------
    clean["symbol"] = clean["symbol"].astype(str).str.strip().str.upper()
    clean["buyer"] = pd.to_numeric(clean["buyer"], errors="coerce")
    clean["seller"] = pd.to_numeric(clean["seller"], errors="coerce")
    clean["transaction_no"] = pd.to_numeric(clean["transaction_no"], errors="coerce")

    # transaction_no/buyer/seller must end up as whole numbers to fit in the
    # nullable Int64 dtype used below. pd.to_numeric only guarantees float64,
    # not integer-valued float64 -- a scraper artifact like "12345.5" (or a
    # float-precision glitch) will still pass through here as a non-NaN,
    # non-whole float. astype("Int64") later does a *safe* cast and raises
    # TypeError on those, crashing the whole run. Coerce any non-whole value
    # to NaN now (before critical validation) so such rows are flagged
    # invalid via is_valid_row instead of blowing up the pipeline.
    for _id_col in ("transaction_no", "buyer", "seller"):
        _is_whole = clean[_id_col].isna() | (clean[_id_col] % 1 == 0)
        _n_bad = int((~_is_whole).sum())
        if _n_bad:
            report[f"{_id_col}_non_integer_coerced_to_na"] = _n_bad
            clean.loc[~_is_whole, _id_col] = pd.NA

    # ---- sector (kept as-is from the source CSV) --------------------------------
    clean["sector"] = clean["sector"].astype(str).str.strip()
    clean.loc[clean["sector"].isin(["nan", "None", ""]), "sector"] = "Unknown"

    # ---- numeric fields ----------------------------------------------------------
    # Strip thousands-separator commas (and stray whitespace) before coercion.
    # Scraped floorsheet quantity values often come through as "1,234"-style
    # strings; without this, pd.to_numeric(errors="coerce") turns every
    # comma-containing value to NaN (later filled with 0), silently collapsing
    # buy_quantity/sell_quantity while rate/amount (if already numeric) are
    # unaffected.
    for col in NUMERIC_COLS:
        clean[col] = pd.to_numeric(
            clean[col].astype(str).str.replace(",", "", regex=False).str.strip(),
            errors="coerce",
        )

    # =================================================================================
    # PHASE 1 — rows missing EXACTLY ONE of quantity/rate (or missing amount)
    # =================================================================================
    # These are self-contained arithmetic facts about their own row -- no lookup
    # at other rows is needed, so they run FIRST. This matters for PHASE 2 below:
    # once a row that was "rate missing, quantity known" gets its rate filled in
    # right here, it becomes a valid same-symbol NEIGHBOR that PHASE 2 can average
    # against. Without this ordering, two adjacent partially-missing rows would
    # leave each other unresolved even though both are individually solvable.

    # amount missing but rate & quantity known -> recompute amount
    mask_fix_amount = clean["amount"].isna() & clean["rate"].notna() & clean["quantity"].notna()
    clean.loc[mask_fix_amount, "amount"] = clean.loc[mask_fix_amount, "rate"] * clean.loc[mask_fix_amount, "quantity"]
    report["amount_recomputed_from_rate_qty"] = int(mask_fix_amount.sum())

    # RATE missing, quantity known (amount & quantity != 0 known) -> recompute rate
    mask_fix_rate = clean["rate"].isna() & clean["amount"].notna() & clean["quantity"].notna() & (clean["quantity"] != 0)
    clean.loc[mask_fix_rate, "rate"] = clean.loc[mask_fix_rate, "amount"] / clean.loc[mask_fix_rate, "quantity"]
    report["rate_recomputed_from_amount_qty"] = int(mask_fix_rate.sum())

    # QUANTITY missing (or zero), rate known (amount & rate != 0 known) -> recompute quantity
    mask_fix_quantity = (
        (clean["quantity"].isna() | (clean["quantity"] == 0))
        & clean["amount"].notna()
        & clean["rate"].notna()
        & (clean["rate"] != 0)
    )
    clean.loc[mask_fix_quantity, "quantity"] = clean.loc[mask_fix_quantity, "amount"] / clean.loc[mask_fix_quantity, "rate"]
    report["quantity_recomputed_from_amount_rate"] = int(mask_fix_quantity.sum())

    # =================================================================================
    # PHASE 2 — rows missing BOTH quantity and rate
    # =================================================================================
    # Anything still missing both fields at this point couldn't be solved directly
    # by PHASE 1 (neither quantity nor rate was known to begin with). Resolve these
    # using only same-symbol neighboring trades -- never another symbol's rate, and
    # never an invented one. This mask is evaluated fresh here (after PHASE 1 has
    # already run mask_fix_amount/_rate/_quantity above), so it reflects the
    # now-more-complete "rate" column rather than the raw, pre-recompute one.
    both_missing_mask = clean["quantity"].isna() & clean["rate"].isna()
    report["both_qty_and_rate_missing"] = int(both_missing_mask.sum())

    if both_missing_mask.any():
        # Sort so "previous"/"next" trade means something (chronological, within
        # the same symbol). "date" hasn't been parsed to datetime yet (that
        # happens further below), so build a throwaway datetime key just for
        # ordering -- the real "date" column is left untouched here and is
        # still coerced properly later.
        _sort_key = pd.to_datetime(clean["date"], errors="coerce")
        clean = (
            clean.assign(_sort_key=_sort_key)
            .sort_values(["symbol", "_sort_key", "transaction_no"], kind="stable")
            .drop(columns="_sort_key")
        )

        # groupby("symbol") guarantees ffill/bfill never cross symbol boundaries --
        # NRN only ever sees NRN rates, NABIL only ever sees NABIL rates, etc.
        # prev_rate = last known valid rate at/before this row, within the symbol.
        # next_rate = next known valid rate at/after this row, within the symbol.
        # Because the single-field recomputes above already ran, a neighbor that
        # was merely "rate missing, quantity known" is now a valid rate here too --
        # not just neighbors that were valid straight from the source data.
        prev_rate = clean.groupby("symbol")["rate"].ffill()
        next_rate = clean.groupby("symbol")["rate"].bfill()

        # Average the two. mean(..., skipna=False) means: if EITHER side is
        # missing (e.g. the gap sits at the very start/end of a symbol's trades,
        # so there's no valid same-symbol neighbor on one side), the result is
        # NaN -- i.e. left unresolved rather than invented from a partial average
        # or borrowed from another symbol, per the "handle gracefully" requirement.
        filled_rate = pd.concat([prev_rate, next_rate], axis=1).mean(axis=1, skipna=False)

        clean.loc[both_missing_mask, "rate"] = filled_rate.loc[both_missing_mask]
        report["rate_filled_via_same_symbol_prev_next_avg"] = int(
            both_missing_mask.sum() - clean.loc[both_missing_mask, "rate"].isna().sum()
        )

        # Now that rate has been filled (where a same-symbol prev AND next value
        # both existed), use it with the existing amount to back out quantity for
        # these same rows. Rows whose rate is still unresolved (or amount is also
        # missing, or the resolved rate is 0) are left for the zero-fill step below
        # -- this must NOT touch quantity/rate on any row outside both_missing_mask.
        qty_resolvable = (
            both_missing_mask
            & clean["rate"].notna()
            & (clean["rate"] != 0)
            & clean["amount"].notna()
        )
        clean.loc[qty_resolvable, "quantity"] = (
            clean.loc[qty_resolvable, "amount"] / clean.loc[qty_resolvable, "rate"]
        )
        report["quantity_filled_from_amount_over_new_rate"] = int(qty_resolvable.sum())

    # ---- fill remaining missing additive numeric values with 0 --------------------
    # quantity/amount are additive (summed across rows in downstream aggregations),
    # so any value still missing after the recompute step above is filled with 0
    # rather than left as NaN or dropped. This must run AFTER the recompute logic
    # above, which relies on distinguishing "missing" from "zero".
    report["quantity_filled_with_zero"] = int(clean["quantity"].isna().sum())
    report["amount_filled_with_zero"] = int(clean["amount"].isna().sum())
    clean["quantity"] = clean["quantity"].fillna(0)
    clean["amount"] = clean["amount"].fillna(0)

    # ---- date field ---------------------------------------------------------------
    clean["date"] = pd.to_datetime(clean["date"], errors="coerce")

    # ---- drop the duplicate/legacy "Date" column if present ------------------------
    if "Date" in clean.columns:
        clean = clean.drop(columns=["Date"])

    # ---- de-duplicate on (date, transaction_no) ------------------------------------
    # transaction_no is only unique *within* a trading day, so the key must include
    # date as well (a bare transaction_no dedup would wrongly collapse rows from
    # different days that happen to share a transaction number). When the same
    # (date, transaction_no) appears more than once — e.g. a scraper re-run that
    # re-appended pages, or a checkpoint overlap — keep the LAST occurrence and
    # drop the earlier one(s), since the later row in the file reflects the most
    # recent scrape of that transaction. Rows with a missing date or transaction_no
    # are left alone here (they're already caught by the is_valid_row flag below)
    # so they don't get accidentally collapsed into each other.
    dedup_key_present = clean["date"].notna() & clean["transaction_no"].notna()
    dup_mask = clean.loc[dedup_key_present].duplicated(subset=["date", "transaction_no"], keep="last")
    rows_to_drop = clean.loc[dedup_key_present].index[dup_mask]

    report["duplicate_transactions_removed"] = int(len(rows_to_drop))
    clean = clean.drop(index=rows_to_drop).reset_index(drop=True)

    # ---- critical validation (flag only — no rows are dropped) ----------------------
    before_drop = len(clean)
    valid_mask = clean[CRITICAL_COLS].notna().all(axis=1) & (clean["quantity"] > 0)
    clean["is_valid_row"] = valid_mask

    report["rows_removed_invalid"] = 0
    report["rows_flagged_invalid"] = int((~valid_mask).sum())
    report["rows_removed_reasons"] = {
        "missing_critical_field": int(clean.loc[~valid_mask, CRITICAL_COLS].isna().any(axis=1).sum()),
        "non_positive_quantity": int((clean["quantity"] <= 0).sum()),
    }
    report["output_rows"] = len(clean)
    assert report["output_rows"] == before_drop, "row count changed unexpectedly"

    # ---- dtype cleanup ---------------------------------------------------------------
    # Nullable Int64 (capital I) instead of int64: plain int64 cannot hold NaN, and
    # since invalid rows are no longer dropped, transaction_no/buyer/seller can be NaN.
    # (Non-whole floats were already coerced to NaN above, so this cast is now safe.)
    clean["transaction_no"] = clean["transaction_no"].astype("Int64")
    clean["buyer"] = clean["buyer"].astype("Int64")
    clean["seller"] = clean["seller"].astype("Int64")

    return clean, report


clean_floorsheet_full_all_rows, cleaning_report = clean_floorsheet(floorsheet)

print("Cleaning report:")
for k, v in cleaning_report.items():
    print(f"  {k}: {v}")

# ---- DIAGNOSTIC: quantity column health (added to trace buy/sell qty mismatch) ------
print("\n=== QUANTITY DIAGNOSTIC ===")
print("raw dtype:", floorsheet["quantity"].dtype)
print("raw sample:", floorsheet["quantity"].head(10).tolist())
print("quantity_filled_with_zero:", cleaning_report["quantity_filled_with_zero"],
      "/ input_rows:", cleaning_report["input_rows"])

# Rows that fail critical validation (missing transaction_no/symbol/buyer/seller/date,
# or non-positive/originally-missing quantity) are RETAINED here. "is_valid_row" is kept
# as an informational flag only — e.g. for auditing via
#   clean_floorsheet_full_all_rows.loc[~clean_floorsheet_full_all_rows["is_valid_row"]]
# — but it is no longer used to filter. Every downstream calculation in this file
# (broker sums, matrices, historical/script analysis, etc.) now runs on the FULL
# dataset, under the same variable name the pipeline always used.
#
# NOTE: because nothing is filtered out anymore, aggregations such as trade counts,
# volumes, and value sums will include rows with a zero-filled quantity/amount (from
# originally missing values) and rows with missing/NaT dates or missing buyer/seller
# identifiers. Rows with missing buyer/seller will still be naturally excluded from
# groupby(["buyer", ...]) / groupby(["seller", ...]) aggregations, since pandas drops
# NaN group keys by default. Rows with NaT dates will not match any specific
# `latest_date` in filter_latest_date() and will be excluded from ALL_TRADING_DATES.
clean_floorsheet_full = clean_floorsheet_full_all_rows.reset_index(drop=True)


# ## 4. Identify the Latest Available Trading Date
# The rest of the analysis is driven off this value — never hardcoded.


# In[5]:

def get_latest_trading_date(df: pd.DataFrame, date_col: str = "date") -> pd.Timestamp:
    """Return the most recent trading date present in the cleaned floorsheet."""
    if df[date_col].isna().all():
        raise ValueError("No valid dates found in floorsheet after cleaning.")
    return df[date_col].max()


latest_date = get_latest_trading_date(clean_floorsheet_full)
print("Latest available trading date:", latest_date.date())


# ## 5. Build the Latest-Date Dataset


# In[6]:

def filter_latest_date(df: pd.DataFrame, latest_date: pd.Timestamp, date_col: str = "date") -> pd.DataFrame:
    """Return only the rows belonging to `latest_date`, as an independent copy."""
    return df.loc[df[date_col] == latest_date].reset_index(drop=True).copy()


cleaned_latest_floorsheet = filter_latest_date(clean_floorsheet_full, latest_date)

print("Rows for latest date:", len(cleaned_latest_floorsheet))
cleaned_latest_floorsheet.head()


# ## 6. Broker Summary — Latest Trading Date
# For every transaction the **buyer** and **seller** are credited independently:
#
# - Buyer: `buy_quantity += quantity`, `buy_value += amount`
# - Seller: `sell_quantity += quantity`, `sell_value += amount`
#
# `net_value = buy_value - sell_value`, `net_quantity = buy_quantity - sell_quantity`.
#
# Market-wide totals (used only for validation, not per-broker stats) are computed from the **transaction rows themselves** so each trade is counted once, not once per side.


# In[7]:

def compute_broker_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build the full broker-level statistics table for a single trading date's floorsheet.

    Parameters
    ----------
    df : DataFrame limited to one trading date (e.g. cleaned_latest_floorsheet)

    Returns
    -------
    DataFrame indexed by broker id, one row per broker active that day.
    """
    # ---- buy side (grouped by buyer) -------------------------------------------
    buy_agg = df.groupby("buyer").agg(
        buy_quantity=("quantity", "sum"),
        buy_value=("amount", "sum"),
        buy_transactions=("transaction_no", "count"),
    )
    buy_stocks = df.groupby("buyer")["symbol"].agg(set)
    buy_sectors = df.groupby("buyer")["sector"].agg(set)

    # ---- sell side (grouped by seller) -------------------------------------------
    sell_agg = df.groupby("seller").agg(
        sell_quantity=("quantity", "sum"),
        sell_value=("amount", "sum"),
        sell_transactions=("transaction_no", "count"),
    )
    sell_stocks = df.groupby("seller")["symbol"].agg(set)
    sell_sectors = df.groupby("seller")["sector"].agg(set)

    # ---- combine buy + sell sides (outer join: a broker may only buy or only sell) --
    summary = buy_agg.join(sell_agg, how="outer")
    summary.index.name = "broker"

    numeric_fill_cols = ["buy_quantity", "buy_value", "buy_transactions",
                         "sell_quantity", "sell_value", "sell_transactions"]
    summary[numeric_fill_cols] = summary[numeric_fill_cols].fillna(0)

    # ---- unique stocks / sectors traded (union of buy-side and sell-side sets) ------
    stock_union = buy_stocks.reindex(summary.index, fill_value=set()).combine(
        sell_stocks.reindex(summary.index, fill_value=set()), lambda a, b: a | b
    )
    sector_union = buy_sectors.reindex(summary.index, fill_value=set()).combine(
        sell_sectors.reindex(summary.index, fill_value=set()), lambda a, b: a | b
    )
    summary["unique_stocks_traded"] = stock_union.apply(len)
    summary["unique_sectors_traded"] = sector_union.apply(len)

    # ---- derived metrics -------------------------------------------------------------
    summary["net_value"] = summary["buy_value"] - summary["sell_value"]
    summary["net_quantity"] = summary["buy_quantity"] - summary["sell_quantity"]
    summary["total_transactions"] = summary["buy_transactions"] + summary["sell_transactions"]
    summary["total_trading_value"] = summary["buy_value"] + summary["sell_value"]

    with np.errstate(divide="ignore", invalid="ignore"):
        summary["buy_percentage"] = np.where(
            summary["total_trading_value"] > 0,
            summary["buy_value"] / summary["total_trading_value"] * 100,
            0.0,
        )
        summary["sell_percentage"] = np.where(
            summary["total_trading_value"] > 0,
            summary["sell_value"] / summary["total_trading_value"] * 100,
            0.0,
        )
        # accumulation/distribution ratio: >1 = net accumulator, <1 = net distributor
        summary["accumulation_distribution_ratio"] = np.where(
            summary["sell_value"] > 0,
            summary["buy_value"] / summary["sell_value"],
            np.inf,
        )

    # broker id as a clean int column too (kept in index, exposed as column for convenience)
    summary = summary.reset_index()
    summary["broker"] = summary["broker"].astype("int64")

    # tidy column order
    col_order = [
        "broker",
        "buy_value", "sell_value", "net_value",
        "buy_quantity", "sell_quantity", "net_quantity",
        "buy_transactions", "sell_transactions", "total_transactions",
        "total_trading_value",
        "unique_stocks_traded", "unique_sectors_traded",
        "buy_percentage", "sell_percentage", "accumulation_distribution_ratio",
    ]
    return summary[col_order]


broker_summary = compute_broker_summary(cleaned_latest_floorsheet)
broker_summary = broker_summary.sort_values("total_trading_value", ascending=False).reset_index(drop=True)

print("Active brokers on", latest_date.date(), ":", len(broker_summary))
broker_summary.head()


# ## 7. Top Broker Leaderboards


# In[8]:

def top_n_by(df: pd.DataFrame, col: str, n: int = 10, ascending: bool = False) -> pd.DataFrame:
    """Generic helper: top-n rows of broker_summary ranked by a given column."""
    ranked = df.sort_values(col, ascending=ascending).head(n).reset_index(drop=True)
    ranked.insert(0, "rank", range(1, len(ranked) + 1))
    return ranked


top_10_net_buyers = top_n_by(broker_summary, "net_value", n=10, ascending=False)
top_10_net_sellers = top_n_by(broker_summary, "net_value", n=10, ascending=True)
top_10_active_brokers = top_n_by(broker_summary, "total_trading_value", n=10, ascending=False)

print("Top 10 net buyers:")
display(top_10_net_buyers)

print("\nTop 10 net sellers:")
display(top_10_net_sellers)

print("\nTop 10 active brokers (by total trading value):")
display(top_10_active_brokers)


# ## 8. Validation Summary
# Market-wide totals computed directly from `cleaned_latest_floorsheet` (one row per transaction, so nothing is double-counted).


# In[9]:

def build_validation_summary(df: pd.DataFrame, broker_summary: pd.DataFrame, latest_date: pd.Timestamp) -> pd.DataFrame:
    """Single-row sanity-check table for the latest trading date."""
    active_brokers = pd.unique(pd.concat([df["buyer"], df["seller"]]))
    stats = {
        "latest_trading_date": latest_date.date(),
        "total_transactions": len(df),
        "total_traded_quantity": df["quantity"].sum(),
        "total_traded_value": df["amount"].sum(),
        "active_brokers": len(active_brokers),
        "active_stocks": df["symbol"].nunique(),
        "active_sectors": df["sector"].nunique(),
    }
    return pd.DataFrame([stats])


validation_summary = build_validation_summary(cleaned_latest_floorsheet, broker_summary, latest_date)
validation_summary


# ## 9. Cross-check: Broker Summary vs. Market Totals
# Sanity check only — not part of the reusable output set. Buy-value total and sell-value total across all brokers must each equal the market total traded value (every transaction has exactly one buyer and one seller).


# In[10]:

check_buy_total = broker_summary["buy_value"].sum()
check_sell_total = broker_summary["sell_value"].sum()
market_total = validation_summary.loc[0, "total_traded_value"]

print(f"Sum of broker buy_value   : {check_buy_total:,.2f}")
print(f"Sum of broker sell_value  : {check_sell_total:,.2f}")
print(f"Market total traded value : {market_total:,.2f}")
print(f"Buy side matches market ? {np.isclose(check_buy_total, market_total)}")
print(f"Sell side matches market ? {np.isclose(check_sell_total, market_total)}")

# ---- DIAGNOSTIC: same cross-check for QUANTITY (added to trace buy/sell qty mismatch) --
check_buy_qty = broker_summary["buy_quantity"].sum()
check_sell_qty = broker_summary["sell_quantity"].sum()
market_qty = validation_summary.loc[0, "total_traded_quantity"]
print("\n=== QUANTITY CROSS-CHECK ===")
print(f"Sum of broker buy_quantity  : {check_buy_qty:,.0f}")
print(f"Sum of broker sell_quantity : {check_sell_qty:,.0f}")
print(f"Market total traded quantity: {market_qty:,.0f}")
print(f"Buy qty matches market ?  {np.isclose(check_buy_qty, market_qty)}")
print(f"Sell qty matches market ? {np.isclose(check_sell_qty, market_qty)}")

# one concrete broker spot-check, so you can compare this number against NEPSE directly
_spot_broker = broker_summary.iloc[0]["broker"]
_spot_qty = cleaned_latest_floorsheet.loc[
    cleaned_latest_floorsheet["buyer"] == _spot_broker, "quantity"
].sum()
print(f"Spot-check broker {_spot_broker} buy quantity (recomputed): {_spot_qty:,.0f}"
      f" vs broker_summary value: {broker_summary.loc[broker_summary['broker'] == _spot_broker, 'buy_quantity'].iloc[0]:,.0f}")


# ## 10. Summary of Reusable Outputs
# These variables/DataFrames are the deliverables of this notebook and are what the HTML report stage (Part 2) will consume:
#
# | Variable | Description |
# |---|---|
# | `latest_date` | `pd.Timestamp` of the most recent trading date |
# | `cleaned_latest_floorsheet` | Cleaned transaction-level data for `latest_date` |
# | `broker_summary` | One row per active broker, full stat set |
# | `top_10_net_buyers` | Top 10 brokers by `net_value` (descending) |
# | `top_10_net_sellers` | Top 10 brokers by `net_value` (ascending) |
# | `top_10_active_brokers` | Top 10 brokers by `total_trading_value` |
# | `validation_summary` | One-row sanity-check table |
# | `cleaning_report` | Dict describing rows fixed/removed during cleaning |
#
# The full historical cleaned dataset (`clean_floorsheet_full`) is also kept in memory in case later parts need other dates.


# # Part 2 — Detailed Broker Analysis
# Builds on `cleaned_latest_floorsheet` and `broker_summary` from Part 1. Nothing is reloaded or recomputed from scratch — every function here consumes those two objects (or DataFrames derived from them in this part) directly.
#
# **Scope of this part:**
# 1. Top 10 buyer brokers (display table)
# 2. Top 10 seller brokers (display table)
# 3. Top-10-buyer × top-10-stock purchase matrix + detailed buy DataFrame
# 4. Top-10-seller × top-10-stock selling matrix + detailed sell DataFrame
# 5. Broker sector analysis (buyer side & seller side)
# 6. Broker market-share concentration
# 7. Broker activity score
#
# As before, no popup charts are created — only DataFrames ready to be rendered into HTML tables/charts in the report stage.


# ## 1 & 2. Display-Ready Broker Tables
# One helper formats a `broker_summary` slice into the exact column set requested for the report (rank, value, quantity, transaction and breadth columns).


# In[11]:

def format_broker_display_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert a ranked slice of broker_summary into the report-ready display column set:
    Rank, Broker, Buy Value, Sell Value, Net Value, Buy Quantity, Sell Quantity,
    Transactions, Stocks Traded, Sectors Traded.

    Assumes df is already sorted in the desired order.
    """
    out = pd.DataFrame({
        "Rank": range(1, len(df) + 1),
        "Broker": df["broker"].values,
        "Buy Value": df["buy_value"].values,
        "Sell Value": df["sell_value"].values,
        "Net Value": df["net_value"].values,
        "Buy Quantity": df["buy_quantity"].values,
        "Sell Quantity": df["sell_quantity"].values,
        "Transactions": df["total_transactions"].values,
        "Stocks Traded": df["unique_stocks_traded"].values,
        "Sectors Traded": df["unique_sectors_traded"].values,
    })
    return out


# ---- Top 10 buyer brokers: ranked by NET BUY VALUE (highest net_value) ----------
top_10_buyer_brokers_raw = broker_summary.sort_values("net_value", ascending=False).head(10).reset_index(drop=True)
top_10_buyer_brokers = format_broker_display_table(top_10_buyer_brokers_raw)

# ---- Top 10 seller brokers: ranked by NET SELL VALUE (lowest/most negative net_value) --
top_10_seller_brokers_raw = broker_summary.sort_values("net_value", ascending=True).head(10).reset_index(drop=True)
top_10_seller_brokers = format_broker_display_table(top_10_seller_brokers_raw)

print("Top 10 buyer brokers:")
display(top_10_buyer_brokers)

print("\nTop 10 seller brokers:")
display(top_10_seller_brokers)


# ## 3. Top 10 Buyer Brokers — Stock Purchase Analysis
# Two outputs:
# - `broker_stock_buy_detail` — full broker × stock buy-side detail (kept for **all** brokers, so the HTML report can drill into any broker later, not just the top 10)
# - `top_buyer_stock_matrix` — the top-10-buyer × top-10-stock display matrix


# In[12]:

def compute_broker_stock_detail(df: pd.DataFrame, side: str) -> pd.DataFrame:
    """
    Build a broker x stock detail table for one side of the market.

    side = "buy"  -> grouped by (buyer, symbol),  uses quantity/amount as buy quantity/value
    side = "sell" -> grouped by (seller, symbol), uses quantity/amount as sell quantity/value

    Columns returned: Broker, Stock, Sector, {Buy|Sell} Quantity, {Buy|Sell} Value,
    Average {Buy|Sell} Rate, Number of Transactions, Percentage of Broker {Buying|Selling}
    """
    assert side in ("buy", "sell")
    broker_col = "buyer" if side == "buy" else "seller"
    qty_label = "Buy Quantity" if side == "buy" else "Sell Quantity"
    val_label = "Buy Value" if side == "buy" else "Sell Value"
    rate_label = "Average Buy Rate" if side == "buy" else "Average Sell Rate"
    pct_label = "Percentage of Broker Buying" if side == "buy" else "Percentage of Broker Selling"

    grouped = df.groupby([broker_col, "symbol", "sector"]).agg(
        _quantity=("quantity", "sum"),
        _value=("amount", "sum"),
        _transactions=("transaction_no", "count"),
    ).reset_index()

    grouped["_avg_rate"] = np.where(grouped["_quantity"] > 0, grouped["_value"] / grouped["_quantity"], np.nan)

    # broker's total value on this side, for the "percentage of broker buying/selling" column
    broker_totals = grouped.groupby(broker_col)["_value"].transform("sum")
    grouped["_pct_of_broker"] = np.where(broker_totals > 0, grouped["_value"] / broker_totals * 100, 0.0)

    detail = pd.DataFrame({
        "Broker": grouped[broker_col],
        "Stock": grouped["symbol"],
        "Sector": grouped["sector"],
        qty_label: grouped["_quantity"],
        val_label: grouped["_value"],
        rate_label: grouped["_avg_rate"],
        "Number of Transactions": grouped["_transactions"],
        pct_label: grouped["_pct_of_broker"],
    })
    return detail


def build_top_stock_matrix(detail_df: pd.DataFrame, brokers: list, value_col: str, top_n: int = 5) -> pd.DataFrame:
    """
    Pivot a broker x stock detail table into a display matrix:
    columns = brokers, left to right in the given order (`brokers` is expected to already be
    ranked greatest-to-smallest by whatever metric the caller ordered them by — e.g. Net Value —
    so column 1 is the top broker on this side; that ranking metric does not have to be `value_col`),
    rows = "Rank 1".."Rank N", cell values = the stock symbol ranked at that position for that
    broker, ranked within the column by `value_col` (that broker's own buy/sell value per stock).
    Each column header is prefixed with its rank (#1, #2, ...) so the greatest-to-smallest broker
    order is visible at a glance, not just implied by position.
    """
    matrix = {}
    for position, broker in enumerate(brokers, start=1):
        broker_rows = detail_df.loc[detail_df["Broker"] == broker].sort_values(value_col, ascending=False)
        top_stocks = broker_rows["Stock"].head(top_n).tolist()
        top_stocks += [""] * (top_n - len(top_stocks))  # pad if broker traded fewer than top_n stocks
        matrix[f"#{position} Broker {broker}"] = top_stocks

    matrix_df = pd.DataFrame(matrix, index=[f"Rank {i}" for i in range(1, top_n + 1)])
    matrix_df.index.name = "Stock"
    return matrix_df


# ---- detailed underlying data (kept for ALL brokers, reused by the HTML report) -----
broker_stock_buy_detail = compute_broker_stock_detail(cleaned_latest_floorsheet, side="buy")

# ---- top-10-buyer x top-10-stock display matrix --------------------------------------
top_10_buyer_ids = top_10_buyer_brokers["Broker"].tolist()

# Purchase-pattern broker order: ranked by Net Value (Buy Value − Sell Value), matching the
# Top 10 Net Buyers leaderboard, so the same broker sits at #1 in both places.
top_10_buyer_ids_by_net_value = (
    broker_summary.sort_values("net_value", ascending=False).head(10)["broker"].tolist()
)
top_buyer_stock_matrix = build_top_stock_matrix(
    broker_stock_buy_detail, top_10_buyer_ids_by_net_value, value_col="Buy Value", top_n=10
)

print("Top 10 buyer brokers — top 10 purchased stocks:")
top_buyer_stock_matrix


# ## 4. Top 10 Seller Brokers — Stock Selling Analysis
# Same approach, mirrored for the sell side.


# In[13]:

broker_stock_sell_detail = compute_broker_stock_detail(cleaned_latest_floorsheet, side="sell")

top_10_seller_ids = top_10_seller_brokers["Broker"].tolist()

# Selling-pattern broker order: ranked by Net Value (Buy Value − Sell Value), ascending so the
# most negative (biggest net seller) comes first — matching the Top 10 Net Sellers leaderboard.
top_10_seller_ids_by_net_value = (
    broker_summary.sort_values("net_value", ascending=True).head(10)["broker"].tolist()
)
top_seller_stock_matrix = build_top_stock_matrix(
    broker_stock_sell_detail, top_10_seller_ids_by_net_value, value_col="Sell Value", top_n=10
)

print("Top 10 seller brokers — top 10 sold stocks:")
top_seller_stock_matrix


# ## 5. Broker Sector Analysis
# Per (broker, sector): Buy Value, Sell Value, Net Value, Buy Quantity, Sell Quantity, Number of Stocks. Computed once for the full market, then sliced for the top buyer and top seller brokers.


# In[14]:

def compute_broker_sector_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Broker x sector level summary for every broker/sector combination active on the date."""
    buy_side = df.groupby(["buyer", "sector"]).agg(
        buy_value=("amount", "sum"),
        buy_quantity=("quantity", "sum"),
    )
    buy_side.index.names = ["broker", "sector"]
    buy_stocks = df.groupby(["buyer", "sector"])["symbol"].agg(set)
    buy_stocks.index.names = ["broker", "sector"]

    sell_side = df.groupby(["seller", "sector"]).agg(
        sell_value=("amount", "sum"),
        sell_quantity=("quantity", "sum"),
    )
    sell_side.index.names = ["broker", "sector"]
    sell_stocks = df.groupby(["seller", "sector"])["symbol"].agg(set)
    sell_stocks.index.names = ["broker", "sector"]

    combined = buy_side.join(sell_side, how="outer")
    fill_cols = ["buy_value", "buy_quantity", "sell_value", "sell_quantity"]
    combined[fill_cols] = combined[fill_cols].fillna(0)

    stock_union = buy_stocks.reindex(combined.index, fill_value=set()).combine(
        sell_stocks.reindex(combined.index, fill_value=set()), lambda a, b: a | b
    )
    combined["number_of_stocks"] = stock_union.apply(len)

    combined["net_value"] = combined["buy_value"] - combined["sell_value"]

    combined = combined.reset_index()
    combined["broker"] = combined["broker"].astype("int64")

    col_order = ["broker", "sector", "buy_value", "sell_value", "net_value",
                 "buy_quantity", "sell_quantity", "number_of_stocks"]
    return combined[col_order]


broker_sector_summary = compute_broker_sector_summary(cleaned_latest_floorsheet)

top_buyer_sector_analysis = (
    broker_sector_summary[broker_sector_summary["broker"].isin(top_10_buyer_ids)]
    .sort_values(["broker", "buy_value"], ascending=[True, False])
    .reset_index(drop=True)
)

top_seller_sector_analysis = (
    broker_sector_summary[broker_sector_summary["broker"].isin(top_10_seller_ids)]
    .sort_values(["broker", "sell_value"], ascending=[True, False])
    .reset_index(drop=True)
)

print("Top buyer brokers — sector analysis (sample):")
display(top_buyer_sector_analysis.head(10))

print("\nTop seller brokers — sector analysis (sample):")
display(top_seller_sector_analysis.head(10))


# ## 6. Broker Concentration (Market Share)
# Each broker's `total_trading_value` as a percentage of the market-wide total traded value (`validation_summary.total_traded_value`, i.e. each transaction counted once).


# In[15]:

def compute_broker_concentration(broker_summary: pd.DataFrame, market_total_value: float) -> pd.DataFrame:
    """Broker, Total Trading Value, Market Share % — sorted by market share descending."""
    out = pd.DataFrame({
        "Broker": broker_summary["broker"],
        "Total Trading Value": broker_summary["total_trading_value"],
    })
    out["Market Share %"] = np.where(
        market_total_value > 0, out["Total Trading Value"] / market_total_value * 100, 0.0
    )
    return out.sort_values("Market Share %", ascending=False).reset_index(drop=True)


market_total_value = validation_summary.loc[0, "total_traded_value"]

broker_concentration = compute_broker_concentration(broker_summary, market_total_value)
top_10_broker_concentration = broker_concentration.head(10).copy()
top_10_broker_concentration.insert(0, "Rank", range(1, len(top_10_broker_concentration) + 1))

combined_top_10_share = top_10_broker_concentration["Market Share %"].sum()

print(f"Top 10 brokers combined market share: {combined_top_10_share:.2f}%")
top_10_broker_concentration


# ## 7. Broker Activity Score
# A normalized (0–100) score combining four signals, each min-max scaled across all brokers active on `latest_date` before weighting:
#
# | Component | Weight | What it captures |
# |---|---|---|
# | `total_trading_value` (normalized) | 0.40 | Overall size of the broker's trading |
# | `total_transactions` (normalized) | 0.20 | Frequency / market presence |
# | `unique_stocks_traded` (normalized) | 0.20 | Breadth of coverage across stocks |
# | `\|net_value\|` (normalized) | 0.20 | Strength of directional (net buy/sell) activity |
#
# ```
# activity_score = 100 * (
#     0.40 * norm(total_trading_value) +
#     0.20 * norm(total_transactions) +
#     0.20 * norm(unique_stocks_traded) +
#     0.20 * norm(abs(net_value))
# )
# ```
# where `norm(x) = (x - min(x)) / (max(x) - min(x))` across that day's active brokers (0 if `max == min`).
#
# The score measures **how active** a broker was — not investment intent. Direction is reported separately as `activity_type`, using non-attributive language: **"broker net buying activity"**, **"broker net selling activity"**, **"broker accumulation activity"**, **"broker distribution activity"** — never a claim that the broker firm itself is the investor (brokers execute client orders).


# In[16]:

ACTIVITY_WEIGHTS = {
    "total_trading_value": 0.40,
    "total_transactions": 0.20,
    "unique_stocks_traded": 0.20,
    "abs_net_value": 0.20,
}


def _min_max_normalize(series: pd.Series) -> pd.Series:
    lo, hi = series.min(), series.max()
    if hi == lo:
        return pd.Series(0.0, index=series.index)
    return (series - lo) / (hi - lo)


def compute_broker_activity_score(broker_summary: pd.DataFrame, weights: dict = ACTIVITY_WEIGHTS) -> pd.DataFrame:
    """
    Build a normalized 0-100 activity score per broker plus a descriptive (non-attributive)
    activity_type label based on the sign of net_value.
    """
    df = broker_summary.copy()
    df["abs_net_value"] = df["net_value"].abs()

    norm_value = _min_max_normalize(df["total_trading_value"])
    norm_txn = _min_max_normalize(df["total_transactions"])
    norm_stocks = _min_max_normalize(df["unique_stocks_traded"])
    norm_net = _min_max_normalize(df["abs_net_value"])

    df["activity_score"] = 100 * (
        weights["total_trading_value"] * norm_value
        + weights["total_transactions"] * norm_txn
        + weights["unique_stocks_traded"] * norm_stocks
        + weights["abs_net_value"] * norm_net
    )

    # Descriptive, non-attributive direction label.
    # "accumulation/distribution" reflects the day's net flow strength (net_value magnitude vs turnover);
    # "net buying/selling" is the plain directional label.
    net_ratio = np.where(df["total_trading_value"] > 0, df["net_value"] / df["total_trading_value"], 0.0)
    conditions = [net_ratio > 0.2, net_ratio < -0.2, net_ratio > 0, net_ratio < 0]
    choices = [
        "broker accumulation activity",
        "broker distribution activity",
        "broker net buying activity",
        "broker net selling activity",
    ]
    df["activity_type"] = np.select(conditions, choices, default="broker balanced activity")

    out = df[["broker", "activity_score", "activity_type", "total_trading_value",
              "total_transactions", "unique_stocks_traded", "net_value"]]
    return out.sort_values("activity_score", ascending=False).reset_index(drop=True)


broker_activity_score = compute_broker_activity_score(broker_summary)
top_10_broker_activity_score = broker_activity_score.head(10).copy()
top_10_broker_activity_score.insert(0, "Rank", range(1, len(top_10_broker_activity_score) + 1))

top_10_broker_activity_score


# ## Summary of Part 2 Reusable Outputs
#
# | Variable | Description |
# |---|---|
# | `top_10_buyer_brokers` | Display table, ranked by net buy value |
# | `top_10_seller_brokers` | Display table, ranked by net sell value |
# | `broker_stock_buy_detail` | Broker x stock buy-side detail, all brokers |
# | `broker_stock_sell_detail` | Broker x stock sell-side detail, all brokers |
# | `top_buyer_stock_matrix` | Top-10-buyer x top-10-stock purchase matrix |
# | `top_seller_stock_matrix` | Top-10-seller x top-10-stock selling matrix |
# | `broker_sector_summary` | Broker x sector summary, all brokers |
# | `top_buyer_sector_analysis` | Sector summary sliced to top 10 buyer brokers |
# | `top_seller_sector_analysis` | Sector summary sliced to top 10 seller brokers |
# | `broker_concentration` | Broker, Total Trading Value, Market Share %, all brokers |
# | `top_10_broker_concentration` | Top 10 by market share, with combined-share figure |
# | `broker_activity_score` | Normalized 0-100 activity score + activity_type, all brokers |
# | `top_10_broker_activity_score` | Top 10 by activity score |
#
# All are plain DataFrames — ready to be rendered into HTML tables/charts in the next part.


# # Part 3 — Stock / Script Broker Scanner
# Works on `cleaned_latest_floorsheet` from Part 1 — no reload, no hardcoded symbol. Every function below takes a `symbol` argument, so any stock traded on the latest date can be scanned. Everything culminates in one entry point, `analyze_script(symbol, df)`, which returns a dict of DataFrames ready to back an interactive stock selector in the HTML report.
#
# **Scope of this part:**
# 1. Script overview
# 2. Top 10 buyer brokers for the stock
# 3. Top 10 seller brokers for the stock
# 4. Broker activity vs. total stock trading
# 5. Broker dominance (concentration within the stock)
# 6. Buyer vs. seller balance & classification
# 7. Broker pair analysis
# 8. `analyze_script()` — the single reusable entry point
#
# No popup charts — only DataFrames/dicts.


# ## Helper: Isolate a Symbol's Trades
# Every function below starts from this same slice, so the filtering logic (and the "symbol not found" guard) lives in one place.


# In[17]:

def get_symbol_trades(symbol: str, df: pd.DataFrame) -> pd.DataFrame:
    """
    Return all trades for `symbol` on the given (already latest-date-filtered) floorsheet.
    Raises a clear error if the symbol did not trade on that date, so the scanner
    fails loudly instead of silently returning empty tables.
    """
    symbol = str(symbol).strip().upper()
    symbol_df = df.loc[df["symbol"] == symbol].copy()
    if symbol_df.empty:
        available = sorted(df["symbol"].unique())
        date_label = df["date"].max().date() if "date" in df.columns else "this date"
        raise ValueError(
            f"Symbol '{symbol}' has no trades on {date_label}. "
            f"{len(available)} symbols were traded that day."
        )
    return symbol_df


# ## 1. Script Overview


# In[18]:

def compute_script_overview(symbol: str, symbol_df: pd.DataFrame) -> dict:
    """One-dict summary of a stock's trading activity on the selected date."""
    total_quantity = symbol_df["quantity"].sum()
    total_value = symbol_df["amount"].sum()

    return {
        "symbol": symbol,
        "sector": symbol_df["sector"].iloc[0],
        "total_transactions": len(symbol_df),
        "total_quantity": total_quantity,
        "total_traded_value": total_value,
        "active_buyer_brokers": symbol_df["buyer"].nunique(),
        "active_seller_brokers": symbol_df["seller"].nunique(),
        # volume-weighted average traded rate (value / quantity), not a simple mean of `rate`
        "average_traded_rate": (total_value / total_quantity) if total_quantity > 0 else np.nan,
        "highest_traded_rate": symbol_df["rate"].max(),
        "lowest_traded_rate": symbol_df["rate"].min(),
    }


# ## 2 & 3. Top 10 Buyer / Seller Brokers for the Selected Stock


# In[19]:

def compute_stock_broker_side(symbol_df: pd.DataFrame, side: str, top_n: int = 10) -> pd.DataFrame:
    """
    Top-n brokers on one side (buy/sell) of a single stock's trading.

    Columns: Rank, Broker, {Buy|Sell} Quantity, {Buy|Sell} Value, Average {Buy|Sell} Rate,
    Transactions, % of Total Stock Quantity, % of Total Stock Value
    """
    assert side in ("buy", "sell")
    broker_col = "buyer" if side == "buy" else "seller"
    qty_label = "Buy Quantity" if side == "buy" else "Sell Quantity"
    val_label = "Buy Value" if side == "buy" else "Sell Value"
    rate_label = "Average Buy Rate" if side == "buy" else "Average Sell Rate"

    total_quantity = symbol_df["quantity"].sum()
    total_value = symbol_df["amount"].sum()

    grouped = symbol_df.groupby(broker_col).agg(
        _quantity=("quantity", "sum"),
        _value=("amount", "sum"),
        _transactions=("transaction_no", "count"),
    ).reset_index()

    grouped["_avg_rate"] = np.where(grouped["_quantity"] > 0, grouped["_value"] / grouped["_quantity"], np.nan)
    grouped["_pct_qty"] = np.where(total_quantity > 0, grouped["_quantity"] / total_quantity * 100, 0.0)
    grouped["_pct_val"] = np.where(total_value > 0, grouped["_value"] / total_value * 100, 0.0)

    grouped = grouped.sort_values("_value", ascending=False).head(top_n).reset_index(drop=True)

    out = pd.DataFrame({
        "Rank": range(1, len(grouped) + 1),
        "Broker": grouped[broker_col],
        qty_label: grouped["_quantity"],
        val_label: grouped["_value"],
        rate_label: grouped["_avg_rate"],
        "Transactions": grouped["_transactions"],
        "% of Total Stock Quantity": grouped["_pct_qty"],
        "% of Total Stock Value": grouped["_pct_val"],
    })
    return out


# ## 4. Broker Activity vs. Total Stock Trading
# For every broker active on either side of this stock: buy value, sell value, net value, the stock's total traded value (constant across rows, for easy comparison), and three share metrics.
#
# **Definitions** (documented so the report can explain them):
# - `Broker Buy Share %` = broker buy value ÷ stock total traded value × 100
# - `Broker Sell Share %` = broker sell value ÷ stock total traded value × 100
# - `Broker Market Share %` = (broker buy value + sell value) ÷ stock total traded value × 100 — this is a turnover/participation share. Since every transaction has one buyer and one seller, the sum of this column across *all* brokers in a stock totals 200%, not 100%; it should be read per-broker ("how much of this stock's turnover did this broker touch"), not as a share-of-100 breakdown.


# In[20]:

def compute_broker_vs_stock(symbol_df: pd.DataFrame) -> pd.DataFrame:
    """Broker Buy Value, Sell Value, Net Value, Stock Total Value, and share metrics — all brokers."""
    total_value = symbol_df["amount"].sum()

    buy_side = symbol_df.groupby("buyer")["amount"].sum().rename("buy_value")
    sell_side = symbol_df.groupby("seller")["amount"].sum().rename("sell_value")

    combined = pd.concat([buy_side, sell_side], axis=1).fillna(0.0)
    combined.index.name = "broker"
    combined = combined.reset_index()

    combined["net_value"] = combined["buy_value"] - combined["sell_value"]
    combined["total_stock_traded_value"] = total_value
    combined["broker_market_share_pct"] = np.where(
        total_value > 0, (combined["buy_value"] + combined["sell_value"]) / total_value * 100, 0.0
    )
    combined["broker_buy_share_pct"] = np.where(total_value > 0, combined["buy_value"] / total_value * 100, 0.0)
    combined["broker_sell_share_pct"] = np.where(total_value > 0, combined["sell_value"] / total_value * 100, 0.0)

    return combined.sort_values("broker_market_share_pct", ascending=False).reset_index(drop=True)


# ## 5. Broker Dominance
# Concentration of the stock's trading among its most active brokers, on each side independently.


# In[21]:

def compute_broker_dominance(top_buyers: pd.DataFrame, top_sellers: pd.DataFrame) -> dict:
    """
    Dominance metrics derived from the (already-sorted, already-percent-computed) top buyer/seller tables.
    Uses the "% of Total Stock Value" column, so this stays consistent even if top_n < 10.
    """
    buyer_pct = top_buyers["% of Total Stock Value"]
    seller_pct = top_sellers["% of Total Stock Value"]

    return {
        "top_buyer_broker_share_pct": buyer_pct.iloc[0] if len(buyer_pct) else 0.0,
        "top_seller_broker_share_pct": seller_pct.iloc[0] if len(seller_pct) else 0.0,
        "top_3_buyer_broker_share_pct": buyer_pct.head(3).sum(),
        "top_3_seller_broker_share_pct": seller_pct.head(3).sum(),
        "top_10_buyer_broker_share_pct": buyer_pct.head(10).sum(),
        "top_10_seller_broker_share_pct": seller_pct.head(10).sum(),
    }


# ## 6. Buyer vs. Seller Balance & Classification
# Classification is based on **Net % of Stock Trading Value** (`net_value / stock_total_traded_value * 100`), using fixed, documented thresholds:
#
# | Net % of stock value | Classification |
# |---|---|
# | ≥ +15% | Strong Buyer |
# | +3% to +15% | Buyer |
# | -3% to +3% | Balanced |
# | -15% to -3% | Seller |
# | ≤ -15% | Strong Seller |
#
# These thresholds (`BALANCE_STRONG_PCT = 15`, `BALANCE_MILD_PCT = 3`) are named constants below so they can be tuned once real distributions are reviewed.


# In[22]:

BALANCE_STRONG_PCT = 15.0   # |net% of stock value| at/above this -> "Strong Buyer"/"Strong Seller"
BALANCE_MILD_PCT = 3.0      # |net% of stock value| at/above this (below strong) -> "Buyer"/"Seller"


def classify_balance(net_pct: float) -> str:
    if net_pct >= BALANCE_STRONG_PCT:
        return "Strong Buyer"
    if net_pct >= BALANCE_MILD_PCT:
        return "Buyer"
    if net_pct <= -BALANCE_STRONG_PCT:
        return "Strong Seller"
    if net_pct <= -BALANCE_MILD_PCT:
        return "Seller"
    return "Balanced"


def compute_buyer_seller_balance(symbol_df: pd.DataFrame) -> pd.DataFrame:
    """Broker, Buy Value, Sell Value, Net Value, Buy/Sell Ratio, Net % of Stock Trading Value, Classification."""
    total_value = symbol_df["amount"].sum()

    buy_side = symbol_df.groupby("buyer")["amount"].sum().rename("buy_value")
    sell_side = symbol_df.groupby("seller")["amount"].sum().rename("sell_value")

    combined = pd.concat([buy_side, sell_side], axis=1).fillna(0.0)
    combined.index.name = "broker"
    combined = combined.reset_index()

    combined["net_value"] = combined["buy_value"] - combined["sell_value"]
    combined["buy_sell_ratio"] = np.where(
        combined["sell_value"] > 0, combined["buy_value"] / combined["sell_value"], np.inf
    )
    combined["net_pct_of_stock_value"] = np.where(
        total_value > 0, combined["net_value"] / total_value * 100, 0.0
    )
    combined["classification"] = combined["net_pct_of_stock_value"].apply(classify_balance)

    out = combined.rename(columns={
        "broker": "Broker", "buy_value": "Buy Value", "sell_value": "Sell Value",
        "net_value": "Net Value", "buy_sell_ratio": "Buy/Sell Ratio",
        "net_pct_of_stock_value": "Net % of Stock Trading Value", "classification": "Classification",
    })
    return out.sort_values("Net Value", ascending=False).reset_index(drop=True)


# ## 7. Scanner Entry Point — `analyze_script()`
# One function, any symbol. Returns a dict of DataFrames (plus the overview dict) so an HTML report can wire up a dropdown/search box and re-render this whole section for whichever symbol the user picks — no recomputation logic needs to live in the report layer.


# In[24]:

def analyze_script(symbol: str, df: pd.DataFrame = None) -> dict:
    """
    Full broker-scanner analysis for a single symbol on the latest trading date.

    Parameters
    ----------
    symbol : the stock symbol to analyze (case-insensitive)
    df     : latest-date floorsheet to analyze; defaults to `cleaned_latest_floorsheet`

    Returns
    -------
    dict with keys:
      "overview"                 -> dict (script overview)
      "top_buyer_brokers"        -> DataFrame (top 10, sorted by Buy Value)
      "top_seller_brokers"       -> DataFrame (top 10, sorted by Sell Value)
      "broker_vs_stock"          -> DataFrame (all brokers vs. total stock trading)
      "dominance"                -> dict (concentration metrics)
      "buyer_seller_balance"     -> DataFrame (all brokers, classified)
    """
    if df is None:
        df = cleaned_latest_floorsheet

    symbol_df = get_symbol_trades(symbol, df)
    symbol = symbol_df["symbol"].iloc[0]  # normalized (upper/stripped) form

    overview = compute_script_overview(symbol, symbol_df)
    top_buyer_brokers = compute_stock_broker_side(symbol_df, side="buy", top_n=10)
    top_seller_brokers = compute_stock_broker_side(symbol_df, side="sell", top_n=10)
    broker_vs_stock = compute_broker_vs_stock(symbol_df)
    dominance = compute_broker_dominance(top_buyer_brokers, top_seller_brokers)
    buyer_seller_balance = compute_buyer_seller_balance(symbol_df)

    return {
        "overview": overview,
        "top_buyer_brokers": top_buyer_brokers,
        "top_seller_brokers": top_seller_brokers,
        "broker_vs_stock": broker_vs_stock,
        "dominance": dominance,
        "buyer_seller_balance": buyer_seller_balance,
    }


# ## Demo Run
# Picks a symbol dynamically (the highest-turnover stock on the latest date) purely to demonstrate the scanner — `analyze_script()` itself takes any symbol as input, nothing is hardcoded in the function.


# In[25]:

demo_symbol = (
    cleaned_latest_floorsheet.groupby("symbol")["amount"].sum().sort_values(ascending=False).index[0]
)

scanner_result = analyze_script(demo_symbol)

print("Scanner demo for:", demo_symbol)
print("\nOverview:")
for k, v in scanner_result["overview"].items():
    print(f"  {k}: {v}")

print("\nTop buyer brokers:")
display(scanner_result["top_buyer_brokers"])

print("\nTop seller brokers:")
display(scanner_result["top_seller_brokers"])

print("\nBroker vs. stock (head):")
display(scanner_result["broker_vs_stock"].head(10))

print("\nDominance:")
for k, v in scanner_result["dominance"].items():
    print(f"  {k}: {v:.2f}%")

print("\nBuyer/seller balance (head):")
display(scanner_result["buyer_seller_balance"].head(10))


# ## Summary of Part 3 Reusable Outputs
#
# | Name | Description |
# |---|---|
# | `get_symbol_trades(symbol, df)` | Filters the floorsheet to one symbol, with a clear error if not traded |
# | `compute_script_overview` | Symbol-level overview dict |
# | `compute_stock_broker_side` | Top-n buyer/seller brokers for one stock |
# | `compute_broker_vs_stock` | All brokers vs. total stock trading, with share metrics |
# | `compute_broker_dominance` | Top/top-3/top-10 concentration on each side |
# | `compute_buyer_seller_balance` | Per-broker net position + Strong Buyer…Strong Seller classification |
# | **`analyze_script(symbol, df)`** | Single entry point — returns all of the above for any symbol |
#
# `analyze_script()` is the function the HTML report's interactive stock selector should call directly; everything it returns is already report-ready (plain dict + DataFrames, no charts).


# # Part 4 — Rolling-Period Broker Accumulation / Distribution Analysis
# Uses the **complete historical floorsheet** (`clean_floorsheet_full` from Part 1), not just the latest date. Rolling windows are defined by **available trading dates**, not calendar days — "Past 7 Days" means the 7 most recent trading dates in the data, so weekends and market holidays are handled automatically.
#
# **Terminology used throughout this part** (the floorsheet shows observed transactions, not actual holdings, so results are described only in these terms):
# - Broker Cumulative Buy Quantity / Value
# - Broker Cumulative Sell Quantity / Value
# - Broker Net Quantity / Net Value
# - Broker Accumulation Activity (net buying over a period)
# - Broker Distribution Activity (net selling over a period)
#
# **Scope of this part:**
# 1. Broker historical buy analysis (3 rolling periods)
# 2. Broker historical sell analysis
# 3. Broker net activity (ratios, percentages)
# 4. Top broker historical accumulation (by qty & by value)
# 5. Top broker historical distribution (by qty & by value)
# 6. `analyze_broker_history(broker_id, df)` — reusable, any broker
# 7. Broker top stocks by period (buy & sell, 3 periods each)
# 8. Cross-period stock persistence
# 9. Broker accumulation ranking (recency-weighted, persistence-aware)
# 10. Data integrity note on trading-day-based windows


# ## Rolling Periods — Defined by Trading Dates, Not Calendar Days
# `get_period_dates()` takes the N most recent *unique trading dates present in the data*, ending at `latest_date`. If fewer than N trading dates exist in the whole dataset, it simply uses all available dates (documented in Section 10).


# In[26]:

PERIOD_DEFINITIONS = {"1D": 1, "3D": 3, "7D": 7}

# Sorted ascending, so [-1] is latest_date and [-n:] is "the last n trading dates"
ALL_TRADING_DATES = sorted(clean_floorsheet_full["date"].dropna().unique())


def get_period_dates(n_days: int, all_dates=ALL_TRADING_DATES) -> list:
    """Return the last `n_days` available trading dates (ascending), capped by data availability."""
    n_days = min(n_days, len(all_dates))
    return list(all_dates[-n_days:])


def get_period_df(n_days: int, df: pd.DataFrame = None, all_dates=ALL_TRADING_DATES) -> pd.DataFrame:
    """Slice the full historical floorsheet down to the last `n_days` trading dates."""
    if df is None:
        df = clean_floorsheet_full
    period_dates = get_period_dates(n_days, all_dates)
    return df.loc[df["date"].isin(period_dates)].copy()


# Pre-computed period slices, reused by every function below (no repeated filtering)
PERIOD_FRAMES = {label: get_period_df(n) for label, n in PERIOD_DEFINITIONS.items()}

for label, n in PERIOD_DEFINITIONS.items():
    dates = get_period_dates(n)
    print(f"{label}: {len(dates)} trading dates ({pd.Timestamp(dates[0]).date()} to {pd.Timestamp(dates[-1]).date()}), "
          f"{len(PERIOD_FRAMES[label]):,} transactions")


# ## 1. Broker Historical Buy Analysis
# One row per (Broker, Period). Ranked by Buy Quantity and separately by Buy Value *within each period*.


# In[27]:

def compute_broker_period_side(period_df: pd.DataFrame, side: str, period_label: str) -> pd.DataFrame:
    """
    Broker-level Buy or Sell stats for a single period slice.
    Columns: Broker, Period, {Buy|Sell} Quantity, {Buy|Sell} Value, Average {Buy|Sell} Rate,
    Number of Transactions, Number of Stocks.
    """
    assert side in ("buy", "sell")
    broker_col = "buyer" if side == "buy" else "seller"
    qty_label = "Buy Quantity" if side == "buy" else "Sell Quantity"
    val_label = "Buy Value" if side == "buy" else "Sell Value"
    rate_label = "Average Buy Rate" if side == "buy" else "Average Sell Rate"

    grouped = period_df.groupby(broker_col).agg(
        _quantity=("quantity", "sum"),
        _value=("amount", "sum"),
        _transactions=("transaction_no", "count"),
        _stocks=("symbol", "nunique"),
    ).reset_index()

    grouped["_avg_rate"] = np.where(grouped["_quantity"] > 0, grouped["_value"] / grouped["_quantity"], np.nan)

    out = pd.DataFrame({
        "Broker": grouped[broker_col],
        "Period": period_label,
        qty_label: grouped["_quantity"],
        val_label: grouped["_value"],
        rate_label: grouped["_avg_rate"],
        "Number of Transactions": grouped["_transactions"],
        "Number of Stocks": grouped["_stocks"],
    })
    out[f"Rank by {qty_label}"] = out[qty_label].rank(ascending=False, method="min").astype(int)
    out[f"Rank by {val_label}"] = out[val_label].rank(ascending=False, method="min").astype(int)
    return out


broker_historical_buy = pd.concat(
    [compute_broker_period_side(PERIOD_FRAMES[label], "buy", label) for label in PERIOD_DEFINITIONS],
    ignore_index=True,
)

print("Broker historical buy analysis — sample (7D):")
broker_historical_buy[broker_historical_buy["Period"] == "7D"].sort_values("Buy Value", ascending=False).head(10)


# ## 2. Broker Historical Sell Analysis


# In[28]:

broker_historical_sell = pd.concat(
    [compute_broker_period_side(PERIOD_FRAMES[label], "sell", label) for label in PERIOD_DEFINITIONS],
    ignore_index=True,
)

print("Broker historical sell analysis — sample (7D):")
broker_historical_sell[broker_historical_sell["Period"] == "7D"].sort_values("Sell Value", ascending=False).head(10)


# ## 3. Broker Net Activity
# Merges the buy and sell tables per (Broker, Period). Definitions used:
#
# - `Net Quantity = Buy Quantity - Sell Quantity`, `Net Value = Buy Value - Sell Value`
# - `Buy/Sell Quantity Ratio = Buy Quantity / Sell Quantity` (∞ when Sell Quantity = 0)
# - `Buy/Sell Value Ratio = Buy Value / Sell Value` (∞ when Sell Value = 0)
# - `Net Quantity % = Net Quantity / (Buy Quantity + Sell Quantity) * 100` — how skewed the broker's own activity was toward buying vs. selling that period (not a share of market total)
# - `Net Value %` — the same, computed on value


# In[29]:

def compute_broker_net_activity(buy_df: pd.DataFrame, sell_df: pd.DataFrame, period_label: str) -> pd.DataFrame:
    """Combine one period's buy and sell tables into a single net-activity table."""
    b = buy_df.loc[buy_df["Period"] == period_label, ["Broker", "Buy Quantity", "Buy Value", "Number of Transactions", "Number of Stocks"]]
    s = sell_df.loc[sell_df["Period"] == period_label, ["Broker", "Sell Quantity", "Sell Value", "Number of Transactions", "Number of Stocks"]]

    merged = pd.merge(b, s, on="Broker", how="outer", suffixes=("_buy", "_sell"))
    fill_cols = ["Buy Quantity", "Buy Value", "Sell Quantity", "Sell Value",
                 "Number of Transactions_buy", "Number of Transactions_sell",
                 "Number of Stocks_buy", "Number of Stocks_sell"]
    merged[fill_cols] = merged[fill_cols].fillna(0)

    merged["Period"] = period_label
    merged["Net Quantity"] = merged["Buy Quantity"] - merged["Sell Quantity"]
    merged["Net Value"] = merged["Buy Value"] - merged["Sell Value"]
    merged["Buy/Sell Quantity Ratio"] = np.where(merged["Sell Quantity"] > 0, merged["Buy Quantity"] / merged["Sell Quantity"], np.inf)
    merged["Buy/Sell Value Ratio"] = np.where(merged["Sell Value"] > 0, merged["Buy Value"] / merged["Sell Value"], np.inf)

    total_qty = merged["Buy Quantity"] + merged["Sell Quantity"]
    total_val = merged["Buy Value"] + merged["Sell Value"]
    merged["Net Quantity %"] = np.where(total_qty > 0, merged["Net Quantity"] / total_qty * 100, 0.0)
    merged["Net Value %"] = np.where(total_val > 0, merged["Net Value"] / total_val * 100, 0.0)

    merged["Total Transactions"] = merged["Number of Transactions_buy"] + merged["Number of Transactions_sell"]

    return merged[[
        "Broker", "Period", "Buy Quantity", "Sell Quantity", "Net Quantity",
        "Buy Value", "Sell Value", "Net Value",
        "Buy/Sell Quantity Ratio", "Buy/Sell Value Ratio",
        "Net Quantity %", "Net Value %", "Total Transactions",
    ]]


broker_net_activity = pd.concat(
    [compute_broker_net_activity(broker_historical_buy, broker_historical_sell, label) for label in PERIOD_DEFINITIONS],
    ignore_index=True,
)

print("Broker net activity — sample (7D, top by Net Value):")
broker_net_activity[broker_net_activity["Period"] == "7D"].sort_values("Net Value", ascending=False).head(10)


# ## 4. Top Broker Historical Accumulation
# For each period, the top 10 brokers by Net Quantity (and separately by Net Value) are identified. The wide comparison table takes the **union** of brokers that appear in any period's top 10, and displays their net figures across all three periods side by side — ranked by the **7D** column (the longest, most stable window) so the ranking reflects sustained accumulation rather than a single short spike.


# In[30]:

def build_period_comparison_table(net_activity_df: pd.DataFrame, metric_col: str, rank_period: str = "7D", top_n: int = 10) -> pd.DataFrame:
    """
    Wide Broker x Period comparison table for a net-activity metric ("Net Quantity" or "Net Value").
    Includes any broker in the top-10 (by metric_col) of ANY period; ranked by `rank_period`'s value.
    """
    top_per_period = set()
    for label in PERIOD_DEFINITIONS:
        period_slice = net_activity_df[net_activity_df["Period"] == label]
        top_per_period.update(period_slice.sort_values(metric_col, ascending=False).head(top_n)["Broker"])

    pivot = net_activity_df.pivot(index="Broker", columns="Period", values=metric_col)
    pivot = pivot.loc[pivot.index.isin(top_per_period)]
    pivot = pivot.reindex(columns=list(PERIOD_DEFINITIONS.keys()))  # 1D, 3D, 7D order
    pivot = pivot.sort_values(rank_period, ascending=False).reset_index()

    col_map = {label: f"{label} {metric_col.replace('Net ', 'Net ')}" for label in PERIOD_DEFINITIONS}
    # produce labels like "3D Net Qty" / "3D Net Value"
    short_metric = "Net Qty" if metric_col == "Net Quantity" else "Net Value"
    pivot = pivot.rename(columns={label: f"{label} {short_metric}" for label in PERIOD_DEFINITIONS})
    pivot.insert(0, "Rank", range(1, len(pivot) + 1))
    return pivot.head(top_n).reset_index(drop=True)


top_accumulation_by_qty = build_period_comparison_table(broker_net_activity, "Net Quantity", rank_period="7D")
top_accumulation_by_value = build_period_comparison_table(broker_net_activity, "Net Value", rank_period="7D")

print("Top broker historical accumulation — by Net Quantity:")
display(top_accumulation_by_qty)

print("\nTop broker historical accumulation — by Net Value:")
display(top_accumulation_by_value)


# ## 5. Top Broker Historical Distribution
# Same construction, mirrored for the strongest **net selling** (most negative net quantity/value) brokers.


# In[31]:

def build_period_comparison_table_bottom(net_activity_df: pd.DataFrame, metric_col: str, rank_period: str = "7D", top_n: int = 10) -> pd.DataFrame:
    """Same as build_period_comparison_table but for the most-negative (distribution) end."""
    bottom_per_period = set()
    for label in PERIOD_DEFINITIONS:
        period_slice = net_activity_df[net_activity_df["Period"] == label]
        bottom_per_period.update(period_slice.sort_values(metric_col, ascending=True).head(top_n)["Broker"])

    pivot = net_activity_df.pivot(index="Broker", columns="Period", values=metric_col)
    pivot = pivot.loc[pivot.index.isin(bottom_per_period)]
    pivot = pivot.reindex(columns=list(PERIOD_DEFINITIONS.keys()))
    pivot = pivot.sort_values(rank_period, ascending=True).reset_index()

    short_metric = "Net Qty" if metric_col == "Net Quantity" else "Net Value"
    pivot = pivot.rename(columns={label: f"{label} {short_metric}" for label in PERIOD_DEFINITIONS})
    pivot.insert(0, "Rank", range(1, len(pivot) + 1))
    return pivot.head(top_n).reset_index(drop=True)


top_distribution_by_qty = build_period_comparison_table_bottom(broker_net_activity, "Net Quantity", rank_period="7D")
top_distribution_by_value = build_period_comparison_table_bottom(broker_net_activity, "Net Value", rank_period="7D")

print("Top broker historical distribution — by Net Quantity:")
display(top_distribution_by_qty)

print("\nTop broker historical distribution — by Net Value:")
display(top_distribution_by_value)


# ## 6. Particular Broker Historical Analysis — `analyze_broker_history()`
# Reusable for any broker id. Returns per-period stats plus each period's top 5 purchased/sold stocks (the full top-10 tables are built separately in Section 7).


# In[32]:

def _broker_period_top_stocks(period_df: pd.DataFrame, broker_id: int, side: str, top_n: int = 5) -> pd.DataFrame:
    """Top-n stocks a broker traded on one side, within one period slice."""
    broker_col = "buyer" if side == "buy" else "seller"
    qty_label = "Quantity"
    val_label = "Value"

    broker_rows = period_df.loc[period_df[broker_col] == broker_id]
    if broker_rows.empty:
        return pd.DataFrame(columns=["Symbol", "Sector", qty_label, val_label, "Average Rate"])

    grouped = broker_rows.groupby(["symbol", "sector"]).agg(
        _quantity=("quantity", "sum"),
        _value=("amount", "sum"),
    ).reset_index()
    grouped["_avg_rate"] = np.where(grouped["_quantity"] > 0, grouped["_value"] / grouped["_quantity"], np.nan)
    grouped = grouped.sort_values("_value", ascending=False).head(top_n).reset_index(drop=True)

    return grouped.rename(columns={
        "symbol": "Symbol", "sector": "Sector", "_quantity": qty_label,
        "_value": val_label, "_avg_rate": "Average Rate",
    })


def _broker_period_symbol_breakdown(period_df: pd.DataFrame, broker_id: int) -> pd.DataFrame:
    """
    All-stock (uncapped), buy+sell-combined breakdown for one broker within a period slice —
    powers the "Compare Broker & Script" lookup table. Independent of `_broker_period_top_stocks`
    (the top-N helper used by the existing Broker Only panel), so that panel's behavior is untouched.
    """
    buy_rows = period_df.loc[period_df["buyer"] == broker_id]
    sell_rows = period_df.loc[period_df["seller"] == broker_id]

    buy_g = buy_rows.groupby("symbol").agg(
        buy_quantity=("quantity", "sum"), buy_value=("amount", "sum"), buy_transactions=("quantity", "size"),
    )
    sell_g = sell_rows.groupby("symbol").agg(
        sell_quantity=("quantity", "sum"), sell_value=("amount", "sum"), sell_transactions=("quantity", "size"),
    )
    combined = buy_g.join(sell_g, how="outer").fillna(0.0)
    combined.index.name = "Symbol"
    combined = combined.reset_index()
    if combined.empty:
        return combined

    combined["net_quantity"] = combined["buy_quantity"] - combined["sell_quantity"]
    combined["net_value"] = combined["buy_value"] - combined["sell_value"]
    combined["avg_buy_rate"] = np.where(
        combined["buy_quantity"] > 0, combined["buy_value"] / combined["buy_quantity"], 0.0
    )
    combined["avg_sell_rate"] = np.where(
        combined["sell_quantity"] > 0, combined["sell_value"] / combined["sell_quantity"], 0.0
    )
    combined["combined_value"] = combined["buy_value"] + combined["sell_value"]
    combined["net_pct_of_combined"] = np.where(
        combined["combined_value"] > 0, combined["net_value"] / combined["combined_value"] * 100, 0.0
    )
    combined["position"] = combined["net_pct_of_combined"].apply(classify_balance)
    return combined.drop(columns=["combined_value", "net_pct_of_combined"])


def analyze_broker_history(broker_id: int, df: pd.DataFrame = None) -> dict:
    """
    Full rolling-period history for a single broker.

    Returns
    -------
    dict with:
      "broker"           -> broker id
      "by_period"        -> DataFrame, one row per period (1D/3D/7D) with buy/sell/net stats
      "top_purchased"    -> dict {period_label: DataFrame of top 5 purchased stocks}
      "top_sold"         -> dict {period_label: DataFrame of top 5 sold stocks}
    """
    if df is None:
        df = clean_floorsheet_full

    rows = []
    top_purchased, top_sold = {}, {}

    for label, n_days in PERIOD_DEFINITIONS.items():
        period_df = get_period_df(n_days, df)
        buy_rows = period_df.loc[period_df["buyer"] == broker_id]
        sell_rows = period_df.loc[period_df["seller"] == broker_id]

        buy_qty, buy_val = buy_rows["quantity"].sum(), buy_rows["amount"].sum()
        sell_qty, sell_val = sell_rows["quantity"].sum(), sell_rows["amount"].sum()
        stocks_traded = pd.concat([buy_rows["symbol"], sell_rows["symbol"]]).nunique()

        rows.append({
            "Period": label,
            "Buy Quantity": buy_qty,
            "Sell Quantity": sell_qty,
            "Net Quantity": buy_qty - sell_qty,
            "Buy Value": buy_val,
            "Sell Value": sell_val,
            "Net Value": buy_val - sell_val,
            "Transactions": len(buy_rows) + len(sell_rows),
            "Stocks Traded": stocks_traded,
        })

        top_purchased[label] = _broker_period_top_stocks(period_df, broker_id, side="buy", top_n=5)
        top_sold[label] = _broker_period_top_stocks(period_df, broker_id, side="sell", top_n=5)

    by_period = pd.DataFrame(rows)

    return {
        "broker": broker_id,
        "by_period": by_period,
        "top_purchased": top_purchased,
        "top_sold": top_sold,
    }


# ## 6b. Particular Script Historical Analysis — `analyze_script_history()`
# Mirror of `analyze_broker_history()` above, but keyed on a stock symbol instead of a broker id.
# Since every transaction row already has a buyer broker and a seller broker, a stock's own
# "buy value" and "sell value" are identical (both equal total turnover for that symbol) — so
# instead the script view reports **market-wide traded quantity/value for the stock** per rolling
# period, plus the top buying and selling brokers *in that stock* for each window. This keeps the
# shape parallel to the broker view (same periods, same "top table per period" pattern) so the two
# can be looked up independently or displayed side by side for a broker-vs-script comparison.


# In[32b]:

def _script_period_top_brokers(period_df: pd.DataFrame, symbol: str, side: str, top_n: int = 5) -> pd.DataFrame:
    """Top-N broker rows (ranked by value) on one side (buy/sell) for a symbol within a period slice.

    Also reports each broker's "% of Total Stock Value" — that broker's value on this side divided
    by the stock's total traded value for the period (both sides combined), matching the definition
    used by `compute_stock_broker_side()` for the latest-day scanner view.
    """
    assert side in ("buy", "sell")
    broker_col = "buyer" if side == "buy" else "seller"
    rows = period_df.loc[period_df["symbol"] == symbol]
    if rows.empty:
        return pd.DataFrame(columns=["Rank", "Broker", "Quantity", "Value", "Average Rate", "% of Total Stock Value"])

    total_value = rows["amount"].sum()

    grouped = rows.groupby(broker_col).agg(
        Quantity=("quantity", "sum"),
        Value=("amount", "sum"),
    ).reset_index().rename(columns={broker_col: "Broker"})
    grouped["Average Rate"] = np.where(grouped["Quantity"] > 0, grouped["Value"] / grouped["Quantity"], np.nan)
    grouped["% of Total Stock Value"] = np.where(total_value > 0, grouped["Value"] / total_value * 100, 0.0)
    grouped = grouped.sort_values("Value", ascending=False).head(top_n).reset_index(drop=True)
    grouped.insert(0, "Rank", range(1, len(grouped) + 1))
    return grouped


def analyze_script_history(symbol: str, df: pd.DataFrame = None) -> dict:
    """
    Full rolling-period history for a single stock symbol — the script-side counterpart to
    `analyze_broker_history()`, sharing the same rolling periods (1D/3D/7D) so a broker
    and a script can be compared on the same timeline in the report.

    Returns
    -------
    dict with:
      "symbol"       -> the symbol
      "by_period"    -> DataFrame, one row per period, with market-wide traded quantity/value,
                        average rate, transaction count, and number of distinct buyer/seller
                        brokers active in the stock during that window
      "top_buyers"   -> dict {period_label: DataFrame of top 5 buyer brokers by value, each with
                        a "% of Total Stock Value" share of the period's total traded value}
      "top_sellers"  -> dict {period_label: DataFrame of top 5 seller brokers by value, with the
                        same "% of Total Stock Value" share}
    """
    if df is None:
        df = clean_floorsheet_full

    rows = []
    top_buyers, top_sellers = {}, {}

    for label, n_days in PERIOD_DEFINITIONS.items():
        period_df = get_period_df(n_days, df)
        sym_rows = period_df.loc[period_df["symbol"] == symbol]

        traded_qty = sym_rows["quantity"].sum()
        traded_val = sym_rows["amount"].sum()
        avg_rate = (traded_val / traded_qty) if traded_qty else np.nan

        rows.append({
            "Period": label,
            "Traded Quantity": traded_qty,
            "Traded Value": traded_val,
            "Average Rate": avg_rate,
            "Transactions": len(sym_rows),
            "Buyer Brokers": sym_rows["buyer"].nunique(),
            "Seller Brokers": sym_rows["seller"].nunique(),
        })

        top_buyers[label] = _script_period_top_brokers(period_df, symbol, side="buy", top_n=5)
        top_sellers[label] = _script_period_top_brokers(period_df, symbol, side="sell", top_n=5)

    by_period = pd.DataFrame(rows)

    return {
        "symbol": symbol,
        "by_period": by_period,
        "top_buyers": top_buyers,
        "top_sellers": top_sellers,
    }


# ## 7. Broker Top Stocks by Period
# The full top-10 (not top-5) purchased/sold stock tables for a given broker, one table per period, for both sides — 6 tables total.


# In[33]:

def compute_broker_top_stocks_by_period(broker_id: int, side: str, df: pd.DataFrame = None, top_n: int = 10) -> dict:
    """
    Build the period tables (1D/3D/7D) of top-n purchased or sold stocks for one broker.
    Each table has columns: Symbol, Sector, Quantity, Value, Average Rate.
    """
    if df is None:
        df = clean_floorsheet_full

    tables = {}
    for label, n_days in PERIOD_DEFINITIONS.items():
        period_df = get_period_df(n_days, df)
        tables[label] = _broker_period_top_stocks(period_df, broker_id, side=side, top_n=top_n)
    return tables


# ---- demo: use the top accumulation broker from the 7D view -----------------------
demo_broker_id = int(top_accumulation_by_value.loc[0, "Broker"])

broker_top_purchased_by_period = compute_broker_top_stocks_by_period(demo_broker_id, side="buy", top_n=10)
broker_top_sold_by_period = compute_broker_top_stocks_by_period(demo_broker_id, side="sell", top_n=10)

print(f"Broker {demo_broker_id} — Top 10 purchased stocks, past 7 trading days:")
display(broker_top_purchased_by_period["7D"])

print(f"\nBroker {demo_broker_id} — Top 10 sold stocks, past 7 trading days:")
display(broker_top_sold_by_period["7D"])


# ## 8. Cross-Period Persistence
# For a broker, checks whether each stock they traded appears on that side (buy or sell) in each of the 1D/3D/7D windows. `Persistence Score` = number of periods (0–3) the stock shows up in. A stock present in all three windows (score 3) has been consistently bought/sold right up to the latest date; a score of 1 means it only shows up in the longer look-back (i.e., not recent).


# In[34]:

def compute_stock_persistence(broker_id: int, side: str, df: pd.DataFrame = None) -> pd.DataFrame:
    """
    Broker Stock Persistence table: Symbol, Sector, presence flag per period, Persistence Score (0-3).
    side = "buy" or "sell".
    """
    if df is None:
        df = clean_floorsheet_full
    broker_col = "buyer" if side == "buy" else "seller"

    presence = {}
    sector_lookup = {}
    for label, n_days in PERIOD_DEFINITIONS.items():
        period_df = get_period_df(n_days, df)
        broker_rows = period_df.loc[period_df[broker_col] == broker_id]
        symbols_this_period = set(broker_rows["symbol"].unique())
        presence[label] = symbols_this_period
        for sym, sec in broker_rows[["symbol", "sector"]].drop_duplicates().itertuples(index=False):
            sector_lookup[sym] = sec

    all_symbols = sorted(set().union(*presence.values())) if presence else []
    records = []
    for sym in all_symbols:
        row = {"Symbol": sym, "Sector": sector_lookup.get(sym, "Unknown")}
        score = 0
        for label in PERIOD_DEFINITIONS:
            present = sym in presence[label]
            row[f"Present {label}"] = present
            score += int(present)
        row["Persistence Score"] = score
        records.append(row)

    result = pd.DataFrame(records)
    if not result.empty:
        result = result.sort_values("Persistence Score", ascending=False).reset_index(drop=True)
    return result


broker_stock_buy_persistence = compute_stock_persistence(demo_broker_id, side="buy")
broker_stock_sell_persistence = compute_stock_persistence(demo_broker_id, side="sell")

print(f"Broker {demo_broker_id} — stock buy persistence (most persistent first):")
display(broker_stock_buy_persistence.head(10))

print(f"\nBroker {demo_broker_id} — stock sell persistence:")
display(broker_stock_sell_persistence.head(10))


# ## 9. Broker Accumulation Ranking
# A single recency-weighted score combining all three periods' **Net Value**, so it captures both recent conviction and longer-term persistence.
#
# **Formula:**
# ```
# accumulation_score = 100 * (
#     (0.35 / 0.85) * norm(Net Value, 1D) +
#     (0.30 / 0.85) * norm(Net Value, 3D) +
#     (0.20 / 0.85) * norm(Net Value, 7D)
# )
# ```
# where `norm(x, period) = (x - min(x)) / (max(x) - min(x))` computed across all brokers active in that period (0 if max == min). The weights keep their original 1D:3D:7D ratio (0.35 : 0.30 : 0.20) — favoring the most recent trading session — and are rescaled to sum to 1 (dividing by 0.35+0.30+0.20 = 0.85) so the score still spans 0–100.
#
# `Persistence Count` (0–3) — the number of periods in which the broker's Net Value was positive — is reported alongside the score as a transparency check: two brokers with a similar score can look very different if one was consistently positive across all three periods and the other spiked in only one. Brokers with **negative** scores/mostly-negative period activity are, symmetrically, showing persistent **distribution** rather than accumulation.


# In[35]:

ACCUMULATION_PERIOD_WEIGHTS = {"1D": 0.35 / 0.85, "3D": 0.30 / 0.85, "7D": 0.20 / 0.85}


def compute_broker_accumulation_ranking(net_activity_df: pd.DataFrame, weights: dict = ACCUMULATION_PERIOD_WEIGHTS) -> pd.DataFrame:
    """Recency-weighted, persistence-aware accumulation/distribution ranking for every broker."""
    pivot = net_activity_df.pivot(index="Broker", columns="Period", values="Net Value")
    pivot = pivot.reindex(columns=list(PERIOD_DEFINITIONS.keys())).fillna(0.0)

    normalized = pd.DataFrame(index=pivot.index)
    for label in PERIOD_DEFINITIONS:
        col = pivot[label]
        lo, hi = col.min(), col.max()
        normalized[label] = 0.0 if hi == lo else (col - lo) / (hi - lo)

    weighted_score = sum(normalized[label] * weight for label, weight in weights.items()) * 100
    persistence_count = (pivot > 0).sum(axis=1)

    result = pivot.reset_index()
    result = result.rename(columns={label: f"{label} Net Value" for label in PERIOD_DEFINITIONS})
    result["Accumulation Score"] = weighted_score.values
    result["Persistence Count"] = persistence_count.values
    result["Activity Type"] = np.where(
        result["Accumulation Score"] >= 50, "Broker Accumulation Activity",
        np.where(result["Accumulation Score"] <= -50, "Broker Distribution Activity", "Broker Mixed/Neutral Activity")
    )

    return result.sort_values("Accumulation Score", ascending=False).reset_index(drop=True)


broker_accumulation_ranking = compute_broker_accumulation_ranking(broker_net_activity)

top_10_accumulation_ranking = broker_accumulation_ranking.head(10).copy()
top_10_accumulation_ranking.insert(0, "Rank", range(1, len(top_10_accumulation_ranking) + 1))

top_10_distribution_ranking = broker_accumulation_ranking.tail(10).sort_values("Accumulation Score").reset_index(drop=True)
top_10_distribution_ranking.insert(0, "Rank", range(1, len(top_10_distribution_ranking) + 1))

print("Top 10 brokers — persistent accumulation activity:")
display(top_10_accumulation_ranking)

print("\nTop 10 brokers — persistent distribution activity:")
display(top_10_distribution_ranking)


# ## 10. Historical Data Integrity Note
# Rolling windows are built entirely from `ALL_TRADING_DATES`, the sorted list of **unique dates actually present** in the historical floorsheet — not a fixed calendar offset. This means:
# - Weekends and NEPSE holidays are automatically skipped, since no trades exist on them
# - "Past 7 Days" always means the 7 most recent *trading* sessions, whatever calendar span that took
# - If the dataset contains fewer trading dates than a period requires (e.g. brand-new listing history with only 10 sessions total), `get_period_dates()` gracefully falls back to all available dates rather than erroring — the cell below reports whether that happened for any period.


# In[36]:

print(f"Total unique trading dates in historical dataset: {len(ALL_TRADING_DATES)}")
print(f"Earliest date: {pd.Timestamp(ALL_TRADING_DATES[0]).date()}   Latest date: {pd.Timestamp(ALL_TRADING_DATES[-1]).date()}\n")

for label, n_days in PERIOD_DEFINITIONS.items():
    actual = len(get_period_dates(n_days))
    status = "OK" if actual == n_days else f"CAPPED (only {actual} trading dates available)"
    print(f"{label} (requested {n_days} trading days): {actual} dates used — {status}")


# ## Summary of Part 4 Reusable Outputs
#
# | Name | Description |
# |---|---|
# | `PERIOD_DEFINITIONS`, `ALL_TRADING_DATES` | Period config + full sorted trading-date list |
# | `get_period_dates(n)` / `get_period_df(n, df)` | Trading-day-based rolling window helpers |
# | `broker_historical_buy` | Broker x Period buy stats, ranked |
# | `broker_historical_sell` | Broker x Period sell stats, ranked |
# | `broker_net_activity` | Broker x Period net stats, ratios, percentages |
# | `top_accumulation_by_qty` / `top_accumulation_by_value` | Wide 3-period accumulation comparison tables |
# | `top_distribution_by_qty` / `top_distribution_by_value` | Wide 3-period distribution comparison tables |
# | **`analyze_broker_history(broker_id, df)`** | Full rolling-period history for any broker |
# | `compute_broker_top_stocks_by_period(broker_id, side)` | 3-period top-10 stock tables, either side |
# | `compute_stock_persistence(broker_id, side)` | Cross-period persistence table for any broker |
# | `broker_accumulation_ranking` | Recency-weighted, persistence-aware score for all brokers |
# | `top_10_accumulation_ranking` / `top_10_distribution_ranking` | Top 10 each direction |
#
# All outputs are plain DataFrames/dicts — ready for the HTML report, and consistent with the required terminology (activity, not holdings).


# # Part 5 — HTML Report Generation
# Builds the final standalone **NEPSE Broker Analysis** HTML report from every reusable output produced in Parts 1–4. Nothing is reloaded or recomputed from raw data — this part only formats, aggregates for presentation, and renders.
#
# **Scope of this part:**
# 1. Formatting & HTML helper functions (currency/number/percent formatting, JSON-safety for embedding data in `<script>` tags)
# 2. Static report sections rendered directly from Part 1–2 DataFrames: header, KPI cards, broker market activity, purchase/selling matrices, sector analysis, concentration
# 3. Script Broker Scanner — `analyze_script()` (Part 3) is run once for **every** symbol traded on the latest date and the results are embedded as JSON so the report's stock selector works instantly, with no server and no page reload
# 4. Broker Historical Analysis — `analyze_broker_history()` and the Part 4 period/persistence helpers are run once for every active broker and embedded the same way, powering the broker selector and 1D/3D/7D tabs
# 5. Broker Intelligence Summary — automatically generated observations, worded only in terms of observed activity (never a price prediction or investment recommendation)
# 6. Methodology / disclaimer section
# 7. Embedded CSS + vanilla JavaScript (no external dependencies, no charting libraries, no popups)
# 8. `generate_broker_html_report()` — the single entry point that assembles and writes the final file
#
# The output file is always named from the **detected** `latest_date` (never hardcoded) and written to `reports/html_report/YYYY-MM-DD-nepse_broker_analysis.html`. The generated HTML is fully standalone — it does not require Jupyter, a server, or an internet connection to view (no CDN links are used).


# ## 5.1 Report Configuration


# In[37]:

import json
import math

REPORT_OUTPUT_DIR = Path("reports/html_report")
REPORT_GENERATED_AT = pd.Timestamp.now()
CURRENCY_PREFIX = "Rs. "


# ## 5.2 JSON-Safety & Formatting Helpers


# In[38]:

def json_safe(obj):
    """Recursively convert a value (DataFrame, dict, numpy scalar, Timestamp,
    inf/nan, set) into something json.dumps can serialize."""
    if isinstance(obj, pd.DataFrame):
        return json_safe(obj.to_dict(orient="records"))
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        if math.isinf(v) or math.isnan(v):
            return None
        return v
    if isinstance(obj, float):
        if math.isinf(obj) or math.isnan(obj):
            return None
        return obj
    if isinstance(obj, (pd.Timestamp,)):
        return obj.strftime("%Y-%m-%d")
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if obj is pd.NaT:
        return None
    return obj


def esc(text) -> str:
    """Minimal HTML-escape for text placed into markup."""
    if text is None:
        return ""
    s = str(text)
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def fmt_int(x) -> str:
    try:
        if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
            return "-"
        return f"{int(round(float(x))):,}"
    except (TypeError, ValueError):
        return "-"


def fmt_money(x) -> str:
    try:
        if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
            return "-"
        return CURRENCY_PREFIX + f"{float(x):,.2f}"
    except (TypeError, ValueError):
        return "-"


def fmt_pct(x, decimals=2) -> str:
    try:
        if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
            return "-"
        return f"{float(x):,.{decimals}f}%"
    except (TypeError, ValueError):
        return "-"


def fmt_ratio(x) -> str:
    try:
        if x is None:
            return "-"
        xv = float(x)
        if math.isinf(xv):
            return "&#8734;"  # infinity symbol
        if math.isnan(xv):
            return "-"
        return f"{xv:,.2f}"
    except (TypeError, ValueError):
        return "-"


def net_badge(value) -> str:
    """Colored badge with an up/down indicator for a signed value (currency)."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "-"
    if math.isnan(v):
        return "-"
    cls = "pos" if v >= 0 else "neg"
    arrow = "&#9650;" if v >= 0 else "&#9660;"
    return f'<span class="badge {cls}">{arrow} {fmt_money(abs(v))}</span>'


def fmt_broker_id(value) -> str:
    """Format a broker id as 'Broker N'. Guards against the float-upcasting that
    happens when a mixed-dtype DataFrame row is extracted as a pandas Series
    (e.g. via .iloc[0]), which silently turns integer broker ids into floats."""
    try:
        return f"Broker {int(round(float(value)))}"
    except (TypeError, ValueError):
        return f"Broker {esc(value)}"


def net_qty_badge(value) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "-"
    if math.isnan(v):
        return "-"
    cls = "pos" if v >= 0 else "neg"
    arrow = "&#9650;" if v >= 0 else "&#9660;"
    return f'<span class="badge {cls}">{arrow} {fmt_int(abs(v))}</span>'


# ## 5.3 Generic HTML Table Renderer


# In[39]:

def render_table(rows, columns, table_class="data-table", empty_msg="No data available.", table_id=None):
    """
    rows: list[dict]
    columns: list of (key, label, formatter_or_None)
    """
    if not rows:
        return f'<p class="empty-note">{esc(empty_msg)}</p>'
    thead = "<tr>" + "".join(f"<th>{esc(label)}</th>" for _, label, _ in columns) + "</tr>"
    body_parts = []
    for row in rows:
        cells = []
        for key, _label, fmt in columns:
            val = row.get(key)
            cells.append(f"<td>{fmt(val) if fmt else esc(val)}</td>")
        body_parts.append("<tr>" + "".join(cells) + "</tr>")
    tbody = "".join(body_parts)
    id_attr = f' id="{esc(table_id)}"' if table_id else ""
    return (
        f'<div class="table-wrap"><table class="{table_class}"{id_attr}>'
        f"<thead>{thead}</thead><tbody>{tbody}</tbody></table></div>"
    )


def render_sortable_table(rows, columns, table_id, sortable_keys=(), table_class="data-table",
                           empty_msg="No data available."):
    """
    Same shape as render_table, but marks `sortable_keys` columns as click-to-sort headers.
    Raw numeric values are embedded in a data-value attribute so REPORT_JS's generic
    sortable-table handler can sort correctly regardless of formatted display text.
    """
    if not rows:
        return f'<p class="empty-note">{esc(empty_msg)}</p>'
    thead_cells = []
    for key, label, _fmt in columns:
        if key in sortable_keys:
            thead_cells.append(
                f'<th data-key="{esc(key)}" class="sortable">{esc(label)}<span class="sort-arrow"></span></th>'
            )
        else:
            thead_cells.append(f"<th>{esc(label)}</th>")
    thead = "<tr>" + "".join(thead_cells) + "</tr>"
    body_parts = []
    for row in rows:
        cells = []
        for key, _label, fmt in columns:
            val = row.get(key)
            content = fmt(val) if fmt else esc(val)
            if key in sortable_keys:
                raw = val if isinstance(val, (int, float)) and pd.notna(val) else 0
                cells.append(f'<td data-key="{esc(key)}" data-value="{raw}">{content}</td>')
            else:
                cells.append(f"<td>{content}</td>")
        body_parts.append("<tr>" + "".join(cells) + "</tr>")
    tbody = "".join(body_parts)
    return (
        f'<div class="table-wrap"><table class="{table_class} sortable-table" id="{esc(table_id)}">'
        f"<thead>{thead}</thead><tbody>{tbody}</tbody></table></div>"
    )


def build_search_box(input_id: str, target_ids: list, cols: list, placeholder: str) -> str:
    """A text input that filters one or more rendered tables client-side, with a native
    dropdown of suggested values (populated from the target table's own data by REPORT_JS)
    so the user can pick a broker/script from a list instead of typing it exactly.
    `cols` are the 0-based <td> column indices to match against in each target table."""
    targets = ",".join(target_ids)
    col_str = ",".join(str(c) for c in cols)
    list_id = f"{input_id}List"
    return (
        f'<div class="search-box"><input type="text" id="{esc(input_id)}" class="row-filter" '
        f'list="{esc(list_id)}" autocomplete="off" '
        f'data-target="{esc(targets)}" data-cols="{esc(col_str)}" '
        f'placeholder="{esc(placeholder)}">'
        f'<datalist id="{esc(list_id)}"></datalist></div>'
    )


def render_expandable_table(rows, columns, table_id, table_class="data-table",
                             empty_msg="No data available.", initial_rows=10):
    """
    Same shape as render_table (all rows rendered, nothing hidden) — kept as a separate
    function/name for call-site compatibility. Long tables are handled by the global
    scrollable-table behavior in REPORT_JS (see `applyTableScrollLimits`), which caps every
    `.table-wrap` to a fixed height showing exactly 8 rows with the rest reachable by
    scrolling, so no server/client-side row truncation is needed here.
    """
    if not rows:
        return f'<p class="empty-note">{esc(empty_msg)}</p>'
    thead = "<tr>" + "".join(f"<th>{esc(label)}</th>" for _, label, _ in columns) + "</tr>"
    body_parts = []
    for row in rows:
        cells = []
        for key, _label, fmt in columns:
            val = row.get(key)
            cells.append(f"<td>{fmt(val) if fmt else esc(val)}</td>")
        body_parts.append("<tr>" + "".join(cells) + "</tr>")
    tbody = "".join(body_parts)
    return (
        f'<div class="table-wrap"><table class="{table_class}" id="{esc(table_id)}">'
        f"<thead>{thead}</thead><tbody>{tbody}</tbody></table></div>"
    )


def df_rows(df: pd.DataFrame) -> list:
    return df.to_dict(orient="records")


# ## 5.4 Header & KPI Cards


# In[40]:

def build_site_nav_html() -> str:
    return """
    <nav id="topnav">
      <div class="top-inner">
        <div class="brand">NEPSE Broker Analysis</div>
        <div id="navlinks" class="no-print">
        <a href="index.html">Summary</a>
        <a href="broker.html">Broker</a>
        <a href="technical_signal.html" class="active">Technical Signal</a>

        </div>
        <div class="navtools no-print">
          <button class="icon-btn" id="themeToggle" title="Toggle dark / light mode" aria-label="Toggle dark / light mode">&#9790;</button>
          <button class="icon-btn" id="menuToggle" title="Menu">&#9776;</button>
        </div>
      </div>
    </nav>
    """


def build_header_html(latest_date, generated_at) -> str:
    return f"""
    <header class="report-header">
      <div class="header-main">
        <h1>NEPSE Broker Analysis</h1>
        <div class="header-meta">
          <span><strong>Latest Trading Date:</strong> {esc(pd.Timestamp(latest_date).strftime('%Y-%m-%d'))}</span>
          <span><strong>Report Generated:</strong> {esc(pd.Timestamp(generated_at).strftime('%Y-%m-%d %I:%M %p'))} NPT</span>
        </div>
      </div>
      <p class="methodology-note">
        Built entirely from NEPSE floorsheet transaction data using pandas. Every broker figure reflects
        broker-side transaction activity (buy or sell execution), not confirmed investment holdings or intent.
        Rolling-period figures use the most recent available <em>trading</em> dates, not calendar days.
      </p>
    </header>
    """


def kpi_card(label, value, sub=None) -> str:
    if sub is None:
        subs = []
    elif isinstance(sub, (list, tuple)):
        subs = list(sub)
    else:
        subs = [sub]
    sub_html = "".join(f'<div class="kpi-sub">{esc(s)}</div>' for s in subs)
    return (
        f'<div class="kpi-card"><div class="kpi-label">{esc(label)}</div>'
        f'<div class="kpi-value">{value}</div>{sub_html}</div>'
    )


def build_kpi_section(validation_row: dict, top_buyer_row: dict, top_seller_row: dict,
                       top_active_row: dict, combined_top10_share: float) -> str:
    cards = [
        kpi_card("Total Trading Value", fmt_money(validation_row.get("total_traded_value"))),
        kpi_card("Total Transactions", fmt_int(validation_row.get("total_transactions"))),
        kpi_card("Active Brokers", fmt_int(validation_row.get("active_brokers"))),
        kpi_card("Active Stocks", fmt_int(validation_row.get("active_stocks"))),
        kpi_card("Top Net Buyer", fmt_broker_id(top_buyer_row.get("Broker")),
                  sub=[f"Buy {fmt_money(top_buyer_row.get('Buy Value'))}",
                       f"Sell {fmt_money(top_buyer_row.get('Sell Value'))}",
                       f"Net {fmt_money(top_buyer_row.get('Net Value'))}"]),
        kpi_card("Top Net Seller", fmt_broker_id(top_seller_row.get("Broker")),
                  sub=[f"Buy {fmt_money(top_seller_row.get('Buy Value'))}",
                       f"Sell {fmt_money(top_seller_row.get('Sell Value'))}",
                       f"Net {fmt_money(top_seller_row.get('Net Value'))}"]),
        kpi_card("Most Active Broker", fmt_broker_id(top_active_row.get("broker")),
                  sub=fmt_money(top_active_row.get("total_trading_value"))),
        kpi_card("Broker Concentration", fmt_pct(combined_top10_share), sub="Top 10 brokers, combined market share"),
    ]
    return '<section class="kpi-grid">' + "".join(cards) + "</section>"


# ## 5.5 Broker Market Activity (Top 10 Net Buyers / Sellers)


# In[41]:

def build_broker_activity_section(top_10_net_buyers: pd.DataFrame, top_10_net_sellers: pd.DataFrame,
                                   broker_concentration: pd.DataFrame) -> str:
    share_lookup = broker_concentration.set_index("Broker")["Market Share %"].to_dict()

    def with_share(df):
        rows = df_rows(df)
        for r in rows:
            r["_market_share"] = share_lookup.get(r.get("Broker"), 0.0)
        return rows

    cols = [
        ("Rank", "Rank", None),
        ("Broker", "Broker", lambda v: f"Broker {esc(v)}"),
        ("Buy Value", "Buy Value", fmt_money),
        ("Sell Value", "Sell Value", fmt_money),
        ("Net Value", "Net Value", net_badge),
        ("Buy Quantity", "Buy Quantity", fmt_int),
        ("Sell Quantity", "Sell Quantity", fmt_int),
        ("Transactions", "Transactions", fmt_int),
        ("_market_share", "Market Share", fmt_pct),
    ]

    buyers_html = render_sortable_table(
        with_share(top_10_net_buyers), cols, table_id="buyersActivityTable",
        sortable_keys=("Buy Value", "Sell Value"),
    )
    sellers_html = render_sortable_table(
        with_share(top_10_net_sellers), cols, table_id="sellersActivityTable",
        sortable_keys=("Buy Value", "Sell Value"),
    )

    return f"""
    <section id="broker-activity" class="report-section">
      <h2>Broker Market Activity</h2>
      <div class="stacked-rows">
        <div>
          <h3>Top 10 Net Buyers</h3>
          <p class="section-note">Click Buy Value or Sell Value to sort. Table scrolls horizontally and vertically on smaller screens.</p>
          <div class="activity-scroll-wrap">{buyers_html}</div>
        </div>
        <div>
          <h3>Top 10 Net Sellers</h3>
          <p class="section-note">Click Buy Value or Sell Value to sort. Table scrolls horizontally and vertically on smaller screens.</p>
          <div class="activity-scroll-wrap">{sellers_html}</div>
        </div>
      </div>
    </section>
    """


# ## 5.6 Purchase & Selling Matrix Sections


# In[42]:

def build_matrix_table_html(matrix_df: pd.DataFrame) -> str:
    cols = list(matrix_df.columns)
    thead = "<tr><th>Rank</th>" + "".join(f"<th>{esc(c)}</th>" for c in cols) + "</tr>"
    body = []
    for idx, row in matrix_df.iterrows():
        cells = "".join(f"<td>{esc(row[c]) if row[c] else '&mdash;'}</td>" for c in cols)
        body.append(f"<tr><td>{esc(idx)}</td>{cells}</tr>")
    return (
        f'<div class="table-wrap matrix-wrap"><table class="data-table matrix-table">'
        f"<thead>{thead}</thead><tbody>{''.join(body)}</tbody></table></div>"
    )


def build_detail_table(detail_df: pd.DataFrame, broker_ids: list, value_col: str, qty_col: str,
                        rate_col: str, pct_col: str, table_id: str = None) -> str:
    # Ordered by Quantity (descending) within each broker, not by Value.
    subset = detail_df[detail_df["Broker"].isin(broker_ids)].sort_values(
        ["Broker", qty_col], ascending=[True, False]
    )
    cols = [
        ("Broker", "Broker", lambda v: f"Broker {esc(v)}"),
        ("Stock", "Stock", None),
        ("Sector", "Sector", None),
        (qty_col, qty_col, fmt_int),
        (value_col, value_col, fmt_money),
        (rate_col, rate_col, fmt_money),
        ("Number of Transactions", "Transactions", fmt_int),
        (pct_col, "% of Broker Total", fmt_pct),
    ]
    return render_expandable_table(df_rows(subset), cols, table_id=table_id, initial_rows=10)


def build_purchase_matrix_section(top_buyer_stock_matrix: pd.DataFrame, broker_stock_buy_detail: pd.DataFrame,
                                   top_10_buyer_ids_by_net_value: list) -> str:
    matrix_html = build_matrix_table_html(top_buyer_stock_matrix)
    detail_html = build_detail_table(
        broker_stock_buy_detail, top_10_buyer_ids_by_net_value,
        "Buy Value", "Buy Quantity", "Average Buy Rate", "Percentage of Broker Buying",
        table_id="buyDetailTable",
    )
    search_html = build_search_box(
        "buyDetailSearch", ["buyDetailTable"], [0, 1], "Search by broker or script...",
    )
    return f"""
    <section id="purchase-matrix" class="report-section">
      <h2>Top 10 Broker Purchase Matrix</h2>
      <p class="section-note">Columns are the top 10 buyer brokers, ordered by Net Value (Buy Value &minus; Sell Value); each column lists that broker's top 10 purchased stocks by buy value.</p>
      {matrix_html}
      <details class="expand-block">
        <summary>Show detailed buy-side breakdown</summary>
        {search_html}
        {detail_html}
      </details>
    </section>
    """


def build_selling_matrix_section(top_seller_stock_matrix: pd.DataFrame, broker_stock_sell_detail: pd.DataFrame,
                                  top_10_seller_ids_by_net_value: list) -> str:
    matrix_html = build_matrix_table_html(top_seller_stock_matrix)
    detail_html = build_detail_table(
        broker_stock_sell_detail, top_10_seller_ids_by_net_value,
        "Sell Value", "Sell Quantity", "Average Sell Rate", "Percentage of Broker Selling",
        table_id="sellDetailTable",
    )
    search_html = build_search_box(
        "sellDetailSearch", ["sellDetailTable"], [0, 1], "Search by broker or script...",
    )
    return f"""
    <section id="selling-matrix" class="report-section">
      <h2>Top 10 Broker Selling Matrix</h2>
      <p class="section-note">Columns are the top 10 seller brokers, ordered by Net Value (Buy Value &minus; Sell Value, most negative first); each column lists that broker's top 10 sold stocks by sell value.</p>
      {matrix_html}
      <details class="expand-block">
        <summary>Show detailed sell-side breakdown</summary>
        {search_html}
        {detail_html}
      </details>
    </section>
    """


# ## 5.7 Broker Sector Analysis Section


# In[43]:

def build_sector_section(top_buyer_sector_analysis: pd.DataFrame, top_seller_sector_analysis: pd.DataFrame) -> str:
    cols = [
        ("broker", "Broker", lambda v: f"Broker {esc(v)}"),
        ("sector", "Sector", None),
        ("buy_value", "Buy Value", fmt_money),
        ("sell_value", "Sell Value", fmt_money),
        ("net_value", "Net Value", net_badge),
        ("buy_quantity", "Buy Qty", fmt_int),
        ("sell_quantity", "Sell Qty", fmt_int),
    ]
    buyer_html = render_expandable_table(
        df_rows(top_buyer_sector_analysis), cols, table_id="sectorBuyerTable", initial_rows=10
    )
    seller_html = render_expandable_table(
        df_rows(top_seller_sector_analysis), cols, table_id="sectorSellerTable", initial_rows=10
    )
    search_html = build_search_box(
        "sectorBrokerSearch", ["sectorBuyerTable", "sectorSellerTable"], [0], "Search by broker name...",
    )
    return f"""
    <section id="sector-analysis" class="report-section">
      <h2>Broker Sector Analysis</h2>
      <p class="section-note">Where the top buyer and seller brokers were accumulating or distributing, by sector.</p>
      {search_html}
      <div class="stacked-rows">
        <div><h3>Top Buyer Brokers &mdash; Sector Breakdown</h3>{buyer_html}</div>
        <div><h3>Top Seller Brokers &mdash; Sector Breakdown</h3>{seller_html}</div>
      </div>
    </section>
    """


# ## 5.8 Broker Concentration Section


# In[44]:

def build_concentration_section(top_10_broker_concentration: pd.DataFrame, combined_top_10_share: float) -> str:
    cols = [
        ("Rank", "Rank", None),
        ("Broker", "Broker", lambda v: f"Broker {esc(v)}"),
        ("Total Trading Value", "Total Trading Value", fmt_money),
        ("Market Share %", "Market Share", fmt_pct),
    ]
    table_html = render_table(df_rows(top_10_broker_concentration), cols)
    return f"""
    <section id="concentration" class="report-section">
      <h2>Broker Concentration</h2>
      <p class="section-note">
        The top 10 brokers by trading value together account for
        <strong>{fmt_pct(combined_top_10_share)}</strong> of total market turnover on the latest trading date.
      </p>
      {table_html}
    </section>
    """


# ## 5.9 Script Scanner — Precompute for Every Traded Stock


# In[45]:

def precompute_scanner_data(cleaned_latest_floorsheet: pd.DataFrame) -> dict:
    """Run analyze_script() for every symbol traded on the latest date and
    return a JSON-serializable dict keyed by symbol."""
    symbols = sorted(cleaned_latest_floorsheet["symbol"].dropna().unique().tolist())
    data = {}
    for sym in symbols:
        result = analyze_script(sym, cleaned_latest_floorsheet)
        data[sym] = {
            "overview": json_safe(result["overview"]),
            "top_buyer_brokers": json_safe(result["top_buyer_brokers"]),
            "top_seller_brokers": json_safe(result["top_seller_brokers"]),
            "broker_vs_stock": json_safe(
                result["broker_vs_stock"].sort_values("broker_market_share_pct", ascending=False).head(15)
            ),
            "dominance": json_safe(result["dominance"]),
            "buyer_seller_balance": json_safe(result["buyer_seller_balance"].head(15)),
        }
    return data


# ## 5.10 Historical Broker Analysis — Precompute for Every Active Broker


# In[46]:

def precompute_history_data(broker_ids: list, clean_floorsheet_full: pd.DataFrame,
                             accumulation_ranking: pd.DataFrame) -> dict:
    """Run analyze_broker_history() + related Part-4 functions for every broker id
    and return a JSON-serializable dict keyed by (string) broker id."""
    ranking_lookup = accumulation_ranking.set_index("Broker").to_dict(orient="index")
    data = {}
    for bid in broker_ids:
        bid = int(bid)
        history = analyze_broker_history(bid, clean_floorsheet_full)
        top_purchased = compute_broker_top_stocks_by_period(bid, side="buy", df=clean_floorsheet_full, top_n=10)
        top_sold = compute_broker_top_stocks_by_period(bid, side="sell", df=clean_floorsheet_full, top_n=10)

        rank_info = ranking_lookup.get(bid, {})

        # Compare Broker & Script: per-period, per-symbol buy/sell breakdown for this broker,
        # keyed by Symbol for O(1) client-side lookup. Purely additive — doesn't touch any
        # existing key or computation above.
        by_stock = {}
        for label, n_days in PERIOD_DEFINITIONS.items():
            period_df = get_period_df(n_days, clean_floorsheet_full)
            detail = _broker_period_symbol_breakdown(period_df, bid)
            by_stock[label] = {
                rec["Symbol"]: json_safe({k: v for k, v in rec.items() if k != "Symbol"})
                for rec in detail.to_dict(orient="records")
            }

        data[str(bid)] = {
            "broker": bid,
            "by_period": json_safe(history["by_period"]),
            "top_purchased": {label: json_safe(df) for label, df in top_purchased.items()},
            "top_sold": {label: json_safe(df) for label, df in top_sold.items()},
            "accumulation_score": json_safe(rank_info.get("Accumulation Score")),
            "persistence_count": json_safe(rank_info.get("Persistence Count")),
            "activity_type": rank_info.get("Activity Type"),
            "by_stock": by_stock,
        }
    return data


# ## 5.10b Historical Script Analysis — Precompute for Every Traded Symbol
# Same idea as `precompute_history_data()` above, but keyed by symbol via `analyze_script_history()`
# (Part 4) so the report's historical-analysis section can look up a script exactly like it looks
# up a broker, and render both together for a broker-vs-script comparison.


# In[46b]:

def precompute_script_history_data(symbols: list, clean_floorsheet_full: pd.DataFrame) -> dict:
    """Run analyze_script_history() for every symbol and return a JSON-serializable
    dict keyed by symbol, mirroring precompute_history_data()'s broker structure."""
    data = {}
    for sym in symbols:
        history = analyze_script_history(sym, clean_floorsheet_full)
        data[sym] = {
            "symbol": sym,
            "by_period": json_safe(history["by_period"]),
            "top_buyers": {label: json_safe(df) for label, df in history["top_buyers"].items()},
            "top_sellers": {label: json_safe(df) for label, df in history["top_sellers"].items()},
        }
    return data


# ## 5.11 Broker Intelligence Summary — Insight Generation


# In[47]:

def _stock_side_dominance(df: pd.DataFrame, side: str) -> pd.DataFrame:
    broker_col = "buyer" if side == "buy" else "seller"
    grp = df.groupby(["symbol", broker_col])["amount"].sum().reset_index()
    grp = grp.rename(columns={broker_col: "broker"})
    totals = df.groupby("symbol")["amount"].sum().rename("total_value")
    grp = grp.merge(totals, on="symbol")
    grp["pct"] = np.where(grp["total_value"] > 0, grp["amount"] / grp["total_value"] * 100, 0.0)
    top_per_symbol = (
        grp.sort_values(["symbol", "pct"], ascending=[True, False])
        .groupby("symbol", as_index=False)
        .first()
    )
    return top_per_symbol.sort_values("pct", ascending=False).reset_index(drop=True)


def _combined_stock_concentration(df: pd.DataFrame) -> pd.DataFrame:
    """Top broker's share of a stock's COMBINED (buy+sell) turnover, per stock."""
    long_buy = df[["symbol", "buyer", "amount"]].rename(columns={"buyer": "broker"})
    long_sell = df[["symbol", "seller", "amount"]].rename(columns={"seller": "broker"})
    long_df = pd.concat([long_buy, long_sell], ignore_index=True)
    grp = long_df.groupby(["symbol", "broker"])["amount"].sum().reset_index()
    totals = df.groupby("symbol")["amount"].sum().rename("total_value")
    grp = grp.merge(totals, on="symbol")
    grp["pct"] = np.where(grp["total_value"] > 0, grp["amount"] / grp["total_value"] * 100, 0.0)
    top_per_symbol = (
        grp.sort_values(["symbol", "pct"], ascending=[True, False])
        .groupby("symbol", as_index=False)
        .first()
    )
    return top_per_symbol.sort_values("pct", ascending=False).reset_index(drop=True)


def generate_insights(cleaned_latest_floorsheet: pd.DataFrame, top_10_net_buyers: pd.DataFrame,
                       top_10_net_sellers: pd.DataFrame, broker_activity_score: pd.DataFrame,
                       broker_sector_summary: pd.DataFrame, broker_accumulation_ranking: pd.DataFrame) -> list:
    insights = []

    if len(top_10_net_buyers):
        r = top_10_net_buyers.iloc[0]
        insights.append(
            f"{fmt_broker_id(r['Broker'])} shows the strongest net buying activity on the latest trading date, "
            f"with a net value of {fmt_money(r['Net Value'])}."
        )
    if len(top_10_net_sellers):
        r = top_10_net_sellers.iloc[0]
        insights.append(
            f"{fmt_broker_id(r['Broker'])} shows the strongest net selling activity on the latest trading date, "
            f"with a net value of {fmt_money(r['Net Value'])}."
        )
    if len(broker_activity_score):
        r = broker_activity_score.iloc[0]
        insights.append(
            f"{fmt_broker_id(r['broker'])} shows the highest overall market participation "
            f"(activity score {r['activity_score']:.1f}/100), reflecting a combination of trading size, "
            f"transaction frequency and breadth of stocks covered."
        )

    conc = _combined_stock_concentration(cleaned_latest_floorsheet)
    if len(conc):
        r = conc.iloc[0]
        insights.append(
            f"{esc(r['symbol'])} shows the most concentrated broker activity of the day &mdash; "
            f"Broker {esc(int(r['broker']))} alone accounts for {fmt_pct(r['pct'])} of its combined turnover."
        )

    acc_dom = _stock_side_dominance(cleaned_latest_floorsheet, side="buy")
    if len(acc_dom):
        r = acc_dom.iloc[0]
        insights.append(
            f"{esc(r['symbol'])} shows the strongest single-broker buying accumulation activity &mdash; "
            f"Broker {esc(int(r['broker']))} represents {fmt_pct(r['pct'])} of its total buy-side value."
        )
    dist_dom = _stock_side_dominance(cleaned_latest_floorsheet, side="sell")
    if len(dist_dom):
        r = dist_dom.iloc[0]
        insights.append(
            f"{esc(r['symbol'])} shows the strongest single-broker distribution activity &mdash; "
            f"Broker {esc(int(r['broker']))} represents {fmt_pct(r['pct'])} of its total sell-side value."
        )

    n_periods = len(PERIOD_DEFINITIONS)
    period_labels_str = "/".join(PERIOD_DEFINITIONS.keys())
    persistent_acc = broker_accumulation_ranking[broker_accumulation_ranking["Persistence Count"] == n_periods]
    if len(persistent_acc):
        r = persistent_acc.sort_values("Accumulation Score", ascending=False).iloc[0]
        insights.append(
            f"{fmt_broker_id(r['Broker'])} shows persistent accumulation activity, remaining a net buyer across "
            f"all {n_periods} rolling periods ({period_labels_str}) with an accumulation score of {r['Accumulation Score']:.1f}."
        )
    persistent_dist = broker_accumulation_ranking[broker_accumulation_ranking["Persistence Count"] == 0]
    if len(persistent_dist):
        r = persistent_dist.sort_values("Accumulation Score", ascending=True).iloc[0]
        insights.append(
            f"{fmt_broker_id(r['Broker'])} shows persistent distribution activity, remaining a net seller across "
            f"all {n_periods} rolling periods ({period_labels_str}) with an accumulation score of {r['Accumulation Score']:.1f}."
        )

    sector_totals = broker_sector_summary.groupby("sector")[["buy_value", "sell_value", "net_value"]].sum()
    if len(sector_totals):
        buy_sector = sector_totals["net_value"].idxmax()
        sell_sector = sector_totals["net_value"].idxmin()
        insights.append(
            f"The {esc(buy_sector)} sector shows the strongest net broker buying activity across all brokers today."
        )
        insights.append(
            f"The {esc(sell_sector)} sector shows the strongest net broker selling activity across all brokers today."
        )

    return insights


# ## 5.11b Insight & Methodology Section Rendering


# In[48]:

def build_insights_section(insights: list) -> str:
    items = "".join(f"<li>{txt}</li>" for txt in insights)
    return f"""
    <section id="insights" class="report-section">
      <h2>Broker Intelligence Summary</h2>
      <p class="section-note">Automatically generated observations. These describe observed transaction activity only
        &mdash; they are not price forecasts or investment recommendations.</p>
      <ul class="insight-list">{items}</ul>
    </section>
    """


def build_methodology_section() -> str:
    return """
    <section id="methodology" class="report-section">
      <h2>Methodology &amp; Disclaimer</h2>
      <ul class="methodology-list">
        <li>Floorsheet data is transaction-level data: each row is a single matched trade with a buyer broker and a seller broker.</li>
        <li>Buyer/seller broker figures represent broker-side transaction (execution) activity only.</li>
        <li>This analysis does not identify the ultimate investor behind any trade &mdash; brokers execute orders on behalf of clients.</li>
        <li>Cumulative broker buy/sell quantities should not be interpreted as actual broker or client holdings.</li>
        <li>Missing or invalid floorsheet values are handled during preprocessing; rows failing critical validation are excluded and reported.</li>
        <li>Historical rolling windows (1D/3D/7D) use the most recent available <em>trading</em> dates, not calendar days, so weekends and market holidays are automatically skipped.</li>
        <li>All wording in this report describes observed trading activity ("net buying activity", "accumulation activity") and never predicts future price direction or guarantees investment outcomes.</li>
      </ul>
    </section>
    """


# ## 5.12 Report CSS (Embedded Stylesheet)


# In[49]:

REPORT_CSS = """
:root {
  --navy: #0f2540;
  --navy-light: #16375e;
  --heading: #0f2540;
  --slate: #3c4a5e;
  --bg: #f4f6f9;
  --card-bg: #ffffff;
  --row-alt: #fafbfd;
  --row-hover: #eef3fa;
  --border: #e1e6ed;
  --green: #0f8a5f;
  --green-bg: #e6f6ef;
  --red: #c0392b;
  --red-bg: #fbeae8;
  --text: #1c2733;
  --text-mute: #5b6b7d;
  --accent: #1f6feb;
  --radius: 10px;
  --nav-h: 56px;
  --shadow: rgba(15,37,64,0.06);
}
:root[data-theme="dark"] {
  --navy: #22304A;
  --navy-light: #7FB3E8;
  --heading: #FFFFFF;
  --slate: #93A1B8;
  --bg: #0B1220;
  --card-bg: #111A2B;
  --row-alt: #0F1729;
  --row-hover: #0F1729;
  --border: #22304A;
  --green: #3DDC84;
  --green-bg: #0F2A1E;
  --red: #FF6B6B;
  --red-bg: #2C1414;
  --text: #FFFFFF;
  --text-mute: #93A1B8;
  --accent: #5B9BD5;
  --shadow: rgba(0,0,0,0.4);
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  font-size: 14px;
  line-height: 1.5;
  transition: background .15s, color .15s;
}
.container { max-width: 1320px; margin: 0 auto; padding: 24px 20px 80px; }

#topnav {
  position: sticky; top: 0; z-index: 110; background: var(--card-bg);
  border-bottom: 1px solid var(--border); height: var(--nav-h); transition: background .15s;
}
#topnav .top-inner {
  max-width: 1320px; margin: 0 auto; padding: 0 20px;
  display: flex; align-items: center; justify-content: space-between; height: 100%; gap: 16px;
}
.brand { font-weight: 800; font-size: 15px; letter-spacing: .2px; color: var(--heading); white-space: nowrap; }
#navlinks { display: flex; gap: 2px; }
#navlinks a {
  white-space: nowrap; padding: 8px 12px; border-radius: 8px; font-size: 12.5px; font-weight: 600;
  color: var(--slate); text-decoration: none; transition: .15s;
}
#navlinks a:hover, #navlinks a.active { background: var(--bg); color: var(--heading); }
.navtools { display: flex; align-items: center; gap: 8px; }
.icon-btn {
  border: 1px solid var(--border); background: var(--bg); color: var(--heading);
  width: 34px; height: 34px; border-radius: 8px; display: flex; align-items: center; justify-content: center;
  cursor: pointer; font-size: 15px;
}
.icon-btn:hover { border-color: var(--accent); }
#menuToggle { display: none; }
@media (max-width: 860px) {
  #navlinks {
    display: none; position: absolute; top: var(--nav-h); left: 0; right: 0; background: var(--card-bg);
    flex-direction: column; border-bottom: 1px solid var(--border); padding: 8px; max-height: 70vh; overflow-y: auto;
  }
  #navlinks.open { display: flex; }
  #menuToggle { display: flex; }
}

.report-header {
  background: var(--card-bg);
  border: 1px solid var(--border);
  color: var(--text);
  border-radius: var(--radius);
  padding: 28px 32px;
  margin-bottom: 20px;
}
.report-header h1 { margin: 0 0 8px; font-size: 26px; font-weight: 700; letter-spacing: .2px; color: var(--heading); }
.header-meta { display: flex; flex-wrap: wrap; gap: 20px; font-size: 13.5px; color: var(--text-mute); margin-bottom: 14px; }
.header-meta strong { color: var(--text); font-weight: 600; }
.methodology-note { font-size: 12.5px; color: var(--text-mute); max-width: 900px; margin: 0; }

.subnav {
  position: sticky; top: var(--nav-h); z-index: 50;
  background: var(--card-bg); border: 1px solid var(--border); border-radius: var(--radius);
  padding: 8px 10px; margin-bottom: 20px;
  display: flex; flex-wrap: wrap; gap: 4px;
  box-shadow: 0 1px 3px var(--shadow);
}
.subnav a {
  color: var(--slate); text-decoration: none; font-size: 12.5px; font-weight: 600;
  padding: 7px 11px; border-radius: 6px; white-space: nowrap;
}
.subnav a:hover { background: var(--bg); color: var(--heading); }

.kpi-grid {
  display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 24px;
}
.kpi-card {
  background: var(--card-bg); border: 1px solid var(--border); border-radius: var(--radius);
  padding: 16px 18px;
}
.kpi-label { font-size: 11.5px; text-transform: uppercase; letter-spacing: .5px; color: var(--text-mute); font-weight: 600; margin-bottom: 6px; }
.kpi-value { font-size: 19px; font-weight: 700; color: var(--heading); }
.kpi-sub { font-size: 12px; color: var(--text-mute); margin-top: 4px; }

.report-section {
  background: var(--card-bg); border: 1px solid var(--border); border-radius: var(--radius);
  padding: 22px 24px; margin-bottom: 20px; scroll-margin-top: 70px;
}
.report-section h2 { margin: 0 0 6px; font-size: 18px; color: var(--heading); }
.report-section h3 { margin: 18px 0 8px; font-size: 14.5px; color: var(--slate); }
.section-note { color: var(--text-mute); font-size: 12.8px; margin: 0 0 14px; }

.two-col { display: grid; grid-template-columns: 1fr 1fr; gap: 24px; }
.two-col > div { min-width: 0; }
.history-panels { display: flex; flex-direction: column; gap: 28px; }
.history-panels > div { min-width: 0; }
.history-panels > div + div { border-top: 1px solid var(--border); padding-top: 24px; }

.stacked-rows > div { margin-bottom: 22px; }
.stacked-rows > div:last-child { margin-bottom: 0; }

.search-box { margin-bottom: 12px; }
.search-box input.row-filter {
  width: 100%; max-width: 360px; padding: 8px 12px; border: 1px solid var(--border);
  border-radius: 6px; font-size: 13px; background: var(--card-bg); color: var(--text);
}

table.sortable-table th.sortable { cursor: pointer; user-select: none; }
table.sortable-table th.sortable:hover { background: var(--navy-light); }
.sort-arrow { display: inline-block; margin-left: 4px; font-size: 9px; }

.table-wrap { overflow-x: auto; -webkit-overflow-scrolling: touch; border: 1px solid var(--border); border-radius: 8px; }

/* Top 10 Net Buyers / Net Sellers tables: force both-axis scrolling so the
   table stays fully responsive on narrow screens instead of squeezing columns. */
.activity-scroll-wrap { width: 100%; min-width: 0; overflow-x: auto; -webkit-overflow-scrolling: touch; }
.activity-scroll-wrap .table-wrap { max-height: 380px; overflow-y: auto; min-width: 0; }
@media (max-width: 700px) {
  .activity-scroll-wrap .table-wrap { max-height: 320px; }
}

.view-all-wrap { text-align: center; padding: 10px 0 2px; }
.view-all-btn {
  background: var(--card-bg); border: 1px solid var(--accent); color: var(--accent);
  border-radius: 20px; padding: 6px 18px; font-size: 12.5px; font-weight: 600; cursor: pointer;
}
.view-all-btn:hover { background: var(--accent); color: #fff; }
table.kv-table { min-width: 0; max-width: 420px; }
table.kv-table td.kv-key { font-weight: 600; color: var(--slate); width: 1%; }
table.data-table { width: 100%; border-collapse: collapse; font-size: 12.8px; min-width: 560px; }
table.data-table th {
  position: sticky; top: 0; background: var(--navy); color: #fff;
  text-align: left; padding: 9px 10px; font-weight: 600; font-size: 11.8px;
  text-transform: uppercase; letter-spacing: .3px; white-space: nowrap;
}
table.data-table td { padding: 8px 10px; border-top: 1px solid var(--border); white-space: nowrap; }
table.data-table tbody tr:nth-child(even) { background: var(--row-alt); }
table.data-table tbody tr:hover { background: var(--row-hover); }

table.matrix-table th, table.matrix-table td { text-align: center; }
.matrix-wrap { max-height: 420px; }

.badge {
  display: inline-block; padding: 2px 8px; border-radius: 12px; font-weight: 700; font-size: 12px;
}
.badge.pos { background: var(--green-bg); color: var(--green); }
.badge.neg { background: var(--red-bg); color: var(--red); }

.expand-block { margin-top: 14px; }
.expand-block summary {
  cursor: pointer; font-weight: 600; color: var(--accent); font-size: 13px; padding: 6px 0;
}

.insight-list { margin: 0; padding-left: 20px; }
.insight-list li { margin-bottom: 8px; font-size: 13.3px; }

.methodology-list { margin: 0; padding-left: 20px; }
.methodology-list li { margin-bottom: 8px; font-size: 12.8px; color: var(--text-mute); }

/* Scanner & Historical selectors */
.control-row { display: flex; flex-wrap: wrap; align-items: center; gap: 12px; margin-bottom: 16px; }
.control-row label { font-weight: 600; font-size: 12.8px; color: var(--slate); }
.control-row select, .control-row input[type="text"] {
  padding: 7px 10px; border: 1px solid var(--border); border-radius: 6px; font-size: 13px;
  background: var(--card-bg); color: var(--text); min-width: 160px;
}
.mini-kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 10px; margin-bottom: 18px; }
.mini-kpi { background: var(--bg); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; }
.mini-kpi .mk-label { font-size: 10.8px; text-transform: uppercase; color: var(--text-mute); font-weight: 600; }
.mini-kpi .mk-value { font-size: 15px; font-weight: 700; color: var(--heading); margin-top: 2px; }

.period-tabs { display: flex; gap: 6px; margin: 14px 0 10px; }
.period-tab {
  border: 1px solid var(--border); background: var(--card-bg); padding: 6px 14px; border-radius: 20px;
  font-size: 12.5px; font-weight: 600; cursor: pointer; color: var(--slate);
}
.period-tab.active { background: var(--navy); border-color: var(--navy); color: #fff; }

.subblock-title { font-size: 13px; font-weight: 700; color: var(--slate); margin: 16px 0 6px; }
.empty-note { color: var(--text-mute); font-size: 12.8px; font-style: italic; padding: 10px 0; }

footer.report-footer { text-align: center; color: var(--text-mute); font-size: 11.8px; padding: 20px 0 0; }

@media (max-width: 900px) {
  .kpi-grid { grid-template-columns: repeat(2, 1fr); }
  .two-col { grid-template-columns: 1fr; }
}
@media (max-width: 560px) {
  .kpi-grid { grid-template-columns: 1fr 1fr; }
  .container { padding: 14px 10px 60px; }
  .report-header { padding: 20px; }
  .report-section { padding: 16px; }
}
"""


# ## 5.13 Report JavaScript (Interactive Scanner & Historical Analysis)


# In[50]:

REPORT_JS = """
(function () {
  "use strict";

  function esc(v) {
    if (v === null || v === undefined) return "";
    return String(v)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }
  function isNum(v) { return typeof v === "number" && isFinite(v); }
  function fmtInt(v) {
    if (!isNum(v)) return "-";
    return Math.round(v).toLocaleString("en-US");
  }
  function fmtMoney(v) {
    if (!isNum(v)) return "-";
    return "Rs. " + v.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  }
  function fmtPct(v) {
    if (!isNum(v)) return "-";
    return v.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 }) + "%";
  }
  function fmtRatio(v) {
    if (v === null || v === undefined) return "-";
    if (!isFinite(v)) return "&#8734;";
    if (!isNum(v)) return "-";
    return v.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  }
  function netBadge(v, isQty) {
    if (!isNum(v)) return "-";
    var cls = v >= 0 ? "pos" : "neg";
    var arrow = v >= 0 ? "&#9650;" : "&#9660;";
    var body = isQty ? fmtInt(Math.abs(v)) : fmtMoney(Math.abs(v));
    return '<span class="badge ' + cls + '">' + arrow + " " + body + "</span>";
  }
  function boolFlag(v) {
    return v ? '<span class="badge pos">&#10003;</span>' : '<span class="badge neg">&#8212;</span>';
  }

  // type: 'text' | 'int' | 'money' | 'pct' | 'net' | 'netQty' | 'ratio' | 'bool'
  function fmtCell(val, type) {
    switch (type) {
      case "int": return fmtInt(val);
      case "money": return fmtMoney(val);
      case "pct": return fmtPct(val);
      case "net": return netBadge(val, false);
      case "netQty": return netBadge(val, true);
      case "ratio": return fmtRatio(val);
      case "bool": return boolFlag(val);
      case "broker": return "Broker " + esc(val);
      default: return esc(val);
    }
  }

  function renderTable(elId, rows, cols) {
    var el = document.getElementById(elId);
    if (!el) return;
    if (!rows || !rows.length) {
      el.innerHTML = '<p class="empty-note">No data available.</p>';
      return;
    }
    var thead = "<tr>" + cols.map(function (c) { return "<th>" + esc(c[1]) + "</th>"; }).join("") + "</tr>";
    var body = rows.map(function (row) {
      var cells = cols.map(function (c) {
        return "<td>" + fmtCell(row[c[0]], c[2]) + "</td>";
      }).join("");
      return "<tr>" + cells + "</tr>";
    }).join("");
    el.innerHTML = '<div class="table-wrap"><table class="data-table">' +
      "<thead>" + thead + "</thead><tbody>" + body + "</tbody></table></div>";
    applyTableScrollLimits(el);
  }

  function renderMiniKpis(elId, items) {
    var el = document.getElementById(elId);
    if (!el) return;
    el.innerHTML = items.map(function (it) {
      return '<div class="mini-kpi"><div class="mk-label">' + esc(it[0]) +
        '</div><div class="mk-value">' + it[1] + "</div></div>";
    }).join("");
  }

  // ---------------------------------------------------------------
  // Script Broker Scanner data (window.SCANNER_DATA, latest trading date only) —
  // merged into the "Script Only" panel of Broker & Script Historical Analysis
  // below, alongside analyze_script_history(). Its own top-10 buyer/seller broker
  // tables are dropped here since the historical panel already shows top buyer/
  // seller brokers (per selected period); only the non-duplicate parts (overview,
  // broker-vs-stock comparison, dominance, buyer/seller balance) are rendered.
  // ---------------------------------------------------------------

  function renderScriptLatestDay(symbol) {
    var d = window.SCANNER_DATA[symbol];
    if (!d) {
      renderScriptLatestDayEmpty();
      return;
    }
    var ov = d.overview;
    renderMiniKpis("historyScriptOverview", [
      ["Sector", esc(ov.sector)],
      ["Total Trading Value", fmtMoney(ov.total_traded_value)],
      ["Total Quantity", fmtInt(ov.total_quantity)],
      ["Transactions", fmtInt(ov.total_transactions)],
      ["Active Buyer Brokers", fmtInt(ov.active_buyer_brokers)],
      ["Active Seller Brokers", fmtInt(ov.active_seller_brokers)],
      ["Average Traded Rate", fmtMoney(ov.average_traded_rate)],
    ]);

    renderTable("historyScriptBrokerVsStock", d.broker_vs_stock, [
      ["broker", "Broker", "broker"], ["buy_value", "Buy Value", "money"],
      ["sell_value", "Sell Value", "money"], ["net_value", "Net Value", "net"],
      ["broker_buy_share_pct", "Buy Share %", "pct"], ["broker_sell_share_pct", "Sell Share %", "pct"],
      ["broker_market_share_pct", "Market Share %", "pct"],
    ]);
    renderTable("historyScriptBalance", d.buyer_seller_balance, [
      ["Broker", "Broker", "broker"], ["Buy Value", "Buy Value", "money"],
      ["Sell Value", "Sell Value", "money"], ["Net Value", "Net Value", "net"],
      ["Buy/Sell Ratio", "Buy/Sell Ratio", "ratio"],
      ["Net % of Stock Trading Value", "Net % of Stock", "pct"],
      ["Classification", "Classification", "text"],
    ]);

    var dom = document.getElementById("historyScriptDominance");
    if (dom) {
      var dm = d.dominance;
      dom.innerHTML =
        "Top buyer broker holds <strong>" + fmtPct(dm.top_buyer_broker_share_pct) +
        "</strong> of stock value; top 3 buyer brokers combined hold <strong>" +
        fmtPct(dm.top_3_buyer_broker_share_pct) + "</strong>. Top seller broker holds <strong>" +
        fmtPct(dm.top_seller_broker_share_pct) + "</strong>; top 3 seller brokers combined hold <strong>" +
        fmtPct(dm.top_3_seller_broker_share_pct) + "</strong>.";
    }
  }

  function renderScriptLatestDayEmpty() {
    var msg = '<p class="empty-note">No trades recorded for this symbol on the latest trading date.</p>';
    ["historyScriptOverview", "historyScriptBrokerVsStock", "historyScriptBalance"].forEach(function (id) {
      var el = document.getElementById(id);
      if (el) el.innerHTML = msg;
    });
    var dom = document.getElementById("historyScriptDominance");
    if (dom) dom.innerHTML = "";
  }

  // ---------------------------------------------------------------
  // Broker & Script Historical Analysis
  // ---------------------------------------------------------------
  var historyBrokers = Object.keys(window.HISTORY_DATA || {}).sort(function (a, b) { return Number(a) - Number(b); });
  var historyScripts = Object.keys(window.SCRIPT_HISTORY_DATA || {}).sort();
  var currentHistoryPeriod = "1D";
  var currentHistoryMode = "broker"; // "broker" | "script" | "compare"

  // ---- Broker side ------------------------------------------------

  function renderHistoryByPeriod(d) {
    renderTable("historyByPeriod", d.by_period, [
      ["Period", "Period", "text"], ["Buy Quantity", "Buy Qty", "int"],
      ["Sell Quantity", "Sell Qty", "int"], ["Net Quantity", "Net Qty", "netQty"],
      ["Buy Value", "Buy Value", "money"], ["Sell Value", "Sell Value", "money"],
      ["Net Value", "Net Value", "net"], ["Transactions", "Txns", "int"],
      ["Stocks Traded", "Stocks Traded", "int"],
    ]);
    var scoreEl = document.getElementById("historyAccumulationScore");
    if (scoreEl) {
      if (d.accumulation_score !== null && d.accumulation_score !== undefined) {
        scoreEl.innerHTML =
          "Recency-weighted accumulation score: <strong>" + Number(d.accumulation_score).toFixed(1) +
          "</strong> / 100 &nbsp;&middot;&nbsp; Persistence count: <strong>" + esc(d.persistence_count) +
          "/" + (window.PERIOD_COUNT || 5) + "</strong> &nbsp;&middot;&nbsp; " + esc(d.activity_type || "");
      } else {
        scoreEl.innerHTML = "";
      }
    }
  }

  function renderHistoryPeriodTables(d, period) {
    renderTable("historyTopPurchased", (d.top_purchased || {})[period] || [], [
      ["Rank", "Rank", "int"], ["Symbol", "Symbol", "text"], ["Sector", "Sector", "text"],
      ["Quantity", "Quantity", "int"], ["Value", "Value", "money"], ["Average Rate", "Avg Rate", "money"],
    ]);
    renderTable("historyTopSold", (d.top_sold || {})[period] || [], [
      ["Rank", "Rank", "int"], ["Symbol", "Symbol", "text"], ["Sector", "Sector", "text"],
      ["Quantity", "Quantity", "int"], ["Value", "Value", "money"], ["Average Rate", "Avg Rate", "money"],
    ]);
  }

  function renderHistory(brokerId) {
    var d = window.HISTORY_DATA[String(brokerId)];
    if (!d) return;
    renderHistoryByPeriod(d);
    renderHistoryPeriodTables(d, currentHistoryPeriod);
  }

  function resolveHistoryBroker(raw) {
    var q = (raw || "").trim();
    if (!q) return null;
    if (window.HISTORY_DATA[q]) return q;
    // Accept either a bare id ("12") or the suggested label ("Broker 12").
    var digits = q.replace(/[^0-9]/g, "");
    if (digits && window.HISTORY_DATA[digits]) return digits;
    return null;
  }

  function showHistoryHint(query) {
    var hint = document.getElementById("historySelectHint");
    if (!hint) return;
    var example = historyBrokers.length ? (" Try Broker " + historyBrokers[0] + ".") : "";
    hint.style.display = "";
    hint.textContent = "No broker found for \\u201c" + query + "\\u201d." + example;
    ["historyByPeriod", "historyTopPurchased", "historyTopSold"].forEach(function (id) {
      var el = document.getElementById(id);
      if (el) el.innerHTML = "";
    });
    var scoreEl = document.getElementById("historyAccumulationScore");
    if (scoreEl) scoreEl.innerHTML = "";
  }

  function hideHistoryHint() {
    var hint = document.getElementById("historySelectHint");
    if (hint) hint.style.display = "none";
  }

  // ---- Script side --------------------------------------------------

  function renderScriptHistoryByPeriod(d) {
    renderTable("historyScriptByPeriod", d.by_period, [
      ["Period", "Period", "text"], ["Traded Quantity", "Traded Qty", "int"],
      ["Traded Value", "Traded Value", "money"], ["Average Rate", "Avg Rate", "money"],
      ["Transactions", "Txns", "int"], ["Buyer Brokers", "Buyer Brokers", "int"],
      ["Seller Brokers", "Seller Brokers", "int"],
    ]);
  }

  function renderScriptHistoryPeriodTables(d, period) {
    renderTable("historyScriptTopBuyers", (d.top_buyers || {})[period] || [], [
      ["Rank", "Rank", "int"], ["Broker", "Broker", "broker"],
      ["Quantity", "Quantity", "int"], ["Value", "Value", "money"], ["Average Rate", "Avg Rate", "money"],
      ["% of Total Stock Value", "% of Stock Value", "pct"],
    ]);
    renderTable("historyScriptTopSellers", (d.top_sellers || {})[period] || [], [
      ["Rank", "Rank", "int"], ["Broker", "Broker", "broker"],
      ["Quantity", "Quantity", "int"], ["Value", "Value", "money"], ["Average Rate", "Avg Rate", "money"],
      ["% of Total Stock Value", "% of Stock Value", "pct"],
    ]);
  }

  function renderScriptHistory(symbol) {
    var d = window.SCRIPT_HISTORY_DATA[symbol];
    if (!d) return;
    renderScriptHistoryByPeriod(d);
    renderScriptHistoryPeriodTables(d, currentHistoryPeriod);
    renderScriptLatestDay(symbol);
  }

  function resolveHistoryScript(raw) {
    var q = (raw || "").trim();
    if (!q) return null;
    if (window.SCRIPT_HISTORY_DATA[q]) return q;
    var upper = q.toUpperCase();
    var match = historyScripts.filter(function (s) { return s.toUpperCase() === upper; });
    return match.length ? match[0] : null;
  }

  function showHistoryScriptHint(query) {
    var hint = document.getElementById("historyScriptSelectHint");
    if (!hint) return;
    var example = historyScripts.length ? (" Try " + historyScripts[0] + ".") : "";
    hint.style.display = "";
    hint.textContent = "No script found for \\u201c" + query + "\\u201d." + example;
    ["historyScriptByPeriod", "historyScriptTopBuyers", "historyScriptTopSellers",
     "historyScriptOverview", "historyScriptBrokerVsStock", "historyScriptBalance"].forEach(function (id) {
      var el = document.getElementById(id);
      if (el) el.innerHTML = "";
    });
    var dom = document.getElementById("historyScriptDominance");
    if (dom) dom.innerHTML = "";
  }

  function hideHistoryScriptHint() {
    var hint = document.getElementById("historyScriptSelectHint");
    if (hint) hint.style.display = "none";
  }

  // ---- Mode / visibility --------------------------------------------

  function updateHistoryVisibility() {
    var brokerControl = document.getElementById("historyBrokerControl");
    var scriptControl = document.getElementById("historyScriptControl");
    var brokerPanel = document.getElementById("historyBrokerPanel");
    var scriptPanel = document.getElementById("historyScriptPanel");
    var comparePanel = document.getElementById("historyComparePanel");
    var isCompare = currentHistoryMode === "compare";
    var showBroker = currentHistoryMode === "broker" || isCompare;
    var showScript = currentHistoryMode === "script" || isCompare;
    if (brokerControl) brokerControl.style.display = showBroker ? "" : "none";
    if (scriptControl) scriptControl.style.display = showScript ? "" : "none";
    if (brokerPanel) brokerPanel.style.display = currentHistoryMode === "broker" ? "" : "none";
    if (scriptPanel) scriptPanel.style.display = currentHistoryMode === "script" ? "" : "none";
    if (comparePanel) comparePanel.style.display = isCompare ? "" : "none";
    if (!showBroker) hideHistoryHint();
    if (!showScript) hideHistoryScriptHint();
  }

  // ---- Compare Broker & Script (key-value summary) -------------------

  var HISTORY_PERIODS = ["1D", "3D", "7D"];

  function renderCompareTable(brokerId, symbol, period) {
    var el = document.getElementById("historyCompareTable");
    if (!el) return;
    var bd = window.HISTORY_DATA[String(brokerId)];
    var stock = bd && bd.by_stock && bd.by_stock[period] ? bd.by_stock[period][symbol] : null;
    if (!stock) {
      var otherPeriods = [];
      if (bd && bd.by_stock) {
        HISTORY_PERIODS.forEach(function (p) {
          if (p !== period && bd.by_stock[p] && bd.by_stock[p][symbol]) otherPeriods.push(p);
        });
      }
      var hint = otherPeriods.length
        ? (" This broker has recorded activity in " + esc(symbol) + " during: " +
           esc(otherPeriods.join(", ")) + " &mdash; try switching periods.")
        : "";
      el.innerHTML = '<p class="empty-note">Broker ' + esc(brokerId) + " has no recorded trades in " +
        esc(symbol) + " during the " + esc(period) + " window." + hint + "</p>";
      return;
    }
    var rows = [
      ["Buy Quantity", fmtCell(stock.buy_quantity, "int")],
      ["Sell Quantity", fmtCell(stock.sell_quantity, "int")],
      ["Net Quantity (Buy &minus; Sell)", fmtCell(stock.net_quantity, "netQty")],
      ["Buy Value", fmtCell(stock.buy_value, "money")],
      ["Sell Value", fmtCell(stock.sell_value, "money")],
      ["Net Value (Buy &minus; Sell)", fmtCell(stock.net_value, "net")],
      ["Average Buy Rate", fmtCell(stock.avg_buy_rate, "money")],
      ["Average Sell Rate", fmtCell(stock.avg_sell_rate, "money")],
      ["Buy Transactions", fmtCell(stock.buy_transactions, "int")],
      ["Sell Transactions", fmtCell(stock.sell_transactions, "int")],
      ["Position", esc(stock.position || "")],
    ];
    var body = rows.map(function (r) {
      return '<tr><td class="kv-key">' + r[0] + "</td><td>" + r[1] + "</td></tr>";
    }).join("");
    el.innerHTML = '<div class="table-wrap"><table class="data-table kv-table">' +
      "<tbody>" + body + "</tbody></table></div>";
    applyTableScrollLimits(el);
  }

  function refreshCompare() {
    var el = document.getElementById("historyCompareTable");
    var brokerInput = document.getElementById("historySelect");
    var scriptInput = document.getElementById("historyScriptSelect");
    if (!el || !brokerInput || !scriptInput) return;
    var brokerId = resolveHistoryBroker(brokerInput.value);
    var symbol = resolveHistoryScript(scriptInput.value);
    if (brokerId && symbol) {
      renderCompareTable(brokerId, symbol, currentHistoryPeriod);
    } else {
      var missing = !brokerId && !symbol ? "a broker and a script" : (!brokerId ? "a valid broker" : "a valid script");
      el.innerHTML = '<p class="empty-note">Enter ' + esc(missing) + " to compare.</p>";
    }
  }

  function refreshHistory() {
    var brokerInput = document.getElementById("historySelect");
    var scriptInput = document.getElementById("historyScriptSelect");
    if (currentHistoryMode === "broker" && brokerInput) {
      var brokerId = resolveHistoryBroker(brokerInput.value);
      if (brokerId) { hideHistoryHint(); renderHistory(brokerId); }
      else { showHistoryHint(brokerInput.value); }
    }
    if (currentHistoryMode === "script" && scriptInput) {
      var symbol = resolveHistoryScript(scriptInput.value);
      if (symbol) { hideHistoryScriptHint(); renderScriptHistory(symbol); }
      else { showHistoryScriptHint(scriptInput.value); }
    }
    if (currentHistoryMode === "compare") {
      hideHistoryHint();
      hideHistoryScriptHint();
      refreshCompare();
    }
  }

  function initHistory() {
    var input = document.getElementById("historySelect");
    var scriptInput = document.getElementById("historyScriptSelect");
    if (!input && !scriptInput) return;

    var listEl = document.getElementById("historyBrokerList");
    if (listEl) {
      listEl.innerHTML = historyBrokers.map(function (b) {
        return '<option value="Broker ' + esc(b) + '"></option>';
      }).join("");
    }
    var scriptListEl = document.getElementById("historyScriptList");
    if (scriptListEl) {
      scriptListEl.innerHTML = historyScripts.map(function (s) {
        return '<option value="' + esc(s) + '"></option>';
      }).join("");
    }

    if (input) {
      input.addEventListener("input", refreshHistory);
      input.addEventListener("change", refreshHistory);
    }
    if (scriptInput) {
      scriptInput.addEventListener("input", refreshHistory);
      scriptInput.addEventListener("change", refreshHistory);
    }

    var modeTabs = document.querySelectorAll("#historyModeTabs .period-tab");
    modeTabs.forEach(function (tab) {
      tab.addEventListener("click", function () {
        modeTabs.forEach(function (t) { t.classList.remove("active"); });
        tab.classList.add("active");
        currentHistoryMode = tab.getAttribute("data-mode");
        updateHistoryVisibility();
        refreshHistory();
      });
    });

    var periodTabs = document.querySelectorAll("#historyPeriodTabs .period-tab");
    periodTabs.forEach(function (tab) {
      tab.addEventListener("click", function () {
        periodTabs.forEach(function (t) { t.classList.remove("active"); });
        tab.classList.add("active");
        currentHistoryPeriod = tab.getAttribute("data-period");
        refreshHistory();
      });
    });

    updateHistoryVisibility();

    if (input && historyBrokers.length) {
      input.value = "Broker " + historyBrokers[0];
    }
    if (scriptInput && historyScripts.length) {
      scriptInput.value = historyScripts[0];
    }
    refreshHistory();
  }

  // ---------------------------------------------------------------
  // Generic client-side row search/filter (search boxes)
  // ---------------------------------------------------------------
  function initRowFilters() {
    var inputs = document.querySelectorAll("input.row-filter");
    inputs.forEach(function (input) {
      var targets = (input.getAttribute("data-target") || "")
        .split(",").map(function (s) { return s.trim(); }).filter(Boolean);
      var cols = (input.getAttribute("data-cols") || "")
        .split(",").map(function (s) { return parseInt(s, 10); }).filter(function (n) { return !isNaN(n); });
      input.addEventListener("input", function () {
        var q = input.value.trim().toLowerCase();
        targets.forEach(function (tid) {
          var table = document.getElementById(tid);
          if (!table) return;
          var rows = table.querySelectorAll("tbody tr");
          rows.forEach(function (row) {
            if (q === "") {
              row.style.display = "";
              return;
            }
            var cells = row.querySelectorAll("td");
            var haystack;
            if (cols.length) {
              haystack = cols.map(function (i) { return cells[i] ? cells[i].textContent : ""; }).join(" ");
            } else {
              haystack = row.textContent;
            }
            row.style.display = haystack.toLowerCase().indexOf(q) === -1 ? "none" : "";
          });
        });
      });
    });
  }

  // ---------------------------------------------------------------
  // Scrollable tables: every table with more than 8 rows is capped to a fixed
  // height that shows exactly 8 rows (header + 8 body rows), scrollable inside
  // for the rest, plus a "View All" button underneath that expands it fully
  // ("Show Less" re-collapses it back to 8 rows). Height is measured from the
  // actual rendered row sizes so it stays exact regardless of font/content.
  // ---------------------------------------------------------------
  var scrollWrapCounter = 0;

  function applyTableScrollLimits(root) {
    var scope = (root && root.querySelectorAll) ? root : document;
    var wraps = (scope.classList && scope.classList.contains("table-wrap"))
      ? [scope]
      : scope.querySelectorAll(".table-wrap");
    wraps.forEach(function (wrap) {
      var table = wrap.querySelector("table");
      if (!table) return;
      var thead = table.querySelector("thead");
      var bodyRows = table.querySelectorAll("tbody tr");
      var existingBtnWrap = (wrap.nextElementSibling && wrap.nextElementSibling.classList.contains("view-all-wrap"))
        ? wrap.nextElementSibling : null;

      if (!thead || bodyRows.length <= 8) {
        wrap.style.maxHeight = "";
        wrap.style.overflowY = "";
        wrap.removeAttribute("data-capped-height");
        wrap.removeAttribute("data-expanded");
        if (existingBtnWrap) existingBtnWrap.remove();
        return;
      }

      var headH = thead.getBoundingClientRect().height;
      var rowsH = 0;
      for (var i = 0; i < 8; i++) {
        rowsH += bodyRows[i].getBoundingClientRect().height;
      }
      var cappedHeight = Math.ceil(headH + rowsH);
      wrap.setAttribute("data-capped-height", cappedHeight);
      if (!wrap.id) {
        scrollWrapCounter += 1;
        wrap.id = "tblwrap-" + scrollWrapCounter;
      }

      var total = bodyRows.length;
      var isExpanded = wrap.getAttribute("data-expanded") === "true";
      wrap.style.maxHeight = isExpanded ? "none" : cappedHeight + "px";
      wrap.style.overflowY = isExpanded ? "visible" : "auto";

      if (existingBtnWrap) {
        var btn = existingBtnWrap.querySelector(".view-all-btn");
        if (btn) {
          btn.setAttribute("data-target", wrap.id);
          btn.setAttribute("data-total", total);
          btn.textContent = isExpanded ? "Show Less" : ("View All (" + total + " rows)");
        }
      } else {
        wrap.insertAdjacentHTML(
          "afterend",
          '<div class="view-all-wrap"><button type="button" class="view-all-btn" ' +
          'data-target="' + esc(wrap.id) + '" data-total="' + total + '">' +
          (isExpanded ? "Show Less" : "View All (" + total + " rows)") + "</button></div>"
        );
      }
    });
  }

  function initViewAllButtons() {
    // Delegated on document (not per-button) so this also works for buttons created
    // after the fact on the Script Broker Scanner / Broker Historical Analysis tables.
    document.addEventListener("click", function (e) {
      var btn = e.target.closest ? e.target.closest(".view-all-btn") : null;
      if (!btn) return;
      var wrap = document.getElementById(btn.getAttribute("data-target"));
      if (!wrap) return;
      var expanded = wrap.getAttribute("data-expanded") === "true";
      if (expanded) {
        wrap.removeAttribute("data-expanded");
        var capped = wrap.getAttribute("data-capped-height");
        wrap.style.maxHeight = capped ? capped + "px" : "";
        wrap.style.overflowY = "auto";
        btn.textContent = "View All (" + btn.getAttribute("data-total") + " rows)";
      } else {
        wrap.setAttribute("data-expanded", "true");
        wrap.style.maxHeight = "none";
        wrap.style.overflowY = "visible";
        btn.textContent = "Show Less";
      }
    });
  }

  // ---------------------------------------------------------------
  // Populate each search box's dropdown suggestion list from the values
  // actually present in the column(s) it filters, so typing (or the native
  // dropdown arrow) offers real brokers/scripts to pick from.
  // ---------------------------------------------------------------
  function initSearchSuggestions(root) {
    var scope = (root && root.querySelectorAll) ? root : document;
    scope.querySelectorAll("input.row-filter").forEach(function (input) {
      var listId = input.getAttribute("list");
      if (!listId) return;
      var datalist = document.getElementById(listId);
      if (!datalist) return;
      var targets = (input.getAttribute("data-target") || "")
        .split(",").map(function (s) { return s.trim(); }).filter(Boolean);
      var cols = (input.getAttribute("data-cols") || "")
        .split(",").map(function (s) { return parseInt(s, 10); }).filter(function (n) { return !isNaN(n); });
      var seen = {};
      targets.forEach(function (tid) {
        var table = document.getElementById(tid);
        if (!table) return;
        table.querySelectorAll("tbody tr").forEach(function (row) {
          var cells = row.querySelectorAll("td");
          var vals = cols.length
            ? cols.map(function (i) { return cells[i] ? cells[i].textContent.trim() : ""; })
            : [row.textContent.trim()];
          vals.forEach(function (v) { if (v) seen[v] = true; });
        });
      });
      var options = Object.keys(seen).sort();
      datalist.innerHTML = options.map(function (v) { return '<option value="' + esc(v) + '"></option>'; }).join("");
    });
  }

  // ---------------------------------------------------------------
  // Generic click-to-sort tables (e.g. Buy Value / Sell Value columns)
  // ---------------------------------------------------------------
  function initSortableTables() {
    document.querySelectorAll("table.sortable-table").forEach(function (table) {
      var tbody = table.querySelector("tbody");
      if (!tbody) return;
      var headers = table.querySelectorAll("th[data-key]");
      headers.forEach(function (th) {
        th.addEventListener("click", function () {
          var key = th.getAttribute("data-key");
          var nextDir = th.getAttribute("data-dir") === "desc" ? "asc" : "desc";
          headers.forEach(function (t) {
            t.removeAttribute("data-dir");
            var arrow = t.querySelector(".sort-arrow");
            if (arrow) arrow.innerHTML = "";
          });
          th.setAttribute("data-dir", nextDir);
          var arrow = th.querySelector(".sort-arrow");
          if (arrow) arrow.innerHTML = nextDir === "desc" ? " &#9660;" : " &#9650;";
          var rows = Array.prototype.slice.call(tbody.querySelectorAll("tr"));
          rows.sort(function (r1, r2) {
            var c1 = r1.querySelector('td[data-key="' + key + '"]');
            var c2 = r2.querySelector('td[data-key="' + key + '"]');
            var v1 = c1 ? (parseFloat(c1.getAttribute("data-value")) || 0) : 0;
            var v2 = c2 ? (parseFloat(c2.getAttribute("data-value")) || 0) : 0;
            return nextDir === "desc" ? v2 - v1 : v1 - v2;
          });
          rows.forEach(function (r) { tbody.appendChild(r); });
        });
      });
    });
  }

  function initThemeToggle() {
    var root = document.documentElement;
    var btn = document.getElementById("themeToggle");
    if (!btn) return;

    function currentTheme() {
      return root.getAttribute("data-theme") === "light" ? "light" : "dark";
    }
    function applyIcon(theme) {
      btn.innerHTML = theme === "dark" ? "&#9790;" : "&#9728;";
      var label = theme === "dark" ? "Switch to light mode" : "Switch to dark mode";
      btn.title = label;
      btn.setAttribute("aria-label", label);
    }

    applyIcon(currentTheme());

    btn.addEventListener("click", function () {
      var next = currentTheme() === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      try { localStorage.setItem("nepse-theme", next); } catch (e) {}
      applyIcon(next);
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    var menuToggle = document.getElementById("menuToggle");
    var navlinks = document.getElementById("navlinks");
    if (menuToggle && navlinks) {
      menuToggle.addEventListener("click", function () { navlinks.classList.toggle("open"); });
      navlinks.querySelectorAll("a").forEach(function (l) {
        l.addEventListener("click", function () { navlinks.classList.remove("open"); });
      });
    }
    initThemeToggle();
    initHistory();
    initRowFilters();
    initSearchSuggestions(document);
    initSortableTables();
    applyTableScrollLimits(document);
    initViewAllButtons();
    window.addEventListener("resize", function () { applyTableScrollLimits(document); });
  });
})();
"""


# ## 5.14 Historical Analysis — HTML Shell + Sub-navigation
#
# The standalone "Script Broker Scanner" section (analyze_script(), latest trading
# date only) has been merged into the "Script Only" tab below rather than kept as
# its own section. Its top-10 buyer/seller broker tables are dropped here since
# this panel already shows top buyer/seller brokers per selected period; only the
# non-duplicate parts — overview KPIs, broker-vs-stock comparison, dominance note,
# and buyer/seller balance — are carried over, driven by the same symbol input
# used for the rolling-period history (no separate selector).


# In[51]:

def build_historical_shell_html() -> str:
    return """
    <section id="historical-analysis" class="report-section">
      <h2>Broker &amp; Script Historical Analysis</h2>
      <p class="section-note">Look up a broker ID, a stock symbol, or both together to compare rolling-period
      (1D/3D/7D) activity — buy/sell stats, top traded stocks or top brokers per period, and (for
      brokers) cross-period persistence. Updates instantly, no page reload.</p>

      <div class="period-tabs" id="historyModeTabs">
        <button type="button" class="period-tab active" data-mode="broker">Broker Only</button>
        <button type="button" class="period-tab" data-mode="script">Script Only</button>
        <button type="button" class="period-tab" data-mode="compare">Compare Broker &amp; Script</button>
      </div>

      <div class="control-row" id="historyBrokerControl">
        <label for="historySelect">Select Broker</label>
        <input type="text" id="historySelect" list="historyBrokerList" value=""
               placeholder="e.g. Broker 12 or 12" autocomplete="off">
        <datalist id="historyBrokerList"></datalist>
      </div>
      <p id="historySelectHint" class="empty-note" style="display:none;"></p>

      <div class="control-row" id="historyScriptControl" style="display:none;">
        <label for="historyScriptSelect">Enter Stock Symbol</label>
        <input type="text" id="historyScriptSelect" list="historyScriptList" value=""
               placeholder="e.g. Shivm" autocomplete="off">
        <datalist id="historyScriptList"></datalist>
      </div>
      <p id="historyScriptSelectHint" class="empty-note" style="display:none;"></p>

      <div class="period-tabs" id="historyPeriodTabs">
        <button type="button" class="period-tab active" data-period="1D">1D</button>
        <button type="button" class="period-tab" data-period="3D">3D</button>
        <button type="button" class="period-tab" data-period="7D">7D</button>
      </div>

      <div id="historyPanels" class="history-panels">
        <div id="historyBrokerPanel">
          <div class="subblock-title">Broker &mdash; Rolling-Period Activity</div>
          <div id="historyByPeriod"></div>
          <p id="historyAccumulationScore" class="section-note"></p>
          <div class="subblock-title">Top Purchased Stocks (selected period)</div>
          <div id="historyTopPurchased"></div>
          <div class="subblock-title">Top Sold Stocks (selected period)</div>
          <div id="historyTopSold"></div>
        </div>
        <div id="historyScriptPanel" style="display:none;">
          <div class="subblock-title">Script &mdash; Overview (Latest Trading Date)</div>
          <div id="historyScriptOverview" class="mini-kpis"></div>
          <div class="subblock-title">Script &mdash; Rolling-Period Activity</div>
          <div id="historyScriptByPeriod"></div>
          <div class="subblock-title">Top Buyer Brokers (selected period)</div>
          <div id="historyScriptTopBuyers"></div>
          <div class="subblock-title">Top Seller Brokers (selected period)</div>
          <div id="historyScriptTopSellers"></div>
          <div class="subblock-title">Broker Buy/Sell Comparison &amp; Share of Total Stock Trading (Latest Trading Date)</div>
          <div id="historyScriptBrokerVsStock"></div>
          <p id="historyScriptDominance" class="section-note"></p>
          <div class="subblock-title">Buyer/Seller Balance Classification (Latest Trading Date)</div>
          <div id="historyScriptBalance"></div>
        </div>
        <div id="historyComparePanel" style="display:none;">
          <div class="subblock-title">Broker Activity in Selected Script (selected period)</div>
          <div id="historyCompareTable"></div>
        </div>
      </div>
    </section>
    """


# ## 5.15 Sub-navigation Links


# In[52]:

SUBNAV_LINKS = [
    ("broker-activity", "Broker Activity"),
    ("concentration", "Concentration"),
    ("purchase-matrix", "Purchase Matrix"),
    ("selling-matrix", "Selling Matrix"),
    ("historical-analysis", "Historical Analysis"),
    ("sector-analysis", "Sector Analysis"),
    ("insights", "Insights"),
    ("methodology", "Methodology"),
]


def build_subnav_html() -> str:
    links = "".join(f'<a href="#{anchor}">{esc(label)}</a>' for anchor, label in SUBNAV_LINKS)
    return f'<nav class="subnav">{links}</nav>'


# ## 5.16 Full HTML Assembly


# In[53]:

def assemble_html_report(latest_date, generated_at, validation_summary: pd.DataFrame,
                          top_10_buyer_brokers: pd.DataFrame, top_10_seller_brokers: pd.DataFrame,
                          broker_summary: pd.DataFrame, broker_concentration: pd.DataFrame,
                          top_10_broker_concentration: pd.DataFrame, combined_top_10_share: float,
                          top_buyer_stock_matrix: pd.DataFrame, broker_stock_buy_detail: pd.DataFrame,
                          top_10_buyer_ids_by_net_value: list, top_seller_stock_matrix: pd.DataFrame,
                          broker_stock_sell_detail: pd.DataFrame, top_10_seller_ids_by_net_value: list,
                          top_buyer_sector_analysis: pd.DataFrame, top_seller_sector_analysis: pd.DataFrame,
                          insights: list, scanner_data: dict, history_data: dict,
                          script_history_data: dict) -> str:
    vrow = validation_summary.to_dict(orient="records")[0]
    top_buyer_row = top_10_buyer_brokers.iloc[0].to_dict()
    top_seller_row = top_10_seller_brokers.iloc[0].to_dict()
    top_active_row = broker_summary.sort_values("total_trading_value", ascending=False).iloc[0].to_dict()

    site_nav_html = build_site_nav_html()
    header_html = build_header_html(latest_date, generated_at)
    kpi_html = build_kpi_section(vrow, top_buyer_row, top_seller_row, top_active_row, combined_top_10_share)
    activity_html = build_broker_activity_section(top_10_buyer_brokers, top_10_seller_brokers, broker_concentration)
    concentration_html = build_concentration_section(top_10_broker_concentration, combined_top_10_share)
    purchase_html = build_purchase_matrix_section(
        top_buyer_stock_matrix, broker_stock_buy_detail, top_10_buyer_ids_by_net_value
    )
    selling_html = build_selling_matrix_section(
        top_seller_stock_matrix, broker_stock_sell_detail, top_10_seller_ids_by_net_value
    )
    sector_html = build_sector_section(top_buyer_sector_analysis, top_seller_sector_analysis)
    historical_html = build_historical_shell_html()
    insights_html = build_insights_section(insights)
    methodology_html = build_methodology_section()
    subnav_html = build_subnav_html()

    scanner_json = json.dumps(json_safe(scanner_data))
    history_json = json.dumps(json_safe(history_data))
    script_history_json = json.dumps(json_safe(script_history_data))
    period_count = len(PERIOD_DEFINITIONS)

    html = f"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>NEPSE Broker Analysis &mdash; {esc(pd.Timestamp(latest_date).strftime('%Y-%m-%d'))}</title>
<script>
(function () {{
  try {{
    var saved = localStorage.getItem("nepse-theme");
    if (saved === "light" || saved === "dark") {{
      document.documentElement.setAttribute("data-theme", saved);
    }}
  }} catch (e) {{}}
}})();
</script>
<style>{REPORT_CSS}</style>
</head>
<body>
{site_nav_html}
<div class="container">
  {header_html}
  {kpi_html}
  {subnav_html}
  {activity_html}
  {concentration_html}
  {purchase_html}
  {selling_html}
  {historical_html}
  {sector_html}
  {insights_html}
  {methodology_html}
  <footer class="report-footer">Generated automatically from NEPSE floorsheet data. For informational purposes only &mdash; not investment advice.</footer>
</div>
<script>
window.SCANNER_DATA = {scanner_json};
window.HISTORY_DATA = {history_json};
window.SCRIPT_HISTORY_DATA = {script_history_json};
window.PERIOD_COUNT = {period_count};
</script>
<script>{REPORT_JS}</script>
</body>
</html>
"""
    return html


# ## 5.17 Main Entry Point & File Export


# In[54]:

def generate_broker_html_report() -> dict:
    """
    Build the full standalone NEPSE Broker Analysis HTML report and write it to
    reports/html_report/YYYY-MM-DD-nepse_broker_analysis.html (date = latest_date,
    never hardcoded). Returns a small status dict.
    """
    global combined_top_10_share

    combined_top_10_share = top_10_broker_concentration["Market Share %"].sum()

    scanner_data = precompute_scanner_data(cleaned_latest_floorsheet)

    history_broker_ids = sorted(
        set(int(b) for b in broker_summary["broker"].tolist())
        | set(int(b) for b in broker_accumulation_ranking["Broker"].tolist())
    )
    history_data = precompute_history_data(history_broker_ids, clean_floorsheet_full, broker_accumulation_ranking)

    script_history_symbols = sorted(clean_floorsheet_full["symbol"].dropna().unique().tolist())
    script_history_data = precompute_script_history_data(script_history_symbols, clean_floorsheet_full)

    insights = generate_insights(
        cleaned_latest_floorsheet, top_10_buyer_brokers, top_10_seller_brokers,
        broker_activity_score, broker_sector_summary, broker_accumulation_ranking,
    )

    # pd.Timestamp.now() would be naive server time — on the GitHub Actions runner
    # that's UTC, not Nepal time, so capture it explicitly in Asia/Kathmandu (NPT,
    # UTC+5:45) rather than trusting the CI machine's local clock.
    generated_at = pd.Timestamp.now(tz="Asia/Kathmandu")

    html = assemble_html_report(
        latest_date, generated_at, validation_summary,
        top_10_buyer_brokers, top_10_seller_brokers,
        broker_summary, broker_concentration, top_10_broker_concentration, combined_top_10_share,
        top_buyer_stock_matrix, broker_stock_buy_detail, top_10_buyer_ids_by_net_value,
        top_seller_stock_matrix, broker_stock_sell_detail, top_10_seller_ids_by_net_value,
        top_buyer_sector_analysis, top_seller_sector_analysis,
        insights, scanner_data, history_data, script_history_data,
    )

    output_dir = REPORT_OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{pd.Timestamp(latest_date).strftime('%Y-%m-%d')}-nepse_broker_analysis.html"
    output_path = output_dir / filename
    output_path.write_text(html, encoding="utf-8")

    status = {
        "Latest Date": pd.Timestamp(latest_date).strftime("%Y-%m-%d"),
        "Output Path": str(output_path),
        "Number of Brokers": int(broker_summary["broker"].nunique()),
        "Number of Stocks": int(cleaned_latest_floorsheet["symbol"].nunique()),
        "Report Status": "SUCCESS",
    }
    return status


_report_status = generate_broker_html_report()
print("NEPSE Broker Analysis report generated:")
for k, v in _report_status.items():
    print(f"  {k}: {v}")


# ## Summary of Part 5 Reusable Outputs
#
# | Name | Description |
# |---|---|
# | `json_safe(obj)` | Recursively makes any DataFrame/dict/numpy/Timestamp value JSON-serializable |
# | `render_table(rows, columns)` | Generic Python-side HTML table renderer used by every static section |
# | `build_header_html`, `build_kpi_section` | Report header and KPI-card row |
# | `build_broker_activity_section` | Top 10 Net Buyers / Sellers tables with market-share column |
# | `build_purchase_matrix_section`, `build_selling_matrix_section` | Top-10×top-10 matrices + expandable detail tables |
# | `build_sector_section`, `build_concentration_section` | Sector breakdown and broker concentration tables |
# | `precompute_scanner_data(df)` | Runs `analyze_script()` for every traded symbol, JSON-ready |
# | `precompute_history_data(ids, df, ranking)` | Runs `analyze_broker_history()` + period/persistence helpers for every broker, JSON-ready |
# | `generate_insights(...)` | Produces the Broker Intelligence Summary bullet list |
# | `REPORT_CSS`, `REPORT_JS` | Embedded stylesheet and vanilla-JS interactivity (selectors, tabs) — no external dependencies |
# | `assemble_html_report(...)` | Combines every section into the final HTML document |
# | **`generate_broker_html_report()`** | Single entry point — builds everything and writes the dated output file |
#
# Running the final cell above both generates the file and prints the required completion summary (Latest Date, Output Path, Number of Brokers, Number of Stocks, Report Status).