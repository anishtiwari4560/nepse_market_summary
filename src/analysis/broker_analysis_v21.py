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
# The output file is always named from the **detected** `latest_date` (never hardcoded) and written to `reports/show/broker.html` (overwritten on every run). The generated HTML is fully standalone — it does not require Jupyter, a server, or an internet connection to view (no CDN links are used).


# ## 5.1 Report Configuration


# In[37]:

import json
import math

# Integrated-site output: one fixed file, overwritten on every run (no date-stamped filename).
# PROJECT_ROOT is defined in Part 1 (E:\nepse-market-report when run from the project tree).
OUTPUT_DIR = PROJECT_ROOT / "reports" / "show"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_HTML = OUTPUT_DIR / "broker.html"
REPORT_OUTPUT_DIR = OUTPUT_DIR      # kept for backward compatibility with any code that referenced it
REPORT_GENERATED_AT = pd.Timestamp.now()
SITE_NAME = "NEPSE MARKET INTELLIGENCE"
SITE_SUBTITLE = "Integrated Market Research Dashboard"
PAGE_NAME = "Broker Analysis"
ACTIVE_PAGE_HREF = "broker.html"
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


# ## 5.2b Additional Formatting Helpers (dashboard)


# In[38b]:

def fmt_compact(x) -> str:
    """Compact magnitude for chart labels (K / M / B). Exact values stay in tables and tooltips."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "-"
    if math.isnan(v) or math.isinf(v):
        return "-"
    a = abs(v)
    sign = "-" if v < 0 else ""
    for div, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if a >= div:
            return f"{sign}{a / div:,.2f}{suffix}"
    return f"{sign}{a:,.0f}"


def fmt_score(x) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "-"
    if math.isnan(v) or math.isinf(v):
        return "-"
    return f"{v:,.1f}"


def score_bar(x) -> str:
    """0-100 score rendered as a small bar plus the number."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "-"
    if math.isnan(v) or math.isinf(v):
        return "-"
    w = max(0.0, min(100.0, v))
    return f'<span class="score"><span class="score-track"><i style="width:{w:.1f}%"></i></span>{v:,.1f}</span>'


def activity_badge(label) -> str:
    """Badge for the descriptive (non-attributive) activity_type labels."""
    text = "" if label is None else str(label)
    low = text.lower()
    if "accumulation" in low or "net buying" in low:
        cls = "pos"
    elif "distribution" in low or "net selling" in low:
        cls = "neg"
    else:
        cls = "neutral"
    return f'<span class="badge {cls}">{esc(text)}</span>'


def classification_badge(label) -> str:
    text = "" if label is None else str(label)
    low = text.lower()
    cls = "pos" if "buyer" in low else ("neg" if "seller" in low else "neutral")
    return f'<span class="badge {cls}">{esc(text)}</span>'


def net_class(value) -> str:
    try:
        return "pos" if float(value) >= 0 else "neg"
    except (TypeError, ValueError):
        return "neutral"


# ## 5.3 Generic HTML Table Renderer


# In[39]:

# Formatters whose output is a number. Their columns get the `num` class (right-aligned,
# tabular figures) so numeric columns line up consistently in every table.
NUMERIC_FORMATTERS = (fmt_int, fmt_money, fmt_pct, fmt_ratio, net_badge, net_qty_badge, fmt_score, score_bar)


def _num_attr(fmt, extra: str = "") -> str:
    is_num = fmt is not None and any(fmt is f for f in NUMERIC_FORMATTERS)
    classes = " ".join(c for c in (extra, "num" if is_num else "") if c)
    return f' class="{classes}"' if classes else ""


def _table_wrap(inner: str, extra_class: str = "") -> str:
    cls = ("table-wrap " + extra_class).strip()
    return f'<div class="{cls}" tabindex="0" role="region" aria-label="Scrollable data table">{inner}</div>'


def render_table(rows, columns, table_class="data-table", empty_msg="No data available.", table_id=None):
    """
    rows: list[dict]
    columns: list of (key, label, formatter_or_None)
    """
    if not rows:
        return f'<p class="empty-note">{esc(empty_msg)}</p>'
    thead = "<tr>" + "".join(f"<th{_num_attr(fmt)}>{esc(label)}</th>" for _, label, fmt in columns) + "</tr>"
    body_parts = []
    for row in rows:
        cells = []
        for key, _label, fmt in columns:
            val = row.get(key)
            cells.append(f"<td{_num_attr(fmt)}>{fmt(val) if fmt else esc(val)}</td>")
        body_parts.append("<tr>" + "".join(cells) + "</tr>")
    tbody = "".join(body_parts)
    id_attr = f' id="{esc(table_id)}"' if table_id else ""
    return _table_wrap(f'<table class="{table_class}"{id_attr}><thead>{thead}</thead><tbody>{tbody}</tbody></table>')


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
    for key, label, fmt in columns:
        if key in sortable_keys:
            thead_cells.append(
                f'<th data-key="{esc(key)}"{_num_attr(fmt, "sortable")}>{esc(label)}<span class="sort-arrow"></span></th>'
            )
        else:
            thead_cells.append(f"<th{_num_attr(fmt)}>{esc(label)}</th>")
    thead = "<tr>" + "".join(thead_cells) + "</tr>"
    body_parts = []
    for row in rows:
        cells = []
        for key, _label, fmt in columns:
            val = row.get(key)
            content = fmt(val) if fmt else esc(val)
            if key in sortable_keys:
                raw = val if isinstance(val, (int, float)) and pd.notna(val) else 0
                cells.append(f'<td data-key="{esc(key)}" data-value="{raw}"{_num_attr(fmt)}>{content}</td>')
            else:
                cells.append(f"<td{_num_attr(fmt)}>{content}</td>")
        body_parts.append("<tr>" + "".join(cells) + "</tr>")
    tbody = "".join(body_parts)
    return _table_wrap(
        f'<table class="{table_class} sortable-table" id="{esc(table_id)}">'
        f"<thead>{thead}</thead><tbody>{tbody}</tbody></table>"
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
        f'list="{esc(list_id)}" autocomplete="off" aria-label="{esc(placeholder)}" '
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
    return render_table(rows, columns, table_class=table_class, empty_msg=empty_msg, table_id=table_id)


def df_rows(df: pd.DataFrame) -> list:
    return df.to_dict(orient="records")


def render_df_table(df: pd.DataFrame, table_id: str = None, empty_msg: str = "No data available.") -> str:
    """Render a DataFrame whose columns follow the Part 4 naming (Rank, Broker, '<P> Net Value',
    '<P> Net Qty', 'Accumulation Score', 'Persistence Count', 'Activity Type', ...). Values are
    shown as computed; only the display formatting is chosen from the column name."""
    cols = []
    for c in df.columns:
        name = str(c)
        if name == "Broker":
            cols.append((c, name, lambda v: fmt_broker_id(v)))
        elif name.endswith("Net Value"):
            cols.append((c, name, net_badge))
        elif name.endswith("Net Qty") or name.endswith("Net Quantity"):
            cols.append((c, name, net_qty_badge))
        elif name == "Accumulation Score":
            cols.append((c, name, score_bar))
        elif name in ("Persistence Count", "Rank"):
            cols.append((c, name, fmt_int))
        elif name == "Activity Type":
            cols.append((c, name, activity_badge))
        else:
            cols.append((c, name, None))
    return render_table(df_rows(df), cols, table_id=table_id, empty_msg=empty_msg)


# ## 5.3b Native HTML/CSS Charts (no external libraries)
# Pure markup + CSS bars. There is nothing to initialise or resize, so they render correctly the
# moment a dashboard view becomes visible. Each chart sits beside the table holding the exact values.


# In[39b]:

def _finite(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if (math.isnan(v) or math.isinf(v)) else v


def chart_legend(items) -> str:
    return '<div class="legend">' + "".join(
        f'<span class="lg"><i class="sw {cls}"></i>{esc(label)}</span>' for cls, label in items
    ) + "</div>"


def chart_diverging(items, aria: str = "") -> str:
    """items: [(label, signed_value)]. Positive bars extend right (green), negative left (red)."""
    vals = [(_l, _finite(_v)) for _l, _v in items]
    mx = max((abs(v) for _l, v in vals if v is not None), default=0)
    if not vals or mx == 0:
        return '<p class="empty-note">No data available.</p>'
    rows = []
    for label, v in vals:
        v = 0.0 if v is None else v
        w = abs(v) / mx * 100
        pos = v >= 0
        left = "" if pos else f'<i class="b-fill neg" style="width:{w:.1f}%"></i>'
        right = f'<i class="b-fill pos" style="width:{w:.1f}%"></i>' if pos else ""
        text = ("+" if pos else "-") + fmt_compact(abs(v))
        rows.append(
            f'<div class="dbar" title="{esc(label)}: {esc(fmt_money(v))}">'
            f'<span class="b-label">{esc(label)}</span>'
            f'<span class="b-track"><span class="b-half b-left">{left}</span><span class="b-half b-right">{right}</span></span>'
            f'<span class="b-val {"pos" if pos else "neg"}">{esc(text)}</span></div>'
        )
    return f'<div class="chart" role="img" aria-label="{esc(aria)}">{"".join(rows)}</div>'


def chart_pairs(items, aria: str = "") -> str:
    """items: [(label, buy_value, sell_value)] -> two thin bars per row (green buy, red sell)."""
    vals = [(l, _finite(b) or 0.0, _finite(s) or 0.0) for l, b, s in items]
    mx = max((max(b, s) for _l, b, s in vals), default=0)
    if not vals or mx == 0:
        return '<p class="empty-note">No data available.</p>'
    rows = []
    for label, b, s in vals:
        rows.append(
            f'<div class="pbar" title="{esc(label)} - buy {esc(fmt_money(b))} / sell {esc(fmt_money(s))}">'
            f'<span class="b-label">{esc(label)}</span><span class="p-bars">'
            f'<span class="p-row"><span class="b-track"><i class="b-fill pos" style="width:{b / mx * 100:.1f}%"></i></span><em>{esc(fmt_compact(b))}</em></span>'
            f'<span class="p-row"><span class="b-track"><i class="b-fill neg" style="width:{s / mx * 100:.1f}%"></i></span><em>{esc(fmt_compact(s))}</em></span>'
            f"</span></div>"
        )
    return (chart_legend([("pos", "Buy value"), ("neg", "Sell value")]) +
            f'<div class="chart" role="img" aria-label="{esc(aria)}">{"".join(rows)}</div>')


def chart_share(items, aria: str = "", cls: str = "accent", suffix: str = "%") -> str:
    """items: [(label, value, display_text)] -> single-series horizontal bars scaled to the max value."""
    vals = [(l, _finite(v) or 0.0, t) for l, v, t in items]
    mx = max((v for _l, v, _t in vals), default=0)
    if not vals or mx <= 0:
        return '<p class="empty-note">No data available.</p>'
    rows = []
    for label, v, text in vals:
        rows.append(
            f'<div class="sbar" title="{esc(label)}: {esc(text)}"><span class="b-label">{esc(label)}</span>'
            f'<span class="b-track"><i class="b-fill {esc(cls)}" style="width:{v / mx * 100:.1f}%"></i></span>'
            f'<span class="b-val">{esc(text)}</span></div>'
        )
    return f'<div class="chart" role="img" aria-label="{esc(aria)}">{"".join(rows)}</div>'


# ## 5.4 Dashboard Shell — Views, Sidebar Navigation, Header


# In[40]:

# One navigation system for the whole dashboard: (hash, sidebar label, view title, subtitle, icon key).
DASHBOARD_VIEWS = [
    ("overview", "Broker Overview", "Broker Overview",
     "Snapshot of the latest trading date: turnover, participation and the leading brokers.", "overview"),
    ("broker-activity", "Broker Activity & Market Concentration", "Broker Activity & Market Concentration",
     "Net buyers and sellers, buy versus sell value, activity score and market-share concentration.", "activity"),
    ("purchase", "Purchase Analysis", "Purchase Analysis",
     "Top buyer brokers and the stocks they bought, with the full broker-by-stock buy detail.", "purchase"),
    ("selling", "Selling Analysis", "Selling Analysis",
     "Top seller brokers and the stocks they sold, with the full broker-by-stock sell detail.", "selling"),
    ("sector", "Sector Analysis", "Sector Analysis",
     "Where broker buy and sell value was concentrated, by sector.", "sector"),
    ("historical-analysis", "Broker Historical Analysis", "Broker Historical Analysis",
     "Rolling 1D / 3D / 7D broker and stock activity over the most recent available trading dates.", "historical"),
    ("scanner", "Stock / Script Broker Scanner", "Stock / Script Broker Scanner",
     "Pick any stock traded on the latest date to see which brokers drove its turnover.", "scanner"),
    ("intelligence", "Broker Intelligence", "Broker Intelligence",
     "Observations generated from the report's own calculations, grouped by theme.", "intelligence"),
    ("methodology", "Methodology & Data Validation", "Methodology & Data Validation",
     "How the figures are built, what was checked, and the limits of the data.", "methodology"),
]

# Old in-page anchors (and shorthand) that should still land on the right view.
LEGACY_VIEW_ALIASES = {
    "concentration": "broker-activity",
    "purchase-matrix": "purchase",
    "selling-matrix": "selling",
    "sector-analysis": "sector",
    "insights": "intelligence",
    "historical": "historical-analysis",
    "script-scanner": "scanner",
    "methodology-validation": "methodology",
}

# Links to the sibling reports in the same site (unchanged from the previous top navigation).
# Shared site navigation: (relative href, label, icon key). Identical on all three reports; relative
# URLs because index.html, broker.html and tech_signal.html live in the same directory.
EXTERNAL_REPORT_LINKS = [
    ("index.html", "Market Summary", "site-summary"),
    ("broker.html", "Broker Analysis", "site-broker"),
    ("tech_signal.html", "Technical Analysis", "site-technical"),
]

NAV_ICONS = {
    "overview": '<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/>',
    "activity": '<polyline points="3 12 7 12 10 4 14 20 17 12 21 12"/>',
    "purchase": '<line x1="7" y1="17" x2="17" y2="7"/><polyline points="8 7 17 7 17 16"/>',
    "selling": '<line x1="7" y1="7" x2="17" y2="17"/><polyline points="17 8 17 17 8 17"/>',
    "sector": '<path d="M21 12A9 9 0 1 1 12 3v9z"/><path d="M15 3.5A9 9 0 0 1 20.5 9H15z"/>',
    "historical": '<circle cx="12" cy="12" r="9"/><polyline points="12 7 12 12 15 14"/>',
    "scanner": '<circle cx="11" cy="11" r="7"/><line x1="21" y1="21" x2="16.5" y2="16.5"/>',
    "intelligence": '<path d="M9 18h6"/><path d="M10 21h4"/><path d="M12 3a6 6 0 0 0-4 10.5c.7.7 1 1.5 1 2.5h6c0-1 .3-1.8 1-2.5A6 6 0 0 0 12 3z"/>',
    "methodology": '<path d="M6 3h9l4 4v14H6z"/><polyline points="15 3 15 7 19 7"/><line x1="9" y1="12" x2="16" y2="12"/><line x1="9" y1="16" x2="16" y2="16"/>',
    "site-summary": '<path d="M3 3v18h18"/><polyline points="7 14 11 10 14 13 20 7"/>',
    "site-broker": '<path d="M3 21h18"/><path d="M5 21V10"/><path d="M12 21V4"/><path d="M19 21v-8"/>',
    "site-technical": '<polyline points="3 17 8 11 12 14 17 7 21 10"/><line x1="3" y1="21" x2="21" y2="21"/>',
    "menu": '<line x1="4" y1="7" x2="20" y2="7"/><line x1="4" y1="12" x2="20" y2="12"/><line x1="4" y1="17" x2="20" y2="17"/>',
}


def _icon(key: str, cls: str = "ni-icon") -> str:
    return (
        f'<svg class="{cls}" viewBox="0 0 24 24" aria-hidden="true" focusable="false" fill="none" '
        f'stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
        f"{NAV_ICONS[key]}</svg>"
    )


def build_subnav_html() -> str:
    """The sidebar's list of dashboard views — the single navigation system (hash based)."""
    items = "".join(
        f'<a class="nav-item" href="#{h}" data-view="{h}">{_icon(icon)}<span class="nav-label">{esc(label)}</span></a>'
        for h, label, _title, _desc, icon in DASHBOARD_VIEWS
    )
    return f'<nav class="sb-nav" aria-label="Dashboard views">{items}</nav>'


def build_site_nav_html() -> str:
    page_links = []
    for href, label, icon in EXTERNAL_REPORT_LINKS:
        is_active = (href == ACTIVE_PAGE_HREF)
        cls = "nav-item site-link active" if is_active else "nav-item site-link"
        current = ' aria-current="page"' if is_active else ""
        page_links.append(
            f'<a class="{cls}" href="{esc(href)}"{current}>{_icon(icon)}'
            f'<span class="nav-label">{esc(label)}</span></a>'
        )
    pages = "".join(page_links)
    return f"""
    <aside class="sidebar" id="sidebar" aria-label="Primary navigation">
      <div class="sb-brand">
        <span class="sb-logo" aria-hidden="true">NMI</span>
        <div><div class="sb-title">{esc(SITE_NAME)}</div><div class="sb-sub">{esc(SITE_SUBTITLE)}</div></div>
      </div>
      <div class="sb-section sb-section-first">Reports</div>
      <nav class="sb-nav sb-pages" aria-label="Reports">{pages}</nav>
      <div class="sb-section">{esc(PAGE_NAME)} views</div>
      {build_subnav_html()}
    </aside>
    <div class="scrim" id="scrim"></div>
    """


def build_header_html(latest_date, generated_at) -> str:
    latest = pd.Timestamp(latest_date).strftime("%Y-%m-%d")
    generated = pd.Timestamp(generated_at).strftime("%Y-%m-%d %I:%M %p")
    return f"""
    <header class="topbar">
      <button type="button" class="icon-btn" id="menuToggle" aria-controls="sidebar" aria-expanded="false"
              aria-label="Open navigation menu" title="Menu">{_icon("menu", "btn-icon")}</button>
      <div class="tb-title">
        <span class="tb-app">{esc(SITE_NAME)}</span>
        <span class="tb-page" id="pageTitle">{esc(PAGE_NAME)}</span>
      </div>
      <div class="tb-meta">
        <span class="chip"><b>Trading date</b><span>{esc(latest)}</span></span>
        <span class="chip"><b>Generated</b><span>{esc(generated)} NPT</span></span>
      </div>
      <button type="button" class="icon-btn" id="themeToggle" title="Toggle dark / light mode"
              aria-label="Toggle dark / light mode">&#9790;</button>
    </header>
    """


def view_wrap(view_id: str, body_html: str) -> str:
    """Wrap a view's content. Every view starts hidden; REPORT_JS shows exactly one at a time."""
    meta = {h: (title, desc) for h, _label, title, desc, _icon_key in DASHBOARD_VIEWS}
    title, desc = meta[view_id]
    return (
        f'<section class="view" id="view-{view_id}" data-view="{view_id}" data-title="{esc(title)}" '
        f'aria-labelledby="title-{view_id}" hidden>'
        f'<div class="view-head"><h1 id="title-{view_id}">{esc(title)}</h1></div>'
        f"{body_html}</section>"
    )


def card(title: str, body: str, note: str = "", cls: str = "", head_extra: str = "") -> str:
    """Generic card. `title`, `note` and `head_extra` are trusted markup written in this file."""
    head = f'<div class="card-head"><h2>{title}</h2>{head_extra}</div>' if title else ""
    note_html = f'<p class="section-note">{note}</p>' if note else ""
    return f'<section class="card {cls}">{head}{note_html}{body}</section>'


def kpi_card(label, value, sub=None, tone=None) -> str:
    if sub is None:
        subs = []
    elif isinstance(sub, (list, tuple)):
        subs = list(sub)
    else:
        subs = [sub]
    sub_html = "".join(f'<div class="kpi-sub">{esc(s)}</div>' for s in subs)
    tone_cls = f" tone-{tone}" if tone else ""
    return (
        f'<div class="kpi-card{tone_cls}"><div class="kpi-label">{esc(label)}</div>'
        f'<div class="kpi-value">{value}</div>{sub_html}</div>'
    )


def build_kpi_section(validation_row: dict, top_buyer_row: dict, top_seller_row: dict,
                       top_active_row: dict, combined_top10_share: float,
                       latest_date=None, generated_at=None) -> str:
    """Row 1: market-level KPIs. Row 2: broker leaderboard. (generated_at is shown once, in the header.)"""
    lead = []
    if latest_date is not None:
        lead.append(kpi_card("Latest Trading Date", esc(pd.Timestamp(latest_date).strftime("%Y-%m-%d"))))
    lead += [
        kpi_card("Total Transactions", fmt_int(validation_row.get("total_transactions"))),
        kpi_card("Total Traded Value", fmt_money(validation_row.get("total_traded_value")),
                 sub=f"{fmt_int(validation_row.get('total_traded_quantity'))} units"),
        kpi_card("Active Brokers", fmt_int(validation_row.get("active_brokers"))),
        kpi_card("Active Stocks", fmt_int(validation_row.get("active_stocks"))),
        kpi_card("Active Sectors", fmt_int(validation_row.get("active_sectors"))),
    ]
    board = [
        kpi_card("Top Net Buyer", fmt_broker_id(top_buyer_row.get("Broker")), tone="pos",
                 sub=[f"Buy {fmt_money(top_buyer_row.get('Buy Value'))}",
                      f"Sell {fmt_money(top_buyer_row.get('Sell Value'))}",
                      f"Net {fmt_money(top_buyer_row.get('Net Value'))}"]),
        kpi_card("Top Net Seller", fmt_broker_id(top_seller_row.get("Broker")), tone="neg",
                 sub=[f"Buy {fmt_money(top_seller_row.get('Buy Value'))}",
                      f"Sell {fmt_money(top_seller_row.get('Sell Value'))}",
                      f"Net {fmt_money(top_seller_row.get('Net Value'))}"]),
        kpi_card("Most Active Broker", fmt_broker_id(top_active_row.get("broker")),
                 sub=fmt_money(top_active_row.get("total_trading_value"))),
        kpi_card("Top-10 Broker Market Share", fmt_pct(combined_top10_share),
                 sub="Combined share of the 10 most active brokers"),
    ]
    return ('<div class="kpi-grid kpi-metrics">' + "".join(lead) + "</div>"
            + '<div class="kpi-grid kpi-board">' + "".join(board) + "</div>")


def _broker_label(value) -> str:
    return fmt_broker_id(value)


def build_overview_section(vrow: dict, top_buyer_row: dict, top_seller_row: dict, top_active_row: dict,
                            combined_top10_share: float, top_10_buyer_brokers: pd.DataFrame,
                            top_10_seller_brokers: pd.DataFrame, top_10_broker_concentration: pd.DataFrame,
                            latest_date, generated_at) -> str:
    kpis = build_kpi_section(vrow, top_buyer_row, top_seller_row, top_active_row, combined_top10_share,
                             latest_date=latest_date, generated_at=generated_at)

    # Short narrative: only what the KPI cards above do not already show, in neutral wording.
    summary = (
        f"{fmt_broker_id(top_buyer_row.get('Broker'))} shows the largest broker net buying activity "
        f"(net {fmt_money(top_buyer_row.get('Net Value'))}) and "
        f"{fmt_broker_id(top_seller_row.get('Broker'))} the largest net selling activity "
        f"(net {fmt_money(top_seller_row.get('Net Value'))}). "
        f"{fmt_broker_id(top_active_row.get('broker'))} was the most active broker by turnover, and the ten most "
        f"active brokers together hold <strong>{fmt_pct(combined_top10_share)}</strong> of total traded value."
    )
    summary_card = card("Trading Activity Summary", f'<p class="lead">{summary}</p>',
                        note="Describes observed broker transaction activity only &mdash; not investment intent or "
                             "a forecast of future prices.")

    share_items = [
        (_broker_label(r["Broker"]), r["Market Share %"], fmt_pct(r["Market Share %"]))
        for r in df_rows(top_10_broker_concentration)
    ]
    share_card = card(
        "Top-10 Broker Market Share",
        chart_share(share_items, aria="Market share of the ten most active brokers"),
        note="Market share = broker buy value + sell value &divide; total traded value (see Methodology).",
    )

    mini_cols = [
        ("Broker", "Broker", _broker_label),
        ("Net Value", "Net Value", net_badge),
        ("Buy Value", "Buy Value", fmt_money),
        ("Sell Value", "Sell Value", fmt_money),
    ]
    buyers_card = card("Leading Net Buying Activity (Top 5)",
                       render_table(df_rows(top_10_buyer_brokers.head(5)), mini_cols))
    sellers_card = card("Leading Net Selling Activity (Top 5)",
                        render_table(df_rows(top_10_seller_brokers.head(5)), mini_cols))

    note = (
        '<div class="notice info" role="note">Broker figures reflect transaction activity (buy or sell execution), '
        "not confirmed holdings or intent. Rolling periods count available <em>trading</em> dates, not calendar days.</div>"
    )
    return (
        kpis + summary_card
        + f'<div class="grid-2 grid-lean">{share_card}<div class="stack">{buyers_card}{sellers_card}</div></div>'
        + note
    )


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

    buyers_chart = chart_diverging(
        [(_broker_label(r["Broker"]), r["Net Value"]) for r in df_rows(top_10_net_buyers)],
        aria="Net value of the ten brokers with the largest net buying activity",
    )
    sellers_chart = chart_diverging(
        [(_broker_label(r["Broker"]), r["Net Value"]) for r in df_rows(top_10_net_sellers)],
        aria="Net value of the ten brokers with the largest net selling activity",
    )

    note = "Click Buy Value or Sell Value to sort. Tables scroll on smaller screens."
    return (
        '<div class="grid-2">'
        + card("Net Buying Activity &mdash; Top 10 Brokers", buyers_chart, note="Net value = buy value &minus; sell value.")
        + card("Net Selling Activity &mdash; Top 10 Brokers", sellers_chart, note="Net value = buy value &minus; sell value.")
        + "</div>"
        + card("Top 10 Net Buyers", buyers_html, note=note)
        + card("Top 10 Net Sellers", sellers_html, note=note)
    )


def build_activity_score_section(broker_activity_score: pd.DataFrame, top_n: int = 10) -> str:
    rows = df_rows(broker_activity_score.head(top_n))
    for i, r in enumerate(rows, start=1):
        r["_rank"] = i
    cols = [
        ("_rank", "Rank", fmt_int),
        ("broker", "Broker", _broker_label),
        ("activity_score", "Activity Score", score_bar),
        ("activity_type", "Activity Type", activity_badge),
        ("total_trading_value", "Total Trading Value", fmt_money),
        ("net_value", "Net Value", net_badge),
        ("total_transactions", "Transactions", fmt_int),
        ("unique_stocks_traded", "Stocks Traded", fmt_int),
    ]
    return card(
        "Broker Activity Score &mdash; Top 10",
        render_table(rows, cols, table_id="activityScoreTable"),
        note="The score (0&ndash;100) measures how <em>active</em> a broker was &mdash; trading value, transaction "
             "count, stocks covered and net-value size. The activity type describes net flow direction only.",
    )


# ## 5.6 Purchase & Selling Matrix Sections


# In[42]:

def build_matrix_table_html(matrix_df: pd.DataFrame) -> str:
    cols = list(matrix_df.columns)
    thead = "<tr><th>Rank</th>" + "".join(f"<th>{esc(c)}</th>" for c in cols) + "</tr>"
    body = []
    for idx, row in matrix_df.iterrows():
        cells = "".join(f"<td>{esc(row[c]) if row[c] else '&mdash;'}</td>" for c in cols)
        body.append(f"<tr><td>{esc(idx)}</td>{cells}</tr>")
    return _table_wrap(
        f'<table class="data-table matrix-table"><thead>{thead}</thead><tbody>{"".join(body)}</tbody></table>',
        "matrix-wrap",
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


def _side_analysis_view(side: str, broker_display: pd.DataFrame, stock_matrix: pd.DataFrame,
                        detail_df: pd.DataFrame, broker_ids: list) -> str:
    """Shared layout for the Purchase and Selling views so they stay visually consistent."""
    buy = side == "buy"
    value_col, qty_col = ("Buy Value", "Buy Quantity") if buy else ("Sell Value", "Sell Quantity")
    rate_col = "Average Buy Rate" if buy else "Average Sell Rate"
    pct_col = "Percentage of Broker Buying" if buy else "Percentage of Broker Selling"
    word, verb, tone = ("buyer", "purchased", "pos") if buy else ("seller", "sold", "neg")
    prefix = "buy" if buy else "sell"

    ranking_note = (
        "Ranked by Net Value (Buy Value &minus; Sell Value)" + ("." if buy else ", most negative first.")
    )
    summary_cols = [
        ("Rank", "Rank", None),
        ("Broker", "Broker", _broker_label),
        ("Buy Value", "Buy Value", fmt_money),
        ("Sell Value", "Sell Value", fmt_money),
        ("Net Value", "Net Value", net_badge),
        ("Buy Quantity", "Buy Qty", fmt_int),
        ("Sell Quantity", "Sell Qty", fmt_int),
        ("Transactions", "Transactions", fmt_int),
        ("Stocks Traded", "Stocks", fmt_int),
        ("Sectors Traded", "Sectors", fmt_int),
    ]
    summary_rows = df_rows(broker_display)
    chart = chart_share(
        [(_broker_label(r["Broker"]), r[value_col], fmt_compact(r[value_col])) for r in summary_rows],
        aria=f"{value_col} of the top ten {word} brokers", cls=tone, suffix="",
    )

    matrix_html = build_matrix_table_html(stock_matrix)
    detail_html = build_detail_table(
        detail_df, broker_ids, value_col, qty_col, rate_col, pct_col, table_id=f"{prefix}DetailTable",
    )
    search_html = build_search_box(f"{prefix}DetailSearch", [f"{prefix}DetailTable"], [0, 1],
                                   "Search by broker or script...")
    return (
        '<div class="grid-2 grid-lean-r">'
        + card(f"Top {word.title()} Brokers", render_table(summary_rows, summary_cols, table_id=f"top{word.title()}sTable"),
               note=ranking_note)
        + card(f"{value_col} by Broker", chart, note="Values in Rs.; hover a bar for the exact amount.")
        + "</div>"
        + card(f"Top 10 Broker {'Purchase' if buy else 'Selling'} Matrix", matrix_html,
               note=f"Columns are the top 10 {word} brokers, ordered by Net Value; each column lists that broker's "
                    f"top 10 {verb} stocks by {value_col.lower()}.")
        + card(f"Detailed Broker-Stock {'Buy' if buy else 'Sell'}-Side Breakdown", search_html + detail_html,
               note=f"{qty_col}, {value_col.lower()}, {rate_col.lower()}, transaction count and each stock's share of "
                    f"the broker's total {'buying' if buy else 'selling'}. Ordered by quantity within each broker.")
    )


def build_purchase_matrix_section(top_buyer_stock_matrix: pd.DataFrame, broker_stock_buy_detail: pd.DataFrame,
                                   top_10_buyer_ids_by_net_value: list,
                                   top_10_buyer_brokers: pd.DataFrame = None) -> str:
    return _side_analysis_view("buy", top_10_buyer_brokers, top_buyer_stock_matrix,
                               broker_stock_buy_detail, top_10_buyer_ids_by_net_value)


def build_selling_matrix_section(top_seller_stock_matrix: pd.DataFrame, broker_stock_sell_detail: pd.DataFrame,
                                  top_10_seller_ids_by_net_value: list,
                                  top_10_seller_brokers: pd.DataFrame = None) -> str:
    return _side_analysis_view("sell", top_10_seller_brokers, top_seller_stock_matrix,
                               broker_stock_sell_detail, top_10_seller_ids_by_net_value)


# ## 5.7 Broker Sector Analysis Section


# In[43]:

def _sector_totals(broker_sector_summary: pd.DataFrame) -> pd.DataFrame:
    """Sector-level sums of the existing broker x sector figures (presentation aggregation only)."""
    grp = broker_sector_summary.groupby("sector")
    totals = grp[["buy_value", "sell_value", "net_value", "buy_quantity", "sell_quantity"]].sum()
    totals["active_brokers"] = grp["broker"].nunique()
    return totals.reset_index().sort_values("net_value", ascending=False).reset_index(drop=True)


def build_sector_section(top_buyer_sector_analysis: pd.DataFrame, top_seller_sector_analysis: pd.DataFrame,
                          broker_sector_summary: pd.DataFrame = None) -> str:
    cols = [
        ("broker", "Broker", lambda v: f"Broker {esc(v)}"),
        ("sector", "Sector", None),
        ("buy_value", "Buy Value", fmt_money),
        ("sell_value", "Sell Value", fmt_money),
        ("net_value", "Net Value", net_badge),
        ("buy_quantity", "Buy Qty", fmt_int),
        ("sell_quantity", "Sell Qty", fmt_int),
        ("number_of_stocks", "Stocks", fmt_int),
    ]
    parts = []
    if broker_sector_summary is not None and len(broker_sector_summary):
        totals = _sector_totals(broker_sector_summary)
        total_cols = [
            ("sector", "Sector", None),
            ("buy_value", "Buy Value", fmt_money),
            ("sell_value", "Sell Value", fmt_money),
            ("net_value", "Net Value", net_badge),
            ("buy_quantity", "Buy Qty", fmt_int),
            ("sell_quantity", "Sell Qty", fmt_int),
            ("active_brokers", "Active Brokers", fmt_int),
        ]
        chart = chart_diverging([(r["sector"], r["net_value"]) for r in df_rows(totals)],
                                aria="Net broker value by sector")
        parts.append(
            '<div class="grid-2 grid-lean">'
            + card("Net Broker Value by Sector", chart,
                   note="Sum of every broker's net value (buy &minus; sell) within each sector.")
            + card("Sector Totals", render_table(df_rows(totals), total_cols, table_id="sectorTotalsTable"),
                   note="All brokers combined. Sector totals sum the broker-by-sector rows below.")
            + "</div>"
        )

    search_html = build_search_box(
        "sectorBrokerSearch", ["sectorBuyerTable", "sectorSellerTable"], [0], "Search by broker name...",
    )
    buyer_html = render_expandable_table(
        df_rows(top_buyer_sector_analysis), cols, table_id="sectorBuyerTable", initial_rows=10
    )
    seller_html = render_expandable_table(
        df_rows(top_seller_sector_analysis), cols, table_id="sectorSellerTable", initial_rows=10
    )
    parts.append(card("Top Broker Sector Analysis", search_html,
                      note="Where the top buyer and seller brokers were accumulating or distributing, by sector. "
                           "The search box filters both tables."))
    parts.append('<div class="grid-2 grid-wide">'
                 + card("Top Buyer Brokers &mdash; Sector Breakdown", buyer_html)
                 + card("Top Seller Brokers &mdash; Sector Breakdown", seller_html) + "</div>")

    if broker_sector_summary is not None and len(broker_sector_summary):
        all_search = build_search_box(
            "sectorAllSearch", ["sectorAllTable"], [0, 1], "Search by broker or sector...",
        )
        all_html = render_expandable_table(
            df_rows(broker_sector_summary), cols, table_id="sectorAllTable", initial_rows=10
        )
        parts.append(card("Broker Activity by Sector &mdash; All Brokers", all_search + all_html,
                          note="Every broker-by-sector combination active on the latest trading date."))
    return "".join(parts)


# ## 5.8 Broker Concentration Section


# In[44]:

def build_concentration_section(top_10_broker_concentration: pd.DataFrame, combined_top_10_share: float,
                                 top_10_active_brokers: pd.DataFrame = None) -> str:
    cols = [
        ("Rank", "Rank", None),
        ("Broker", "Broker", lambda v: f"Broker {esc(v)}"),
        ("Total Trading Value", "Total Trading Value", fmt_money),
        ("Market Share %", "Market Share", fmt_pct),
    ]
    table_html = render_table(df_rows(top_10_broker_concentration), cols, table_id="concentrationTable")
    share_chart = chart_share(
        [(_broker_label(r["Broker"]), r["Market Share %"], fmt_pct(r["Market Share %"]))
         for r in df_rows(top_10_broker_concentration)],
        aria="Market share of the ten most active brokers",
    )
    conc = card(
        "Broker Market-Share Concentration",
        f'<div class="inline-stat"><span class="is-label">Combined top-10 market share</span>'
        f'<span class="is-value">{fmt_pct(combined_top_10_share)}</span></div>' + share_chart + table_html,
        note="Market share = a broker's buy value + sell value &divide; total traded value, so each trade counts "
             "once for its buyer and once for its seller. The combined figure is the sum of the ten largest "
             "brokers' shares.",
    )
    if top_10_active_brokers is None:
        return conc
    pair = chart_pairs(
        [(_broker_label(r["broker"]), r["buy_value"], r["sell_value"]) for r in df_rows(top_10_active_brokers)],
        aria="Buy value versus sell value for the ten most active brokers",
    )
    return '<div class="grid-2">' + conc + card(
        "Buy vs Sell Value &mdash; Most Active Brokers", pair,
        note="The ten brokers with the highest total trading value on the latest date.",
    ) + "</div>"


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




# ## 5.10c Historical Stock Persistence — Additive Precompute
# Part 4's compute_stock_persistence() already defines the persistence table; the previous report just never
# embedded it. This helper calls it unchanged for every broker and buy/sell side and stores the result under a
# NEW "persistence" key of HISTORY_DATA (all existing keys are left exactly as precompute_history_data() made them).


# In[46c]:

def add_history_persistence(history_data: dict, broker_ids: list, period_frame: pd.DataFrame) -> dict:
    """Attach compute_stock_persistence() results to history_data[<broker>]["persistence"].

    `period_frame` must contain every trading date used by the periods (the widest rolling-period slice is
    enough, since get_period_df() only ever selects the last N dates from whatever frame it is given)."""
    for bid in broker_ids:
        bid = int(bid)
        entry = history_data.get(str(bid))
        if entry is None:
            continue
        entry["persistence"] = {
            "buy": json_safe(compute_stock_persistence(bid, "buy", period_frame)),
            "sell": json_safe(compute_stock_persistence(bid, "sell", period_frame)),
        }
    return history_data


# ## 5.11b Insight & Methodology Section Rendering


# In[48]:

# Presentation-only grouping of generate_insights() sentences. Matching is on the fixed wording of the
# templates inside generate_insights(); anything unmatched still renders, under "Other Observations".
INSIGHT_CATEGORIES = [
    ("buying", "Net Buying Activity", "pos",
     "Brokers and stocks showing the strongest buy-side transaction activity."),
    ("selling", "Net Selling Activity", "neg",
     "Brokers and stocks showing the strongest sell-side transaction activity."),
    ("concentration", "Broker Concentration", "info",
     "How much of a stock's turnover a single broker accounts for."),
    ("sector", "Sector Activity", "info",
     "Sectors with the strongest aggregate broker net buying or selling activity."),
    ("history", "Historical Accumulation / Distribution", "info",
     "Brokers whose net direction stayed the same across every rolling period."),
    ("pattern", "Broker Activity Patterns", "info",
     "Overall participation by brokers."),
    ("other", "Other Observations", "info", ""),
]

_INSIGHT_RULES = [
    ("persistent accumulation activity", "history"),
    ("persistent distribution activity", "history"),
    ("single-broker buying accumulation", "buying"),
    ("single-broker distribution", "selling"),
    ("most concentrated broker activity", "concentration"),
    ("highest overall market participation", "pattern"),
    ("strongest net buying activity on the latest trading date", "buying"),
    ("strongest net selling activity on the latest trading date", "selling"),
    ("strongest net broker buying activity", "sector"),
    ("strongest net broker selling activity", "sector"),
]


def categorize_insights(insights: list) -> dict:
    """Group the generate_insights() output by theme without altering any sentence."""
    grouped = {key: [] for key, *_ in INSIGHT_CATEGORIES}
    for text in insights:
        low = str(text).lower()
        key = next((k for needle, k in _INSIGHT_RULES if needle in low), "other")
        grouped[key].append(text)
    return grouped


def build_insights_section(insights: list) -> str:
    grouped = categorize_insights(insights)
    blocks = []
    for key, title, tone, desc in INSIGHT_CATEGORIES:
        items = grouped.get(key) or []
        if not items:
            continue
        li = "".join(f'<li class="insight {tone}"><span class="insight-dot" aria-hidden="true"></span>'
                     f'<span>{txt}</span></li>' for txt in items)
        blocks.append(card(title, f'<ul class="insight-list">{li}</ul>', note=desc, cls=f"insight-card {tone}"))
    if not blocks:
        blocks.append(card("Observations", '<p class="empty-note">No observations could be generated.</p>'))
    intro = (
        '<div class="notice info" role="note">These are automatically generated descriptions of observed broker '
        "transaction activity. They are not statements about investor intent, price forecasts or investment "
        f"recommendations. {len(insights)} observation{'s' if len(insights) != 1 else ''} generated from the "
        "calculations in this report.</div>"
    )
    return intro + '<div class="grid-2 grid-wide">' + "".join(blocks) + "</div>"


def build_validation_crosschecks(broker_summary: pd.DataFrame, validation_summary: pd.DataFrame) -> list:
    """Buy-side / sell-side totals versus market totals (same test as the Part 1 cross-check, np.isclose)."""
    vrow = validation_summary.iloc[0]
    market_value = float(vrow["total_traded_value"])
    market_qty = float(vrow["total_traded_quantity"])
    rows = []
    for label, col, market, kind in (
        ("Sum of broker buy value", "buy_value", market_value, "money"),
        ("Sum of broker sell value", "sell_value", market_value, "money"),
        ("Sum of broker buy quantity", "buy_quantity", market_qty, "int"),
        ("Sum of broker sell quantity", "sell_quantity", market_qty, "int"),
    ):
        total = float(broker_summary[col].sum())
        rows.append({
            "check": label, "kind": kind, "broker_total": total, "market_total": market,
            "difference": total - market, "passes": bool(np.isclose(total, market)),
        })
    return rows


def _humanize_key(key: str) -> str:
    return str(key).replace("_", " ").capitalize()


def _flatten_report(report: dict) -> list:
    rows = []
    for k, v in report.items():
        if isinstance(v, dict):
            for k2, v2 in v.items():
                rows.append((f"{_humanize_key(k)} - {_humanize_key(k2)}", v2))
        else:
            rows.append((_humanize_key(k), v))
    return rows


def _kv_table(pairs: list, table_id: str = None) -> str:
    body = "".join(
        f'<tr><td class="kv-key">{esc(k)}</td><td class="num">{v}</td></tr>' for k, v in pairs
    )
    id_attr = f' id="{esc(table_id)}"' if table_id else ""
    return _table_wrap(f'<table class="data-table kv-table"{id_attr}><tbody>{body}</tbody></table>')


def _bullets(items: list) -> str:
    return '<ul class="methodology-list">' + "".join(f"<li>{i}</li>" for i in items) + "</ul>"


def build_methodology_section(validation_summary: pd.DataFrame = None, cleaning_report: dict = None,
                               crosschecks: list = None) -> str:
    n_periods = len(PERIOD_DEFINITIONS)
    labels = "/".join(PERIOD_DEFINITIONS.keys())
    aw = ACTIVITY_WEIGHTS
    pw = ACCUMULATION_PERIOD_WEIGHTS

    prep = _bullets([
        "Floorsheet data is transaction-level: each row is one matched trade with a buyer broker and a seller broker.",
        "The raw file is never modified; cleaning runs on a copy. Symbols are trimmed and upper-cased, broker and "
        "transaction numbers are converted to whole numbers, and thousands separators are removed from quantity, "
        "rate and amount before they are read as numbers.",
        "Blank sectors are labelled &ldquo;Unknown&rdquo;; otherwise the sector from the source file is used.",
        "The latest trading date is detected from the data (never hard-coded); the single-day views use only that date.",
    ])
    missing = _bullets([
        "Amount missing while rate and quantity are known: amount = rate &times; quantity.",
        "Rate missing while amount and a non-zero quantity are known: rate = amount &divide; quantity.",
        "Quantity missing or zero while amount and a non-zero rate are known: quantity = amount &divide; rate.",
        "Quantity and rate both missing: rate is the average of the previous and next valid rate of the <em>same "
        "symbol</em> (never another symbol), and quantity is then amount &divide; that rate. If either neighbour is "
        "unavailable the value is left unresolved rather than invented.",
        "Any quantity or amount still missing is set to 0 so sums are not broken.",
        "Rows failing critical validation (missing transaction number, symbol, buyer, seller, date, or a "
        "non-positive quantity) are <em>flagged</em>, not removed, and remain in the calculations.",
    ])
    dups = _bullets([
        "Duplicates are identified on the pair (date, transaction number), because transaction numbers repeat across days.",
        "When the same pair appears more than once (for example after a scraper re-run), the last occurrence is kept "
        "and earlier ones are dropped. Rows with a missing date or transaction number are not collapsed.",
    ])
    definitions = _bullets([
        "<strong>Buy value / quantity</strong> of a broker: sum of amount / quantity over trades where it was the buyer. "
        "<strong>Sell value / quantity</strong>: the same over trades where it was the seller.",
        "<strong>Net value</strong> = buy value &minus; sell value; <strong>net quantity</strong> = buy quantity &minus; sell quantity. "
        "Positive values describe broker net buying activity, negative values broker net selling activity.",
        "<strong>Total trading value</strong> = buy value + sell value. Transactions = buy-side + sell-side trade count.",
        "Average buy / sell rate in the detail tables = value &divide; quantity for that broker and stock.",
    ])
    share = _bullets([
        "<strong>Market share</strong> = a broker's total trading value &divide; the market's total traded value &times; 100.",
        "Every trade has exactly one buyer and one seller, so each trade is counted once for each side and the "
        "shares of <em>all</em> brokers add up to 200%, not 100%. The <strong>combined top-10 share</strong> is the "
        "sum of the ten largest brokers' shares and should be read as a participation share.",
        "Within a single stock, <em>Broker Market Share</em> is likewise (buy + sell value) &divide; the stock's traded "
        "value; buy share and sell share use buy value or sell value alone.",
    ])
    score = _bullets([
        f"<strong>Activity score</strong> (0&ndash;100) is a weighted sum of four min-max normalised measures: "
        f"total trading value ({aw['total_trading_value']:.0%}), transaction count ({aw['total_transactions']:.0%}), "
        f"number of stocks traded ({aw['unique_stocks_traded']:.0%}) and absolute net value ({aw['abs_net_value']:.0%}).",
        "It measures how <em>active</em> a broker was, not what it intends. The activity type compares net value to "
        "total trading value: above +20% is &ldquo;broker accumulation activity&rdquo;, below &minus;20% "
        "&ldquo;broker distribution activity&rdquo;, other positive or negative values &ldquo;broker net buying / "
        "net selling activity&rdquo;, and exactly zero &ldquo;broker balanced activity&rdquo;.",
        f"Stock-level <strong>balance classification</strong> uses the broker's net value as a share of the stock's traded "
        f"value: &ge; {BALANCE_STRONG_PCT:g}% Strong Buyer, &ge; {BALANCE_MILD_PCT:g}% Buyer, "
        f"&le; &minus;{BALANCE_MILD_PCT:g}% Seller, &le; &minus;{BALANCE_STRONG_PCT:g}% Strong Seller, otherwise Balanced.",
    ])
    periods = _bullets([
        f"Rolling periods ({labels}) are counted in <strong>available trading dates</strong>, not calendar days: "
        + ", ".join(f"{k} = the latest {v} trading date{'s' if v > 1 else ''}" for k, v in PERIOD_DEFINITIONS.items())
        + ". Weekends and market holidays are therefore skipped automatically.",
        "If fewer trading dates exist than a period asks for, the period is capped at the dates available.",
    ])
    accum = _bullets([
        f"<strong>Accumulation score</strong>: each broker's net value in every period is min-max normalised across brokers, "
        f"then combined with recency weights " + ", ".join(f"{k} {w:.1%}" for k, w in pw.items()) +
        " (they sum to 100%) and scaled to 0&ndash;100.",
        f"<strong>Persistence count</strong> = number of the {n_periods} periods in which the broker's net value is positive. "
        "Ranking by score gives the accumulation ranking; the lowest scores form the distribution ranking.",
        "<strong>Stock persistence</strong> (per broker) = number of periods in which the broker bought, or sold, that "
        "stock at all.",
    ])

    vs_html = ""
    if validation_summary is not None and len(validation_summary):
        vr = validation_summary.iloc[0].to_dict()
        vs_html = _kv_table([
            ("Latest trading date", esc(vr.get("latest_trading_date"))),
            ("Total transactions", fmt_int(vr.get("total_transactions"))),
            ("Total traded quantity", fmt_int(vr.get("total_traded_quantity"))),
            ("Total traded value", fmt_money(vr.get("total_traded_value"))),
            ("Active brokers", fmt_int(vr.get("active_brokers"))),
            ("Active stocks", fmt_int(vr.get("active_stocks"))),
            ("Active sectors", fmt_int(vr.get("active_sectors"))),
        ], table_id="validationSummaryTable")

    cross_html = ""
    if crosschecks:
        cols = [
            ("check", "Check", None),
            ("broker_total", "Broker total", lambda v: v),
            ("market_total", "Market total", lambda v: v),
            ("difference", "Difference", lambda v: v),
            ("status", "Result", lambda v: v),
        ]
        rows = []
        for c in crosschecks:
            f = fmt_money if c["kind"] == "money" else fmt_int
            rows.append({
                "check": c["check"], "broker_total": f(c["broker_total"]), "market_total": f(c["market_total"]),
                "difference": f(c["difference"]),
                "status": '<span class="badge pos">&#10003; Match</span>' if c["passes"]
                          else '<span class="badge warn">&#9888; Mismatch</span>',
            })
        cross_html = render_table(rows, cols, table_id="crossCheckTable")
        if not all(c["passes"] for c in crosschecks):
            cross_html = ('<div class="notice warn" role="alert">At least one market-total cross-check did not match. '
                          "Treat broker totals with caution until the cause is understood.</div>") + cross_html

    clean_html = ""
    quality_notice = ""
    if cleaning_report:
        pairs = []
        for k, v in _flatten_report(cleaning_report):
            pairs.append((k, fmt_int(v) if isinstance(v, (int, float, np.integer, np.floating)) else esc(v)))
        clean_html = _kv_table(pairs, table_id="cleaningReportTable")
        flagged = cleaning_report.get("rows_flagged_invalid") or 0
        zero_q = cleaning_report.get("quantity_filled_with_zero") or 0
        zero_a = cleaning_report.get("amount_filled_with_zero") or 0
        if flagged or zero_q or zero_a:
            quality_notice = (
                '<div class="notice warn" role="note"><strong>Data-quality notice.</strong> '
                f"{fmt_int(flagged)} row(s) were flagged as failing critical validation and "
                f"{fmt_int(zero_q)} quantity and {fmt_int(zero_a)} amount value(s) were set to 0 after recovery steps. "
                "Flagged and zero-filled rows are kept in the calculations; rows without a buyer or seller drop out "
                "of the broker groupings.</div>"
            )

    limits = _bullets([
        "Buyer/seller broker figures represent broker-side transaction (execution) activity only.",
        "This analysis does not identify the ultimate investor behind any trade &mdash; brokers execute orders on behalf of clients.",
        "Cumulative broker buy/sell quantities should not be interpreted as actual broker or client holdings.",
        "Flagged rows and zero-filled values stay in the totals (see the cleaning report above); rows with a missing "
        "buyer or seller cannot be assigned to a broker, and rows with a missing date fall outside every trading-date window.",
        "The stock scanner covers the latest trading date only; rolling-period figures cover the last "
        f"{max(PERIOD_DEFINITIONS.values())} available trading dates at most.",
        "In the scanner, the broker-versus-stock table shows the 15 brokers with the largest market share of the stock, "
        "and the balance table shows the 15 largest net values; brokers outside those lists are counted in the "
        "stock overview but not listed.",
    ])
    disclaimer = _bullets([
        "All wording in this report describes observed trading activity (&ldquo;net buying activity&rdquo;, "
        "&ldquo;accumulation activity&rdquo;) and never predicts future price direction or guarantees investment outcomes.",
        "Generated automatically from NEPSE floorsheet data. For informational purposes only &mdash; not investment advice.",
    ])

    return (
        quality_notice
        + '<div class="grid-2 grid-wide">'
        + card("Data Preparation", prep) + card("Missing-Data Handling", missing)
        + card("Duplicate Transaction Handling", dups) + card("Broker Buy / Sell Definitions", definitions)
        + card("Market-Share Calculation", share) + card("Activity-Score Methodology", score)
        + card("Historical Period Definitions", periods) + card("Accumulation / Distribution Methodology", accum)
        + "</div>"
        + '<div class="grid-2 grid-wide">'
        + (card("Validation Summary", vs_html, note="Market-wide totals for the latest trading date.") if vs_html else "")
        + (card("Market-Total Cross-Checks", cross_html,
                note="Every trade has one buyer and one seller, so broker buy totals and sell totals must each equal the market total.")
           if cross_html else "")
        + "</div>"
        + (card("Cleaning Report", clean_html, note="What the cleaning step fixed, filled, flagged or removed.") if clean_html else "")
        + '<div class="grid-2 grid-wide">' + card("Data Limitations", limits) + card("Disclaimer", disclaimer) + "</div>"
    )


# ## 5.14 Historical Analysis & Scanner — HTML Shells


# In[51]:

def build_period_definitions_html() -> str:
    """Shows the real trading dates behind each rolling period, so the periods are never mistaken for calendar days."""
    items = []
    for label, n in PERIOD_DEFINITIONS.items():
        dates = get_period_dates(n)
        used = len(dates)
        first = pd.Timestamp(dates[0]).strftime("%Y-%m-%d")
        last = pd.Timestamp(dates[-1]).strftime("%Y-%m-%d")
        rng = first if used == 1 else f"{first} &rarr; {last}"
        capped = used < n
        warn = f'<span class="pdef-warn">capped: only {used} trading date{"s" if used != 1 else ""} available</span>' if capped else ""
        items.append(
            f'<div class="pdef{" is-capped" if capped else ""}"><span class="pdef-label">{esc(label)}</span>'
            f'<span class="pdef-text">latest {n} trading date{"s" if n != 1 else ""} &middot; {used} used</span>'
            f'<span class="pdef-range">{rng}</span>{warn}</div>'
        )
    return (
        '<div class="pdefs" aria-label="Rolling period definitions">' + "".join(items) + "</div>"
    )


def build_historical_shell_html(rankings: dict = None) -> str:
    period_tabs = "".join(
        f'<button type="button" class="tab{" active" if i == 0 else ""}" data-period="{esc(label)}" '
        f'title="{esc(label)}: latest {n} available trading date{"s" if n != 1 else ""} (not calendar days)">{esc(label)}</button>'
        for i, (label, n) in enumerate(PERIOD_DEFINITIONS.items())
    )
    rankings_html = _build_rankings_panel(rankings or {})
    body = f"""
    {card("Rolling Trading-Date Periods", build_period_definitions_html(),
          note="Periods are counted in <strong>available trading dates</strong>, not calendar days &mdash; weekends and market holidays are skipped.")}
    <section class="card">
      <div class="tabs" id="historyModeTabs" role="tablist" aria-label="Historical analysis mode">
        <button type="button" class="tab active" data-mode="broker">Broker</button>
        <button type="button" class="tab" data-mode="script">Script</button>
        <button type="button" class="tab" data-mode="compare">Compare Broker &amp; Script</button>
        <button type="button" class="tab" data-mode="rankings">Accumulation / Distribution Rankings</button>
      </div>

      <div class="control-row" id="historyBrokerControl">
        <label for="historySelect">Select Broker</label>
        <input type="text" id="historySelect" list="historyBrokerList" value=""
               placeholder="e.g. Broker 12 or 12" autocomplete="off">
        <datalist id="historyBrokerList"></datalist>
        <div class="entity-bar" id="historySelected" hidden></div>
      </div>
      <p id="historySelectHint" class="empty-note" hidden></p>

      <div class="control-row" id="historyScriptControl" hidden>
        <label for="historyScriptSelect">Enter Stock Symbol</label>
        <input type="text" id="historyScriptSelect" list="historyScriptList" value=""
               placeholder="e.g. NABIL" autocomplete="off">
        <datalist id="historyScriptList"></datalist>
        <div class="entity-bar" id="historyScriptSelected" hidden></div>
      </div>
      <p id="historyScriptSelectHint" class="empty-note" hidden></p>

      <div class="control-row" id="historyPeriodRow">
        <span class="control-label">Period (trading dates)</span>
        <div class="tabs tabs-pill" id="historyPeriodTabs" role="tablist" aria-label="Rolling period">{period_tabs}</div>
      </div>
    </section>

    <div id="historyPanels" class="history-panels">
      <div id="historyBrokerPanel">
        <div id="historyKpis" class="mini-kpis"><div class="skeleton" aria-busy="true"></div></div>
        <div class="grid-2">
          <section class="card"><div class="card-head"><h2>Buy vs Sell by Period</h2></div><div id="historyChart"></div></section>
          <section class="card"><div class="card-head"><h2>Broker &mdash; Rolling-Period Activity</h2></div>
            <div id="historyByPeriod"></div><p id="historyAccumulationScore" class="section-note"></p></section>
        </div>
        <div class="grid-2 grid-wide">
          <section class="card"><div class="card-head"><h2>Top Purchased Stocks <small>(selected period)</small></h2></div><div id="historyTopPurchased"></div></section>
          <section class="card"><div class="card-head"><h2>Top Sold Stocks <small>(selected period)</small></h2></div><div id="historyTopSold"></div></section>
        </div>
        <div class="grid-2 grid-wide">
          <section class="card"><div class="card-head"><h2>Stock Persistence &mdash; Purchased</h2></div>
            <p class="section-note">Stocks the broker bought, and in which periods it bought them.</p><div id="historyPersistBuy"></div></section>
          <section class="card"><div class="card-head"><h2>Stock Persistence &mdash; Sold</h2></div>
            <p class="section-note">Stocks the broker sold, and in which periods it sold them.</p><div id="historyPersistSell"></div></section>
        </div>
      </div>

      <div id="historyScriptPanel" hidden>
        <section class="card"><div class="card-head"><h2>Script &mdash; Rolling-Period Activity</h2>
          <a class="btn-link" id="historyScannerLink" href="#scanner">Open in Stock Scanner &rarr;</a></div>
          <div id="historyScriptByPeriod"></div></section>
        <div class="grid-2 grid-wide">
          <section class="card"><div class="card-head"><h2>Top Buyer Brokers <small>(selected period)</small></h2></div><div id="historyScriptTopBuyers"></div></section>
          <section class="card"><div class="card-head"><h2>Top Seller Brokers <small>(selected period)</small></h2></div><div id="historyScriptTopSellers"></div></section>
        </div>
      </div>

      <div id="historyComparePanel" hidden>
        <section class="card"><div class="card-head"><h2>Broker Activity in Selected Script <small>(selected period)</small></h2></div>
          <div id="historyCompareTable"></div></section>
      </div>

      <div id="historyRankingsPanel" hidden>{rankings_html}</div>
    </div>
    """
    return body


def _build_rankings_panel(r: dict) -> str:
    def table(key, table_id):
        df = r.get(key)
        return render_df_table(df, table_id=table_id) if df is not None else '<p class="empty-note">No data available.</p>'

    labels = "/".join(PERIOD_DEFINITIONS.keys())
    return (
        card("Accumulation Ranking &mdash; Top 10", table("top_10_accumulation_ranking", "rankAccumulationTable"),
             note=f"Recency-weighted, persistence-aware score across {labels} (see Methodology). "
                  "Describes broker net buying activity only.")
        + card("Distribution Ranking &mdash; Bottom 10", table("top_10_distribution_ranking", "rankDistributionTable"),
               note="The ten lowest accumulation scores, i.e. the weakest and least persistent net buying activity.")
        + '<div class="grid-2 grid-wide">'
        + card("Top Accumulation by Net Value", table("top_accumulation_by_value", "rankAccValueTable"),
               note="Ranked by the 7D net value; includes any broker in a period's top 10.")
        + card("Top Accumulation by Net Quantity", table("top_accumulation_by_qty", "rankAccQtyTable"))
        + card("Top Distribution by Net Value", table("top_distribution_by_value", "rankDistValueTable"))
        + card("Top Distribution by Net Quantity", table("top_distribution_by_qty", "rankDistQtyTable"))
        + "</div>"
    )


def build_scanner_shell_html() -> str:
    return """
    <section class="card">
      <div class="control-row">
        <label for="scannerSelect">Select Stock Symbol</label>
        <input type="text" id="scannerSelect" list="scannerList" value="" placeholder="e.g. NABIL" autocomplete="off">
        <datalist id="scannerList"></datalist>
        <span class="control-hint" id="scannerCount"></span>
        <div class="entity-bar" id="scannerSelected" hidden></div>
      </div>
      <p id="scannerSelectHint" class="empty-note" hidden></p>
    </section>
    <div id="scannerBody">
      <section class="card"><div class="card-head"><h2>Stock Overview <small>(latest trading date)</small></h2></div>
        <div id="scannerOverview" class="mini-kpis"><div class="skeleton" aria-busy="true"></div></div></section>
      <div class="stack stack-gap">
        <section class="card"><div class="card-head"><h2>Top 10 Buyer Brokers</h2></div><div id="scannerTopBuyers"></div></section>
        <section class="card"><div class="card-head"><h2>Top 10 Seller Brokers</h2></div><div id="scannerTopSellers"></div></section>
      </div>
      <div class="grid-2">
        <section class="card"><div class="card-head"><h2>Broker Dominance</h2></div>
          <p class="section-note">Share of the stock's total traded value held by its leading buyer and seller brokers.</p>
          <div id="scannerDominanceChart"></div><p id="scannerDominance" class="section-note"></p></section>
        <section class="card"><div class="card-head"><h2>Broker Activity vs Stock Trading</h2></div>
          <p class="section-note">Buy and sell value of the brokers with the largest share of this stock's turnover.</p>
          <div id="scannerVsChart"></div></section>
      </div>
      <section class="card"><div class="card-head"><h2>Broker Activity vs Total Stock Trading</h2></div>
        <p class="section-note">The 15 brokers with the largest market share of the stock (buy + sell value &divide; stock traded value).</p>
        <div id="scannerBrokerVsStock"></div></section>
      <section class="card"><div class="card-head"><h2>Buyer / Seller Balance &amp; Classification</h2></div>
        <p class="section-note">The 15 largest broker net values for the stock, with the balance classification described in Methodology.</p>
        <div id="scannerBalance"></div></section>
    </div>
    """


# ## 5.12 Report CSS (Embedded Stylesheet)
# Split into small named blocks that REPORT_CSS joins in order. Colour roles: green = positive / net buying,
# red = negative / net selling, blue = navigation and selection, amber = warnings, grey = supporting text.


# In[49]:

# ---- NMI shared design system -------------------------------------------------------------------
# ONE token block shared by all three NEPSE reports (Market Summary, Broker Analysis, Technical
# Analysis). To change the platform's look, change these variables only.
#   neutral/info = blue (--accent)   positive = green (--pos)   negative = red (--neg)
# Font: Inter when installed, otherwise the platform system stack (no web-font download, so the
# report stays fully standalone/offline).
CSS_TOKENS = r"""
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
"""

CSS_LAYOUT = r"""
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
"""

CSS_COMPONENTS = r"""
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
"""

CSS_TABLES_CHARTS = r"""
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
"""

CSS_RESPONSIVE = r"""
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
"""


CSS_TERMINAL = r"""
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

REPORT_CSS = "\n".join([CSS_TOKENS, CSS_LAYOUT, CSS_COMPONENTS, CSS_TABLES_CHARTS, CSS_RESPONSIVE, CSS_TERMINAL])


# ## 5.13 Report JavaScript (Router, Interactive Scanner & Historical Analysis)
# Vanilla JS, no external dependencies. REPORT_JS joins the named blocks below inside one function scope.
# Data: window.SCANNER_DATA / HISTORY_DATA / SCRIPT_HISTORY_DATA / PERIOD_COUNT (plus PERIOD_LABELS) are embedded
# once by assemble_html_report(); nothing is recomputed or fetched at runtime.


# In[50]:

JS_UTILS = r"""
  function esc(v) {
    if (v === null || v === undefined) return "";
    return String(v).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }
  function isNum(v) { return typeof v === "number" && isFinite(v); }
  function fmtInt(v) { return isNum(v) ? Math.round(v).toLocaleString("en-US") : "-"; }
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
  function fmtScore(v) { return isNum(v) ? v.toFixed(1) : "-"; }
  function fmtCompact(v) {
    if (!isNum(v)) return "-";
    var a = Math.abs(v), s = v < 0 ? "-" : "";
    if (a >= 1e9) return s + (a / 1e9).toFixed(2) + "B";
    if (a >= 1e6) return s + (a / 1e6).toFixed(2) + "M";
    if (a >= 1e3) return s + (a / 1e3).toFixed(2) + "K";
    return s + Math.round(a);
  }
  function netBadge(v, isQty) {
    if (!isNum(v)) return "-";
    var cls = v >= 0 ? "pos" : "neg";
    var arrow = v >= 0 ? "&#9650;" : "&#9660;";
    var body = isQty ? fmtInt(Math.abs(v)) : fmtMoney(Math.abs(v));
    return '<span class="badge ' + cls + '">' + arrow + " " + body + "</span>";
  }
  function boolFlag(v) {
    return v ? '<span class="badge pos">&#10003;</span>' : '<span class="badge neutral">&#8212;</span>';
  }
  function classBadge(label) {
    var l = String(label || "").toLowerCase();
    var cls = l.indexOf("buyer") > -1 ? "pos" : (l.indexOf("seller") > -1 ? "neg" : "neutral");
    return '<span class="badge ' + cls + '">' + esc(label) + "</span>";
  }
  function activityBadge(label) {
    var l = String(label || "").toLowerCase();
    var cls = (l.indexOf("accumulation") > -1 || l.indexOf("net buying") > -1) ? "pos"
      : ((l.indexOf("distribution") > -1 || l.indexOf("net selling") > -1) ? "neg" : "neutral");
    return '<span class="badge ' + cls + '">' + esc(label) + "</span>";
  }

  var NUM_TYPES = { int: 1, money: 1, pct: 1, net: 1, netQty: 1, ratio: 1, score: 1 };

  // type: 'text' | 'int' | 'money' | 'pct' | 'net' | 'netQty' | 'ratio' | 'bool' | 'broker' | 'score' | 'class' | 'activity'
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
      case "score": return fmtScore(val);
      case "class": return classBadge(val);
      case "activity": return activityBadge(val);
      default: return esc(val);
    }
  }

  function byId(id) { return document.getElementById(id); }

  function renderTable(elId, rows, cols) {
    var el = byId(elId);
    if (!el) return;
    if (!rows || !rows.length) {
      el.innerHTML = '<p class="empty-note">No data available.</p>';
      return;
    }
    var thead = "<tr>" + cols.map(function (c) {
      return "<th" + (NUM_TYPES[c[2]] ? ' class="num"' : "") + ">" + esc(c[1]) + "</th>";
    }).join("") + "</tr>";
    var body = rows.map(function (row, idx) {
      return "<tr>" + cols.map(function (c) {
        var v = row[c[0]];
        // Some embedded record sets carry no Rank field; show the row order instead (display only).
        if (c[0] === "Rank" && (v === undefined || v === null)) v = idx + 1;
        return "<td" + (NUM_TYPES[c[2]] ? ' class="num"' : "") + ">" + fmtCell(v, c[2]) + "</td>";
      }).join("") + "</tr>";
    }).join("");
    el.innerHTML = '<div class="table-wrap" tabindex="0" role="region" aria-label="Scrollable data table">' +
      '<table class="data-table"><thead>' + thead + "</thead><tbody>" + body + "</tbody></table></div>";
    applyTableScrollLimits(el);
  }

  function renderMiniKpis(elId, items) {
    var el = byId(elId);
    if (!el) return;
    el.innerHTML = items.map(function (it) {
      return '<div class="mini-kpi"><div class="mk-label">' + esc(it[0]) + '</div><div class="mk-value">' + it[1] + "</div></div>";
    }).join("");
  }

  function setHtml(id, html) { var el = byId(id); if (el) el.innerHTML = html; }
  function clearIds(ids) { ids.forEach(function (id) { setHtml(id, ""); }); }
"""

JS_CHARTS = r"""
  // Native HTML/CSS bars (same markup as the Python-side chart_* helpers). Nothing to initialise or resize.
  function chartPairs(items, aria) {
    var mx = 0;
    items.forEach(function (i) { mx = Math.max(mx, isNum(i.buy) ? i.buy : 0, isNum(i.sell) ? i.sell : 0); });
    if (!items.length || !mx) return '<p class="empty-note">No data available.</p>';
    var rows = items.map(function (i) {
      var b = isNum(i.buy) ? i.buy : 0, s = isNum(i.sell) ? i.sell : 0;
      return '<div class="pbar" title="' + esc(i.label) + " - buy " + esc(fmtMoney(b)) + " / sell " + esc(fmtMoney(s)) + '">' +
        '<span class="b-label">' + esc(i.label) + '</span><span class="p-bars">' +
        '<span class="p-row"><span class="b-track"><i class="b-fill pos" style="width:' + (b / mx * 100).toFixed(1) + '%"></i></span><em>' + esc(fmtCompact(b)) + "</em></span>" +
        '<span class="p-row"><span class="b-track"><i class="b-fill neg" style="width:' + (s / mx * 100).toFixed(1) + '%"></i></span><em>' + esc(fmtCompact(s)) + "</em></span>" +
        "</span></div>";
    }).join("");
    return '<div class="legend"><span class="lg"><i class="sw pos"></i>Buy value</span><span class="lg"><i class="sw neg"></i>Sell value</span></div>' +
      '<div class="chart" role="img" aria-label="' + esc(aria || "") + '">' + rows + "</div>";
  }

  function chartShare(items, aria) {
    var mx = 0;
    items.forEach(function (i) { mx = Math.max(mx, isNum(i.value) ? i.value : 0); });
    if (!items.length || mx <= 0) return '<p class="empty-note">No data available.</p>';
    var rows = items.map(function (i) {
      var v = isNum(i.value) ? i.value : 0;
      return '<div class="sbar" title="' + esc(i.label) + ": " + esc(i.text) + '"><span class="b-label">' + esc(i.label) + "</span>" +
        '<span class="b-track"><i class="b-fill ' + esc(i.cls || "accent") + '" style="width:' + (v / mx * 100).toFixed(1) + '%"></i></span>' +
        '<span class="b-val">' + esc(i.text) + "</span></div>";
    }).join("");
    return '<div class="chart" role="img" aria-label="' + esc(aria || "") + '">' + rows + "</div>";
  }
"""

JS_TABLES = r"""
  // ---------------------------------------------------------------
  // Scrollable tables: a table with more than 8 rows is capped to the height of header + 8 body rows
  // (rest reachable by scrolling) with a "View All" toggle. Heights are measured, so a table inside a
  // hidden view cannot be measured: those are skipped and sized when their view is first shown.
  // ---------------------------------------------------------------
  var scrollWrapCounter = 0;

  function applyTableScrollLimits(root) {
    var scope = (root && root.querySelectorAll) ? root : document;
    var wraps = (scope.classList && scope.classList.contains("table-wrap")) ? [scope] : scope.querySelectorAll(".table-wrap");
    Array.prototype.forEach.call(wraps, function (wrap) {
      if (!wrap.getClientRects().length) return;          // hidden view: size it once it is shown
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
      var rowsH = 0, counted = 0;
      for (var i = 0; i < bodyRows.length && counted < 8; i++) {
        if (bodyRows[i].style.display === "none") continue;   // rows hidden by a search filter
        rowsH += bodyRows[i].getBoundingClientRect().height;
        counted++;
      }
      var cappedHeight = Math.ceil(headH + rowsH);
      wrap.setAttribute("data-capped-height", cappedHeight);
      if (!wrap.id) { scrollWrapCounter += 1; wrap.id = "tblwrap-" + scrollWrapCounter; }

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
        wrap.insertAdjacentHTML("afterend",
          '<div class="view-all-wrap"><button type="button" class="view-all-btn" data-target="' + esc(wrap.id) +
          '" data-total="' + total + '">' + (isExpanded ? "Show Less" : "View All (" + total + " rows)") + "</button></div>");
      }
    });
  }

  function initViewAllButtons() {
    // One delegated listener for every present and future button.
    document.addEventListener("click", function (e) {
      var btn = e.target.closest ? e.target.closest(".view-all-btn") : null;
      if (!btn) return;
      var wrap = byId(btn.getAttribute("data-target"));
      if (!wrap) return;
      if (wrap.getAttribute("data-expanded") === "true") {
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

  function parseList(attr, asInt) {
    return (attr || "").split(",").map(function (s) { return s.trim(); })
      .filter(Boolean).map(function (s) { return asInt ? parseInt(s, 10) : s; })
      .filter(function (n) { return asInt ? !isNaN(n) : true; });
  }

  // Client-side row filter for the search boxes.
  function initRowFilters() {
    Array.prototype.forEach.call(document.querySelectorAll("input.row-filter"), function (input) {
      var targets = parseList(input.getAttribute("data-target"), false);
      var cols = parseList(input.getAttribute("data-cols"), true);
      input.addEventListener("input", function () {
        var q = input.value.trim().toLowerCase();
        targets.forEach(function (tid) {
          var table = byId(tid);
          if (!table) return;
          Array.prototype.forEach.call(table.querySelectorAll("tbody tr"), function (row) {
            if (q === "") { row.style.display = ""; return; }
            var cells = row.querySelectorAll("td");
            var haystack = cols.length
              ? cols.map(function (i) { return cells[i] ? cells[i].textContent : ""; }).join(" ")
              : row.textContent;
            row.style.display = haystack.toLowerCase().indexOf(q) === -1 ? "none" : "";
          });
        });
      });
    });
  }

  // Populate each search box's suggestion list from the values actually present in the column(s) it filters.
  function initSearchSuggestions() {
    Array.prototype.forEach.call(document.querySelectorAll("input.row-filter"), function (input) {
      var datalist = byId(input.getAttribute("list") || "");
      if (!datalist) return;
      var targets = parseList(input.getAttribute("data-target"), false);
      var cols = parseList(input.getAttribute("data-cols"), true);
      var seen = {};
      targets.forEach(function (tid) {
        var table = byId(tid);
        if (!table) return;
        Array.prototype.forEach.call(table.querySelectorAll("tbody tr"), function (row) {
          var cells = row.querySelectorAll("td");
          var vals = cols.length
            ? cols.map(function (i) { return cells[i] ? cells[i].textContent.trim() : ""; })
            : [row.textContent.trim()];
          vals.forEach(function (v) { if (v) seen[v] = true; });
        });
      });
      datalist.innerHTML = Object.keys(seen).sort().map(function (v) { return '<option value="' + esc(v) + '"></option>'; }).join("");
    });
  }

  // Click-to-sort headers (Buy Value / Sell Value columns).
  function initSortableTables() {
    Array.prototype.forEach.call(document.querySelectorAll("table.sortable-table"), function (table) {
      var tbody = table.querySelector("tbody");
      if (!tbody) return;
      var headers = table.querySelectorAll("th[data-key]");
      Array.prototype.forEach.call(headers, function (th) {
        th.addEventListener("click", function () {
          var key = th.getAttribute("data-key");
          var nextDir = th.getAttribute("data-dir") === "desc" ? "asc" : "desc";
          Array.prototype.forEach.call(headers, function (t) {
            t.removeAttribute("data-dir");
            var a = t.querySelector(".sort-arrow");
            if (a) a.innerHTML = "";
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
"""

JS_HISTORY = r"""
  // ---------------------------------------------------------------
  // Broker Historical Analysis (Broker / Script / Compare / Rankings). Initialised the first time the
  // view is opened; every selector change only re-renders from the embedded data.
  // ---------------------------------------------------------------
  var PERIODS = (window.PERIOD_LABELS && window.PERIOD_LABELS.length) ? window.PERIOD_LABELS : ["1D", "3D", "7D"];
  var historyBrokers = [];
  var historyScripts = [];
  var currentHistoryPeriod = PERIODS[0];
  var currentHistoryMode = "broker"; // "broker" | "script" | "compare" | "rankings"

  function periodRow(d, period) {
    var rows = (d && d.by_period) || [];
    for (var i = 0; i < rows.length; i++) { if (rows[i].Period === period) return rows[i]; }
    return null;
  }

  function renderHistoryKpis(d) {
    var r = periodRow(d, currentHistoryPeriod);
    if (!r) { setHtml("historyKpis", ""); return; }
    var p = currentHistoryPeriod;
    var items = [
      [p + " Buy Value", fmtMoney(r["Buy Value"])],
      [p + " Sell Value", fmtMoney(r["Sell Value"])],
      [p + " Net Value", netBadge(r["Net Value"], false)],
      [p + " Net Quantity", netBadge(r["Net Quantity"], true)],
      [p + " Transactions", fmtInt(r["Transactions"])],
      [p + " Stocks Traded", fmtInt(r["Stocks Traded"])]
    ];
    if (isNum(d.accumulation_score)) {
      items.push(["Accumulation Score", fmtScore(d.accumulation_score) + " / 100"]);
      items.push(["Persistence Count", esc(d.persistence_count) + "/" + (window.PERIOD_COUNT || PERIODS.length)]);
    }
    renderMiniKpis("historyKpis", items);
  }

  function renderHistoryChart(d) {
    var items = (d.by_period || []).map(function (r) {
      return { label: r.Period, buy: r["Buy Value"], sell: r["Sell Value"] };
    });
    setHtml("historyChart", chartPairs(items, "Buy value versus sell value for each rolling period"));
  }

  function renderHistoryByPeriod(d) {
    renderTable("historyByPeriod", d.by_period, [
      ["Period", "Period", "text"], ["Buy Quantity", "Buy Qty", "int"],
      ["Sell Quantity", "Sell Qty", "int"], ["Net Quantity", "Net Qty", "netQty"],
      ["Buy Value", "Buy Value", "money"], ["Sell Value", "Sell Value", "money"],
      ["Net Value", "Net Value", "net"], ["Transactions", "Txns", "int"],
      ["Stocks Traded", "Stocks Traded", "int"]
    ]);
    var scoreEl = byId("historyAccumulationScore");
    if (scoreEl) {
      if (d.accumulation_score !== null && d.accumulation_score !== undefined) {
        scoreEl.innerHTML = "Recency-weighted accumulation score: <strong>" + Number(d.accumulation_score).toFixed(1) +
          "</strong> / 100 &nbsp;&middot;&nbsp; Persistence count: <strong>" + esc(d.persistence_count) +
          "/" + (window.PERIOD_COUNT || PERIODS.length) + "</strong> &nbsp;&middot;&nbsp; " + esc(d.activity_type || "");
      } else {
        scoreEl.innerHTML = "";
      }
    }
  }

  function renderHistoryPeriodTables(d, period) {
    var cols = [
      ["Rank", "Rank", "int"], ["Symbol", "Symbol", "text"], ["Sector", "Sector", "text"],
      ["Quantity", "Quantity", "int"], ["Value", "Value", "money"], ["Average Rate", "Avg Rate", "money"]
    ];
    renderTable("historyTopPurchased", (d.top_purchased || {})[period] || [], cols);
    renderTable("historyTopSold", (d.top_sold || {})[period] || [], cols);
  }

  function renderPersistence(elId, rows) {
    var cols = [["Symbol", "Symbol", "text"], ["Sector", "Sector", "text"]];
    PERIODS.forEach(function (p) { cols.push(["Present " + p, p, "bool"]); });
    cols.push(["Persistence Score", "Score", "int"]);
    renderTable(elId, rows || [], cols);
  }

  function renderHistory(brokerId) {
    var d = window.HISTORY_DATA[String(brokerId)];
    if (!d) return;
    renderEntity("historySelected", "Broker " + d.broker, isNum(d.accumulation_score) ? activityBadge(d.activity_type) : "");
    renderHistoryKpis(d);
    renderHistoryChart(d);
    renderHistoryByPeriod(d);
    renderHistoryPeriodTables(d, currentHistoryPeriod);
    renderPersistence("historyPersistBuy", d.persistence && d.persistence.buy);
    renderPersistence("historyPersistSell", d.persistence && d.persistence.sell);
  }

  function resolveHistoryBroker(raw) {
    var q = (raw || "").trim();
    if (!q) return null;
    if (window.HISTORY_DATA[q]) return q;
    var digits = q.replace(/[^0-9]/g, "");          // accepts "12" or "Broker 12"
    if (digits && window.HISTORY_DATA[digits]) return digits;
    return null;
  }

  function showHint(id, text, idle) {
    var h = byId(id);
    if (h) { h.hidden = false; h.textContent = text; h.setAttribute("data-state", idle ? "idle" : "alert"); }
  }
  function hideHint(id) { var h = byId(id); if (h) h.hidden = true; }

  function showHistoryHint(query) {
    var example = historyBrokers.length ? (" Try Broker " + historyBrokers[0] + ".") : "";
    var empty = !String(query || "").trim();
    showHint("historySelectHint",
             empty ? "Select a broker to view its rolling-period activity." : "No broker found for \u201c" + query + "\u201d." + example, empty);
    clearEntity("historySelected");
    clearIds(["historyKpis", "historyChart", "historyByPeriod", "historyTopPurchased", "historyTopSold",
              "historyPersistBuy", "historyPersistSell", "historyAccumulationScore"]);
  }
  function hideHistoryHint() { hideHint("historySelectHint"); }

  // ---- Script side ----
  function renderScriptHistoryByPeriod(d) {
    renderTable("historyScriptByPeriod", d.by_period, [
      ["Period", "Period", "text"], ["Traded Quantity", "Traded Qty", "int"],
      ["Traded Value", "Traded Value", "money"], ["Average Rate", "Avg Rate", "money"],
      ["Transactions", "Txns", "int"], ["Buyer Brokers", "Buyer Brokers", "int"],
      ["Seller Brokers", "Seller Brokers", "int"]
    ]);
  }

  function renderScriptHistoryPeriodTables(d, period) {
    var cols = [
      ["Rank", "Rank", "int"], ["Broker", "Broker", "broker"],
      ["Quantity", "Quantity", "int"], ["Value", "Value", "money"], ["Average Rate", "Avg Rate", "money"],
      ["% of Total Stock Value", "% of Stock Value", "pct"]
    ];
    renderTable("historyScriptTopBuyers", (d.top_buyers || {})[period] || [], cols);
    renderTable("historyScriptTopSellers", (d.top_sellers || {})[period] || [], cols);
  }

  function renderScriptHistory(symbol) {
    var d = window.SCRIPT_HISTORY_DATA[symbol];
    if (!d) return;
    var sc = window.SCANNER_DATA && window.SCANNER_DATA[symbol];
    renderEntity("historyScriptSelected", symbol, entityTag(sc && sc.overview && sc.overview.sector));
    renderScriptHistoryByPeriod(d);
    renderScriptHistoryPeriodTables(d, currentHistoryPeriod);
    var link = byId("historyScannerLink");
    if (link) link.hidden = !(window.SCANNER_DATA && window.SCANNER_DATA[symbol]);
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
    var example = historyScripts.length ? (" Try " + historyScripts[0] + ".") : "";
    var empty = !String(query || "").trim();
    showHint("historyScriptSelectHint",
             empty ? "Select a script to view its rolling-period broker activity." : "No script found for \u201c" + query + "\u201d." + example, empty);
    clearEntity("historyScriptSelected");
    clearIds(["historyScriptByPeriod", "historyScriptTopBuyers", "historyScriptTopSellers"]);
  }
  function hideHistoryScriptHint() { hideHint("historyScriptSelectHint"); }

  // ---- Mode / visibility ----
  function updateHistoryVisibility() {
    var m = currentHistoryMode;
    var isRank = m === "rankings";
    var showBroker = m === "broker" || m === "compare";
    var showScript = m === "script" || m === "compare";
    function setHidden(id, hidden) { var el = byId(id); if (el) el.hidden = hidden; }
    setHidden("historyBrokerControl", !showBroker);
    setHidden("historyScriptControl", !showScript);
    setHidden("historyPeriodRow", isRank);
    setHidden("historyBrokerPanel", m !== "broker");
    setHidden("historyScriptPanel", m !== "script");
    setHidden("historyComparePanel", m !== "compare");
    setHidden("historyRankingsPanel", !isRank);
    if (!showBroker) hideHistoryHint();
    if (!showScript) hideHistoryScriptHint();
  }

  // ---- Compare Broker & Script (key-value summary) ----
  function renderCompareTable(brokerId, symbol, period) {
    var el = byId("historyCompareTable");
    if (!el) return;
    var bd = window.HISTORY_DATA[String(brokerId)];
    var stock = bd && bd.by_stock && bd.by_stock[period] ? bd.by_stock[period][symbol] : null;
    if (!stock) {
      var otherPeriods = [];
      if (bd && bd.by_stock) {
        PERIODS.forEach(function (p) {
          if (p !== period && bd.by_stock[p] && bd.by_stock[p][symbol]) otherPeriods.push(p);
        });
      }
      var hint = otherPeriods.length
        ? (" This broker has recorded activity in " + esc(symbol) + " during: " + esc(otherPeriods.join(", ")) + " &mdash; try switching periods.")
        : "";
      el.innerHTML = '<p class="empty-note">Broker ' + esc(brokerId) + " has no recorded trades in " + esc(symbol) +
        " during the " + esc(period) + " window." + hint + "</p>";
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
      ["Position", esc(stock.position || "")]
    ];
    var body = rows.map(function (r) {
      return '<tr><td class="kv-key">' + r[0] + '</td><td class="num">' + r[1] + "</td></tr>";
    }).join("");
    el.innerHTML = '<div class="table-wrap" tabindex="0" role="region" aria-label="Scrollable data table">' +
      '<table class="data-table kv-table"><tbody>' + body + "</tbody></table></div>";
    applyTableScrollLimits(el);
  }

  function refreshCompare() {
    var el = byId("historyCompareTable");
    var brokerInput = byId("historySelect");
    var scriptInput = byId("historyScriptSelect");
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
    var brokerInput = byId("historySelect");
    var scriptInput = byId("historyScriptSelect");
    if (currentHistoryMode === "broker" && brokerInput) {
      var brokerId = resolveHistoryBroker(brokerInput.value);
      if (brokerId) { hideHistoryHint(); renderHistory(brokerId); } else { showHistoryHint(brokerInput.value); }
    }
    if (currentHistoryMode === "script" && scriptInput) {
      var symbol = resolveHistoryScript(scriptInput.value);
      if (symbol) { hideHistoryScriptHint(); renderScriptHistory(symbol); } else { showHistoryScriptHint(scriptInput.value); }
    }
    if (currentHistoryMode === "compare") {
      hideHistoryHint();
      hideHistoryScriptHint();
      refreshCompare();
    }
    if (currentHistoryMode === "rankings") {
      applyTableScrollLimits(byId("historyRankingsPanel"));
    }
  }

  function initHistory() {
    var input = byId("historySelect");
    var scriptInput = byId("historyScriptSelect");
    if (!input && !scriptInput) return;

    historyBrokers = Object.keys(window.HISTORY_DATA || {}).sort(function (a, b) { return Number(a) - Number(b); });
    historyScripts = Object.keys(window.SCRIPT_HISTORY_DATA || {}).sort();

    setHtml("historyBrokerList", historyBrokers.map(function (b) { return '<option value="Broker ' + esc(b) + '"></option>'; }).join(""));
    setHtml("historyScriptList", historyScripts.map(function (s) { return '<option value="' + esc(s) + '"></option>'; }).join(""));

    [input, scriptInput].forEach(function (el) {
      if (!el) return;
      el.addEventListener("input", refreshHistory);
      el.addEventListener("change", refreshHistory);
    });

    var modeTabs = document.querySelectorAll("#historyModeTabs .tab");
    Array.prototype.forEach.call(modeTabs, function (tab) {
      tab.addEventListener("click", function () {
        Array.prototype.forEach.call(modeTabs, function (t) { t.classList.remove("active"); });
        tab.classList.add("active");
        currentHistoryMode = tab.getAttribute("data-mode");
        updateHistoryVisibility();
        refreshHistory();
        applyTableScrollLimits(byId("historyPanels"));
      });
    });

    var periodTabs = document.querySelectorAll("#historyPeriodTabs .tab");
    Array.prototype.forEach.call(periodTabs, function (tab) {
      tab.addEventListener("click", function () {
        Array.prototype.forEach.call(periodTabs, function (t) { t.classList.remove("active"); });
        tab.classList.add("active");
        currentHistoryPeriod = tab.getAttribute("data-period");
        refreshHistory();
      });
    });

    // "Open in Stock Scanner": carry the selected symbol over, then let the link's own #scanner navigation run.
    var link = byId("historyScannerLink");
    if (link) {
      link.addEventListener("click", function () {
        var sym = resolveHistoryScript(scriptInput && scriptInput.value);
        if (sym) setScannerSymbol(sym);
      });
    }

    updateHistoryVisibility();
    if (input && historyBrokers.length) input.value = "Broker " + historyBrokers[0];
    if (scriptInput && historyScripts.length) scriptInput.value = historyScripts[0];
    refreshHistory();
  }
"""

JS_SCANNER = r"""
  // ---------------------------------------------------------------
  // Stock / Script Broker Scanner (latest trading date). Reads window.SCANNER_DATA only.
  // ---------------------------------------------------------------
  var scannerSymbols = [];
  var scannerReady = false;
  var pendingScannerSymbol = null;

  function scannerDefaultSymbol() {
    var best = null, bestVal = -Infinity;
    scannerSymbols.forEach(function (s) {
      var v = window.SCANNER_DATA[s] && window.SCANNER_DATA[s].overview && window.SCANNER_DATA[s].overview.total_traded_value;
      if (isNum(v) && v > bestVal) { bestVal = v; best = s; }
    });
    return best || scannerSymbols[0] || "";
  }

  function resolveScannerSymbol(raw) {
    var q = (raw || "").trim();
    if (!q) return null;
    if (window.SCANNER_DATA[q]) return q;
    var upper = q.toUpperCase();
    var match = scannerSymbols.filter(function (s) { return s.toUpperCase() === upper; });
    return match.length ? match[0] : null;
  }

  function renderScanner(symbol) {
    var d = window.SCANNER_DATA[symbol];
    if (!d) return;
    var ov = d.overview || {};
    renderEntity("scannerSelected", symbol, entityTag(ov.sector));
    renderMiniKpis("scannerOverview", [
      ["Total Transactions", fmtInt(ov.total_transactions)],
      ["Total Quantity", fmtInt(ov.total_quantity)],
      ["Total Traded Value", fmtMoney(ov.total_traded_value)],
      ["Average Traded Rate", fmtMoney(ov.average_traded_rate)],
      ["Highest Traded Rate", fmtMoney(ov.highest_traded_rate)],
      ["Lowest Traded Rate", fmtMoney(ov.lowest_traded_rate)],
      ["Active Buyer Brokers", fmtInt(ov.active_buyer_brokers)],
      ["Active Seller Brokers", fmtInt(ov.active_seller_brokers)]
    ]);

    renderTable("scannerTopBuyers", d.top_buyer_brokers, [
      ["Rank", "Rank", "int"], ["Broker", "Broker", "broker"], ["Buy Quantity", "Buy Qty", "int"],
      ["Buy Value", "Buy Value", "money"], ["Average Buy Rate", "Avg Buy Rate", "money"],
      ["Transactions", "Txns", "int"], ["% of Total Stock Quantity", "% of Qty", "pct"],
      ["% of Total Stock Value", "% of Value", "pct"]
    ]);
    renderTable("scannerTopSellers", d.top_seller_brokers, [
      ["Rank", "Rank", "int"], ["Broker", "Broker", "broker"], ["Sell Quantity", "Sell Qty", "int"],
      ["Sell Value", "Sell Value", "money"], ["Average Sell Rate", "Avg Sell Rate", "money"],
      ["Transactions", "Txns", "int"], ["% of Total Stock Quantity", "% of Qty", "pct"],
      ["% of Total Stock Value", "% of Value", "pct"]
    ]);

    var dm = d.dominance || {};
    setHtml("scannerDominanceChart", chartShare([
      { label: "Top buyer", value: dm.top_buyer_broker_share_pct, text: fmtPct(dm.top_buyer_broker_share_pct), cls: "pos" },
      { label: "Top 3 buyers", value: dm.top_3_buyer_broker_share_pct, text: fmtPct(dm.top_3_buyer_broker_share_pct), cls: "pos" },
      { label: "Top 10 buyers", value: dm.top_10_buyer_broker_share_pct, text: fmtPct(dm.top_10_buyer_broker_share_pct), cls: "pos" },
      { label: "Top seller", value: dm.top_seller_broker_share_pct, text: fmtPct(dm.top_seller_broker_share_pct), cls: "neg" },
      { label: "Top 3 sellers", value: dm.top_3_seller_broker_share_pct, text: fmtPct(dm.top_3_seller_broker_share_pct), cls: "neg" },
      { label: "Top 10 sellers", value: dm.top_10_seller_broker_share_pct, text: fmtPct(dm.top_10_seller_broker_share_pct), cls: "neg" }
    ], "Share of the stock's traded value held by its leading buyer and seller brokers"));
    setHtml("scannerDominance",
      "Top buyer broker holds <strong>" + fmtPct(dm.top_buyer_broker_share_pct) +
      "</strong> of stock value; top 3 buyer brokers combined hold <strong>" + fmtPct(dm.top_3_buyer_broker_share_pct) +
      "</strong>. Top seller broker holds <strong>" + fmtPct(dm.top_seller_broker_share_pct) +
      "</strong>; top 3 seller brokers combined hold <strong>" + fmtPct(dm.top_3_seller_broker_share_pct) + "</strong>.");

    var vs = d.broker_vs_stock || [];
    setHtml("scannerVsChart", chartPairs(vs.slice(0, 10).map(function (r) {
      return { label: "Broker " + r.broker, buy: r.buy_value, sell: r.sell_value };
    }), "Buy and sell value of the brokers with the largest share of this stock's turnover"));
    renderTable("scannerBrokerVsStock", vs, [
      ["broker", "Broker", "broker"], ["buy_value", "Buy Value", "money"], ["sell_value", "Sell Value", "money"],
      ["net_value", "Net Value", "net"], ["broker_buy_share_pct", "Buy Share %", "pct"],
      ["broker_sell_share_pct", "Sell Share %", "pct"], ["broker_market_share_pct", "Market Share %", "pct"]
    ]);
    renderTable("scannerBalance", d.buyer_seller_balance, [
      ["Broker", "Broker", "broker"], ["Buy Value", "Buy Value", "money"], ["Sell Value", "Sell Value", "money"],
      ["Net Value", "Net Value", "net"], ["Buy/Sell Ratio", "Buy/Sell Ratio", "ratio"],
      ["Net % of Stock Trading Value", "Net % of Stock", "pct"], ["Classification", "Classification", "class"]
    ]);
  }

  function refreshScanner() {
    var input = byId("scannerSelect");
    if (!input) return;
    var sym = resolveScannerSymbol(input.value);
    var body = byId("scannerBody");
    if (sym) {
      hideHint("scannerSelectHint");
      if (body) body.hidden = false;
      renderScanner(sym);
    } else {
      var example = scannerSymbols.length ? (" Try " + scannerSymbols[0] + ".") : "";
      var emptyQ = !String(input.value || "").trim();
      showHint("scannerSelectHint",
               emptyQ ? "Select a stock symbol to view its broker activity." : "No stock found for \u201c" + input.value + "\u201d on the latest trading date." + example, emptyQ);
      clearEntity("scannerSelected");
      if (body) body.hidden = true;
    }
  }

  function setScannerSymbol(sym) {
    pendingScannerSymbol = sym;
    var input = byId("scannerSelect");
    if (scannerReady && input) { input.value = sym; refreshScanner(); }
  }

  function initScanner() {
    var input = byId("scannerSelect");
    if (!input) return;
    scannerSymbols = Object.keys(window.SCANNER_DATA || {}).sort();
    setHtml("scannerList", scannerSymbols.map(function (s) { return '<option value="' + esc(s) + '"></option>'; }).join(""));
    var count = byId("scannerCount");
    if (count) count.textContent = scannerSymbols.length + " stocks traded on the latest trading date";
    input.addEventListener("input", refreshScanner);
    input.addEventListener("change", refreshScanner);
    scannerReady = true;
    input.value = pendingScannerSymbol || scannerDefaultSymbol();
    refreshScanner();
  }
"""

JS_COMBO = r"""
  // ---------------------------------------------------------------------------------------------
  // Selected-entity bar + terminal-style suggestion dropdown for the broker / stock selectors.
  // Progressive enhancement: the <datalist> stays the data source; choosing a suggestion writes the
  // value to the input and fires the same input/change events the existing selector logic listens to.
  // ---------------------------------------------------------------------------------------------
  function entityTag(text) { return text ? '<span class="eb-tag">' + esc(text) + "</span>" : ""; }
  function renderEntity(elId, name, tagHtml) {
    var el = byId(elId);
    if (!el) return;
    el.hidden = false;
    el.innerHTML = '<span class="eb-name">' + esc(name) + "</span>" + (tagHtml || "");
  }
  function clearEntity(elId) { var el = byId(elId); if (el) { el.hidden = true; el.innerHTML = ""; } }

  function comboMeta(inputId, value) {
    try {
      if (inputId === "scannerSelect" || inputId === "historyScriptSelect") {
        var s = window.SCANNER_DATA && window.SCANNER_DATA[value];
        return s && s.overview && s.overview.sector ? s.overview.sector : "";
      }
      if (inputId === "historySelect") {
        var h = window.HISTORY_DATA && window.HISTORY_DATA[String(value).replace(/[^0-9]/g, "")];
        return h && h.activity_type ? h.activity_type : "";
      }
    } catch (e) {}
    return "";
  }

  function enhanceCombo(input) {
    var listId = input.getAttribute("list");
    var source = listId ? byId(listId) : null;
    if (!source || input.getAttribute("data-combo")) return;
    input.setAttribute("data-combo", "1");
    input.removeAttribute("list");                       // hide the native dropdown; the datalist remains the data source
    var wrap = document.createElement("div");
    wrap.className = "search-field";
    input.parentNode.insertBefore(wrap, input);
    wrap.appendChild(input);
    wrap.insertAdjacentHTML("afterbegin", '<svg class="sf-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/></svg>');
    var clear = document.createElement("button");
    clear.type = "button"; clear.className = "sf-clear"; clear.setAttribute("aria-label", "Clear selection"); clear.innerHTML = "&times;";
    var list = document.createElement("div");
    list.className = "combo-list"; list.id = input.id + "Combo"; list.setAttribute("role", "listbox"); list.hidden = true;
    wrap.appendChild(clear); wrap.appendChild(list);
    input.setAttribute("role", "combobox"); input.setAttribute("aria-autocomplete", "list");
    input.setAttribute("aria-expanded", "false"); input.setAttribute("aria-controls", list.id);

    var shown = [], active = -1, typed = false;

    function values() { return Array.prototype.map.call(source.options, function (o) { return o.value; }); }
    function fire() {
      input.dispatchEvent(new Event("input", { bubbles: true }));
      input.dispatchEvent(new Event("change", { bubbles: true }));
    }
    function close() {
      list.hidden = true; active = -1;
      input.setAttribute("aria-expanded", "false"); input.removeAttribute("aria-activedescendant");
    }
    function setActive(i) {
      var nodes = list.querySelectorAll(".combo-item");
      if (!nodes.length) { active = -1; return; }
      active = (i + nodes.length) % nodes.length;
      for (var k = 0; k < nodes.length; k++) nodes[k].classList.toggle("active", k === active);
      input.setAttribute("aria-activedescendant", nodes[active].id);
      if (nodes[active].scrollIntoView) nodes[active].scrollIntoView({ block: "nearest" });
    }
    function rank(v, q) { var l = v.toLowerCase(); return l === q ? 0 : (l.indexOf(q) === 0 ? 1 : 2); }
    function render() {
      var q = typed ? input.value.trim().toLowerCase() : "";
      var all = values();
      var hits = q ? all.filter(function (v) { return v.toLowerCase().indexOf(q) !== -1; }) : all;
      if (q) hits = hits.map(function (v, i) { return [v, i]; })
                        .sort(function (a, b) { return (rank(a[0], q) - rank(b[0], q)) || (a[1] - b[1]); })
                        .map(function (p) { return p[0]; });
      shown = hits.slice(0, 50);
      var html;
      if (!shown.length) {
        html = '<div class="combo-empty">No matches for \u201c' + esc(input.value.trim()) + '\u201d. Check the entry or clear the field.</div>';
      } else {
        html = shown.map(function (v, i) {
          var meta = comboMeta(input.id, v), at = q ? v.toLowerCase().indexOf(q) : -1;
          var label = at >= 0 ? esc(v.slice(0, at)) + "<mark>" + esc(v.slice(at, at + q.length)) + "</mark>" + esc(v.slice(at + q.length)) : esc(v);
          return '<div class="combo-item" role="option" id="' + list.id + "-" + i + '" data-value="' + esc(v) + '">' +
                 '<span class="ci-main">' + label + "</span>" + (meta ? '<span class="ci-meta">' + esc(meta) + "</span>" : "") + "</div>";
        }).join("");
        if (hits.length > shown.length) {
          html += '<div class="combo-foot">Showing ' + shown.length + " of " + hits.length + " &mdash; keep typing to narrow the list</div>";
        }
      }
      list.innerHTML = html;
      list.hidden = false;
      input.setAttribute("aria-expanded", "true");
      var cur = typed ? -1 : shown.indexOf(input.value.trim());
      setActive(shown.length ? (cur >= 0 ? cur : 0) : -1);
    }
    function pick(v) { input.value = v; typed = false; close(); fire(); }

    input.addEventListener("focus", function () { typed = false; render(); });
    input.addEventListener("click", function () { if (list.hidden) { typed = false; render(); } });
    input.addEventListener("input", function (e) { if (e.isTrusted) { typed = true; render(); } });
    input.addEventListener("blur", close);
    input.addEventListener("keydown", function (e) {
      if (e.key === "ArrowDown") { e.preventDefault(); if (list.hidden) { typed = false; render(); } else setActive(active + 1); }
      else if (e.key === "ArrowUp") { e.preventDefault(); if (!list.hidden) setActive(active - 1); }
      else if (e.key === "Enter") { if (!list.hidden && active >= 0 && shown[active] !== undefined) { e.preventDefault(); pick(shown[active]); } }
      else if (e.key === "Escape" || e.key === "Tab") { close(); }
    });
    list.addEventListener("mousedown", function (e) {
      e.preventDefault();                                // keep focus in the input
      var n = e.target.closest ? e.target.closest(".combo-item") : null;
      if (n) pick(n.getAttribute("data-value"));
    });
    clear.addEventListener("mousedown", function (e) {
      e.preventDefault();
      input.value = ""; fire(); typed = false; input.focus(); render();
    });
  }

  function initComboboxes() {
    ["scannerSelect", "historySelect", "historyScriptSelect"].forEach(function (id) {
      var el = byId(id);
      if (el) enhanceCombo(el);
    });
  }
"""

JS_ROUTER = r"""
  // ---------------------------------------------------------------
  // Navigation: one hash router for every dashboard view, plus the mobile drawer.
  // ---------------------------------------------------------------
  var LEGACY_ALIASES = __LEGACY_ALIASES__;
  var DEFAULT_VIEW = "overview";
  var viewEls = {};
  var navItems = [];
  var viewInit = { "historical-analysis": initHistory, "scanner": initScanner };
  var viewInitDone = {};
  var viewSizedAtWidth = {};
  var currentView = null;

  function viewFromHash() {
    var h = (window.location.hash || "").replace(/^#\/?/, "");
    try { h = decodeURIComponent(h); } catch (e) {}
    h = h.toLowerCase();
    if (Object.prototype.hasOwnProperty.call(LEGACY_ALIASES, h)) h = LEGACY_ALIASES[h];
    return Object.prototype.hasOwnProperty.call(viewEls, h) ? h : null;
  }

  function writeCanonicalHash(name) {
    if (window.location.hash === "#" + name) return;
    try { window.history.replaceState(null, "", "#" + name); }
    catch (e) { window.location.hash = name; }
  }

  function showView(name, scrollTop) {
    if (name !== currentView) {
      Object.keys(viewEls).forEach(function (k) { viewEls[k].hidden = (k !== name); });
      currentView = name;
      navItems.forEach(function (a) {
        var on = a.getAttribute("data-view") === name;
        a.classList.toggle("active", on);
        if (on) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
      });
      var title = byId("currentViewTitle");
      if (title) title.textContent = viewEls[name].getAttribute("data-title") || "";
      if (scrollTop) window.scrollTo(0, 0);
    }
    if (!viewInitDone[name] && viewInit[name]) { viewInitDone[name] = true; viewInit[name](); }
    // Size scroll-capped tables once the view is visible (re-size only if the viewport width changed).
    if (viewSizedAtWidth[name] !== window.innerWidth) {
      viewSizedAtWidth[name] = window.innerWidth;
      applyTableScrollLimits(viewEls[name]);
    }
    closeDrawer(false);
  }

  function onHashChange(initial) {
    var name = viewFromHash();
    if (!name) { name = DEFAULT_VIEW; writeCanonicalHash(name); }
    else if (window.location.hash !== "#" + name) { writeCanonicalHash(name); }   // legacy alias -> canonical
    showView(name, !initial);
  }

  function initRouter() {
    Array.prototype.forEach.call(document.querySelectorAll(".view[data-view]"), function (el) {
      viewEls[el.getAttribute("data-view")] = el;
    });
    navItems = Array.prototype.slice.call(document.querySelectorAll(".nav-item[data-view]"));
    window.addEventListener("hashchange", function () { onHashChange(false); });
    // Same-hash clicks do not fire hashchange; still close the drawer.
    Array.prototype.forEach.call(document.querySelectorAll("#sidebar a"), function (a) {
      a.addEventListener("click", function () { closeDrawer(false); });
    });
    onHashChange(true);
  }

  // ---- mobile drawer ----
  function drawerOpen() { return document.body.classList.contains("nav-open"); }

  function openDrawer() {
    document.body.classList.add("nav-open");
    var t = byId("menuToggle");
    if (t) { t.setAttribute("aria-expanded", "true"); t.setAttribute("aria-label", "Close navigation menu"); }
    var first = document.querySelector("#sidebar .nav-item.active") || document.querySelector("#sidebar .nav-item");
    if (first) first.focus();
  }

  function closeDrawer(restoreFocus) {
    if (!drawerOpen()) return;
    document.body.classList.remove("nav-open");
    var t = byId("menuToggle");
    if (t) {
      t.setAttribute("aria-expanded", "false");
      t.setAttribute("aria-label", "Open navigation menu");
      if (restoreFocus) t.focus();
    }
  }

  function initDrawer() {
    var toggle = byId("menuToggle");
    var scrim = byId("scrim");
    if (toggle) toggle.addEventListener("click", function () { if (drawerOpen()) closeDrawer(true); else openDrawer(); });
    if (scrim) scrim.addEventListener("click", function () { closeDrawer(true); });
    document.addEventListener("keydown", function (e) {
      if ((e.key === "Escape" || e.key === "Esc") && drawerOpen()) closeDrawer(true);
    });
    // A drawer left open must not survive a resize up to the desktop layout.
    var mq = window.matchMedia ? window.matchMedia("(min-width: 901px)") : null;
    if (mq) {
      var onChange = function (ev) { if (ev.matches) closeDrawer(false); };
      if (mq.addEventListener) mq.addEventListener("change", onChange); else if (mq.addListener) mq.addListener(onChange);
    }
  }
"""

JS_BOOT = r"""
  function initThemeToggle() {
    var root = document.documentElement;
    var btn = byId("themeToggle");
    if (!btn) return;
    function currentTheme() { return root.getAttribute("data-theme") === "light" ? "light" : "dark"; }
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
    // Another NEPSE page (same origin) changed the shared theme: follow it.
    window.addEventListener("storage", function (e) {
      if (e.key === "nepse-theme" && (e.newValue === "light" || e.newValue === "dark")) {
        root.setAttribute("data-theme", e.newValue);
        applyIcon(e.newValue);
      }
    });
  }

  function boot() {
    initThemeToggle();
    initDrawer();
    initSortableTables();
    initRowFilters();
    initSearchSuggestions();
    initComboboxes();
    initViewAllButtons();
    initRouter();
    var resizeTimer = null;
    window.addEventListener("resize", function () {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(function () {
        if (currentView && viewEls[currentView]) {
          viewSizedAtWidth[currentView] = window.innerWidth;
          applyTableScrollLimits(viewEls[currentView]);
        }
      }, 150);
    });
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();
"""

REPORT_JS = (
    '(function () {\n  "use strict";\n'
    + "\n".join([JS_UTILS, JS_CHARTS, JS_TABLES, JS_HISTORY, JS_SCANNER, JS_COMBO,
                JS_ROUTER.replace("__LEGACY_ALIASES__", json.dumps(LEGACY_VIEW_ALIASES)), JS_BOOT])
    + "\n})();\n"
)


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
                          script_history_data: dict,
                          broker_activity_score: pd.DataFrame = None,
                          broker_sector_summary: pd.DataFrame = None,
                          top_10_active_brokers: pd.DataFrame = None,
                          cleaning_report: dict = None,
                          rankings: dict = None) -> str:
    vrow = validation_summary.to_dict(orient="records")[0]
    top_buyer_row = top_10_buyer_brokers.iloc[0].to_dict()
    top_seller_row = top_10_seller_brokers.iloc[0].to_dict()
    top_active_row = broker_summary.sort_values("total_trading_value", ascending=False).iloc[0].to_dict()
    crosschecks = build_validation_crosschecks(broker_summary, validation_summary)

    views = {
        "overview": build_overview_section(
            vrow, top_buyer_row, top_seller_row, top_active_row, combined_top_10_share,
            top_10_buyer_brokers, top_10_seller_brokers, top_10_broker_concentration, latest_date, generated_at),
        "broker-activity": (
            build_broker_activity_section(top_10_buyer_brokers, top_10_seller_brokers, broker_concentration)
            + build_concentration_section(top_10_broker_concentration, combined_top_10_share, top_10_active_brokers)
            + (build_activity_score_section(broker_activity_score) if broker_activity_score is not None else "")
        ),
        "purchase": build_purchase_matrix_section(
            top_buyer_stock_matrix, broker_stock_buy_detail, top_10_buyer_ids_by_net_value, top_10_buyer_brokers),
        "selling": build_selling_matrix_section(
            top_seller_stock_matrix, broker_stock_sell_detail, top_10_seller_ids_by_net_value, top_10_seller_brokers),
        "sector": build_sector_section(top_buyer_sector_analysis, top_seller_sector_analysis, broker_sector_summary),
        "historical-analysis": build_historical_shell_html(rankings),
        "scanner": build_scanner_shell_html(),
        "intelligence": build_insights_section(insights),
        "methodology": build_methodology_section(validation_summary, cleaning_report, crosschecks),
    }
    assert [h for h, *_ in DASHBOARD_VIEWS] == list(views), "every dashboard view needs a builder"
    views_html = "".join(view_wrap(h, views[h]) for h, *_ in DASHBOARD_VIEWS)

    scanner_json = json.dumps(json_safe(scanner_data))
    history_json = json.dumps(json_safe(history_data))
    script_history_json = json.dumps(json_safe(script_history_data))
    period_count = len(PERIOD_DEFINITIONS)
    period_labels = json.dumps(list(PERIOD_DEFINITIONS.keys()))
    # "</" inside inline JSON could end the <script> element early; escape it (JSON stays valid).
    scanner_json, history_json, script_history_json = (
        s.replace("</", "<\\/") for s in (scanner_json, history_json, script_history_json)
    )

    html = f"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<meta name="color-scheme" content="dark light">
<title>{esc(PAGE_NAME)} &mdash; {esc(SITE_NAME)} &mdash; {esc(pd.Timestamp(latest_date).strftime('%Y-%m-%d'))}</title>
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
{build_site_nav_html()}
<div class="main">
  {build_header_html(latest_date, generated_at)}
  <main class="content" id="content">
    {views_html}
    <footer class="report-footer">Generated automatically from NEPSE floorsheet data. For informational purposes only &mdash; not investment advice.</footer>
  </main>
</div>
<script>
window.SCANNER_DATA = {scanner_json};
window.HISTORY_DATA = {history_json};
window.SCRIPT_HISTORY_DATA = {script_history_json};
window.PERIOD_COUNT = {period_count};
window.PERIOD_LABELS = {period_labels};
</script>
<script>{REPORT_JS}</script>
</body>
</html>
"""
    return html


# ## 5.17 Main Entry Point & File Export


# In[54]:

def validate_broker_output(path, latest_date) -> dict:
    """
    Static validation of the written broker.html. Returns {check name: bool}; raises AssertionError
    listing every failed check. (Theme switching, drawer behaviour and selector interaction are
    JavaScript behaviours: this verifies the elements, handlers and storage key they depend on.)
    """
    import re as _re
    path = Path(path)
    checks = {}
    exists = path.exists()
    checks["file exists"] = exists
    text = path.read_text(encoding="utf-8") if exists else ""
    checks["file not empty"] = len(text.strip()) > 0

    view_ids = [h for h, *_ in DASHBOARD_VIEWS]
    checks["9 dashboard views defined"] = len(view_ids) == 9
    checks["all 9 view sections present"] = all(f'id="view-{h}"' in text for h in view_ids)
    checks["all 9 sidebar view links present"] = all(f'data-view="{h}"' in text and f'href="#{h}"' in text for h in view_ids)

    checks["external links correct"] = all(
        _re.search(r'<a class="nav-item site-link[^"]*" href="' + _re.escape(h) + '"', text) for h, *_ in EXTERNAL_REPORT_LINKS
    ) and [h for h, *_ in EXTERNAL_REPORT_LINKS] == ["index.html", "broker.html", "tech_signal.html"]
    _side = text[text.index('id="sidebar"'):text.index('id="scrim"')]
    _ext = _re.findall(r'<a class="nav-item site-link[^"]*" href="([^"]*)"', _side)
    checks["external links are relative"] = len(_ext) == 3 and all("/" not in h and ":" not in h for h in _ext)
    checks["broker.html is the active page"] = bool(_re.search(
        r'<a class="nav-item site-link active" href="broker.html" aria-current="page"', text)) and text.count("site-link active") == 1

    checks["branding present"] = SITE_NAME in text and SITE_SUBTITLE in text
    checks["latest trading date in header"] = pd.Timestamp(latest_date).strftime("%Y-%m-%d") in text
    checks["generated timestamp (NPT) in header"] = " NPT</span>" in text

    checks["theme key nepse-theme (read + write)"] = text.count('"nepse-theme"') >= 3 and 'id="themeToggle"' in text
    checks["mobile drawer elements"] = all(s in text for s in ('id="menuToggle"', 'id="scrim"', "nav-open", "max-width: 900px"))
    checks["history broker selector"] = all(s in text for s in ('id="historySelect"', 'id="historyBrokerList"', 'id="historyModeTabs"'))
    checks["stock scanner"] = all(s in text for s in ('id="scannerSelect"', 'id="scannerList"', 'id="scannerBody"'))
    checks["print rules kept"] = "@media print" in text
    checks["no decorative gradients / shadows"] = "gradient(" not in text and "box-shadow: var(--shadow)" not in text
    checks["shared design tokens present"] = all(s in text for s in ("--fs-base: 15px", "--bg: #0a0f1e", "--accent: #3b82f6", '"Inter"', "--sb-w: 272px"))
    checks["terminal selectors (combobox + entity bars)"] = all(
        s in text for s in ("initComboboxes", "enhanceCombo", 'id="scannerSelected"', 'id="historySelected"', 'id="historyScriptSelected"'))
    checks["empty / loading states"] = all(s in text for s in ('class="skeleton"', "Select a stock symbol", "Select a broker"))
    checks["no duplicate view title in header"] = 'id="currentViewTitle"' not in text and 'id="pageTitle"' in text
    checks["overview KPI + leaderboard present"] = all(
        s in text for s in ("Latest Trading Date", "Total Transactions", "Total Traded Value", "Active Brokers",
                            "Active Stocks", "Active Sectors", "Top Net Buyer", "Top Net Seller",
                            "Most Active Broker", "Top-10 Broker Market Share", "Trading Activity Summary",
                            "Leading Net Buying Activity"))

    # Embedded JSON must parse.
    json_ok = True
    for var in ("SCANNER_DATA", "HISTORY_DATA", "SCRIPT_HISTORY_DATA"):
        m = _re.search(r"window\." + var + r" = (.*?);\nwindow\.", text, _re.S)
        try:
            json.loads(m.group(1)) if m else (_ for _ in ()).throw(ValueError("missing"))
        except Exception:
            json_ok = False
    checks["embedded JSON valid"] = json_ok

    failed = [k for k, v in checks.items() if not v]
    for k, v in checks.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    assert not failed, f"broker.html validation failed: {failed}"
    return checks


def generate_broker_html_report() -> dict:
    """
    Build the full standalone NEPSE Broker Analysis HTML report and write it to
    reports/show/broker.html (fixed filename, overwritten every run;
    the latest trading date is auto-detected and shown in the header). Returns a small status dict.
    """
    import time as _time
    _t0 = _time.time()
    global combined_top_10_share

    combined_top_10_share = top_10_broker_concentration["Market Share %"].sum()

    # Every Part 4 helper reads the frame only through get_period_df(n_days, df), i.e. "the last n trading
    # dates of df". Slicing once to the widest rolling period therefore gives identical results while the
    # per-broker / per-symbol loops below scan a handful of dates instead of the whole history.
    period_frame = get_period_df(max(PERIOD_DEFINITIONS.values()), clean_floorsheet_full)

    scanner_data = precompute_scanner_data(cleaned_latest_floorsheet)

    history_broker_ids = sorted(
        set(int(b) for b in broker_summary["broker"].tolist())
        | set(int(b) for b in broker_accumulation_ranking["Broker"].tolist())
    )
    history_data = precompute_history_data(history_broker_ids, period_frame, broker_accumulation_ranking)
    history_data = add_history_persistence(history_data, history_broker_ids, period_frame)

    script_history_symbols = sorted(clean_floorsheet_full["symbol"].dropna().unique().tolist())
    script_history_data = precompute_script_history_data(script_history_symbols, period_frame)

    insights = generate_insights(
        cleaned_latest_floorsheet, top_10_buyer_brokers, top_10_seller_brokers,
        broker_activity_score, broker_sector_summary, broker_accumulation_ranking,
    )

    rankings = {
        "top_10_accumulation_ranking": top_10_accumulation_ranking,
        "top_10_distribution_ranking": top_10_distribution_ranking,
        "top_accumulation_by_value": top_accumulation_by_value,
        "top_accumulation_by_qty": top_accumulation_by_qty,
        "top_distribution_by_value": top_distribution_by_value,
        "top_distribution_by_qty": top_distribution_by_qty,
    }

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
        broker_activity_score=broker_activity_score, broker_sector_summary=broker_sector_summary,
        top_10_active_brokers=top_10_active_brokers, cleaning_report=cleaning_report, rankings=rankings,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_HTML                      # fixed name: overwritten on every run
    output_path.write_text(html, encoding="utf-8")
    validation_checks = validate_broker_output(output_path, latest_date)

    status = {
        "Latest Date": pd.Timestamp(latest_date).strftime("%Y-%m-%d"),
        "Output Path": str(output_path),
        "Output Size (bytes)": output_path.stat().st_size,
        "Output Validation": f"{sum(validation_checks.values())}/{len(validation_checks)} checks passed",
        "Number of Brokers": int(broker_summary["broker"].nunique()),
        "Number of Stocks": int(cleaned_latest_floorsheet["symbol"].nunique()),
        "Embedded History Brokers": len(history_data),
        "Embedded Scanner Stocks": len(scanner_data),
        "Embedded History Stocks": len(script_history_data),
        "HTML Size (MB)": round(len(html.encode("utf-8")) / 1_048_576, 2),
        "Part 5 Time (s)": round(_time.time() - _t0, 1),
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
# | `DASHBOARD_VIEWS` | The nine dashboard views (hash, label, title, description) driving the sidebar and router |
# | `view_wrap`, `card`, `kpi_card` | Layout primitives for a view, a card and a KPI tile |
# | `render_table`, `render_sortable_table`, `render_df_table` | Python-side HTML table renderers |
# | `chart_diverging`, `chart_pairs`, `chart_share` | Native HTML/CSS bar charts (no libraries) |
# | `build_*_section` / `build_overview_section` | One builder per dashboard view's content |
# | `precompute_*`, `add_history_persistence` | Embedded datasets: scanner, broker history (+ persistence), script history |
# | `generate_insights`, `categorize_insights` | Observations and their presentation grouping |
# | `REPORT_CSS`, `REPORT_JS` | Embedded stylesheet / vanilla JS, each assembled from small named blocks |
# | `assemble_html_report(...)` | Combines every view into the final standalone HTML document |
# | **`generate_broker_html_report()`** | Single entry point — builds everything and writes the dated output file |