# # Stock Data Scraper## Lightweight version: scrape → clean → add sector → save daily CSV → update historical CSV → upload to Snowflake.

# ============================================================
# 1. IMPORT REQUIRED LIBRARIES
# ============================================================

import os
import sys
import re
from datetime import date
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
import snowflake.connector
from snowflake.connector.pandas_tools import write_pandas

URL = "https://www.sharesansar.com/today-share-price"
TODAY = date.today()

# ============================================================
# 2. FIND PROJECT ROOT AND LOAD .ENV
# ============================================================
# We search upward until we find the project root containing .env.
# The .env file stores Snowflake credentials securely.

PROJECT_ROOT = Path.cwd()

while (
    PROJECT_ROOT != PROJECT_ROOT.parent
    and not (
        (PROJECT_ROOT / ".env").exists()
        or (PROJECT_ROOT / "data").exists()
    )
):
    PROJECT_ROOT = PROJECT_ROOT.parent

# .env is optional because Snowflake is an optional step.
env_file = PROJECT_ROOT / ".env"

if env_file.exists():
    load_dotenv(env_file)
    print(f"Project root: {PROJECT_ROOT}")
    print(f".env loaded: {env_file}")
else:
    print(f"Project root: {PROJECT_ROOT}")
    print(".env not found - Snowflake upload will be skipped if credentials are unavailable.")

# Scrape table
response = requests.get(
    URL,
    headers={"User-Agent": "Mozilla/5.0"},
    timeout=30
)
response.raise_for_status()

soup = BeautifulSoup(response.text, "html.parser")
table = soup.find("table", id="headFixed")

if table is None:
    raise ValueError("Stock price table not found.")

headers = [th.get_text(" ", strip=True) for th in table.find_all("th")]
rows = []

for tr in table.select("tbody tr"):
    values = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
    if len(values) == len(headers):
        rows.append(values)

if not rows:
    raise ValueError("No stock data found.")

df = pd.DataFrame(rows, columns=headers)

# Market date
# The page shows this as: <div id="todaysshareprice_data"> ... <h5>As
# of : <span class="text-org">2026-09-03</span></h5> ... </div>
# (not inside a <p> as previously assumed), so scope the lookup to
# that container/tag rather than "p span.text-org".
market_date_el = soup.select_one("#todaysshareprice_data h5 span.text-org")
if market_date_el is None:
    # Fallback in case the wrapping id/tag changes on the site.
    market_date_el = soup.select_one("h5 span.text-org") or soup.select_one("span.text-org")

market_date_text = market_date_el.get_text(" ", strip=True) if market_date_el else None

# Try to parse the scraped date so we can actually use it (filenames,
# historical de-dup, Snowflake DATE column) instead of just today's
# system date -- important when the script runs after the market's
# last published session (weekends/holidays/late runs).
MARKET_DATE = TODAY
if market_date_text:
    parsed_market_date = pd.to_datetime(market_date_text, errors="coerce")
    if pd.notna(parsed_market_date):
        MARKET_DATE = parsed_market_date.date()
        print(f"Market date (scraped): {MARKET_DATE}")
    else:
        print(
            f"Could not parse scraped market date '{market_date_text}', "
            f"falling back to today's date: {TODAY}"
        )
else:
    print(f"Market date not found on page, falling back to today's date: {TODAY}")

df["Market Date"] = market_date_text if market_date_text else str(MARKET_DATE)

# Clean column names
df.columns = df.columns.str.strip().str.replace(r"\s+", " ", regex=True)

# Clean numeric fields
numeric_columns = [
    "S.No", "Conf.", "Open", "High", "Low", "Close", "LTP",
    "Close - LTP", "Close - LTP %", "VWAP", "Vol", "Prev. Close",
    "Turnover", "Trans.", "Diff", "Range", "Diff %", "Range %",
    "VWAP %", "120 Days", "180 Days", "52 Weeks High", "52 Weeks Low"
]

for col in numeric_columns:
    if col in df.columns:
        df[col] = pd.to_numeric(
            df[col].astype(str).str.replace(",", "", regex=False),
            errors="coerce"
        )

from IPython.display import display
print(f"Scraped {len(df)} stocks.")
display(df.head())

# ============================================================
# 7. LOAD SECTOR MAPPING
# ============================================================
# Sector lists are kept in a separate file so new sectors/scripts
# can be added without modifying this scraper.
try:
    from sector_mapping import SECTOR_MAPPING
except ImportError as e:
    print(f"Sector mapping file could not be loaded: {e}")
    print("Continuing without sector mapping...")
    SECTOR_MAPPING = {}

df["sector"] = df["Symbol"].map(SECTOR_MAPPING).fillna("Unknown")

print("\nSector distribution:")
print(df["sector"].value_counts(dropna=False))

# Save daily stock data
# Filenames/de-dup use MARKET_DATE (the date scraped from the page)
# rather than TODAY, so the file always reflects the session the data
# actually belongs to -- e.g. if the script runs on a day the market
# was closed, or after hours, and the site is still showing the last
# published session.
stock_folder = PROJECT_ROOT / "data" / "raw" / "stock_data"
stock_folder.mkdir(parents=True, exist_ok=True)

daily_file = stock_folder / f"{MARKET_DATE:%Y-%m-%d}-stock_data.csv"
df.to_csv(daily_file, index=False)

# Update historical data without duplicating the scraped market date
history_folder = PROJECT_ROOT / "data" / "raw" / "historic_stock_data"
history_folder.mkdir(parents=True, exist_ok=True)

history_file = history_folder / "historic_stock_data.csv"

today_df = df.copy()
today_df["Date"] = MARKET_DATE

if history_file.exists():
    old = pd.read_csv(history_file)
    old["Date"] = pd.to_datetime(old["Date"], errors="coerce").dt.date
    old = old[old["Date"] != MARKET_DATE]
    historic_df = pd.concat([old, today_df], ignore_index=True)
else:
    historic_df = today_df

historic_df.to_csv(history_file, index=False)

print(f"Daily file     : {daily_file}")
print(f"Historical file: {history_file}")
print(f"Historical rows: {len(historic_df)}")

# ============================================================
# 10. OPTIONAL: UPLOAD DATA TO SNOWFLAKE
# ============================================================
# Snowflake is OPTIONAL.
#
# If connection/authentication/upload fails:
#   1. Print the error.
#   2. Skip Snowflake.
#   3. Continue/finish the scraper normally.
#
# This keeps local CSV files independent from Snowflake.

try:
    # Import Snowflake only when we actually need it.
    import snowflake.connector
    from snowflake.connector.pandas_tools import write_pandas

    # --------------------------------------------------------
    # 10.1 CHECK SNOWFLAKE CREDENTIALS
    # --------------------------------------------------------
    required_env = [
        "SNOWFLAKE_ACCOUNT",
        "SNOWFLAKE_USER",
        "SNOWFLAKE_PASSWORD",
        "SNOWFLAKE_WAREHOUSE",
    ]

    missing_env = [
        key for key in required_env
        if not os.getenv(key)
    ]

    if missing_env:
        print("\n========================================")
        print("SNOWFLAKE SKIPPED")
        print("========================================")
        print("Missing Snowflake settings:", ", ".join(missing_env))
        print("Local CSV files were saved successfully.")
    else:
        # ----------------------------------------------------
        # 10.2 CREATE SNOWFLAKE CONNECTION
        # ----------------------------------------------------
        conn = None

        try:
            conn = snowflake.connector.connect(
                account=os.getenv("SNOWFLAKE_ACCOUNT"),
                user=os.getenv("SNOWFLAKE_USER"),
                password=os.getenv("SNOWFLAKE_PASSWORD"),
                warehouse=os.getenv("SNOWFLAKE_WAREHOUSE"),
                database="NEPSE_DB",
                schema="NEPSE_SCHEMA"
            )

            print("\nSnowflake connection established successfully!")

            # ------------------------------------------------
            # 10.3 PREPARE COPY FOR SNOWFLAKE
            # ------------------------------------------------
            snow_df = df.copy()
            snow_df["Date"] = MARKET_DATE

            column_mapping = {
                "S.No": "SNO", "Symbol": "SYMBOL", "Conf.": "CONF",
                "Open": "OPEN", "High": "HIGH", "Low": "LOW",
                "Close": "CLOSE", "LTP": "LTP",
                "Close - LTP": "CLOSE_LTP",
                "Close - LTP %": "CLOSE_LTP_PCT",
                "VWAP": "VWAP", "Vol": "VOL",
                "Prev. Close": "PREV_CLOSE",
                "Turnover": "TURNOVER", "Trans.": "TRANS",
                "Diff": "DIFF", "Range": "RANGE",
                "Diff %": "DIFF_PCT", "Range %": "RANGE_PCT",
                "VWAP %": "VWAP_PCT", "120 Days": "DAYS_120",
                "180 Days": "DAYS_180",
                "52 Weeks High": "WEEKS_52_HIGH",
                "52 Weeks Low": "WEEKS_52_LOW",
                "Market Date": "MARKET",
                "sector": "SECTOR", "Date": "DATE"
            }

            snow_df.rename(columns=column_mapping, inplace=True)

            # Standardize column names.
            snow_df.columns = [
                re.sub(
                    r"[^A-Z0-9_]",
                    "_",
                    str(col).strip().upper()
                ).strip("_")
                for col in snow_df.columns
            ]

            expected_columns = [
                "SNO", "SYMBOL", "CONF", "OPEN", "HIGH", "LOW", "CLOSE",
                "LTP", "CLOSE_LTP", "CLOSE_LTP_PCT", "VWAP", "VOL",
                "PREV_CLOSE", "TURNOVER", "TRANS", "DIFF", "RANGE",
                "DIFF_PCT", "RANGE_PCT", "VWAP_PCT", "DAYS_120",
                "DAYS_180", "WEEKS_52_HIGH", "WEEKS_52_LOW",
                "MARKET", "SECTOR", "DATE"
            ]

            missing_columns = [
                c for c in expected_columns
                if c not in snow_df.columns
            ]

            if missing_columns:
                raise ValueError(
                    "Missing columns in Snowflake DataFrame: "
                    f"{missing_columns}"
                )

            snow_df = snow_df[expected_columns]

            numeric_columns = [
                c for c in expected_columns
                if c not in {
                    "SYMBOL", "CONF", "MARKET", "SECTOR", "DATE"
                }
            ]

            for col in numeric_columns:
                snow_df[col] = pd.to_numeric(
                    snow_df[col],
                    errors="coerce"
                )

            snow_df["DATE"] = pd.to_datetime(
                snow_df["DATE"],
                errors="coerce"
            ).dt.date

            # ------------------------------------------------
            # 10.4 UPLOAD
            # ------------------------------------------------
            success, nchunks, nrows, output = write_pandas(
                conn=conn,
                df=snow_df,
                database="NEPSE_DB",
                schema="NEPSE_SCHEMA",
                table_name="SCRIPT_DATA",
                auto_create_table=False,
                overwrite=False,
                quote_identifiers=False
            )

            print("\n========================================")
            print("SNOWFLAKE UPLOAD RESULT")
            print("========================================")
            print("Success       :", success)
            print("Rows inserted :", nrows)
            print("Chunks        :", nchunks)
            print("Table         : NEPSE_DB.NEPSE_SCHEMA.SCRIPT_DATA")

            if success:
                print("\nData successfully inserted into Snowflake.")
            else:
                print("\nSnowflake upload failed, but the local files are safe.")

        except Exception as snowflake_error:
            print("\n========================================")
            print("SNOWFLAKE SKIPPED")
            print("========================================")
            print(f"Reason: {snowflake_error}")
            print("Continuing without Snowflake...")

        finally:
            if conn is not None:
                try:
                    conn.close()
                    print("Snowflake connection closed.")
                except Exception as close_error:
                    print(
                        f"Could not close Snowflake connection: "
                        f"{close_error}"
                    )

except ImportError as import_error:
    print("\n========================================")
    print("SNOWFLAKE SKIPPED")
    print("========================================")
    print(f"Snowflake package is not available: {import_error}")
    print("Install it later if you want Snowflake uploads.")
    print("Local CSV files are still available.")

except Exception as unexpected_error:
    print("\n========================================")
    print("SNOWFLAKE SKIPPED")
    print("========================================")
    print(f"Unexpected Snowflake error: {unexpected_error}")
    print("Continuing without Snowflake...")

# ============================================================
# 11. FINISHED
# ============================================================

print("\n====================================")
print("Stock data scraping completed")
print("====================================")
print(f"Daily file     : {daily_file}")
print(f"Historical file: {history_file}")