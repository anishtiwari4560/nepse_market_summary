# ============================================================
# NEPSE MARKET SUMMARY SCRAPER
# ============================================================
# Purpose:
#   1. Scrape NEPSE market summary from ShareSansar
#   2. Extract the actual Market Date from ShareSansar
#   3. Convert the market data into flat format
#   4. Save / update the local historical master CSV
#   5. Upload data to Snowflake as an optional step
#
# IMPORTANT:
#   The DATE is taken from ShareSansar's Market Date,
#   NOT from the computer/system date.
# ============================================================


# ============================================================
# 1. IMPORT REQUIRED LIBRARIES
# ============================================================

import requests
from bs4 import BeautifulSoup
import pandas as pd
from pathlib import Path

import re
import sys


# ============================================================
# 2. LOAD SHARE SANSAR MARKET PAGE
# ============================================================

url = "https://www.sharesansar.com/market"

headers = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/125.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.sharesansar.com/"
}


response = requests.get(
    url,
    headers=headers,
    timeout=30
)

print(f"Status code: {response.status_code}")
print(f"Final URL: {response.url}")


if response.status_code != 200:
    raise RuntimeError(
        f"Request failed: {response.status_code}\n"
        f"{response.text[:500]}"
    )


html = response.text

print(html[:500])


# Parse HTML
soup = BeautifulSoup(
    html,
    "html.parser"
)


# ============================================================
# 3. GET MARKET DATE FROM SHARE SANSAR
# ============================================================
# IMPORTANT:
# We get the market date directly from the website.
#
# Example HTML:
#
# <p>
#     <span class="text-org">Sep 4, 2026</span>
# </p>
#
# This is better than date.today() because the system date
# may be different from the actual trading/market date.
# ============================================================

date_element = soup.select_one(
    "p span.text-org"
)


if date_element is None:
    raise ValueError(
        "Market date not found"
    )


# Extract text from the HTML element
market_date = date_element.get_text(
    strip=True
)


print(
    "Market Date:",
    market_date
)


# Convert website date into proper Python/Pandas date
market_date = pd.to_datetime(
    market_date,
    errors="raise"
).date()


print(
    "Parsed Market Date:",
    market_date
)


# ============================================================
# 4. FIND MARKET SUMMARY TABLE
# ============================================================

table = soup.find(
    "table",
    class_="table"
)


if table is None:
    raise ValueError(
        "Market summary table not found"
    )


# ============================================================
# 5. SCRAPE MARKET SUMMARY TABLE
# ============================================================

data = []


for row in table.find("tbody").find_all("tr"):

    cells = row.find_all("td")


    if len(cells) == 8:

        data.append({
            "Index": cells[0].get_text(
                strip=True
            ),

            "Open": cells[1].get_text(
                strip=True
            ),

            "High": cells[2].get_text(
                strip=True
            ),

            "Low": cells[3].get_text(
                strip=True
            ),

            "Close": cells[4].get_text(
                strip=True
            ),

            "Point Change": cells[5].get_text(
                strip=True
            ),

            "% Change": cells[6].get_text(
                strip=True
            ),

            "Turnover": cells[7].get_text(
                strip=True
            )
        })


# ============================================================
# 6. CREATE DATAFRAME
# ============================================================

df = pd.DataFrame(data)


print("\nRaw Market Data:")
print(df)


# ============================================================
# 7. CLEAN NUMERIC COLUMNS
# ============================================================

numeric_columns = [
    "Open",
    "High",
    "Low",
    "Close",
    "Point Change",
    "% Change",
    "Turnover"
]


for col in numeric_columns:

    df[col] = (
        df[col]
        .str.replace(
            ",",
            "",
            regex=False
        )
        .astype(float)
    )


print("\nCleaned Market Data:")
print(df)


# ============================================================
# 8. CONVERT DATAFRAME TO FLAT FORMAT
# ============================================================
# Each market index becomes a group of columns.
#
# Example:
#
# NEPSE Index
#       ↓
# NEPSE_Open
# NEPSE_High
# NEPSE_Low
# NEPSE_Close
# etc.
# ============================================================

flat_data = {}


for _, row in df.iterrows():

    index_name = row["Index"]


    # --------------------------------------------------------
    # Create safe prefix for column names
    # --------------------------------------------------------

    prefix = (
        index_name
        .replace(
            " Index",
            ""
        )
        .replace(
            " ",
            "_"
        )
    )


    # --------------------------------------------------------
    # Add market values
    # --------------------------------------------------------

    for column in df.columns[1:]:

        flat_column = (
            f"{prefix}_"
            f"{column.replace('%', 'Pct')}"
        )


        flat_data[flat_column] = row[column]


# ============================================================
# 9. ADD MARKET DATE
# ============================================================
# IMPORTANT:
# Do NOT use:
#
#     date.today()
#
# The date comes directly from ShareSansar.
# ============================================================

flat_data["Date"] = market_date


# ============================================================
# 10. CREATE ONE-ROW DATAFRAME
# ============================================================

flat_df = pd.DataFrame(
    [flat_data]
)


# Put Date as the first column

columns = ["Date"] + [
    col
    for col in flat_df.columns
    if col != "Date"
]


flat_df = flat_df[columns]


print("\nFlat Data:")
print(flat_df.T)



# ============================================================
# 11. LOAD PROJECT DATABASE CONNECTION
# ============================================================
# Expected layout:
#   project-root/
#       common/config.py
#       common/db.py
#       src/scraper/nepse_scrapper.py

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sqlalchemy import text
from common.db import engine, check_database_connection


# ============================================================
# 12. SAVE MARKET SUMMARY TO SUPABASE POSTGRESQL
# ============================================================
# One row is stored per actual ShareSansar market date.
# Re-running the scraper for the same date updates that row.
# Local CSV persistence is maintained alongside Supabase.

TABLE_NAME = "market_summary"

# Local historical CSV (kept in sync with Supabase).
LOCAL_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "market_summary"
LOCAL_CSV_PATH = LOCAL_DATA_DIR / "market_summary.csv"

LOCAL_COLUMNS = [
    "Date",
    "NEPSE_Open", "NEPSE_High", "NEPSE_Low", "NEPSE_Close",
    "NEPSE_Point Change", "NEPSE_Pct Change", "NEPSE_Turnover",
    "Sensitive_Open", "Sensitive_High", "Sensitive_Low", "Sensitive_Close",
    "Sensitive_Point Change", "Sensitive_Pct Change", "Sensitive_Turnover",
    "Float_Open", "Float_High", "Float_Low", "Float_Close",
    "Float_Point Change", "Float_Pct Change", "Float_Turnover",
    "Sensitive_Float_Open", "Sensitive_Float_High", "Sensitive_Float_Low",
    "Sensitive_Float_Close", "Sensitive_Float_Point Change",
    "Sensitive_Float_Pct Change", "Sensitive_Float_Turnover",
]


def save_market_summary_to_local_csv(dataframe):
    """
    Append/update one market-date row in the master local CSV.
    Historical dates are preserved; reruns update the matching Date row.
    """
    if dataframe is None or dataframe.empty:
        raise ValueError("No market summary data available for local CSV save.")

    LOCAL_DATA_DIR.mkdir(parents=True, exist_ok=True)

    current = dataframe.copy()
    for column in LOCAL_COLUMNS:
        if column not in current.columns:
            current[column] = None
    current = current[LOCAL_COLUMNS]
    current["Date"] = pd.to_datetime(current["Date"], errors="raise").dt.strftime("%Y-%m-%d")

    if LOCAL_CSV_PATH.exists():
        try:
            existing = pd.read_csv(
                LOCAL_CSV_PATH,
                dtype={"Date": str},
            )
            for column in LOCAL_COLUMNS:
                if column not in existing.columns:
                    existing[column] = None
            existing = existing[LOCAL_COLUMNS]
            existing["Date"] = pd.to_datetime(
                existing["Date"], errors="coerce"
            ).dt.strftime("%Y-%m-%d")
            combined = pd.concat([existing, current], ignore_index=True)
        except (pd.errors.EmptyDataError, pd.errors.ParserError):
            combined = current
    else:
        combined = current

    # One row per actual ShareSansar market date; latest scrape wins.
    combined = combined.drop_duplicates(subset=["Date"], keep="last")
    combined = combined[LOCAL_COLUMNS].sort_values(
        "Date", kind="stable"
    ).reset_index(drop=True)

    temp_path = LOCAL_CSV_PATH.with_suffix(".csv.tmp")
    combined.to_csv(temp_path, index=False, encoding="utf-8-sig")
    temp_path.replace(LOCAL_CSV_PATH)

    print(
        f"[local] saved market date {current['Date'].iloc[0]} "
        f"({len(combined)} total historical rows): {LOCAL_CSV_PATH}"
    )
    return LOCAL_CSV_PATH


# Convert the flattened DataFrame column names to safe PostgreSQL identifiers.
# Example: "NEPSE_Pct Change" -> "nepse_pct_change"
def to_db_column(column_name):
    name = re.sub(r"[^A-Za-z0-9_]", "_", str(column_name).strip())
    name = re.sub(r"_+", "_", name).strip("_").lower()
    if not name:
        raise ValueError(f"Invalid database column name: {column_name!r}")
    return name


if flat_df.empty:
    raise RuntimeError("No market summary data was scraped; nothing to save.")

# Save locally as well as to Supabase. The CSV is a historical master file.
save_market_summary_to_local_csv(flat_df)

if not check_database_connection():
    raise ConnectionError(
        "Could not connect to Supabase PostgreSQL. "
        "Check DATABASE_URL in your project .env file."
    )

# Keep Date as a PostgreSQL DATE and all market measurements as NUMERIC.
column_map = {column: to_db_column(column) for column in flat_df.columns}
if len(set(column_map.values())) != len(column_map):
    raise ValueError("Two or more DataFrame columns map to the same database column.")

db_columns = list(column_map.values())
if "date" not in db_columns:
    raise ValueError("The flattened market data does not contain a Date column.")

create_columns_sql = []
for original_column, db_column in column_map.items():
    if db_column == "date":
        create_columns_sql.append('"date" DATE PRIMARY KEY')
    else:
        create_columns_sql.append(f'"{db_column}" NUMERIC(24, 6)')

create_table_sql = f'''
CREATE TABLE IF NOT EXISTS public.{TABLE_NAME} (
    {", ".join(create_columns_sql)}
)
'''

# Build a parameterized INSERT ... ON CONFLICT statement.
quoted_columns = ", ".join(f'"{column}"' for column in db_columns)
bind_parameters = ", ".join(f":{column}" for column in db_columns)
update_columns = [column for column in db_columns if column != "date"]

if update_columns:
    conflict_action = ", ".join(
        f'"{column}" = EXCLUDED."{column}"' for column in update_columns
    )
    conflict_sql = f'ON CONFLICT ("date") DO UPDATE SET {conflict_action}'
else:
    conflict_sql = 'ON CONFLICT ("date") DO NOTHING'

upsert_sql = text(
    f'''
    INSERT INTO public.{TABLE_NAME} ({quoted_columns})
    VALUES ({bind_parameters})
    {conflict_sql}
    '''
)

# Convert the one-row DataFrame into plain Python values for SQLAlchemy.
record = {}
for original_column, db_column in column_map.items():
    value = flat_df.iloc[0][original_column]
    if pd.isna(value):
        record[db_column] = None
    elif db_column == "date":
        record[db_column] = pd.to_datetime(value).date()
    else:
        record[db_column] = float(value)

with engine.begin() as connection:
    connection.execute(text(create_table_sql))
    connection.execute(upsert_sql, record)

print("\n" + "=" * 60)
print("SUPABASE DATABASE SAVE COMPLETED")
print("=" * 60)
print(f"Table: public.{TABLE_NAME}")
print(f"Market date: {market_date}")
print("Rows inserted/updated: 1")
print("Existing row for this market date is updated on reruns.")

print("\nSaved market data:")
print(flat_df.T)

print("\nMarket summary scraping completed successfully.")
