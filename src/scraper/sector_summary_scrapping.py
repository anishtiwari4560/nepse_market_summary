import os
import re
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import requests
import snowflake.connector
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from snowflake.connector.pandas_tools import write_pandas

url = "https://www.sharesansar.com/market"

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.sharesansar.com/"
}

response = requests.get(url, headers=headers, timeout=30)

print(f"Status code: {response.status_code}")
print(f"Final URL: {response.url}")

if response.status_code != 200:
    raise RuntimeError(f"Request failed: {response.status_code}\n{response.text[:500]}")

html = response.text
print(html[:500])  # preview of HTML

soup = BeautifulSoup(html, "html.parser")

print(soup.prettify())

# ==================================================
# 1. GET MARKET DATE
# ==================================================

date_element = soup.select_one(
    "p span.text-org"
)

if date_element is None:
    raise ValueError(
        "Market date not found"
    )

market_date = date_element.get_text(
    strip=True
)

print("Market Date:", market_date)


# ==================================================
# 2. FIND SUB INDICES SECTION
# ==================================================
#
# The page contains multiple tables.
# So instead of selecting the first table,
# first find the "Sub Indices" heading.
#
# HTML structure:
#
# <h3 class="heading-title">
#     Sub
#     <span class="text-org">Indices</span>
# </h3>
#
# Then the table is inside the same parent container.
# ==================================================

heading = soup.find(
    "h3",
    class_="heading-title",
    string=lambda text: text and "Sub" in text
)

if heading is None:

    # More reliable because "Sub" and "Indices"
    # are split between text nodes.
    headings = soup.find_all(
        "h3",
        class_="heading-title"
    )

    heading = None

    for h in headings:

        heading_text = h.get_text(
            " ",
            strip=True
        )

        if heading_text.lower() == "sub indices":

            heading = h
            break


if heading is None:

    raise ValueError(
        "Sub Indices heading not found"
    )


print(
    "Found section:",
    heading.get_text(
        " ",
        strip=True
    )
)


# ==================================================
# 3. FIND THE CORRECT TABLE
# ==================================================
#
# The table is inside the same .b-shadow container
# as the "Sub Indices" heading.
# ==================================================

section = heading.find_parent(
    "div",
    class_="b-shadow"
)

if section is None:

    raise ValueError(
        "Sub Indices section container not found"
    )


table = section.find(
    "table",
    class_="table table-bordered table-striped table-hover"
)

if table is None:

    raise ValueError(
        "Sub Indices table not found"
    )


print(
    "Correct Sub Indices table found."
)


# ==================================================
# 4. SCRAPE TABLE
# ==================================================

data = []

for row in table.find_all("tr"):

    cells = row.find_all("td")

    # Skip header and invalid rows
    if len(cells) != 8:
        continue

    values = [
        cell.get_text(
            " ",
            strip=True
        )
        for cell in cells
    ]

    data.append(values)


# ==================================================
# 5. CREATE DATAFRAME
# ==================================================

columns = [
    "Sub Index",
    "Open",
    "High",
    "Low",
    "Close",
    "Point",
    "% Change",
    "Turnover"
]

df = pd.DataFrame(
    data,
    columns=columns
)


# ==================================================
# 6. CLEAN NUMERIC COLUMNS
# ==================================================

numeric_columns = [
    "Open",
    "High",
    "Low",
    "Close",
    "Point",
    "% Change",
    "Turnover"
]

for column in numeric_columns:

    df[column] = (
        df[column]
        .str.replace(
            ",",
            "",
            regex=False
        )
        .astype(float)
    )


print(
    "\nScraped Sub Index Data:"
)

print(df)

# ==================================================
# 7. FIND PROJECT ROOT
# ==================================================

current_path = Path.cwd()

project_root = None

for path in [current_path] + list(current_path.parents):

    if (
        (path / "data").exists()
        and
        (path / "src").exists()
    ):

        project_root = path

        break


if project_root is None:

    raise FileNotFoundError(
        "Could not find project root."
    )


print("\nProject Root:")
print(project_root)


# ==================================================
# 8. OUTPUT DIRECTORY
# ==================================================

output_dir = (
    project_root
    / "data"
    / "raw"
    / "sector_summary"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True
)


# ==================================================
# 9. SINGLE OUTPUT FILE
# ==================================================

file_path = (
    output_dir
    / "sector_data.csv"
)


# ==================================================
# 10. CREATE ONE ROW FOR TODAY
# ==================================================

sector_data = {}


for _, row in df.iterrows():
    
    
    

    # ----------------------------------------------
    # Get Sub Index Name
    # ----------------------------------------------

    sub_index_name = str(
        row["Sub Index"]
    ).strip()


    # ----------------------------------------------
    # Create safe column prefix
    # ----------------------------------------------

    prefix = re.sub(
        r"[^a-zA-Z0-9]+",
        "_",
        sub_index_name
    ).strip("_")


    # ----------------------------------------------
    # Add values
    # ----------------------------------------------

    sector_data[
        f"{prefix}_Open"
    ] = row["Open"]

    sector_data[
        f"{prefix}_High"
    ] = row["High"]

    sector_data[
        f"{prefix}_Low"
    ] = row["Low"]

    sector_data[
        f"{prefix}_Close"
    ] = row["Close"]

    sector_data[
        f"{prefix}_Point"
    ] = row["Point"]

    sector_data[
        f"{prefix}_Pct_Change"
    ] = row["% Change"]

    sector_data[
        f"{prefix}_Turnover"
    ] = row["Turnover"]


# ==================================================
# 11. CREATE DATAFRAME
# ==================================================

new_data = pd.DataFrame(
    [sector_data],
    index=pd.to_datetime(
        [market_date]
    )
)

new_data.index.name = "Date"


# ==================================================
# 12. SAVE / APPEND DATA
# ==================================================

if (
    not file_path.exists()
    or file_path.stat().st_size == 0
):

    # ----------------------------------------------
    # CREATE NEW FILE
    # ----------------------------------------------

    new_data.to_csv(
        file_path
    )

    print(
        f"\nCreated: {file_path.name}"
    )


else:

    try:

        # ------------------------------------------
        # READ EXISTING DATA
        # ------------------------------------------

        existing_df = pd.read_csv(
            file_path,
            index_col="Date"
        )


        # ------------------------------------------
        # Convert Date index
        # ------------------------------------------

        existing_df.index = pd.to_datetime(
            existing_df.index
        )


        # ------------------------------------------
        # Current market date
        # ------------------------------------------

        market_timestamp = pd.Timestamp(
            market_date
        )


        # ------------------------------------------
        # CHECK DUPLICATE DATE
        # ------------------------------------------

        if market_timestamp in existing_df.index:

            print(
                f"\n{market_date} already exists."
            )

            print(
                "No new row added."
            )


        else:

            # --------------------------------------
            # APPEND NEW TRADING DAY
            # --------------------------------------

            combined_df = pd.concat(
                [
                    existing_df,
                    new_data
                ]
            )


            # --------------------------------------
            # Sort by date
            # --------------------------------------

            combined_df.sort_index(
                inplace=True
            )


            # --------------------------------------
            # Save complete file
            # --------------------------------------

            combined_df.to_csv(
                file_path
            )


            print(
                f"\nAdded new data for: "
                f"{market_date}"
            )


    except (
        pd.errors.EmptyDataError,
        ValueError,
        KeyError
    ):

        # ------------------------------------------
        # RECREATE INVALID FILE
        # ------------------------------------------

        new_data.to_csv(
            file_path
        )

        print(
            f"\nRecreated: "
            f"{file_path.name}"
        )


# ==================================================
# 13. COMPLETED
# ==================================================

print(
    "\n========================================"
)

print(
    "SECTOR DATA SAVING COMPLETED"
)

print(
    "========================================"
)

print(
    "\nFile saved to:"
)

print(
    file_path
)


# ============================================================
# 14. PUSH SECTOR SUMMARY DATA TO SNOWFLAKE
# ============================================================
# This section follows the same Snowflake pattern used in
# nepse_scrapper.py:
#
#   1. Find project root
#   2. Load .env
#   3. Create Snowflake connection
#   4. Prepare DataFrame
#   5. Validate expected columns
#   6. Keep exact column order
#   7. Upload with write_pandas()
#   8. Display upload result
#   9. Close connection
# ============================================================

# ============================================================
# 14.1 FIND PROJECT ROOT
# ============================================================
# We search upward until we find the project's .env file.
# This makes the script work even when it is started from
# a subfolder of the project.
# ============================================================

project_root = Path.cwd()

while (
    not (project_root / ".env").exists()
    and project_root != project_root.parent
):
    project_root = project_root.parent

if not (project_root / ".env").exists():
    raise FileNotFoundError(
        "Could not find .env file in project root."
    )

print(f"\nProject root found: {project_root}")


# ============================================================
# 14.2 LOAD SNOWFLAKE CREDENTIALS FROM .ENV
# ============================================================
# Credentials are kept in .env instead of being hard-coded
# directly inside this Python file.
# ============================================================

load_dotenv(project_root / ".env")

print("Environment variables loaded.")


# ============================================================
# 14.3 CREATE SNOWFLAKE CONNECTION
# ============================================================
# Create the connection directly using the same approach as
# the reference NEPSE scraper.
#
# The credentials are read from:
#   SNOWFLAKE_ACCOUNT
#   SNOWFLAKE_USER
#   SNOWFLAKE_PASSWORD
#   SNOWFLAKE_WAREHOUSE
# ============================================================

conn = snowflake.connector.connect(
    account=os.getenv("SNOWFLAKE_ACCOUNT"),
    user=os.getenv("SNOWFLAKE_USER"),
    password=os.getenv("SNOWFLAKE_PASSWORD"),
    warehouse=os.getenv("SNOWFLAKE_WAREHOUSE"),
    database="NEPSE_DB",
    schema="NEPSE_SCHEMA"
)

print("Snowflake connection established successfully!")


# ============================================================
# 14.4 PREPARE DATAFRAME FOR SNOWFLAKE
# ============================================================
# new_data stores DATE as the DataFrame index.
# Snowflake needs DATE to be a normal column, so we reset
# the index first.
# ============================================================

print("\nOriginal data shape:", new_data.shape)

snow_df = new_data.reset_index()

# Rename Date column to Snowflake-style DATE.
snow_df.rename(
    columns={"Date": "DATE"},
    inplace=True
)

# ============================================================
# 14.5 STANDARDIZE COLUMN NAMES
# ============================================================
# Snowflake column names are normalized to:
#   - UPPERCASE
#   - underscores instead of spaces/special characters
# ============================================================

snow_df.columns = [
    re.sub(
        r"[^A-Z0-9_]",
        "_",
        str(column).strip().upper()
    ).strip("_")
    for column in snow_df.columns
]

# Convert DATE into a Python date object.
snow_df["DATE"] = pd.to_datetime(
    snow_df["DATE"],
    errors="coerce"
).dt.date


# ============================================================
# 14.6 EXPECTED SNOWFLAKE COLUMNS
# ============================================================
# IMPORTANT:
# These columns must match the SECTOR_DATA table in Snowflake.
#
# Keeping this list explicit helps us detect a mismatch
# BEFORE attempting the upload.
# ============================================================

expected_columns = [

    "DATE",

    # --------------------------------------------------------
    # BANKING SUBINDEX
    # --------------------------------------------------------
    "BANKING_SUBINDEX_OPEN",
    "BANKING_SUBINDEX_HIGH",
    "BANKING_SUBINDEX_LOW",
    "BANKING_SUBINDEX_CLOSE",
    "BANKING_SUBINDEX_POINT",
    "BANKING_SUBINDEX_PCT_CHANGE",
    "BANKING_SUBINDEX_TURNOVER",

    # --------------------------------------------------------
    # DEVELOPMENT BANK
    # --------------------------------------------------------
    "DEVELOPMENT_BANK_INDEX_OPEN",
    "DEVELOPMENT_BANK_INDEX_HIGH",
    "DEVELOPMENT_BANK_INDEX_LOW",
    "DEVELOPMENT_BANK_INDEX_CLOSE",
    "DEVELOPMENT_BANK_INDEX_POINT",
    "DEVELOPMENT_BANK_INDEX_PCT_CHANGE",
    "DEVELOPMENT_BANK_INDEX_TURNOVER",

    # --------------------------------------------------------
    # FINANCE
    # --------------------------------------------------------
    "FINANCE_INDEX_OPEN",
    "FINANCE_INDEX_HIGH",
    "FINANCE_INDEX_LOW",
    "FINANCE_INDEX_CLOSE",
    "FINANCE_INDEX_POINT",
    "FINANCE_INDEX_PCT_CHANGE",
    "FINANCE_INDEX_TURNOVER",

    # --------------------------------------------------------
    # HOTELS AND TOURISM
    # --------------------------------------------------------
    "HOTELS_AND_TOURISM_OPEN",
    "HOTELS_AND_TOURISM_HIGH",
    "HOTELS_AND_TOURISM_LOW",
    "HOTELS_AND_TOURISM_CLOSE",
    "HOTELS_AND_TOURISM_POINT",
    "HOTELS_AND_TOURISM_PCT_CHANGE",
    "HOTELS_AND_TOURISM_TURNOVER",

    # --------------------------------------------------------
    # HYDROPOWER
    # --------------------------------------------------------
    "HYDROPOWER_INDEX_OPEN",
    "HYDROPOWER_INDEX_HIGH",
    "HYDROPOWER_INDEX_LOW",
    "HYDROPOWER_INDEX_CLOSE",
    "HYDROPOWER_INDEX_POINT",
    "HYDROPOWER_INDEX_PCT_CHANGE",
    "HYDROPOWER_INDEX_TURNOVER",

    # --------------------------------------------------------
    # INVESTMENT
    # --------------------------------------------------------
    "INVESTMENT_OPEN",
    "INVESTMENT_HIGH",
    "INVESTMENT_LOW",
    "INVESTMENT_CLOSE",
    "INVESTMENT_POINT",
    "INVESTMENT_PCT_CHANGE",
    "INVESTMENT_TURNOVER",

    # --------------------------------------------------------
    # LIFE INSURANCE
    # --------------------------------------------------------
    "LIFE_INSURANCE_OPEN",
    "LIFE_INSURANCE_HIGH",
    "LIFE_INSURANCE_LOW",
    "LIFE_INSURANCE_CLOSE",
    "LIFE_INSURANCE_POINT",
    "LIFE_INSURANCE_PCT_CHANGE",
    "LIFE_INSURANCE_TURNOVER",

    # --------------------------------------------------------
    # MANUFACTURING AND PROCESSING
    # --------------------------------------------------------
    "MANUFACTURING_AND_PROCESSING_OPEN",
    "MANUFACTURING_AND_PROCESSING_HIGH",
    "MANUFACTURING_AND_PROCESSING_LOW",
    "MANUFACTURING_AND_PROCESSING_CLOSE",
    "MANUFACTURING_AND_PROCESSING_POINT",
    "MANUFACTURING_AND_PROCESSING_PCT_CHANGE",
    "MANUFACTURING_AND_PROCESSING_TURNOVER",

    # --------------------------------------------------------
    # MICROFINANCE
    # --------------------------------------------------------
    "MICROFINANCE_INDEX_OPEN",
    "MICROFINANCE_INDEX_HIGH",
    "MICROFINANCE_INDEX_LOW",
    "MICROFINANCE_INDEX_CLOSE",
    "MICROFINANCE_INDEX_POINT",
    "MICROFINANCE_INDEX_PCT_CHANGE",
    "MICROFINANCE_INDEX_TURNOVER",

    # --------------------------------------------------------
    # MUTUAL FUND
    # --------------------------------------------------------
    "MUTUAL_FUND_OPEN",
    "MUTUAL_FUND_HIGH",
    "MUTUAL_FUND_LOW",
    "MUTUAL_FUND_CLOSE",
    "MUTUAL_FUND_POINT",
    "MUTUAL_FUND_PCT_CHANGE",
    "MUTUAL_FUND_TURNOVER",

    # --------------------------------------------------------
    # NON-LIFE INSURANCE
    # --------------------------------------------------------
    "NON_LIFE_INSURANCE_OPEN",
    "NON_LIFE_INSURANCE_HIGH",
    "NON_LIFE_INSURANCE_LOW",
    "NON_LIFE_INSURANCE_CLOSE",
    "NON_LIFE_INSURANCE_POINT",
    "NON_LIFE_INSURANCE_PCT_CHANGE",
    "NON_LIFE_INSURANCE_TURNOVER",

    # --------------------------------------------------------
    # OTHERS INDEX
    # --------------------------------------------------------
    "OTHERS_INDEX_OPEN",
    "OTHERS_INDEX_HIGH",
    "OTHERS_INDEX_LOW",
    "OTHERS_INDEX_CLOSE",
    "OTHERS_INDEX_POINT",
    "OTHERS_INDEX_PCT_CHANGE",
    "OTHERS_INDEX_TURNOVER",

    # --------------------------------------------------------
    # TRADING INDEX
    # --------------------------------------------------------
    "TRADING_INDEX_OPEN",
    "TRADING_INDEX_HIGH",
    "TRADING_INDEX_LOW",
    "TRADING_INDEX_CLOSE",
    "TRADING_INDEX_POINT",
    "TRADING_INDEX_PCT_CHANGE",
    "TRADING_INDEX_TURNOVER",
]


# ============================================================
# 14.7 CHECK REQUIRED COLUMNS
# ============================================================
# Stop the upload if any expected column is missing.
# This prevents accidentally inserting an incomplete dataset.
# ============================================================

missing_columns = [
    column
    for column in expected_columns
    if column not in snow_df.columns
]

if missing_columns:
    conn.close()

    raise ValueError(
        f"Missing columns in snow_df: {missing_columns}"
    )


# ============================================================
# 14.8 KEEP EXACT SNOWFLAKE COLUMN ORDER
# ============================================================
# write_pandas() will receive the columns in exactly the
# same order defined above.
# ============================================================

snow_df = snow_df[expected_columns]

# Remove accidental duplicate rows before upload.
snow_df.drop_duplicates(inplace=True)

# Reset Pandas index so it does not interfere with uploading.
snow_df.reset_index(drop=True, inplace=True)

print("\nFinal DataFrame shape:", snow_df.shape)


# ============================================================
# 14.9 CONVERT DATA TYPES
# ============================================================
# All sector metrics are numeric.
# DATE remains a date.
# ============================================================

numeric_columns = [
    column
    for column in expected_columns
    if column != "DATE"
]

for column in numeric_columns:
    snow_df[column] = pd.to_numeric(
        snow_df[column],
        errors="coerce"
    )


# ============================================================
# 14.10 UPLOAD DATA TO SNOWFLAKE
# ============================================================
# write_pandas() uploads the Pandas DataFrame directly into
# the existing SECTOR_DATA table.
#
# auto_create_table=False
#     -> Do NOT create a new table automatically.
#
# overwrite=False
#     -> Do NOT overwrite existing Snowflake data.
#
# quote_identifiers=False
#     -> Use the uppercase Snowflake column names directly.
# ============================================================

try:

    success, nchunks, nrows, output = write_pandas(
        conn=conn,
        df=snow_df,
        database="NEPSE_DB",
        schema="NEPSE_SCHEMA",
        table_name="SECTOR_DATA",
        auto_create_table=False,
        overwrite=False,
        quote_identifiers=False
    )

    # ========================================================
    # 14.11 DISPLAY UPLOAD RESULT
    # ========================================================

    print("\n========================================")
    print("SNOWFLAKE UPLOAD RESULT")
    print("========================================")

    print("Success       :", success)
    print("Rows inserted :", nrows)
    print("Chunks        :", nchunks)
    print("Table         :", "NEPSE_DB.NEPSE_SCHEMA.SECTOR_DATA")

    if success:
        print(
            "\nData successfully inserted into "
            "NEPSE_DB.NEPSE_SCHEMA.SECTOR_DATA"
        )
    else:
        raise RuntimeError(
            "Snowflake data insertion failed."
        )

finally:

    # ========================================================
    # 14.12 CLOSE SNOWFLAKE CONNECTION
    # ========================================================
    # Always close the connection, even if the upload fails.
    # ========================================================

    conn.close()

    print("\nSnowflake connection closed.")