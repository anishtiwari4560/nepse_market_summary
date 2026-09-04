# ============================================================
# NEPSE MARKET SUMMARY SCRAPER
# ============================================================
# Purpose:
#   1. Scrape NEPSE market summary from ShareSansar
#   2. Extract the actual Market Date from ShareSansar
#   3. Convert the market data into flat format
#   4. Save / update CSV files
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

import os
import re
from dotenv import load_dotenv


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
# 11. FIND PROJECT ROOT
# ============================================================

current_path = Path.cwd()

project_root = None


for path in [current_path] + list(
    current_path.parents
):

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


print(
    f"\nProject root:\n{project_root}"
)


# ============================================================
# 12. CREATE OUTPUT DIRECTORY
# ============================================================

output_dir = (
    project_root
    / "data"
    / "raw"
    / "market_summary"
)


output_dir.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 13. CREATE MARKET SUMMARY CSV PATH
# ============================================================

file_path = (
    output_dir
    / "market_summary.csv"
)


# ============================================================
# 14. APPEND / UPDATE MARKET SUMMARY CSV
# ============================================================
# If today's market date already exists:
#       replace the existing row
#
# If today's market date does not exist:
#       append a new row
#
# NOTE:
# "today" is NOT the system date anymore.
# "market_date" is the actual ShareSansar market date.
# ============================================================

if (
    file_path.exists()
    and
    file_path.stat().st_size > 0
):

    # --------------------------------------------------------
    # Read existing CSV
    # --------------------------------------------------------

    existing_df = pd.read_csv(
        file_path
    )


    # --------------------------------------------------------
    # Make sure Date is a proper date
    # --------------------------------------------------------

    existing_df["Date"] = pd.to_datetime(
        existing_df["Date"],
        errors="coerce"
    ).dt.date


    # --------------------------------------------------------
    # Check whether market date already exists
    # --------------------------------------------------------

    if market_date in existing_df["Date"].values:

        # Remove old data for this market date

        existing_df = existing_df[
            existing_df["Date"] != market_date
        ]


        # Add newly scraped data

        updated_df = pd.concat(
            [
                existing_df,
                flat_df
            ],
            ignore_index=True
        )


        # Sort by date

        updated_df["Date"] = pd.to_datetime(
            updated_df["Date"]
        ).dt.date


        updated_df = updated_df.sort_values(
            "Date"
        )


        # Save updated file

        updated_df.to_csv(
            file_path,
            mode="w",
            header=True,
            index=False
        )


        print(
            f"Replaced market data for "
            f"{market_date}"
        )


    else:

        # ----------------------------------------------------
        # Add new market day
        # ----------------------------------------------------

        flat_df.to_csv(
            file_path,
            mode="a",
            header=False,
            index=False
        )


        print(
            f"Added market data for "
            f"{market_date}"
        )


else:

    # ========================================================
    # FILE DOES NOT EXIST OR IS EMPTY
    # ========================================================

    flat_df.to_csv(
        file_path,
        mode="w",
        header=True,
        index=False
    )


    print(
        "Created/initialized "
        "market_summary.csv"
    )


# ============================================================
# 15. DISPLAY FILE LOCATION
# ============================================================

print(
    f"\nFile location:\n{file_path}"
)


print("\nFinal Market Data:")
print(flat_df.T)


# ============================================================
# 16. OPTIONAL SNOWFLAKE UPLOAD
# ============================================================
# Snowflake failure will NOT stop the script.
# Local CSV has already been saved above.
# ============================================================

try:

    # --------------------------------------------------------
    # Import Snowflake only when needed
    # --------------------------------------------------------

    import snowflake.connector

    from snowflake.connector.pandas_tools import (
        write_pandas
    )


    # --------------------------------------------------------
    # 16.1 FIND PROJECT ROOT
    # --------------------------------------------------------

    sf_project_root = Path.cwd()


    while (
        not (
            sf_project_root
            / ".env"
        ).exists()
        and
        sf_project_root
        != sf_project_root.parent
    ):

        sf_project_root = (
            sf_project_root.parent
        )


    if not (
        sf_project_root
        / ".env"
    ).exists():

        raise FileNotFoundError(
            "Could not find .env file "
            "in project root."
        )


    # --------------------------------------------------------
    # 16.2 LOAD .ENV
    # --------------------------------------------------------

    load_dotenv(
        sf_project_root / ".env"
    )


    # --------------------------------------------------------
    # 16.3 CREATE SNOWFLAKE CONNECTION
    # --------------------------------------------------------

    print(
        "\nAttempting Snowflake connection..."
    )


    conn = snowflake.connector.connect(

        account=os.getenv(
            "SNOWFLAKE_ACCOUNT"
        ),

        user=os.getenv(
            "SNOWFLAKE_USER"
        ),

        password=os.getenv(
            "SNOWFLAKE_PASSWORD"
        ),

        warehouse=os.getenv(
            "SNOWFLAKE_WAREHOUSE"
        ),

        database="NEPSE_DB",

        schema="NEPSE_SCHEMA"
    )


    print(
        "Snowflake connection "
        "established successfully!"
    )


    try:

        # ====================================================
        # 16.4 PREPARE DATAFRAME FOR SNOWFLAKE
        # ====================================================

        snowflake_df = flat_df.copy()


        # ----------------------------------------------------
        # Standardize column names
        # ----------------------------------------------------

        snowflake_df.columns = [

            re.sub(
                r"[^A-Z0-9_]",
                "_",
                str(col)
                .strip()
                .upper()
            ).strip("_")

            for col in snowflake_df.columns
        ]


        # ----------------------------------------------------
        # Convert DATE column
        # ----------------------------------------------------

        snowflake_df["DATE"] = pd.to_datetime(
            snowflake_df["DATE"],
            errors="coerce"
        ).dt.date


        # ----------------------------------------------------
        # Reset DataFrame index
        # ----------------------------------------------------

        snowflake_df.reset_index(
            drop=True,
            inplace=True
        )


        # ====================================================
        # 16.5 EXPECTED SNOWFLAKE COLUMNS
        # ====================================================

        expected_columns = [

            "DATE",

            "NEPSE_OPEN",
            "NEPSE_HIGH",
            "NEPSE_LOW",
            "NEPSE_CLOSE",
            "NEPSE_POINT_CHANGE",
            "NEPSE_PCT_CHANGE",
            "NEPSE_TURNOVER",

            "SENSITIVE_OPEN",
            "SENSITIVE_HIGH",
            "SENSITIVE_LOW",
            "SENSITIVE_CLOSE",
            "SENSITIVE_POINT_CHANGE",
            "SENSITIVE_PCT_CHANGE",
            "SENSITIVE_TURNOVER",

            "FLOAT_OPEN",
            "FLOAT_HIGH",
            "FLOAT_LOW",
            "FLOAT_CLOSE",
            "FLOAT_POINT_CHANGE",
            "FLOAT_PCT_CHANGE",
            "FLOAT_TURNOVER",

            "SENSITIVE_FLOAT_OPEN",
            "SENSITIVE_FLOAT_HIGH",
            "SENSITIVE_FLOAT_LOW",
            "SENSITIVE_FLOAT_CLOSE",
            "SENSITIVE_FLOAT_POINT_CHANGE",
            "SENSITIVE_FLOAT_PCT_CHANGE",
            "SENSITIVE_FLOAT_TURNOVER"
        ]


        # ====================================================
        # 16.6 CHECK REQUIRED COLUMNS
        # ====================================================

        missing_columns = [

            col
            for col in expected_columns
            if col not in snowflake_df.columns

        ]


        if missing_columns:

            raise ValueError(
                "Missing columns in "
                f"Snowflake DataFrame: "
                f"{missing_columns}"
            )


        # ----------------------------------------------------
        # Keep exact Snowflake column order
        # ----------------------------------------------------

        snowflake_df = (
            snowflake_df[
                expected_columns
            ]
            .copy()
        )


        # ====================================================
        # 16.7 INSERT INTO SNOWFLAKE
        # ====================================================

        success, nchunks, nrows, output = (
            write_pandas(

                conn=conn,

                df=snowflake_df,

                database="NEPSE_DB",

                schema="NEPSE_SCHEMA",

                table_name="MARKET_SUMMARY",

                auto_create_table=False,

                overwrite=False
            )
        )


        # ====================================================
        # 16.8 DISPLAY UPLOAD RESULT
        # ====================================================

        print(
            "\n========================================"
        )

        print(
            "SNOWFLAKE UPLOAD RESULT"
        )

        print(
            "========================================"
        )

        print(
            "Success       :",
            success
        )

        print(
            "Rows inserted :",
            nrows
        )

        print(
            "Chunks        :",
            nchunks
        )


        if success:

            print(
                "\nData successfully inserted into "
                "NEPSE_DB.NEPSE_SCHEMA.MARKET_SUMMARY"
            )

        else:

            print(
                "\nData insertion failed."
                " Local CSV is safe."
            )


    finally:

        # ====================================================
        # 16.9 CLOSE SNOWFLAKE CONNECTION
        # ====================================================

        try:

            conn.close()

            print(
                "Snowflake connection closed."
            )

        except Exception as close_error:

            print(
                "Could not close Snowflake "
                f"connection: {close_error}"
            )


except Exception as snowflake_error:

    # ========================================================
    # SNOWFLAKE ERROR
    # ========================================================
    # IMPORTANT:
    # Do not stop the scraper.
    # Local CSV has already been saved.
    # ========================================================

    print(
        "\n========================================"
    )

    print(
        "SNOWFLAKE STEP SKIPPED"
    )

    print(
        "========================================"
    )

    print(
        f"Reason: {snowflake_error}"
    )

    print(
        "Local CSV data is already saved."
    )

    print(
        "Continuing without Snowflake..."
    )


# ============================================================
# 17. FINISHED
# ============================================================

print(
    "\n===================================="
)

print(
    "Market summary scraping completed"
)

print(
    "===================================="
)

print(
    f"\nFiles saved to:\n{output_dir}"
)