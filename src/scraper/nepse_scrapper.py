import requests
from bs4 import BeautifulSoup
import pandas as pd
from pathlib import Path
from datetime import date

import os
import re
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from dotenv import load_dotenv

load_dotenv()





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

print(soup.prettify())  # preview of parsed HTML

# Find the table
table = soup.find("table", class_="table")

# Store scraped data
data = []

# Loop through table rows
for row in table.find("tbody").find_all("tr"):

    cells = row.find_all("td")

    if len(cells) == 8:

        data.append({
            "Index": cells[0].get_text(strip=True),
            "Open": cells[1].get_text(strip=True),
            "High": cells[2].get_text(strip=True),
            "Low": cells[3].get_text(strip=True),
            "Close": cells[4].get_text(strip=True),
            "Point Change": cells[5].get_text(strip=True),
            "% Change": cells[6].get_text(strip=True),
            "Turnover": cells[7].get_text(strip=True)
        })

# Create DataFrame
df = pd.DataFrame(data)

print(df)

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
        .str.replace(",", "", regex=False)
        .astype(float)
    )

print(df)



# --------------------------------------------------
# 1. CONVERT DATAFRAME TO FLAT FORMAT
# --------------------------------------------------

flat_data = {}

for _, row in df.iterrows():

    index_name = row["Index"]

    # Make a short name for the columns
    prefix = (
        index_name
        .replace(" Index", "")
        .replace(" ", "_")
    )

    for column in df.columns[1:]:

        flat_column = f"{prefix}_{column.replace('%', 'Pct')}"

        flat_data[flat_column] = row[column]


# --------------------------------------------------
# 2. ADD TODAY'S DATE
# --------------------------------------------------

today = date.today().isoformat()

flat_data["Date"] = today


# --------------------------------------------------
# 3. CREATE ONE-ROW DATAFRAME
# --------------------------------------------------

flat_df = pd.DataFrame([flat_data])

# Put Date as the first column
columns = ["Date"] + [
    col for col in flat_df.columns
    if col != "Date"
]

flat_df = flat_df[columns]

print("\nFlat Data:")
print(flat_df.T)


# --------------------------------------------------
# 4. FIND PROJECT ROOT
# --------------------------------------------------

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


print(f"\nProject root:\n{project_root}")


# --------------------------------------------------
# 5. CREATE FILE PATH
# --------------------------------------------------

file_path = (
    project_root
    / "data"
    / "raw"
    / "market_summary"
    / "market_summary.csv"
)


# Create directory if it doesn't exist
file_path.parent.mkdir(
    parents=True,
    exist_ok=True
)


# --------------------------------------------------
# 6. APPEND TO EXISTING CSV
# --------------------------------------------------
# --------------------------------------------------
# 6. APPEND TO EXISTING CSV
# --------------------------------------------------

if file_path.exists() and file_path.stat().st_size > 0:

    # File exists and contains data
    existing_df = pd.read_csv(file_path)

    # Replace existing date if present
    if today in existing_df["Date"].astype(str).values:

        existing_df = existing_df[
            existing_df["Date"].astype(str) != today
        ]

        updated_df = pd.concat(
            [existing_df, flat_df],
            ignore_index=True
        )

        updated_df.to_csv(
            file_path,
            mode="w",
            header=True,
            index=False
        )

        print(f"Replaced market data for {today}")

    else:

        flat_df.to_csv(
            file_path,
            mode="a",
            header=False,
            index=False
        )

        print(f"Added market data for {today}")

else:

    # File does not exist OR file is empty
    flat_df.to_csv(
        file_path,
        mode="w",
        header=True,
        index=False
    )

    print(f"Created/initialized market_summary.csv")

# --------------------------------------------------
# 7. DISPLAY FILE LOCATION
# --------------------------------------------------

print(
    f"\nFile location:\n{file_path}"
)

print(flat_df.T)




# ============================================================
# SNOWFLAKE UPLOAD (OPTIONAL)
# ============================================================
# IMPORTANT:
# Snowflake is treated as an OPTIONAL step.
# If the connection fails, credentials are missing, or the upload fails,
# the script will print the error and CONTINUE with the remaining tasks.
# =====================================================
try:
    # Import Snowflake here instead of at the top of the file.
    # This prevents the whole script from stopping if the package is unavailable.
    import snowflake.connector
    from snowflake.connector.pandas_tools import write_pandas

    # ------------------------------------------------------------
    # 1. FIND PROJECT ROOT
    # ------------------------------------------------------------
    sf_project_root = Path.cwd()

    while (
        not (sf_project_root / ".env").exists()
        and sf_project_root != sf_project_root.parent
    ):
        sf_project_root = sf_project_root.parent

    if not (sf_project_root / ".env").exists():
        raise FileNotFoundError(
            "Could not find .env file in project root."
        )

    # ------------------------------------------------------------
    # 2. LOAD .ENV
    # ------------------------------------------------------------
    load_dotenv(sf_project_root / ".env")

    # ------------------------------------------------------------
    # 3. CREATE SNOWFLAKE CONNECTION
    # ------------------------------------------------------------
    print("\nAttempting Snowflake connection...")

    conn = snowflake.connector.connect(
        account=os.getenv("SNOWFLAKE_ACCOUNT"),
        user=os.getenv("SNOWFLAKE_USER"),
        password=os.getenv("SNOWFLAKE_PASSWORD"),
        warehouse=os.getenv("SNOWFLAKE_WAREHOUSE"),
        database="NEPSE_DB",
        schema="NEPSE_SCHEMA"
    )

    print("Snowflake connection established successfully!")

    try:
        # --------------------------------------------------------
        # 4. PREPARE flat_df
        # --------------------------------------------------------
        snowflake_df = flat_df.copy()

        snowflake_df.columns = [
            re.sub(
                r"[^A-Z0-9_]",
                "_",
                str(col).strip().upper()
            ).strip("_")
            for col in snowflake_df.columns
        ]

        # Convert DATE
        snowflake_df["DATE"] = pd.to_datetime(
            snowflake_df["DATE"]
        ).dt.date

        # Reset index
        snowflake_df.reset_index(drop=True, inplace=True)

        # --------------------------------------------------------
        # 5. EXPECTED SNOWFLAKE COLUMNS
        # --------------------------------------------------------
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

        # --------------------------------------------------------
        # 6. CHECK COLUMNS
        # --------------------------------------------------------
        missing_columns = [
            col for col in expected_columns
            if col not in snowflake_df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing columns in flat_df: {missing_columns}"
            )

        # Keep exact Snowflake column order
        snowflake_df = snowflake_df[expected_columns]

        # --------------------------------------------------------
        # 7. INSERT INTO SNOWFLAKE
        # --------------------------------------------------------
        success, nchunks, nrows, output = write_pandas(
            conn=conn,
            df=snowflake_df,
            database="NEPSE_DB",
            schema="NEPSE_SCHEMA",
            table_name="MARKET_SUMMARY",
            auto_create_table=False,
            overwrite=False
        )

        # --------------------------------------------------------
        # 8. RESULT
        # --------------------------------------------------------
        print("\n========================================")
        print("SNOWFLAKE UPLOAD RESULT")
        print("========================================")
        print("Success       :", success)
        print("Rows inserted :", nrows)
        print("Chunks        :", nchunks)

        if success:
            print(
                "\nData successfully inserted into "
                "NEPSE_DB.NEPSE_SCHEMA.MARKET_SUMMARY"
            )
        else:
            print("\nData insertion failed. Continuing remaining tasks...")

    finally:
        # Always close the connection if it was successfully created.
        try:
            conn.close()
            print("Snowflake connection closed.")
        except Exception as close_error:
            print(f"Could not close Snowflake connection: {close_error}")

except Exception as snowflake_error:
    # ------------------------------------------------------------
    # IMPORTANT:
    # Any Snowflake-related error is caught here.
    # We DO NOT raise the error again, so the script continues.
    # ------------------------------------------------------------
    print("\n========================================")
    print("SNOWFLAKE STEP SKIPPED")
    print("========================================")
    print(f"Reason: {snowflake_error}")
    print("Continuing with the remaining tasks...\n")


#===========================================# 2. FIND MARKET SUMMARY TABLE
# ===========================================
table = soup.find(
    "table",
    class_="table table-bordered table-striped table-hover"
)

if table is None:
    raise ValueError(
        "Market summary table not found"
    )


# ===========================================# 3. CREATE df
# ===========================================
data = []

for row in table.select("tbody tr"):

    cells = row.find_all("td")

    if len(cells) != 8:
        continue

    values = [
        cell.get_text(" ", strip=True)
        for cell in cells
    ]

    data.append(values)


columns = [
    "Index",
    "Open",
    "High",
    "Low",
    "Close",
    "Point Change",
    "% Change",
    "Turnover"
]

df = pd.DataFrame(
    data,
    columns=columns
)


# ===========================================# 4. CLEAN NUMERIC DATA
# ===========================================
numeric_columns = [
    "Open",
    "High",
    "Low",
    "Close",
    "Point Change",
    "% Change",
    "Turnover"
]

for column in numeric_columns:

    df[column] = (
        df[column]
        .str.replace(",", "", regex=False)
        .astype(float)
    )


print("Scraped Data:")
print(df)


# ===========================================# 5. FIND PROJECT ROOT
# ===========================================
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


# ===========================================# 6. OUTPUT DIRECTORY
# ===========================================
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


# ===========================================# 7. TODAY'S DATE
# ===========================================
today = date.today().isoformat()


# ===========================================# 8. CREATE SEPARATE FILE FOR EACH INDEX
# ===========================================
for _, row in df.iterrows():

    # ----------------------------------------------
    # Index name
    # ----------------------------------------------

    index_name = row["Index"]


    # ----------------------------------------------
    # Create filename
    # ----------------------------------------------

    file_name = (
        index_name
        .lower()
        .replace(" ", "_")
    )

    file_name = re.sub(
        r"[^a-z0-9_]",
        "",
        file_name
    )

    file_name = f"{file_name}.csv"

    file_path = output_dir / file_name


    # ----------------------------------------------
    # Create one-row DataFrame
    # ----------------------------------------------

    index_df = pd.DataFrame([{
        "Open": row["Open"],
        "High": row["High"],
        "Low": row["Low"],
        "Close": row["Close"],
        "Point_Change": row["Point Change"],
        "Pct_Change": row["% Change"],
        "Turnover": row["Turnover"]
    }])


    # ----------------------------------------------
    # Date as index
    # ----------------------------------------------

    index_df.index = pd.to_datetime([today])

    index_df.index.name = "Date"


    # ----------------------------------------------
    # Save / Append
    # ----------------------------------------------

    if (
        not file_path.exists()
        or file_path.stat().st_size == 0
    ):

        index_df.to_csv(
            file_path
        )

        print(
            f"Created: {file_name}"
        )

    else:

        existing_df = pd.read_csv(
            file_path,
            index_col="Date"
        )

        existing_df.index = pd.to_datetime(
            existing_df.index
        )

        today_timestamp = pd.Timestamp(today)


        # ------------------------------------------
        # Prevent duplicate date
        # ------------------------------------------

        if today_timestamp in existing_df.index:

            existing_df = existing_df[
                existing_df.index != today_timestamp
            ]

            updated_df = pd.concat(
                [existing_df, index_df]
            ).sort_index()

            updated_df.to_csv(file_path)

            print(
                f"{file_name}: "
                f"Replaced {today}"
            )

        else:

            index_df.to_csv(
                file_path,
                mode="a",
                header=False
            )

            print(
                f"{file_name}: "
                f"Added {today}"
            )


# ===========================================# 9. FINISHED
# ===========================================
print("\n====================================")
print("Market summary scraping completed")
print("====================================")

print(f"\nFiles saved to:")
print(output_dir)
print(output_dir)
