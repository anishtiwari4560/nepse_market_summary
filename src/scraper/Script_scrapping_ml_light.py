
import sys
import time
import csv
from io import StringIO
from pathlib import Path

import pandas as pd

from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import (
    TimeoutException,
    WebDriverException,
)


# ============================================================
# LOCAL HISTORICAL CSV CONFIGURATION
# ============================================================

# This script is expected to live in: <project>/src/scraper/
PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOCAL_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "historic_stock_data"
LOCAL_CSV_PATH = LOCAL_DATA_DIR / "historic_stock_data.csv"

# Exact local CSV column order requested.
LOCAL_COLUMNS = [
    "S.No", "Symbol", "Conf.", "Open", "High", "Low", "Close", "LTP",
    "Close - LTP", "Close - LTP %", "VWAP", "Vol", "Prev. Close",
    "Turnover", "Trans.", "Diff", "Range", "Diff %", "Range %", "VWAP %",
    "120 Days", "180 Days", "52 Weeks High", "52 Weeks Low", "Market Date",
    "sector", "Date", "date",
]


def save_historic_data_to_local_csv(out):
    """
    Maintain one historical master CSV locally.

    New rows are merged with existing history. The (date, Symbol) pair
    identifies a stock record, so rerunning the scraper updates that day's
    record instead of creating duplicates.
    """
    if out.empty:
        print("  No stock rows received; local CSV was not changed.")
        return 0

    LOCAL_DATA_DIR.mkdir(parents=True, exist_ok=True)

    current = out.copy()
    # Keep only the requested CSV columns and enforce their exact order.
    for column in LOCAL_COLUMNS:
        if column not in current.columns:
            current[column] = pd.NA
    current = current[LOCAL_COLUMNS]

    if LOCAL_CSV_PATH.exists():
        try:
            existing = pd.read_csv(
                LOCAL_CSV_PATH,
                dtype={"Symbol": "string", "date": "string", "Date": "string",
                       "Market Date": "string"},
                encoding="utf-8-sig",
            )
            for column in LOCAL_COLUMNS:
                if column not in existing.columns:
                    existing[column] = pd.NA
            existing = existing[LOCAL_COLUMNS]
            combined = pd.concat([existing, current], ignore_index=True)
        except pd.errors.EmptyDataError:
            combined = current
    else:
        combined = current

    # Normalize the key so dates stored in different string formats match.
    combined["date"] = pd.to_datetime(
        combined["date"], errors="coerce"
    ).dt.strftime("%Y-%m-%d")
    combined["Symbol"] = combined["Symbol"].astype("string").str.strip()

    invalid_key = combined["date"].isna() | combined["Symbol"].isna() | combined["Symbol"].eq("")
    if invalid_key.any():
        bad_count = int(invalid_key.sum())
        print(f"  [warn] Excluding {bad_count} row(s) with missing date/Symbol from local CSV.")
        combined = combined.loc[~invalid_key].copy()

    combined = combined.drop_duplicates(
        subset=["date", "Symbol"], keep="last"
    )
    combined = combined.sort_values(
        ["date", "Symbol"], kind="stable"
    ).reset_index(drop=True)

    # Atomic replacement protects the existing historical file if writing fails.
    temp_path = LOCAL_CSV_PATH.with_suffix(".csv.tmp")
    combined.to_csv(temp_path, index=False, encoding="utf-8-sig")
    temp_path.replace(LOCAL_CSV_PATH)

    print(f"  Local historical CSV updated: {LOCAL_CSV_PATH}")
    print(f"  Historical rows in CSV: {len(combined):,}")
    return len(current)


# ============================================================
# CONFIGURATION
# ============================================================

URL = "https://www.nepalstock.com/today-price"

PAGE_LOAD_TIMEOUT = 60
DOWNLOAD_TIMEOUT = 120
DOWNLOAD_POLL_INTERVAL = 1

# Download folder next to this Python script
DOWNLOAD_DIR = Path(__file__).resolve().parent / "_today_price_downloads"
DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CHROME CONFIGURATION
# ============================================================

chrome_options = Options()

# GitHub Actions / Linux
chrome_options.add_argument("--headless=new")
chrome_options.add_argument("--no-sandbox")
chrome_options.add_argument("--disable-dev-shm-usage")
chrome_options.add_argument("--disable-gpu")

# Give Chrome enough space
chrome_options.add_argument("--window-size=1920,1080")

# Stability
chrome_options.add_argument("--disable-extensions")
chrome_options.add_argument("--disable-popup-blocking")
chrome_options.add_argument("--disable-notifications")

# Avoid some automation-related issues
chrome_options.add_argument("--disable-blink-features=AutomationControlled")
chrome_options.add_experimental_option(
    "excludeSwitches",
    ["enable-automation"],
)
chrome_options.add_experimental_option(
    "useAutomationExtension",
    False,
)

# User agent
chrome_options.add_argument(
    "--user-agent=Mozilla/5.0 "
    "(X11; Linux x86_64) "
    "AppleWebKit/537.36 "
    "(KHTML, like Gecko) "
    "Chrome/151.0.0.0 Safari/537.36"
)

# Chrome download settings
chrome_options.add_experimental_option(
    "prefs",
    {
        "download.default_directory": str(DOWNLOAD_DIR),
        "download.prompt_for_download": False,
        "download.directory_upgrade": True,
        "safebrowsing.enabled": True,
        "profile.default_content_setting_values.automatic_downloads": 1,
    },
)


# ============================================================
# CLEAN OLD DOWNLOADS
# ============================================================

def clean_download_directory():
    """
    Remove old CSV/download files before starting.
    """

    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

    for file in DOWNLOAD_DIR.iterdir():

        if file.is_file():
            try:
                file.unlink()
            except Exception as exc:
                print(
                    f"  [warn] Could not remove {file}: {exc}"
                )


# ============================================================
# FIND DOWNLOAD BUTTON
# ============================================================

def find_download_button(driver):
    """
    Find the NEPSE CSV download button using multiple selectors.
    """

    selectors = [
        "a[title='Download as CSV']",
        "a.table__file",
        "a[download]",
        "a[href*='.csv']",
        "button[title='Download as CSV']",
    ]

    for selector in selectors:

        try:
            elements = driver.find_elements(
                By.CSS_SELECTOR,
                selector,
            )

            for element in elements:

                if element.is_displayed():
                    print(
                        f"  Found download button using: {selector}"
                    )

                    return element

        except Exception:
            continue

    return None


# ============================================================
# WAIT FOR CSV DOWNLOAD
# ============================================================

def wait_for_download(
    download_dir,
    timeout=DOWNLOAD_TIMEOUT,
    poll=DOWNLOAD_POLL_INTERVAL,
):
    """
    Wait until Chrome has completely downloaded a CSV.

    Chrome normally creates a .crdownload file while downloading.
    """

    print(
        f"  Waiting up to {timeout} seconds for CSV download..."
    )

    deadline = time.time() + timeout

    last_sizes = {}

    while time.time() < deadline:

        csv_files = list(
            download_dir.glob("*.csv")
        )

        partial_files = list(
            download_dir.glob("*.crdownload")
        )

        # Debug information
        if partial_files:
            for partial in partial_files:
                try:
                    size = partial.stat().st_size

                    print(
                        f"  Download in progress: "
                        f"{partial.name} "
                        f"({size:,} bytes)"
                    )

                except Exception:
                    pass

        if csv_files and not partial_files:

            candidate = max(
                csv_files,
                key=lambda p: p.stat().st_mtime,
            )

            try:
                size = candidate.stat().st_size

            except FileNotFoundError:
                time.sleep(poll)
                continue

            if size > 0:

                previous_size = last_sizes.get(
                    candidate
                )

                # File size unchanged => download finished
                if previous_size == size:

                    print(
                        f"  Download completed: "
                        f"{candidate.name}"
                    )

                    print(
                        f"  File size: {size:,} bytes"
                    )

                    return candidate

                last_sizes[candidate] = size

        time.sleep(poll)

    print(
        "  [error] Download timeout reached."
    )

    print(
        "  Files currently in download directory:"
    )

    for file in download_dir.iterdir():

        try:
            print(
                f"    {file.name} "
                f"({file.stat().st_size:,} bytes)"
            )

        except Exception:
            print(
                f"    {file.name}"
            )

    return None


# ============================================================
# CREATE SELENIUM DRIVER
# ============================================================

def create_driver():

    print("Starting Chrome...")

    try:

        driver = webdriver.Chrome(
            options=chrome_options
        )

    except WebDriverException as exc:

        print(
            "[error] Could not start Chrome."
        )

        print(exc)

        raise

    # Hide webdriver property
    try:

        driver.execute_cdp_cmd(
            "Page.addScriptToEvaluateOnNewDocument",
            {
                "source": """
                    Object.defineProperty(
                        navigator,
                        'webdriver',
                        {
                            get: () => undefined
                        }
                    );
                """
            },
        )

    except Exception as exc:

        print(
            f"  [warn] Could not modify webdriver property: {exc}"
        )

    # Explicitly allow downloads
    try:

        driver.execute_cdp_cmd(
            "Page.setDownloadBehavior",
            {
                "behavior": "allow",
                "downloadPath": str(DOWNLOAD_DIR),
            },
        )

    except Exception as exc:

        print(
            f"  [warn] Could not set download behavior: {exc}"
        )

    driver.set_page_load_timeout(
        PAGE_LOAD_TIMEOUT
    )

    return driver


# ============================================================
# OPEN NEPSE PAGE
# ============================================================

def open_nepse_page(driver):

    print(
        f"Opening: {URL}"
    )

    try:

        driver.get(URL)

    except TimeoutException:

        print(
            "  [warn] Page load timed out."
        )

        # Selenium can still have a usable page
        try:
            driver.execute_script(
                "window.stop();"
            )
        except Exception:
            pass

    # Wait for table
    print(
        "Waiting for stock table..."
    )

    wait = WebDriverWait(
        driver,
        PAGE_LOAD_TIMEOUT,
    )

    try:

        wait.until(
            EC.presence_of_element_located(
                (
                    By.CSS_SELECTOR,
                    ".table-responsive",
                )
            )
        )

        print(
            "  Stock table detected."
        )

    except TimeoutException:

        # Try generic table as fallback
        try:

            wait.until(
                EC.presence_of_element_located(
                    (
                        By.TAG_NAME,
                        "table",
                    )
                )
            )

            print(
                "  Generic table detected."
            )

        except TimeoutException:

            print(
                "[error] Could not find stock table."
            )

            raise


# ============================================================
# DOWNLOAD STOCK CSV
# ============================================================

def download_stock_csv(driver):

    print(
        "Searching for CSV download button..."
    )

    wait = WebDriverWait(
        driver,
        PAGE_LOAD_TIMEOUT,
    )

    download_button = None

    # Wait for button to appear
    end_time = time.time() + PAGE_LOAD_TIMEOUT

    while time.time() < end_time:

        download_button = find_download_button(
            driver
        )

        if download_button is not None:
            break

        time.sleep(1)

    if download_button is None:

        print(
            "[error] Could not find the "
            "'Download as CSV' button."
        )

        # Print available links for debugging
        try:

            links = driver.find_elements(
                By.TAG_NAME,
                "a",
            )

            print(
                "Available links:"
            )

            for link in links:

                try:

                    text = link.text.strip()
                    href = link.get_attribute(
                        "href"
                    )
                    title = link.get_attribute(
                        "title"
                    )

                    if text or href or title:

                        print(
                            f"  text={text!r}, "
                            f"title={title!r}, "
                            f"href={href!r}"
                        )

                except Exception:
                    continue

        except Exception:
            pass

        raise RuntimeError(
            "Could not find the CSV download button."
        )

    # Scroll to button
    try:

        driver.execute_script(
            """
            arguments[0].scrollIntoView({
                block: 'center',
                inline: 'center'
            });
            """,
            download_button,
        )

        time.sleep(1)

    except Exception:
        pass

    print(
        "Clicking CSV download button..."
    )

    # First attempt: normal Selenium click
    try:

        download_button.click()

    except Exception as exc:

        print(
            f"  [warn] Normal click failed: {exc}"
        )

        print(
            "  Trying JavaScript click..."
        )

        driver.execute_script(
            "arguments[0].click();",
            download_button,
        )

    print(
        "  Download click executed."
    )

    # Give Chrome a moment to create the file
    time.sleep(2)

    print(
        "Files immediately after click:"
    )

    for file in DOWNLOAD_DIR.iterdir():

        try:

            print(
                f"  {file.name} "
                f"({file.stat().st_size:,} bytes)"
            )

        except Exception:

            print(
                f"  {file.name}"
            )

    return wait_for_download(
        DOWNLOAD_DIR
    )


# ============================================================
# READ DOWNLOADED CSV
# ============================================================

def read_downloaded_csv(downloaded_file):

    print(
        f"Reading CSV: {downloaded_file}"
    )

    with open(
        downloaded_file,
        encoding="utf-8-sig",
        newline="",
    ) as f:

        rows = list(
            csv.reader(f)
        )

    if not rows:

        raise RuntimeError(
            "Downloaded CSV is empty."
        )

    header = rows[0]

    clean_rows = [
        header
    ]

    for row in rows[1:]:

        if len(row) == len(header):

            clean_rows.append(row)

    skipped = (
        len(rows)
        - 1
        - (
            len(clean_rows)
            - 1
        )
    )

    if skipped:

        print(
            f"  [warn] Skipped "
            f"{skipped} malformed line(s)."
        )

    buf = StringIO()

    csv.writer(buf).writerows(
        clean_rows
    )

    buf.seek(0)

    df = pd.read_csv(buf)

    print(
        f"  Loaded {len(df)} stock rows."
    )

    print(
        f"  Columns: {len(df.columns)}"
    )

    return df


# ============================================================
# CALCULATE STOCK DATA
# ============================================================

def transform_data(df):

    print(
        "Calculating stock data..."
    )

    NUM_COLS = [
        "Open Price",
        "High Price",
        "Low Price",
        "Close Price",
        "Total Traded Quantity",
        "Total Traded Value",
        "Previous Day Close Price",
        "Fifty Two Week High",
        "Fifty Two Week Low",
        "Last Updated Price",
        "Total Trades",
        "Average Traded Price",
        "Market Capitalization",
    ]

    missing_columns = [
        col
        for col in NUM_COLS
        if col not in df.columns
    ]

    if missing_columns:

        raise RuntimeError(
            "NEPSE CSV is missing expected "
            f"columns: {missing_columns}"
        )

    # Convert numeric columns
    for col in NUM_COLS:

        df[col] = pd.to_numeric(
            df[col]
            .astype(str)
            .str.replace(
                ",",
                "",
                regex=False,
            )
            .str.strip(),
            errors="coerce",
        )

    close = df[
        "Close Price"
    ]

    prev_close = df[
        "Previous Day Close Price"
    ]

    ltp = df[
        "Last Updated Price"
    ]

    high = df[
        "High Price"
    ]

    low = df[
        "Low Price"
    ]

    vwap = df[
        "Average Traded Price"
    ]

    market_date = pd.to_datetime(
        df["Business Date"],
        errors="coerce",
    ).dt.strftime(
        "%Y-%m-%d"
    )

    # ========================================================
    # SECTOR MAPPING
    # ========================================================

    sys.path.append(
        str(
            Path(__file__).resolve().parent
        )
    )

    try:

        from sector_mapping import (
            SECTOR_MAPPING
        )

        sector = df[
            "Symbol"
        ].map(
            SECTOR_MAPPING
        )

    except ImportError:

        print(
            "  [warn] sector_mapping.py "
            "not found next to this script."
        )

        sector = pd.Series(
            [None] * len(df),
            index=df.index,
        )

    # ========================================================
    # OUTPUT FORMAT
    # ========================================================

    out = pd.DataFrame(
        {
            "S.No": df["Id"],

            "Symbol": df[
                "Symbol"
            ],

            "Conf.": pd.NA,

            "Open": df[
                "Open Price"
            ],

            "High": high,

            "Low": low,

            "Close": close,

            "LTP": ltp,

            "Close - LTP": (
                close - ltp
            ).round(2),

            "Close - LTP %": (
                ((close - ltp) / ltp.where(ltp != 0)) * 100
            ).round(2),

            "VWAP": vwap,

            "Vol": df[
                "Total Traded Quantity"
            ],

            "Prev. Close": prev_close,

            "Turnover": df[
                "Total Traded Value"
            ],

            "Trans.": df[
                "Total Trades"
            ],

            "Diff": (
                close - prev_close
            ).round(2),

            "Range": (
                high - low
            ).round(2),

            # Percentage change is always calculated from Previous Day Close.
            # If Previous Day Close is zero, the percentage is mathematically
            # undefined; use 0.00 as a numeric placeholder and explain it in
            # the accompanying status column so the field is never blank.
            "Diff %": (
                (((close - prev_close) / prev_close.where(prev_close != 0)) * 100)
                .replace([float("inf"), float("-inf")], pd.NA)
                .fillna(0)
                .round(2)
            ),

            "Diff % Status": (
                prev_close.eq(0)
                .map({True: "N/A - Previous Day Close is 0", False: "Calculated"})
            ),

            "Range %": (
                ((high - low) / low.where(low != 0)) * 100
            ).round(2),

            "VWAP %": (
                ((close - vwap) / vwap.where(vwap != 0)) * 100
            ).round(2),

            "120 Days": pd.NA,

            "180 Days": pd.NA,

            "52 Weeks High": df[
                "Fifty Two Week High"
            ],

            "52 Weeks Low": df[
                "Fifty Two Week Low"
            ],

            "Market Date": market_date,

            "sector": sector,

            "Date": market_date,

            "date": market_date,
        }
    )

    return out


# ============================================================
# SAVE HISTORIC DATA TO SUPABASE POSTGRESQL
# ============================================================

def save_historic_data(out):
    """
    Save transformed NEPSE stock rows to Supabase PostgreSQL.

    Table:
        public.historic_stock_data

    Unique key:
        (date, Symbol)

    Behaviour:
        - Creates the table if it does not exist.
        - Adds newly introduced columns to an existing table.
        - Inserts new (date, Symbol) records.
        - UPDATES existing records when the same (date, Symbol) is scraped again.
    """

    from decimal import Decimal, InvalidOperation
    from sqlalchemy import text

    # Resolve project root for the shared common/db.py module.
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    try:
        from common.db import engine, check_database_connection
    except ImportError as exc:
        raise RuntimeError(
            "Could not import common.db. Confirm that this script is located "
            "inside the project and common/db.py exists."
        ) from exc

    table_name = "historic_stock_data"

    print("Saving historic stock data to Supabase PostgreSQL...")

    if out.empty:
        print("  No stock rows received; nothing to save.")
        return 0

    required_keys = {"date", "Symbol"}
    missing_keys = required_keys.difference(out.columns)
    if missing_keys:
        raise RuntimeError(
            f"Output is missing required key columns: {sorted(missing_keys)}"
        )

    # Normalize key values before preparing database records.
    out = out.copy()
    out["Symbol"] = out["Symbol"].astype("string").str.strip()
    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.date

    invalid_keys = out["date"].isna() | out["Symbol"].isna() | out["Symbol"].eq("")
    if invalid_keys.any():
        examples = out.loc[invalid_keys, ["date", "Symbol"]].head(5)
        raise RuntimeError(
            "Some scraped rows have a missing/invalid date or Symbol. "
            f"Examples:\n{examples.to_string(index=False)}"
        )

    if not check_database_connection():
        raise RuntimeError(
            "Could not connect to Supabase PostgreSQL. Check DATABASE_URL "
            "and the network/database status."
        )

    date_columns = {"date", "Date", "Market Date"}
    numeric_columns = {
        "S.No", "Open", "High", "Low", "Close", "LTP",
        "Close - LTP", "Close - LTP %", "VWAP", "Vol",
        "Prev. Close", "Turnover", "Trans.", "Diff", "Range",
        "Diff %", "Diff % Status", "Range %", "VWAP %",
        "120 Days", "180 Days", "52 Weeks High", "52 Weeks Low",
    }

    def quote_identifier(identifier):
        return '"' + str(identifier).replace('"', '""') + '"'

    def sql_type(column):
        if column in date_columns:
            return "DATE"
        if column in numeric_columns:
            return "NUMERIC(24, 6)"
        return "TEXT"

    # Create the table on first run.
    column_definitions = []
    for column in out.columns:
        quoted = quote_identifier(column)
        if column == "date":
            column_definitions.append(f"{quoted} DATE NOT NULL")
        elif column == "Symbol":
            column_definitions.append(f"{quoted} TEXT NOT NULL")
        else:
            column_definitions.append(f"{quoted} {sql_type(column)}")

    create_table_sql = text(
        f'CREATE TABLE IF NOT EXISTS public.{quote_identifier(table_name)} '
        f'({", ".join(column_definitions)})'
    )

    # Existing tables are not changed by CREATE TABLE IF NOT EXISTS.
    # Therefore add any columns that may have been introduced since the
    # table was first created.
    add_column_statements = []
    for column in out.columns:
        if column not in {"date", "Symbol"}:
            add_column_statements.append(
                text(
                    f'ALTER TABLE public.{quote_identifier(table_name)} '
                    f'ADD COLUMN IF NOT EXISTS {quote_identifier(column)} '
                    f'{sql_type(column)}'
                )
            )

    # Build an upsert. All non-key columns are refreshed on a rerun.
    insert_columns = list(out.columns)
    columns_sql = ", ".join(quote_identifier(c) for c in insert_columns)
    values_sql = ", ".join(f":v{i}" for i in range(len(insert_columns)))

    update_columns = [c for c in insert_columns if c not in {"date", "Symbol"}]
    if update_columns:
        update_sql = ", ".join(
            f'{quote_identifier(c)} = EXCLUDED.{quote_identifier(c)}'
            for c in update_columns
        )
        conflict_action = f"DO UPDATE SET {update_sql}"
    else:
        conflict_action = "DO NOTHING"

    upsert_sql = text(
        f'INSERT INTO public.{quote_identifier(table_name)} '
        f'({columns_sql}) VALUES ({values_sql}) '
        f'ON CONFLICT ("date", "Symbol") {conflict_action}'
    )

    def to_database_value(value, column):
        if pd.isna(value):
            return None

        if column in date_columns:
            parsed = pd.to_datetime(value, errors="coerce")
            return None if pd.isna(parsed) else parsed.date()

        if column in numeric_columns:
            try:
                cleaned = str(value).replace(",", "").strip()
                if not cleaned:
                    return None

                number = Decimal(cleaned)

                # PostgreSQL NUMERIC cannot accept Infinity/NaN from this
                # scraper. Treat undefined percentages as SQL NULL.
                if not number.is_finite():
                    return None

                return number
            except (InvalidOperation, ValueError, TypeError):
                return None

        return str(value).strip() if column == "Symbol" else str(value)

    records = []
    for row in out.itertuples(index=False, name=None):
        records.append({
            f"v{i}": to_database_value(row[i], column)
            for i, column in enumerate(insert_columns)
        })

    try:
        with engine.begin() as connection:
            connection.execute(create_table_sql)

            for statement in add_column_statements:
                connection.execute(statement)

            # Ensure the conflict target exists even if the table was
            # originally created outside this script.
            connection.execute(text(
                f'CREATE UNIQUE INDEX IF NOT EXISTS '
                f'"ux_{table_name}_date_symbol" '
                f'ON public.{quote_identifier(table_name)} ("date", "Symbol")'
            ))

            batch_size = 500
            for offset in range(0, len(records), batch_size):
                batch = records[offset:offset + batch_size]
                connection.execute(upsert_sql, batch)

            # Verify that the table contains rows for the scraped market dates.
            market_dates = sorted(set(out["date"].tolist()))
            verification = []
            for market_date in market_dates:
                row_count = connection.execute(
                    text(
                        f'SELECT COUNT(*) FROM public.{quote_identifier(table_name)} '
                        f'WHERE "date" = :market_date'
                    ),
                    {"market_date": market_date},
                ).scalar_one()
                verification.append({
                    "date": market_date,
                    "row_count": row_count,
                })

        print(f"  Scraped rows: {len(records):,}")
        print(f"  Market date(s): {', '.join(str(d) for d in market_dates)}")
        print("  Upsert completed: new rows inserted and existing rows refreshed.")
        print(f'  Destination: public."{table_name}"')
        print("  Database verification:")
        for item in verification:
            print(f'    {item["date"]}: {item["row_count"]:,} row(s) in table')

        if not verification:
            raise RuntimeError(
                "The upsert ran but verification found no records for the "
                "scraped market date(s). Check the table schema and database target."
            )

        return len(records)

    except Exception as exc:
        raise RuntimeError(
            f"Failed to write stock data to public.{table_name}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "=========================================="
    )

    print(
        "Running Stock Scraper"
    )

    print(
        "=========================================="
    )

    driver = None

    try:

        # ----------------------------------------------------
        # Clean previous downloads
        # ----------------------------------------------------

        clean_download_directory()

        # ----------------------------------------------------
        # Start Chrome
        # ----------------------------------------------------

        driver = create_driver()

        # ----------------------------------------------------
        # Open NEPSE
        # ----------------------------------------------------

        open_nepse_page(
            driver
        )

        # ----------------------------------------------------
        # Download CSV
        # ----------------------------------------------------

        downloaded_file = (
            download_stock_csv(
                driver
            )
        )

        if downloaded_file is None:

            raise RuntimeError(
                "Download did not complete "
                "within the timeout."
            )

        # ----------------------------------------------------
        # Close browser
        # ----------------------------------------------------

        try:
            driver.quit()
        except Exception:
            pass

        driver = None

        # ----------------------------------------------------
        # Read CSV
        # ----------------------------------------------------

        df = read_downloaded_csv(
            downloaded_file
        )

        # ----------------------------------------------------
        # Transform data
        # ----------------------------------------------------

        out = transform_data(
            df
        )

        # ----------------------------------------------------
        # Save historic data locally AND to Supabase PostgreSQL
        # ----------------------------------------------------

        save_historic_data_to_local_csv(out)

        # Local CSV is written first, so historical data is preserved
        # even if the database connection or upsert fails.
        save_historic_data(
            out
        )

        print(
            "=========================================="
        )

        print(
            "Stock scraper completed successfully."
        )

        print(
            "=========================================="
        )

    except Exception as exc:

        print(
            "=========================================="
        )

        print(
            "STOCK SCRAPER FAILED"
        )

        print(
            "=========================================="
        )

        print(
            f"Error: {exc}"
        )

        # Print traceback
        import traceback

        traceback.print_exc()

        # Make sure GitHub Actions fails
        sys.exit(1)

    finally:

        if driver is not None:

            try:
                driver.quit()
            except Exception:
                pass


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()

