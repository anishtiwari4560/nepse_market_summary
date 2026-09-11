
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
                (
                    (close - ltp)
                    / ltp
                )
                * 100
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

            "Diff %": (
                (
                    (close - prev_close)
                    / prev_close
                )
                * 100
            ).round(2),

            "Range %": (
                (
                    (high - low)
                    / low
                )
                * 100
            ).round(2),

            "VWAP %": (
                (
                    (close - vwap)
                    / vwap
                )
                * 100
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
# MERGE WITH HISTORIC CSV
# ============================================================

def save_historic_data(out):

    print(
        "Updating historic stock data..."
    )

    # Same project-root logic as original script
    PROJECT_ROOT = (
        Path(__file__)
        .resolve()
        .parents[2]
    )

    CSV_PATH = (
        PROJECT_ROOT
        / "data"
        / "raw"
        / "historic_stock_data"
        / "historic_stock_data.csv"
    )

    CSV_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        f"Historic CSV path: {CSV_PATH}"
    )

    if CSV_PATH.exists():

        print(
            "Existing historic CSV found."
        )

        existing_df = pd.read_csv(
            CSV_PATH
        )

        if (
            "date" in existing_df.columns
            and
            "Symbol" in existing_df.columns
        ):

            existing_keys = set(
                zip(
                    existing_df[
                        "date"
                    ].astype(str),

                    existing_df[
                        "Symbol"
                    ].astype(str),
                )
            )

            is_new = ~out.apply(
                lambda r:
                    (
                        str(r["date"]),
                        str(r["Symbol"]),
                    )
                    in existing_keys,
                axis=1,
            )

            already_present = (
                ~is_new
            ).sum()

            new_rows = is_new.sum()

            print(
                f"  {already_present} "
                "row(s) already present — skipped."
            )

            print(
                f"  {new_rows} "
                "new row(s) will be appended."
            )

            merged_df = pd.concat(
                [
                    existing_df,
                    out[is_new],
                ],
                ignore_index=True,
            )

        else:

            print(
                "  [warn] Existing CSV does "
                "not contain date/Symbol columns."
            )

            merged_df = pd.concat(
                [
                    existing_df,
                    out,
                ],
                ignore_index=True,
            )

    else:

        print(
            "  No existing historic CSV found "
            "— creating a new one."
        )

        merged_df = out

    merged_df.to_csv(
        CSV_PATH,
        index=False,
    )

    print(
        f"Saved to: {CSV_PATH}"
    )

    print(
        f"Total rows in historic file: "
        f"{len(merged_df)}"
    )

    return CSV_PATH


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
        # Save historic data
        # ----------------------------------------------------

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

