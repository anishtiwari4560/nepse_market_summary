"""
NEPSE Floorsheet Scraper
------------------------
Scrapes the live floorsheet table from https://www.nepalstock.com/floor-sheet
and appends it to a historic CSV.

What this version adds on top of the original notebook:
1. Scrapes the "As of <date>" timestamp shown on the page and stamps every
   row with that trading date (column: "date").
2. Maps every "symbol" to its sector using SECTOR_MAPPING from
   sector_mapping.py (column: "sector").
3. Resolves the output CSV path relative to the project root (via
   Path(__file__).resolve().parents[2]) instead of a hardcoded absolute
   path, so it works both locally and inside a GitHub Actions runner.
4. Appends to the existing historic CSV (if present) instead of overwriting
   it, de-duplicating on (date, transaction_no).

Expected project layout (adjust parents[2] below if you place the file
somewhere else):

    nepse-market-report/                <- PROJECT_ROOT
    ├── data/
    │   └── raw/
    │       └── historic_stock_data/
    │           └── historic_floorsheet_data.csv
    └── scripts/
        └── scraping/
            ├── floorsheet_scraper.py   <- this file (parents[2] == PROJECT_ROOT)
            └── sector_mapping.py       <- must live next to this file
"""

import re
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import (
    TimeoutException,
    StaleElementReferenceException,
)
from bs4 import BeautifulSoup

# ==================================================
# 0. PATHS (git-action friendly, do not hardcode drive letters)
# ==================================================

# This file is expected at PROJECT_ROOT/scripts/scraping/floorsheet_scraper.py
# -> parents[0] = scraping, parents[1] = scripts, parents[2] = PROJECT_ROOT
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = PROJECT_ROOT / "data" / "raw" / "historic_stock_data" / "historic_floorsheet_data.csv"
CHECKPOINT_CSV = Path(__file__).resolve().parent / "_floorsheet_checkpoint.csv"

# sector_mapping.py must sit next to this script
sys.path.append(str(Path(__file__).resolve().parent))
from sector_mapping import SECTOR_MAPPING  # noqa: E402

# ==================================================
# 1. CONFIG (URL is unchanged — do not edit)
# ==================================================

URL = "https://www.nepalstock.com/floor-sheet"
CHECKPOINT_EVERY = 20          # save to disk every N pages
PAGE_LOAD_TIMEOUT = 30
MAX_RETRIES_PER_PAGE = 3

# ==================================================
# 2. SETUP CHROME
# ==================================================

chrome_options = Options()
chrome_options.add_argument("--headless=new")          # remove if you want to watch it
chrome_options.add_argument("--disable-gpu")
chrome_options.add_argument("--no-sandbox")
chrome_options.add_argument("--disable-dev-shm-usage")  # helps in CI containers
chrome_options.add_argument("--window-size=1920,1080")
chrome_options.add_argument(
    "--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/151.0.0.0 Safari/537.36"
)

driver = webdriver.Chrome(options=chrome_options)
wait = WebDriverWait(driver, PAGE_LOAD_TIMEOUT)

driver.get(URL)

wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, "table.table")))
print("Website loaded successfully")


# ==================================================
# 3. HELPERS
# ==================================================

def get_floorsheet_table(driver):
    """Find the floorsheet table robustly (class string in the live site
    doesn't match what the original script expected)."""
    soup = BeautifulSoup(driver.page_source, "html.parser")

    # Prefer the table inside the .table-responsive wrapper, since that's
    # unique to the floorsheet grid on this page.
    wrapper = soup.find("div", class_="table-responsive")
    table = wrapper.find("table") if wrapper else soup.find("table", class_="table")
    return table


def get_asof_date(driver):
    """Read the 'As of <date>, <time>' banner at the top of the page and
    return it as YYYY-MM-DD. Falls back to today's date if it can't be
    found or parsed."""
    try:
        elem = driver.find_element(By.CSS_SELECTOR, ".ticker__date")
        text = elem.text.strip()  # e.g. "As of Sep 7, 2026, 3:00:00 PM"
        match = re.search(r"([A-Za-z]{3,9}\s+\d{1,2},\s*\d{4})", text)
        if match:
            date_str = match.group(1)
            for fmt in ("%b %d, %Y", "%B %d, %Y"):
                try:
                    return datetime.strptime(date_str, fmt).strftime("%Y-%m-%d")
                except ValueError:
                    continue
    except Exception:
        pass
    print("  Could not read 'As of' date from page, falling back to today's date.")
    return datetime.now().strftime("%Y-%m-%d")


def extract_current_page(driver, trade_date):
    table = get_floorsheet_table(driver)

    if table is None:
        print("Table not found")
        return pd.DataFrame()

    tbody = table.find("tbody")
    if tbody is None:
        print("Table body not found")
        return pd.DataFrame()

    rows = tbody.find_all("tr")
    data = []

    for row in rows:
        cells = row.find_all("td")
        # SN, Contract No, Symbol, Buyer, Seller, Qty, Rate, Amount = 8 cells
        if len(cells) == 8:
            symbol = cells[2].get_text(strip=True)
            data.append({
                "date": trade_date,
                "transaction_no": cells[1].get_text(strip=True),
                "symbol": symbol,
                "sector": SECTOR_MAPPING.get(symbol, "Unknown"),
                "buyer": cells[3].get_text(strip=True),
                "seller": cells[4].get_text(strip=True),
                "quantity": cells[5].get_text(strip=True),
                "rate": cells[6].get_text(strip=True),
                "amount": cells[7].get_text(strip=True),
            })

    return pd.DataFrame(data)


def get_first_transaction_no(driver):
    table = get_floorsheet_table(driver)
    if table is None:
        return None
    tbody = table.find("tbody")
    if tbody is None:
        return None
    first_row = tbody.find("tr")
    if first_row is None:
        return None
    cells = first_row.find_all("td")
    if len(cells) < 2:
        return None
    return cells[1].get_text(strip=True)


def find_next_button(driver):
    """Locate the 'Next' pagination link by its visible text, and make sure
    it isn't the disabled state."""
    try:
        candidates = driver.find_elements(
            By.XPATH,
            "//a[contains(normalize-space(.), 'Next')] | //li[contains(@class,'next')]//a"
        )
    except Exception:
        return None

    for el in candidates:
        try:
            parent_class = el.find_element(By.XPATH, "./..").get_attribute("class") or ""
            el_class = el.get_attribute("class") or ""
            if "disabled" in parent_class.lower() or "disabled" in el_class.lower():
                continue
            return el
        except Exception:
            continue

    return None


def save_checkpoint(all_pages, path):
    if not all_pages:
        return
    df = pd.concat(all_pages, ignore_index=True)
    df = df.drop_duplicates(subset=["date", "transaction_no"]).reset_index(drop=True)
    df.to_csv(path, index=False)
    print(f"  [checkpoint] saved {len(df)} rows -> {path}")


# ==================================================
# 4. SCRAPE ALL PAGES
# ==================================================

trade_date = get_asof_date(driver)
print(f"Floorsheet 'As of' date detected: {trade_date}")

all_pages = []
page_number = 1

while True:
    print(f"\nScraping page {page_number}...")

    df_page = None
    for attempt in range(1, MAX_RETRIES_PER_PAGE + 1):
        try:
            df_page = extract_current_page(driver, trade_date)
            break
        except StaleElementReferenceException:
            print(f"  Stale element, retry {attempt}/{MAX_RETRIES_PER_PAGE}")
            time.sleep(1)

    if df_page is None or df_page.empty:
        print("No data found on current page. Stopping.")
        break

    print(f"Rows extracted: {len(df_page)}")
    all_pages.append(df_page)

    if page_number % CHECKPOINT_EVERY == 0:
        save_checkpoint(all_pages, CHECKPOINT_CSV)

    old_transaction = get_first_transaction_no(driver)
    if old_transaction is None:
        print("Could not read current transaction id. Stopping.")
        break

    next_button = find_next_button(driver)
    if next_button is None:
        print("\nNext button not found or disabled — reached last page.")
        break

    clicked = False
    for attempt in range(1, MAX_RETRIES_PER_PAGE + 1):
        try:
            driver.execute_script("arguments[0].click();", next_button)
            clicked = True
            break
        except StaleElementReferenceException:
            next_button = find_next_button(driver)
            if next_button is None:
                break
        except Exception as e:
            print(f"  Click failed ({attempt}/{MAX_RETRIES_PER_PAGE}): {e}")
            time.sleep(1)

    if not clicked:
        print("Could not click Next Page. Stopping.")
        break

    try:
        wait.until(lambda d: get_first_transaction_no(d) != old_transaction)
    except TimeoutException:
        print("Could not detect page change within timeout, giving it extra time...")
        time.sleep(2)

    page_number += 1


# ==================================================
# 5. CLOSE BROWSER
# ==================================================

driver.quit()


# ==================================================
# 6. COMBINE, CLEAN, MERGE INTO HISTORIC CSV
# ==================================================

if all_pages:
    df = pd.concat(all_pages, ignore_index=True)
else:
    df = pd.DataFrame()

if not df.empty:
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
    df["rate"] = pd.to_numeric(df["rate"], errors="coerce")
    df["amount"] = pd.to_numeric(
        df["amount"].astype(str).str.replace(",", "", regex=False),
        errors="coerce",
    )
    df = df.drop_duplicates(subset=["date", "transaction_no"]).reset_index(drop=True)

    # Make sure the target directory exists (first run on a fresh CI runner)
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Append to the historic file rather than overwriting it, so daily
    # GitHub Actions runs accumulate data over time.
    if CSV_PATH.exists():
        existing_df = pd.read_csv(CSV_PATH)
        df = pd.concat([existing_df, df], ignore_index=True)
        df = df.drop_duplicates(subset=["date", "transaction_no"]).reset_index(drop=True)

    df.to_csv(CSV_PATH, index=False)

    # Clean up the local checkpoint file now that the merge succeeded
    if CHECKPOINT_CSV.exists():
        CHECKPOINT_CSV.unlink()

print("\n" + "=" * 60)
print("SCRAPING COMPLETED")
print("=" * 60)
print("Total pages scraped:", page_number)
print("Total rows scraped this run:", len(df) if not df.empty else 0)
print("Total columns:", len(df.columns) if not df.empty else 0)
print(f"\nSaved to: {CSV_PATH}")
print("\nDataFrame preview:")
print(df.head())