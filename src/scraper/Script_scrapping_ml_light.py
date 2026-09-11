import sys
import time
from pathlib import Path

import pandas as pd
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException

URL = "https://www.nepalstock.com/today-price"
PAGE_LOAD_TIMEOUT = 30
DOWNLOAD_TIMEOUT = 30
DOWNLOAD_POLL_INTERVAL = 0.5

DOWNLOAD_DIR = Path(__file__).resolve().parent / "_today_price_downloads"
DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

chrome_options = Options()
chrome_options.add_argument("--headless=new")
chrome_options.add_argument("--disable-gpu")
chrome_options.add_argument("--no-sandbox")
chrome_options.add_argument("--disable-dev-shm-usage")
chrome_options.add_argument("--window-size=1920,1080")
chrome_options.add_argument(
    "--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/151.0.0.0 Safari/537.36"
)
chrome_options.add_argument("--disable-blink-features=AutomationControlled")
chrome_options.add_experimental_option("excludeSwitches", ["enable-automation"])
chrome_options.add_experimental_option("useAutomationExtension", False)
chrome_options.add_experimental_option(
    "prefs",
    {
        "download.default_directory": str(DOWNLOAD_DIR),
        "download.prompt_for_download": False,
        "download.directory_upgrade": True,
        "safebrowsing.enabled": True,
    },
)

driver = webdriver.Chrome(options=chrome_options)
driver.execute_cdp_cmd(
    "Page.addScriptToEvaluateOnNewDocument",
    {"source": "Object.defineProperty(navigator, 'webdriver', {get: () => undefined})"},
)
driver.execute_cdp_cmd(
    "Page.setDownloadBehavior",
    {"behavior": "allow", "downloadPath": str(DOWNLOAD_DIR)},
)

wait = WebDriverWait(driver, PAGE_LOAD_TIMEOUT)


def find_download_button(driver):
    try:
        return driver.find_element(By.CSS_SELECTOR, "a[title='Download as CSV']")
    except Exception:
        try:
            return driver.find_element(By.CSS_SELECTOR, "a.table__file")
        except Exception:
            return None


def wait_for_download(download_dir, timeout=DOWNLOAD_TIMEOUT, poll=DOWNLOAD_POLL_INTERVAL):
    deadline = time.time() + timeout
    last_size = {}
    while time.time() < deadline:
        in_progress = list(download_dir.glob("*.crdownload"))
        csv_files = list(download_dir.glob("*.csv"))
        if csv_files and not in_progress:
            candidate = max(csv_files, key=lambda p: p.stat().st_mtime)
            size = candidate.stat().st_size
            if last_size.get(candidate) == size and size > 0:
                return candidate
            last_size[candidate] = size
        time.sleep(poll)
    return None


driver.get(URL)

try:
    wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, ".table-responsive")))
except TimeoutException:
    driver.quit()
    raise

download_button = find_download_button(driver)
if download_button is None:
    driver.quit()
    raise SystemExit("Could not find the 'Download as CSV' button.")

for stale in list(DOWNLOAD_DIR.glob("*.csv")) + list(DOWNLOAD_DIR.glob("*.crdownload")):
    stale.unlink()

driver.execute_script("arguments[0].click();", download_button)

downloaded_file = wait_for_download(DOWNLOAD_DIR)
driver.quit()

if downloaded_file is None:
    raise SystemExit("Download did not complete within the timeout.")

# --- Load into DataFrame and calculate pct change ---
# NEPSE's export sometimes has a trailing footer/disclaimer row with an
# extra field, which breaks pandas' parser. Filter out rows whose field
# count doesn't match the header, using the csv module so quoted commas
# (e.g. "1,234.56") aren't mistaken for delimiters.
import csv
from io import StringIO

with open(downloaded_file, encoding="utf-8-sig", newline="") as f:
    rows = list(csv.reader(f))

header = rows[0]
clean_rows = [header] + [r for r in rows[1:] if len(r) == len(header)]
skipped = len(rows) - 1 - (len(clean_rows) - 1)
if skipped:
    print(f"  [warn] Skipped {skipped} malformed line(s) in the downloaded CSV.")

buf = StringIO()
csv.writer(buf).writerows(clean_rows)
buf.seek(0)
df = pd.read_csv(buf)

# ==================================================
# Map scraped columns -> historic CSV schema
# ==================================================
NUM_COLS = [
    "Open Price", "High Price", "Low Price", "Close Price",
    "Total Traded Quantity", "Total Traded Value", "Previous Day Close Price",
    "Fifty Two Week High", "Fifty Two Week Low", "Last Updated Price",
    "Total Trades", "Average Traded Price", "Market Capitalization",
]
for col in NUM_COLS:
    df[col] = pd.to_numeric(
        df[col].astype(str).str.replace(",", "", regex=False).str.strip(),
        errors="coerce",
    )

close = df["Close Price"]
prev_close = df["Previous Day Close Price"]
ltp = df["Last Updated Price"]
high = df["High Price"]
low = df["Low Price"]
vwap = df["Average Traded Price"]

market_date = pd.to_datetime(df["Business Date"]).dt.strftime("%Y-%m-%d")

sys.path.append(str(Path(__file__).resolve().parent))
try:
    from sector_mapping import SECTOR_MAPPING
    sector = df["Symbol"].map(SECTOR_MAPPING)
except ImportError:
    print("  [warn] sector_mapping.py not found next to this script — sector left blank.")
    sector = pd.Series([None] * len(df))

out = pd.DataFrame({
    "S.No": df["Id"],
    "Symbol": df["Symbol"],
    "Conf.": pd.NA,
    "Open": df["Open Price"],
    "High": high,
    "Low": low,
    "Close": close,
    "LTP": ltp,
    "Close - LTP": (close - ltp).round(2),
    "Close - LTP %": (((close - ltp) / ltp) * 100).round(2),
    "VWAP": vwap,
    "Vol": df["Total Traded Quantity"],
    "Prev. Close": prev_close,
    "Turnover": df["Total Traded Value"],
    "Trans.": df["Total Trades"],
    "Diff": (close - prev_close).round(2),
    "Range": (high - low).round(2),
    "Diff %": (((close - prev_close) / prev_close) * 100).round(2),
    "Range %": (((high - low) / low) * 100).round(2),
    "VWAP %": (((close - vwap) / vwap) * 100).round(2),
    "120 Days": pd.NA,
    "180 Days": pd.NA,
    "52 Weeks High": df["Fifty Two Week High"],
    "52 Weeks Low": df["Fifty Two Week Low"],
    "Market Date": market_date,
    "sector": sector,
    "Date": market_date,
    "date": market_date,
})

# ==================================================
# Merge into historic CSV — skip rows already present for (date, Symbol)
# ==================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = PROJECT_ROOT / "data" / "raw" / "historic_stock_data" / "historic_stock_data.csv"
CSV_PATH.parent.mkdir(parents=True, exist_ok=True)

if CSV_PATH.exists():
    existing_df = pd.read_csv(CSV_PATH)
    if "date" in existing_df.columns and "Symbol" in existing_df.columns:
        existing_keys = set(zip(existing_df["date"].astype(str), existing_df["Symbol"].astype(str)))
        is_new = ~out.apply(lambda r: (str(r["date"]), str(r["Symbol"])) in existing_keys, axis=1)
        print(f"  {(~is_new).sum()} row(s) already present — skipped.")
        print(f"  {is_new.sum()} new row(s) will be appended.")
        merged_df = pd.concat([existing_df, out[is_new]], ignore_index=True)
    else:
        merged_df = pd.concat([existing_df, out], ignore_index=True)
else:
    print("  No existing historic CSV found — creating a new one.")
    merged_df = out

merged_df.to_csv(CSV_PATH, index=False)
print(f"Saved to: {CSV_PATH}")
print(f"Total rows in historic file: {len(merged_df)}")