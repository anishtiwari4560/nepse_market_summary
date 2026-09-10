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
from selenium.webdriver.support.ui import WebDriverWait, Select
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
ITEMS_PER_PAGE = "500"          # value attribute of the desired <option> in the page-size dropdown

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
# nepalstock.com is an Angular SPA that fetches the floorsheet via an
# authenticated XHR call after page load. Headless Chrome exposes
# navigator.webdriver = true by default, and some sites (this one included)
# quietly serve an empty/partial page to obvious automation rather than an
# outright error, which is why this can fail in CI while looking fine when
# you watch it run locally in a non-headless browser.
chrome_options.add_argument("--disable-blink-features=AutomationControlled")
chrome_options.add_experimental_option("excludeSwitches", ["enable-automation"])
chrome_options.add_experimental_option("useAutomationExtension", False)

driver = webdriver.Chrome(options=chrome_options)
driver.execute_cdp_cmd(
    "Page.addScriptToEvaluateOnNewDocument",
    {"source": "Object.defineProperty(navigator, 'webdriver', {get: () => undefined})"},
)
wait = WebDriverWait(driver, PAGE_LOAD_TIMEOUT)

driver.get(URL)

wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, "table.table")))
print("Website loaded successfully")


def dump_debug_artifacts(driver, tag):
    """Save a screenshot + full HTML of the current page so a CI failure can
    actually be diagnosed instead of just logging 'not found'. These get
    written next to the script; upload them as a workflow artifact (see the
    actions/upload-artifact step suggested in the accompanying notes)."""
    debug_dir = Path(__file__).resolve().parent / "_debug"
    debug_dir.mkdir(exist_ok=True)
    try:
        driver.save_screenshot(str(debug_dir / f"{tag}.png"))
        (debug_dir / f"{tag}.html").write_text(driver.page_source, encoding="utf-8")
        print(f"  [debug] saved {tag}.png / {tag}.html -> {debug_dir}")
    except Exception as e:
        print(f"  [debug] could not save debug artifacts: {e}")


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
    skipped = 0

    for row in rows:
        cells = row.find_all("td")

        # A single-cell row is a genuine placeholder ("No data available",
        # a colspan'd loading row, etc.) — not a real record, so it's
        # dropped silently and doesn't count as a skip.
        if len(cells) <= 1:
            continue

        # The real cause of most "vanished" rows isn't a bad record — it's
        # a decorative extra <td> (an icon/expand column, a spacer column
        # that's sometimes present and sometimes not) shifting the count
        # away from 8, which made the old strict `== 8` check drop an
        # otherwise perfectly good row. If there are extra cells, drop any
        # that are empty/icon-only (no visible text) and re-check — this
        # recovers rows that would previously have been discarded.
        if len(cells) != 8:
            non_empty_cells = [c for c in cells if c.get_text(strip=True)]
            if len(non_empty_cells) == 8:
                cells = non_empty_cells

        if len(cells) != 8:
            # Still doesn't line up — can't safely map columns, so this
            # one really is unparseable. Log the raw text so it's visible
            # *why*, instead of just a silent count.
            skipped += 1
            raw = " | ".join(c.get_text(strip=True) for c in cells)
            print(f"  [warn] skipped row with {len(cells)} cell(s), expected 8: [{raw}]")
            continue

        symbol = cells[2].get_text(strip=True)
        txn_no = cells[1].get_text(strip=True)
        buyer = cells[3].get_text(strip=True)
        seller = cells[4].get_text(strip=True)
        quantity = clean_number_text(cells[5].get_text(strip=True))
        rate = clean_number_text(cells[6].get_text(strip=True))
        amount = clean_number_text(cells[7].get_text(strip=True))

        # Flag anything that still won't convert to a number so it shows
        # up in the console immediately, tied to its transaction number,
        # instead of quietly turning into NaN two steps later during the
        # final pd.to_numeric() pass.
        for field_name, value in (("quantity", quantity), ("rate", rate), ("amount", amount)):
            if value == "" or not _is_parseable_number(value):
                print(f"  [warn] txn {txn_no}: {field_name} value '{value}' did not parse as a number")

        data.append({
            "date": trade_date,
            "transaction_no": txn_no,
            "symbol": symbol,
            "sector": SECTOR_MAPPING.get(symbol, "Unknown"),
            "buyer": buyer,
            "seller": seller,
            "quantity": quantity,
            "rate": rate,
            "amount": amount,
        })

    if skipped:
        print(f"  [warn] skipped {skipped} row(s) with unexpected cell count on this page")

    return pd.DataFrame(data)


def clean_number_text(text):
    """Normalize a numeric cell's raw text so pd.to_numeric parses it
    correctly. NEPSE renders quantity/rate/amount with thousands
    separators (e.g. "1,234.50") and sometimes non-breaking-space padding.
    The original code only stripped commas from the `amount` column, so
    any quantity or rate over 999 (extremely common) silently became NaN
    — i.e. "empty" — during the later numeric conversion, which is the
    main thing that was throwing off downstream calculations."""
    if text is None:
        return ""
    return text.replace("\xa0", " ").strip().replace(",", "")


def _is_parseable_number(text):
    try:
        float(text)
        return True
    except (TypeError, ValueError):
        return False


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

def wait_for_rows(driver, timeout=PAGE_LOAD_TIMEOUT):
    """Block until the floorsheet tbody actually has at least one <tr>.
    Presence of the <table> element is not enough — on this site the table
    shell renders immediately while the rows are filled in later by an
    async API call, and that call can be slower (or blocked) on a CI
    runner than on a local machine."""
    def _has_rows(d):
        table = get_floorsheet_table(d)
        if table is None:
            return False
        tbody = table.find("tbody")
        return bool(tbody and tbody.find_all("tr"))

    return WebDriverWait(driver, timeout).until(_has_rows)


def wait_for_stable_table(driver, timeout=PAGE_LOAD_TIMEOUT, settle_time=0.4, required_stable_checks=2):
    """Block until the row count of the floorsheet tbody stops changing.

    `wait_for_rows` only proves rows exist — it doesn't prove the async
    render is *done*. On a slow connection (common for CI runners hitting
    this site) a page can transiently show a partial row set (e.g. 8 of
    ~50 rows) that satisfies "at least one row" but is not the final page,
    which is the main source of silently missed rows. This polls the row
    count and only returns once it has held steady for a few checks in a
    row, or returns False if it never stabilizes within `timeout`.
    """
    end_time = time.time() + timeout
    last_count = -1
    stable_checks = 0
    while time.time() < end_time:
        table = get_floorsheet_table(driver)
        tbody = table.find("tbody") if table else None
        count = len(tbody.find_all("tr")) if tbody else 0
        if count > 0 and count == last_count:
            stable_checks += 1
            if stable_checks >= required_stable_checks:
                return True
        else:
            stable_checks = 0
        last_count = count
        time.sleep(settle_time)
    return False


def _current_row_count(driver):
    """Row count of the floorsheet tbody right now (0 if not present)."""
    table = get_floorsheet_table(driver)
    tbody = table.find("tbody") if table else None
    return len(tbody.find_all("tr")) if tbody else 0


def _click_filter_submit_button(driver):
    """Some filter panels (business date / symbol / items-per-page, etc.)
    only actually apply once a 'Search'/'Filter'/'Apply' button next to the
    fields is clicked — the dropdown's own 'change' event isn't guaranteed
    to trigger the real data refetch on every such app. Confirmed via
    devtools: this app's button is `button.box__filter--search` (labeled
    "Filter") inside `div.box__filter--btns`. That's tried first; a
    generic Search/Filter/Apply text match is kept as a fallback in case
    the class ever changes. If neither is found, this is a no-op, so it
    never breaks a page where the dropdown already applies immediately on
    change."""
    try:
        btn = driver.find_element(By.CSS_SELECTOR, "button.box__filter--search")
        if btn.is_displayed() and btn.is_enabled():
            driver.execute_script("arguments[0].click();", btn)
            return True
    except Exception:
        pass

    xpath = (
        "//div[contains(@class,'box__filter')]"
        "//button[contains(translate(normalize-space(.),"
        "'ABCDEFGHIJKLMNOPQRSTUVWXYZ','abcdefghijklmnopqrstuvwxyz'),'search') "
        "or contains(translate(normalize-space(.),"
        "'ABCDEFGHIJKLMNOPQRSTUVWXYZ','abcdefghijklmnopqrstuvwxyz'),'filter') "
        "or contains(translate(normalize-space(.),"
        "'ABCDEFGHIJKLMNOPQRSTUVWXYZ','abcdefghijklmnopqrstuvwxyz'),'apply')]"
    )
    try:
        for btn in driver.find_elements(By.XPATH, xpath):
            try:
                if btn.is_displayed() and btn.is_enabled():
                    driver.execute_script("arguments[0].click();", btn)
                    return True
            except Exception:
                continue
    except Exception:
        pass
    return False


def _locate_items_per_page_dropdown(driver, timeout=PAGE_LOAD_TIMEOUT):
    """Locate the page-size <select>, trying locators from most to least
    specific.

    The real markup (confirmed via devtools) is:
        div.table__perpage > div.box__filter--field > select
    i.e. the wrapper class has a *double* dash (`box__filter--field`), not
    the single dash originally assumed — Angular/BEM-style class names are
    easy to mistype from a quick read, which is exactly what happened here.
    `div.table__perpage select` is tried first since it's the outermost,
    least-likely-to-drift container. `div.box__filter--field select` is
    tried next as the corrected direct-parent match. If both of those ever
    stop matching (further markup changes), fall back to matching any
    <select> that actually contains an `option value="500"` — tied to the
    real content we care about, not a class name.
    """
    locators = [
        (By.CSS_SELECTOR, "div.table__perpage select"),
        (By.CSS_SELECTOR, "div.box__filter--field select"),
        (By.XPATH, "//select[option[@value='500']]"),
        (By.XPATH, "//select[.//option[normalize-space(text())='500']]"),
    ]
    per_locator_timeout = max(5, timeout // len(locators))
    last_exc = None
    for by, selector in locators:
        try:
            return WebDriverWait(driver, per_locator_timeout).until(
                EC.presence_of_element_located((by, selector))
            )
        except TimeoutException as e:
            last_exc = e
            continue
    raise last_exc


def set_items_per_page(driver, target_value=ITEMS_PER_PAGE, timeout=PAGE_LOAD_TIMEOUT,
                        max_retries=MAX_RETRIES_PER_PAGE):
    """Select `target_value` ("500") in the floorsheet's 'Items Per Page'
    dropdown, before pagination starts.

    Locator: the dropdown's own class string (`ng-pristine ng-valid
    ng-touched`) is Angular form-state bookkeeping, not a stable identity —
    it changes the moment the user (or Selenium) interacts with the
    control, so matching on it is fragile. `_locate_items_per_page_dropdown`
    targets the actual wrapper structure instead (`div.table__perpage` /
    `div.box__filter--field`, confirmed from devtools — note the double
    dash), with a content-based fallback (`option value="500"`) in case
    that markup changes again later.

    Reload handling: changing the page size makes Angular refetch and
    re-render the table asynchronously, but — unlike clicking "Next" — it
    normally keeps you on page 1, so the first row's transaction number
    typically stays the same; only the *row count* changes. This waits for
    the row count to change from its pre-selection value (proving the old
    render was torn down), then calls the existing wait_for_stable_table()
    to block until the new, larger table has finished rendering. No new/
    parallel waiting logic is introduced — wait_for_stable_table is reused
    as-is.

    Known gap this works around: Select.select_by_value() clicks the
    target <option>, which normally fires a native 'change' event — but
    against this app that was observed to leave the <select> showing "500"
    as selected while the table kept rendering the old default page size
    even after explicitly dispatching 'change'/'input' events. This filter
    panel (confirmed via devtools) requires an explicit click on its
    Filter/Search button (`button.box__filter--search`, inside
    `div.box__filter--btns`) to actually commit the change — the dropdown
    alone never triggers the refetch. _click_filter_submit_button() clicks
    it; it falls back to generic Search/Filter/Apply text matching if that
    class ever changes, and is a no-op if no button is found at all.

    Verification: success requires BOTH the dropdown's selected value to
    equal target_value AND the table's actual rendered row count to equal
    int(target_value) — checking only the dropdown's own DOM state was
    exactly what produced a false "Items per page set to 500" log while
    every page kept coming back with the old default row count.
    """
    target_count = int(target_value)
    last_error = None

    # Make sure the table's *initial* default-page-size render has already
    # finished before touching the dropdown — otherwise the "row count
    # changed" check below could just be catching the initial load
    # finishing, not our selection taking effect.
    wait_for_rows(driver, timeout=timeout)
    wait_for_stable_table(driver, timeout=timeout)

    for attempt in range(1, max_retries + 1):
        try:
            before_count = _current_row_count(driver)

            dropdown_el = _locate_items_per_page_dropdown(driver, timeout=timeout)
            Select(dropdown_el).select_by_value(target_value)

            # Belt-and-suspenders: force the events Angular's binding needs,
            # in case the click-based selection alone didn't trigger it.
            driver.execute_script(
                "arguments[0].dispatchEvent(new Event('change', {bubbles: true}));"
                "arguments[0].dispatchEvent(new Event('input', {bubbles: true}));",
                dropdown_el,
            )

            # This filter panel requires clicking the Filter/Search button
            # to actually commit the page-size change (confirmed via
            # devtools: button.box__filter--search).
            if _click_filter_submit_button(driver):
                print("  [info] clicked the Filter/Search button after "
                      "changing page size")

            # Wait for the old table to actually be torn down before
            # trusting wait_for_stable_table's row-count polling — otherwise
            # a table that already happened to look "stable" at the old
            # page size could be mistaken for the reload having finished.
            # (Row count, not first-row transaction, is the right signal
            # here: changing page size normally keeps you on page 1, so the
            # first transaction usually stays the same — only the count
            # grows.)
            try:
                WebDriverWait(driver, timeout).until(
                    lambda d: _current_row_count(d) != before_count
                )
            except TimeoutException:
                print(f"  [warn] row count did not change after selecting "
                      f"{target_value} per page (attempt {attempt}/{max_retries}); "
                      "checking table stability anyway.")

            if not wait_for_stable_table(driver, timeout=timeout):
                print(f"  [warn] table did not stabilize after setting items-per-page "
                      f"(attempt {attempt}/{max_retries})")

            # Re-locate (dropdown may have been re-rendered by Angular) and verify
            # against BOTH the dropdown state and the actual rendered row count.
            dropdown_el = _locate_items_per_page_dropdown(driver, timeout=timeout)
            selected_value = Select(dropdown_el).first_selected_option.get_attribute("value")
            actual_row_count = _current_row_count(driver)

            if selected_value == target_value and actual_row_count == target_count:
                print(f"Items per page set to {target_value}")
                return True

            print(f"  [warn] dropdown shows '{selected_value}' but table has "
                  f"{actual_row_count} row(s) (expected {target_count}) "
                  f"(attempt {attempt}/{max_retries})")

        except (TimeoutException, StaleElementReferenceException) as e:
            last_error = e
            print(f"  [warn] failed to set items-per-page to {target_value} "
                  f"(attempt {attempt}/{max_retries}): {e}")
        except Exception as e:
            last_error = e
            print(f"  [warn] unexpected error setting items-per-page to {target_value} "
                  f"(attempt {attempt}/{max_retries}): {e}")

        time.sleep(1)

    print(f"  [error] could not confirm items-per-page = {target_value} after "
          f"{max_retries} attempts. Continuing WITHOUT the requested page size — "
          "pagination will use whatever size the site is currently showing. If the "
          "floorsheet genuinely has fewer than 500 total rows today, this failure "
          "is expected and can be ignored.")
    if last_error:
        print(f"  [error] last error: {last_error}")
    dump_debug_artifacts(driver, "items_per_page_failed")
    return False


# Set the page size to 500 BEFORE trade_date is read and BEFORE pagination
# state (all_pages / page_number) or the main scraping loop starts, so
# every page scraped below is already using the larger page size.
set_items_per_page(driver, target_value=ITEMS_PER_PAGE)

trade_date = get_asof_date(driver)
print(f"Floorsheet 'As of' date detected: {trade_date}")

all_pages = []
page_number = 1

while True:
    print(f"\nScraping page {page_number}...")

    if page_number == 1:
        try:
            wait_for_rows(driver, timeout=PAGE_LOAD_TIMEOUT)
            if not wait_for_stable_table(driver, timeout=PAGE_LOAD_TIMEOUT):
                print("  [warn] page 1 row count never stabilized before timeout; extracting anyway.")
        except TimeoutException:
            print("  No rows appeared after initial load — reloading once and giving it extra time.")
            dump_debug_artifacts(driver, "page1_before_reload")
            driver.get(URL)
            wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, "table.table")))
            try:
                wait_for_rows(driver, timeout=PAGE_LOAD_TIMEOUT)
                wait_for_stable_table(driver, timeout=PAGE_LOAD_TIMEOUT)
            except TimeoutException:
                print("  Still no rows after reload.")
                dump_debug_artifacts(driver, "page1_after_reload")

    df_page = None
    for attempt in range(1, MAX_RETRIES_PER_PAGE + 1):
        try:
            df_page = extract_current_page(driver, trade_date)
            if df_page is not None and not df_page.empty:
                break
            # Table looked empty — this can be a genuine last page, but it
            # can equally be a page caught mid-render (tbody momentarily
            # cleared while the async call for this page is still in
            # flight). Give it another chance to settle before trusting it.
            print(f"  Page looked empty on attempt {attempt}/{MAX_RETRIES_PER_PAGE}, "
                  "re-checking after letting the table settle...")
            wait_for_stable_table(driver, timeout=PAGE_LOAD_TIMEOUT)
        except StaleElementReferenceException:
            print(f"  Stale element, retry {attempt}/{MAX_RETRIES_PER_PAGE}")
            time.sleep(1)

    if df_page is None or df_page.empty:
        print("No data found on current page after retries. Stopping.")
        dump_debug_artifacts(driver, f"page{page_number}_empty")
        break

    print(f"Rows extracted: {len(df_page)}")

    first_txn = df_page["transaction_no"].iloc[0]
    last_txn = df_page["transaction_no"].iloc[-1]
    print(f"Page {page_number}: extracted {len(df_page)} rows | "
          f"first transaction: {first_txn} | last transaction: {last_txn}")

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

    page_changed = False
    for verify_attempt in range(1, MAX_RETRIES_PER_PAGE + 1):
        try:
            wait.until(lambda d: get_first_transaction_no(d) != old_transaction)
            page_changed = True
            break
        except TimeoutException:
            print(f"  [warn] transaction number unchanged after Next click "
                  f"(verify attempt {verify_attempt}/{MAX_RETRIES_PER_PAGE}); "
                  "waiting and re-checking instead of assuming the page loaded.")
            time.sleep(2)

    if not page_changed:
        print("  [warn] transaction number never changed after repeated checks; "
              "falling through to table-stability check rather than treating this "
              "as a successfully loaded page.")

    # The first-row check above only proves navigation *started* — the new
    # page's async row fetch can still be in flight, and reading it too
    # early is exactly how partial pages slip through. Wait for the row
    # count to hold steady before the loop extracts it.
    if not wait_for_stable_table(driver, timeout=PAGE_LOAD_TIMEOUT):
        print("  [warn] row count never stabilized after page change; extracting anyway.")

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
    # .astype(str) + comma-strip is applied to all three numeric columns
    # (not just amount, as before) since quantity and rate are just as
    # likely to carry thousands separators or stray non-breaking spaces
    # left over from rows pulled in from the historic CSV.
    for col in ("quantity", "rate", "amount"):
        df[col] = pd.to_numeric(
            df[col].astype(str).str.replace(",", "", regex=False).str.strip(),
            errors="coerce",
        )

    # Anything that still didn't convert is now a real NaN in the output —
    # surface exactly which rows, so it's obvious in the run log rather
    # than silently skewing sums/averages downstream.
    bad_rows = df[df[["quantity", "rate", "amount"]].isna().any(axis=1)]
    if not bad_rows.empty:
        print(f"\n[warn] {len(bad_rows)} row(s) have a non-numeric quantity/rate/amount after parsing:")
        print(bad_rows[["date", "transaction_no", "symbol", "quantity", "rate", "amount"]].to_string(index=False))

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