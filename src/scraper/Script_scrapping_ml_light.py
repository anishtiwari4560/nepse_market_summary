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
while PROJECT_ROOT != PROJECT_ROOT.parent and not (PROJECT_ROOT / ".env").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent

if not (PROJECT_ROOT / ".env").exists():
    raise FileNotFoundError("Project root / .env not found.")

# Load Snowflake credentials from the project's .env file.
load_dotenv(PROJECT_ROOT / ".env")

print(f"Project root: {PROJECT_ROOT}")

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
market_date = soup.select_one("p span.text-org")
df["Market Date"] = (
    market_date.get_text(" ", strip=True)
    if market_date else TODAY
)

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

# Sector-wise script lists
Bank = ["NABIL", "NIMB", "SCB", "HBL", "SBI", "EBL", "NICA", "MBL", "LSL", "KBL",
        "SBL", "SANIMA", "NMB", "PRVU", "GBIME", "CZBIL", "PCBL", "ADBL", "NBL"]

manufacturing = ["BNL", "NLO", "BNT", "UNL", "HDL", "SHIVM", "GCIL", "SONA",
                 "SARBTM", "OMPL", "SAGAR", "SAIL", "SYPNL", "RSML", "PCIL", "SOPL", "ECL"]

hotel_and_tourism = ["SHL", "TRH", "OHL", "CGH", "KDL", "CITY", "BANDIPUR", "HFIN"]

other = ["NTC", "NRIC", "NRM", "MKCL", "NWCL", "HRL", "PURE", "TTL"]

hydropower = [
    "NHPC", "BPCL", "CHCL", "AHPC", "SHPC", "RIDI", "BARUN", "API",
    "NGPL", "KKHC", "DHPL", "AKPL", "SPDL", "UMHL", "CHL", "HPPL",
    "NHDL", "RADHI", "PMHPL", "KPCL", "AKJCL", "JOSHI", "UPPER", "GHL",
    "UPCL", "MHNL", "PPCL", "HURJA", "UNHPL", "RHPL", "SJCL", "HDHPC",
    "LEC", "SSHL", "MEN", "UMRH", "GLH", "SHEL", "RURU", "MKJC",
    "SAHAS", "TPC", "SPC", "NYADI", "MBJC", "BNHC", "GVL", "BHL",
    "RFPL", "DORDI", "BHDC", "HHL", "UHEWA", "SGHC", "MHL", "USHEC",
    "RHGCL", "SPHL", "PPL", "SIKLES", "EHPL", "PHCL", "BHPL", "SMHL",
    "SPL", "SMH", "MKHC", "AHL", "TAMOR", "MHCL", "SMJC", "MAKAR",
    "MKHL", "DOLTI", "BEDC", "MCHL", "IHL", "MEL", "RAWA", "USHL",
    "TSHL", "KBSH", "MEHL", "ULHC", "MANDU", "BGWT", "MSHL", "MMKJL",
    "TVCL", "VLUCL", "CKHL", "SANVI", "BHCL", "HIMSTAR", "MABEL", "DHEL",
    "BUNGAL", "SOHL", "BJHL", "SKHL", "RLEL", "SKHEL", "SIPD", "KHPL",
    "APHL", "YMHL", "TPKHL", "SNORL", "SGHL", "KAHL", "MEPDL"
]

trading = ["STC", "BBC"]

non_life_insurance = [
    "NICL", "RBCL", "HEI", "UAIL", "SPIL", "NIL", "PRIN",
    "SALICO", "IGI", "SICL", "NLG", "SGIC", "NMIC"
]

development_bank = [
    "NABBC", "EDBL", "LBBL", "MDB", "MLBL", "GBBL", "JBBL", "CORBL",
    "KSBBL", "SADBL", "SHINE", "MNBBL", "SINDU", "GRDBL", "SAPDBL", "SABBL"
]

finance = [
    "NFS", "GUFL", "BFC", "GFCL", "SIFC", "CFCL", "JFL",
    "GMFIL", "ICFC", "PROFL", "MPFL", "MFIL", "RLFL"
]

microfinance = [
    "NUBL", "CBBL", "DDBL", "SWBBL", "NMLBBL", "FMDBL", "SLBBL", "SKBBL",
    "GBLBS", "KMCDB", "MLBBL", "LLBS", "VLBS", "HLBSL", "MATRI", "JSLBB",
    "NMBMF", "GILB", "SWMF", "MERO", "NMFBS", "RSDC", "FOWAD", "SMATA",
    "MSLB", "SMB", "USLB", "WNLB", "NADEP", "ACLBSL", "SLBSL", "ALBSL",
    "GMFBS", "GLBSL", "SMFBS", "ILBS", "NICLBSL", "SMPDA", "MLBSL", "JBLB",
    "MLBS", "NESDO", "ULBSL", "CYCL", "AVYAN", "DLBS", "SHLB", "UNLB",
    "ANLB", "SWASTIK"
]

life_insurance = [
    "NLICL", "NLIC", "LICN", "ALICL", "HLI", "SJLIC", "PMLI",
    "SRLI", "ILI", "RNLI", "SNLI", "CLI", "GMLI", "CREST"
]

investment = [
    "CIT", "HIDCL", "NRN", "NIFRA", "CHDC", "ENL", "HATHY"
]
mutual_fund = [
    "SEF", "NBF2", "SIGS2", "NICBF", "NMB50", "SFMF", "LUK", "SLCF",
    "KEF", "SBCF", "PSF", "NIBSF2", "NICSF", "RMF1", "MMF1", "NBF3",
    "NICFC", "KDBY", "GIBF1", "NSIF2", "NIBLGF", "SAGF", "SFEF", "PRSF",
    "RMF2", "SIGS3", "C30MF", "LVF2", "H8020", "NICGF2", "KSY", "NIBLSTF",
    "MNMF1", "GSY", "NMBHF2", "MBLEF", "RSY", "GBIMESY2", "HLICF", "RBBF40",
    "CSY", "NSY", "SEF2", "SAEF2", "LSH12", "RSY2"
]

preference_share = [
    "NABILPNP",
    "KSBBLPNP",
    "SBLPNP",
    "NMBPNP",
    "SANIMAPNP",
    "MBLPNP"
]

# Create sector mapping
sector_mapping = {}

for script in Bank:
    sector_mapping[script] = "Banking"

for script in manufacturing:
    sector_mapping[script] = "Manufacturing"

for script in hotel_and_tourism:
    sector_mapping[script] = "Hotel and Tourism"

for script in other:
    sector_mapping[script] = "Other"

for script in hydropower:
    sector_mapping[script] = "Hydropower"

for script in trading:
    sector_mapping[script] = "Trading"

for script in non_life_insurance:
    sector_mapping[script] = "Non-Life Insurance"

for script in development_bank:
    sector_mapping[script] = "Development Bank"

for script in finance:
    sector_mapping[script] = "Finance"

for script in microfinance:
    sector_mapping[script] = "Microfinance"

for script in life_insurance:
    sector_mapping[script] = "Life Insurance"

for script in investment:
    sector_mapping[script] = "Investment"

for script in mutual_fund:
    sector_mapping[script] = "Mutual Fund"

for script in preference_share:
    sector_mapping[script] = "Preference Share"

# Create sector column
df["sector"] = df["Symbol"].map(sector_mapping)

# Add sector
df["sector"] = df["Symbol"].map(sector_mapping).fillna("Unknown")

print(df["sector"].value_counts(dropna=False))

# Save daily stock data
stock_folder = PROJECT_ROOT / "data" / "raw" / "stock_data"
stock_folder.mkdir(parents=True, exist_ok=True)

daily_file = stock_folder / f"{TODAY:%Y-%m-%d}-stock_data.csv"
df.to_csv(daily_file, index=False)

# Update historical data without duplicating today's date
history_folder = PROJECT_ROOT / "data" / "raw" / "historic_stock_data"
history_folder.mkdir(parents=True, exist_ok=True)

history_file = history_folder / "historic_stock_data.csv"

today_df = df.copy()
today_df["Date"] = TODAY

if history_file.exists():
    old = pd.read_csv(history_file)
    old["Date"] = pd.to_datetime(old["Date"], errors="coerce").dt.date
    old = old[old["Date"] != TODAY]
    historic_df = pd.concat([old, today_df], ignore_index=True)
else:
    historic_df = today_df

historic_df.to_csv(history_file, index=False)

print(f"Daily file     : {daily_file}")
print(f"Historical file: {history_file}")
print(f"Historical rows: {len(historic_df)}")

# ============================================================
# 10. PREPARE DATA FOR SNOWFLAKE
# ============================================================
# IMPORTANT: This follows the same Snowflake pattern used in
# nepse_scrapper.py: connect -> prepare -> validate -> upload.
# ============================================================

# ------------------------------------------------------------
# 10.1 CREATE SNOWFLAKE CONNECTION
# ------------------------------------------------------------
# Credentials are read from .env instead of being hard-coded.

conn = snowflake.connector.connect(
    account=os.getenv("SNOWFLAKE_ACCOUNT"),
    user=os.getenv("SNOWFLAKE_USER"),
    password=os.getenv("SNOWFLAKE_PASSWORD"),
    warehouse=os.getenv("SNOWFLAKE_WAREHOUSE"),
    database="NEPSE_DB",
    schema="NEPSE_SCHEMA"
)

print("Snowflake connection established successfully!")


# ------------------------------------------------------------
# 10.2 CREATE A COPY FOR SNOWFLAKE
# ------------------------------------------------------------
# Keep the original df unchanged.
snow_df = df.copy()
snow_df["Date"] = TODAY


# ------------------------------------------------------------
# 10.3 MAP SCRAPED COLUMNS TO SNOWFLAKE COLUMN NAMES
# ------------------------------------------------------------
# Website names contain spaces, dots, %, and hyphens.
# These are converted into database-friendly names.

column_mapping = {
    "S.No": "SNO", "Symbol": "SYMBOL", "Conf.": "CONF",
    "Open": "OPEN", "High": "HIGH", "Low": "LOW",
    "Close": "CLOSE", "LTP": "LTP",
    "Close - LTP": "CLOSE_LTP", "Close - LTP %": "CLOSE_LTP_PCT",
    "VWAP": "VWAP", "Vol": "VOL", "Prev. Close": "PREV_CLOSE",
    "Turnover": "TURNOVER", "Trans.": "TRANS", "Diff": "DIFF",
    "Range": "RANGE", "Diff %": "DIFF_PCT", "Range %": "RANGE_PCT",
    "VWAP %": "VWAP_PCT", "120 Days": "DAYS_120",
    "180 Days": "DAYS_180", "52 Weeks High": "WEEKS_52_HIGH",
    "52 Weeks Low": "WEEKS_52_LOW", "Market Date": "MARKET",
    "sector": "SECTOR", "Date": "DATE"
}

snow_df.rename(columns=column_mapping, inplace=True)


# ------------------------------------------------------------
# 10.4 STANDARDIZE COLUMN NAMES
# ------------------------------------------------------------
# Final safety step: uppercase names and replace invalid characters.

snow_df.columns = [
    re.sub(r"[^A-Z0-9_]", "_", str(col).strip().upper()).strip("_")
    for col in snow_df.columns
]


# ------------------------------------------------------------
# 10.5 DEFINE EXPECTED SNOWFLAKE COLUMNS
# ------------------------------------------------------------
# The DataFrame must contain these columns before upload.

expected_columns = [
    "SNO", "SYMBOL", "CONF", "OPEN", "HIGH", "LOW", "CLOSE", "LTP",
    "CLOSE_LTP", "CLOSE_LTP_PCT", "VWAP", "VOL", "PREV_CLOSE",
    "TURNOVER", "TRANS", "DIFF", "RANGE", "DIFF_PCT", "RANGE_PCT",
    "VWAP_PCT", "DAYS_120", "DAYS_180", "WEEKS_52_HIGH",
    "WEEKS_52_LOW", "MARKET", "SECTOR", "DATE"
]


# ------------------------------------------------------------
# 10.6 CHECK FOR MISSING COLUMNS
# ------------------------------------------------------------
missing_columns = [c for c in expected_columns if c not in snow_df.columns]

if missing_columns:
    conn.close()
    raise ValueError(f"Missing columns in Snowflake DataFrame: {missing_columns}")


# ------------------------------------------------------------
# 10.7 KEEP EXACT SNOWFLAKE COLUMN ORDER
# ------------------------------------------------------------
snow_df = snow_df[expected_columns]


# ------------------------------------------------------------
# 10.8 CONVERT DATA TYPES
# ------------------------------------------------------------
# Numeric market fields -> numeric values
# DATE -> Python date

numeric_columns = [
    c for c in expected_columns
    if c not in {"SYMBOL", "CONF", "MARKET", "SECTOR", "DATE"}
]

for col in numeric_columns:
    snow_df[col] = pd.to_numeric(snow_df[col], errors="coerce")

snow_df["DATE"] = pd.to_datetime(snow_df["DATE"], errors="coerce").dt.date


# ============================================================
# 11. UPLOAD DATA TO SNOWFLAKE
# ============================================================
# auto_create_table=False -> table must already exist.
# overwrite=False       -> existing table data is preserved.

try:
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

    # ========================================================
    # 12. DISPLAY SNOWFLAKE UPLOAD RESULT
    # ========================================================
    print("\n========================================")
    print("SNOWFLAKE UPLOAD RESULT")
    print("========================================")
    print("Success       :", success)
    print("Rows inserted :", nrows)
    print("Chunks        :", nchunks)
    print("Table         : NEPSE_DB.NEPSE_SCHEMA.SCRIPT_DATA")

    if success:
        print("\nData successfully inserted into NEPSE_DB.NEPSE_SCHEMA.SCRIPT_DATA")
    else:
        print("\nData insertion failed.")

finally:
    # ========================================================
    # 13. CLOSE SNOWFLAKE CONNECTION
    # ========================================================
    # Always close the connection, even when upload fails.
    conn.close()
    print("Snowflake connection closed.")