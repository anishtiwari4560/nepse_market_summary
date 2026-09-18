from pathlib import Path
import shutil


# ==========================================
# 1. PROJECT ROOT
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ==========================================
# 2. REPORT DIRECTORY
# ==========================================

REPORT_DIR = PROJECT_ROOT / "reports"


# ==========================================
# 3. SHOW DIRECTORY
# ==========================================

SHOW_DIR = REPORT_DIR / "show"

# Create directory if it does not exist
SHOW_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 4. INDEX FILE
# ==========================================

INDEX_FILE = SHOW_DIR / "index.html"


# ==========================================
# 5. FIND HTML REPORTS
# ==========================================

html_files = [
    file
    for file in REPORT_DIR.glob("*.html")
    if file.name != "index.html"
]


# ==========================================
# 6. CHECK REPORTS EXIST
# ==========================================

if not html_files:
    raise FileNotFoundError(
        "No HTML report found in the reports directory."
    )


# ==========================================
# 7. FIND LATEST REPORT
# ==========================================

latest_report = max(
    html_files,
    key=lambda file: file.stat().st_mtime
)


# ==========================================
# 8. COPY LATEST REPORT TO index.html
# ==========================================

shutil.copy2(
    latest_report,
    INDEX_FILE
)


# ==========================================
# 9. BROKER HTML REPORT DIRECTORY
# ==========================================

BROKER_REPORT_DIR = REPORT_DIR / "html_report"


# ==========================================
# 10. BROKER OUTPUT FILE
# ==========================================

BROKER_FILE = SHOW_DIR / "broker.html"


# ==========================================
# 11. FIND BROKER HTML REPORTS
# ==========================================

broker_html_files = list(
    BROKER_REPORT_DIR.glob("*.html")
)


# ==========================================
# 12. CHECK BROKER REPORTS EXIST
# ==========================================

if not broker_html_files:
    raise FileNotFoundError(
        f"No HTML broker report found in: {BROKER_REPORT_DIR}"
    )


# ==========================================
# 13. FIND MOST RECENT BROKER REPORT
# ==========================================

latest_broker_report = max(
    broker_html_files,
    key=lambda file: file.stat().st_mtime
)


# ==========================================
# 14. COPY LATEST BROKER REPORT
# ==========================================

shutil.copy2(
    latest_broker_report,
    BROKER_FILE
)

# ==========================================
# 16. TECHNICAL SIGNAL FILE
# ==========================================

TECHNICAL_SIGNAL_FILE = REPORT_DIR / "technical_signal.html"


# ==========================================
# 17. TECHNICAL SIGNAL OUTPUT FILE
# ==========================================

TECH_SIGNAL_FILE = SHOW_DIR / "tech_signal.html"


# ==========================================
# 18. CHECK TECHNICAL SIGNAL EXISTS
# ==========================================

if not TECHNICAL_SIGNAL_FILE.exists():
    raise FileNotFoundError(
        f"No technical signal report found at: {TECHNICAL_SIGNAL_FILE}"
    )


# ==========================================
# 19. COPY TECHNICAL SIGNAL REPORT
# ==========================================

shutil.copy2(
    TECHNICAL_SIGNAL_FILE,
    TECH_SIGNAL_FILE
)


# ==========================================
# 20. CONFIRM
# ==========================================

print()
print(f"Technical signal report : {TECHNICAL_SIGNAL_FILE.name}")
print(f"Saved as                : {TECH_SIGNAL_FILE}")


# ==========================================
# 15. CONFIRM
# ==========================================

print("Latest reports updated successfully.")
print()
print(f"Latest report        : {latest_report.name}")
print(f"Saved as             : {INDEX_FILE}")
print()
print(f"Latest broker report : {latest_broker_report.name}")
print(f"Saved as             : {BROKER_FILE}")