# ==========================================
# UPDATE LATEST HTML REPORT
# ==========================================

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
# 8. COPY LATEST REPORT
# ==========================================

shutil.copy2(
    latest_report,
    INDEX_FILE
)


# ==========================================
# 9. CONFIRM
# ==========================================

print("Latest report updated successfully.")
print(f"Latest report : {latest_report.name}")
print(f"Saved as      : {INDEX_FILE}")