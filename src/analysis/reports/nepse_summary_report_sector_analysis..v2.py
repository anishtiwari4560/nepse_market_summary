"""
NEPSE Daily Summary Report
Generates: YYYY-MM-DD-nepse_summary.pdf

Run from the analysis folder/project environment where the original
CSV path from nepse_analysis.ipynb is available.
"""

from pathlib import Path
from datetime import date
import re
import difflib
import pandas as pd
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether

# ============================================================
# 1. Configuration
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]

CSV_PATH = PROJECT_ROOT / "data" / "raw" / "market_summary" / "market_summary.csv"

OUTPUT_DIR = PROJECT_ROOT / "reports"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TODAY = date.today()
OUTPUT_PDF = OUTPUT_DIR / f"{TODAY:%Y-%m-%d}-nepse_summary.pdf"
CHART_PATH = OUTPUT_DIR / "nepse_recent_trend.png"

# ============================================================
# ADDITIONAL SECTOR ANALYSIS
# ------------------------------------------------------------
# This section is added from sector_analysis.ipynb.
# The original NEPSE summary-report logic above remains unchanged.
# Each sector is reported separately; index level and % change are combined in one chart.
# ============================================================
SECTOR_CSV_PATH = PROJECT_ROOT / "data" / "raw" / "sector_summary" / "sector_data.csv"
SECTOR_RECENT_DAYS = 7
SECTOR_CHART_DIR = OUTPUT_DIR / "sector_report_charts"
SECTOR_CHART_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# TOP GAINERS / LOSERS ANALYSIS — from top_least.py
# ------------------------------------------------------------
# Uses the same historic stock-data source and logic as
# top_least.py, but renders the results directly in the PDF.
# ============================================================
HISTORIC_STOCK_CSV_PATH = (
    PROJECT_ROOT / "data" / "raw" / "historic_stock_data" / "historic_stock_data.csv"
)
TOP_N = 10
TOP_ANALYSIS_DATES = 1

# ============================================================
# 2. Load data — same source used by the notebook
# ============================================================
if not CSV_PATH.exists():
    raise FileNotFoundError(
        f"CSV file not found: {CSV_PATH}\n"
        "Expected: data\\raw\\market_summary\\market_summary.csv"
    )

df = pd.read_csv(CSV_PATH)
df["Date"] = pd.to_datetime(df["Date"], format="mixed")

# Keep the latest 8 calendar days, excluding weekends, as in the notebook.
dates = pd.date_range(end=TODAY, periods=8, freq="D")
dates = dates[dates.dayofweek < 5]

filtered_df = (
    df[df["Date"].dt.normalize().isin(dates)]
    .copy()
    .sort_values("Date")
)

if filtered_df.empty:
    raise ValueError("No NEPSE records found for the selected period.")

nepse = filtered_df[
    [
        "Date",
        "NEPSE_Open",
        "NEPSE_High",
        "NEPSE_Low",
        "NEPSE_Turnover",
        "NEPSE_Close",
        "NEPSE_Pct Change",
    ]
].copy()

nepse["Intraday_Range_%"] = (
    (nepse["NEPSE_High"] - nepse["NEPSE_Low"])
    / nepse["NEPSE_Open"]
) * 100

nepse["Intraday_Range_Points"] = (
    nepse["NEPSE_High"] - nepse["NEPSE_Low"]
)

# Point change is the actual session movement:
# Close - Open (not a pre-existing/possibly missing CSV column).
nepse["NEPSE_Point_Change"] = (
    nepse["NEPSE_Close"] - nepse["NEPSE_Open"]
)

latest = nepse.iloc[-1]

daily_volatility = nepse["NEPSE_Pct Change"].std()
average_return = nepse["NEPSE_Pct Change"].mean()
average_intraday_range = nepse["Intraday_Range_%"].mean()

# ============================================================
# 3. Chart
# ============================================================
fig, ax = plt.subplots(figsize=(10.5, 4.2), dpi=180)

ax.plot(
    nepse["Date"],
    nepse["NEPSE_Close"],
    marker="o",
    linewidth=2.5,
)

for x, y, pct in zip(
    nepse["Date"],
    nepse["NEPSE_Close"],
    nepse["NEPSE_Pct Change"],
):
    ax.annotate(
        f"{pct:+.2f}%",
        (x, y),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center",
        fontsize=8,
    )

ax.set_title(
    "NEPSE Index — Recent Trading Sessions",
    fontsize=14,
    fontweight="bold",
    loc="left",
)
ax.set_ylabel("NEPSE Index")
ax.grid(axis="y", linestyle="--", alpha=0.25)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.autofmt_xdate()
fig.savefig(CHART_PATH, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ============================================================
# 4. PDF styling
# ============================================================
PAGE_W, PAGE_H = A4
styles = getSampleStyleSheet()

title_style = ParagraphStyle(
    "TitleClean",
    parent=styles["Title"],
    fontName="Helvetica-Bold",
    fontSize=24,
    leading=27,
    textColor=colors.HexColor("#16324F"),
    alignment=TA_LEFT,
    spaceAfter=3,
)

subtitle_style = ParagraphStyle(
    "Subtitle",
    parent=styles["Normal"],
    fontSize=9.5,
    leading=13,
    textColor=colors.HexColor("#667085"),
)

section_style = ParagraphStyle(
    "Section",
    parent=styles["Heading2"],
    fontName="Helvetica-Bold",
    fontSize=13,
    leading=16,
    textColor=colors.HexColor("#16324F"),
    spaceBefore=8,
    spaceAfter=7,
)

small_style = ParagraphStyle(
    "Small",
    parent=styles["Normal"],
    fontSize=8.5,
    leading=11,
    textColor=colors.HexColor("#667085"),
)

def money_bn(v):
    return f"NPR {v / 1e9:.2f}B"

def kpi_card(label, value, note):
    content = [
        Paragraph(label.upper(), ParagraphStyle(
            "KLabel", parent=small_style, fontSize=7.5
        )),
        Spacer(1, 2),
        Paragraph(value, ParagraphStyle(
            "KValue",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=16,
            leading=19,
            textColor=colors.HexColor("#16324F"),
        )),
        Spacer(1, 2),
        Paragraph(note, ParagraphStyle(
            "KNote", parent=small_style, fontSize=7.5
        )),
    ]

    table = Table([[content]], colWidths=[43 * mm], rowHeights=[25 * mm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F5F8FB")),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#D8E0E8")),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    return table

def footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#D8E0E8"))
    canvas.line(15 * mm, 12 * mm, PAGE_W - 15 * mm, 12 * mm)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor("#98A2B3"))
    canvas.drawString(15 * mm, 7 * mm, "NEPSE Market Summary")
    canvas.drawRightString(
        PAGE_W - 15 * mm,
        7 * mm,
        f"Report date: {TODAY:%d %b %Y}",
    )
    canvas.restoreState()


# ============================================================
# ADDITIONAL SECTOR ANALYSIS — from sector_analysis.ipynb
# ============================================================

def smooth_xy(x, y):
    """Create the smooth sector line used by sector_analysis.ipynb."""
    import numpy as np

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]

    if len(x) < 4:
        return x, y

    try:
        from scipy.interpolate import make_interp_spline
        unique_x, unique_idx = np.unique(x, return_index=True)
        x = unique_x
        y = y[unique_idx]

        if len(x) < 4:
            return x, y

        smooth_x = np.linspace(x.min(), x.max(), max(200, len(x) * 30))
        smooth_y = make_interp_spline(x, y, k=3)(smooth_x)
        return smooth_x, smooth_y
    except ImportError:
        # Keep the report runnable even when SciPy is unavailable.
        return x, y


def format_sector_turnover(value):
    """Same compact turnover formatting used in sector_analysis.ipynb."""
    if pd.isna(value):
        return "-"
    value = float(value)
    if abs(value) >= 1_000_000_000:
        return f"{value / 1_000_000_000:.2f}B"
    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if abs(value) >= 1_000:
        return f"{value / 1_000:.2f}K"
    return f"{value:.2f}"


def load_sector_analysis_data():
    """
    Load the same sector source used by sector_analysis.ipynb.

    This is intentionally separate from the existing market-summary
    data-loading logic so the original report logic is not changed.
    """
    if not SECTOR_CSV_PATH.exists():
        raise FileNotFoundError(
            f"Sector CSV file not found: {SECTOR_CSV_PATH}\n"
            "Expected: data\\raw\\sector_summary\\sector_data.csv"
        )

    sector_df = pd.read_csv(SECTOR_CSV_PATH)
    sector_df["Date"] = pd.to_datetime(
        sector_df["Date"],
        format="mixed"
    )
    sector_df = sector_df.sort_values("Date").reset_index(drop=True)

    sector_names = [
        col.replace("_Open", "")
        for col in sector_df.columns
        if col.endswith("_Open")
    ]

    # Same idea as sector_analysis.ipynb: use the latest available
    # market rows rather than combining sectors.
    sector_df = sector_df.tail(SECTOR_RECENT_DAYS).copy()

    return sector_df, sector_names


def create_sector_report_section(
    sector_df,
    sector,
    stock_df=None,
    latest_stock_date=None,
):
    """
    Create the PDF section for ONE sector.

    The sector summary table and chart continue to use the existing
    sector-analysis data source.

    If stock_df/latest_stock_date are supplied, the stock-level
    Top Gainers & Losers analysis is appended immediately after
    this sector's summary table and chart. This keeps each sector's
    analysis together in the PDF even though the stock-level analysis
    uses a different data source.
    """
    import numpy as np

    dates = sector_df["Date"]

    close_values = pd.to_numeric(
        sector_df[f"{sector}_Close"], errors="coerce"
    )
    pct_values = pd.to_numeric(
        sector_df[f"{sector}_Pct_Change"], errors="coerce"
    )

    x = np.arange(len(sector_df), dtype=float)

    index_x, index_y = smooth_xy(
        x, close_values.to_numpy(dtype=float)
    )

    # --------------------------------------------------------
    # ROW 1 — SHORT SUMMARY TABLE
    # --------------------------------------------------------
    table_data = [[
        "Date", "Open", "Close", "% Change", "Turnover"
    ]]

    for _, row in sector_df.sort_values("Date", ascending=False).iterrows():
        table_data.append([
            row["Date"].strftime("%d %b"),
            f"{row[f'{sector}_Open']:,.2f}" if pd.notna(row[f"{sector}_Open"]) else "-",
            f"{row[f'{sector}_Close']:,.2f}" if pd.notna(row[f"{sector}_Close"]) else "-",
            f"{row[f'{sector}_Pct_Change']:+.2f}%" if pd.notna(row[f"{sector}_Pct_Change"]) else "-",
            format_sector_turnover(row[f"{sector}_Turnover"]),
        ])

    sector_table = Table(
        table_data,
        colWidths=[30 * mm, 32 * mm, 32 * mm, 32 * mm, 38 * mm],
        repeatRows=1,
    )

    sector_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#16324F")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D8E0E8")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#F8FAFC")]),
        ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))

    # --------------------------------------------------------
    # ROW 2 — SECTOR CHART
    # Same visual style as the NEPSE chart:
    # Index level + % change labels on the same chart.
    # --------------------------------------------------------
    chart_path = SECTOR_CHART_DIR / f"{sector}_report.png"

    fig, ax = plt.subplots(
        figsize=(10.5, 4.2),
        dpi=180,
    )

    ax.plot(
        dates,
        close_values,
        marker="o",
        linewidth=2.5,
    )

    # Percentage change is shown as a label above each index point,
    # exactly like the main NEPSE chart.
    for x_date, y_close, pct in zip(
        dates,
        close_values,
        pct_values,
    ):
        if pd.notna(y_close) and pd.notna(pct):
            ax.annotate(
                f"{pct:+.2f}%",
                (x_date, y_close),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )

    ax.set_title(
        f"{sector.replace('_', ' ')} Index — Recent Trading Sessions",
        fontsize=14,
        fontweight="bold",
        loc="left",
    )

    ax.set_ylabel("Index")
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.autofmt_xdate()

    fig.savefig(
        chart_path,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)

    flowables = [
        Paragraph(
            f"{sector.replace('_', ' ')} — Sector Analysis",
            section_style,
        ),
        Paragraph(
            "Recent sector performance",
            small_style,
        ),
        Spacer(1, 4),
        sector_table,
        Spacer(1, 8),
        Image(str(chart_path), width=178 * mm, height=71 * mm),
    ]

    # --------------------------------------------------------
    # ROW 3 — SECTOR-SPECIFIC TOP GAINERS / LOSERS
    #
    # IMPORTANT:
    # The sector summary table/chart above comes from
    # sector_data.csv.
    #
    # These stock-level tables come from historic_stock_data.csv.
    # Only stocks belonging to THIS sector are included, and only
    # the latest available stock trading date is used.
    # --------------------------------------------------------
    if stock_df is not None and latest_stock_date is not None:
        flowables.extend(
            create_sector_top_gainer_loser_section(
                stock_df,
                sector,
                latest_stock_date,
            )
        )

    return flowables


# ============================================================
# TOP GAINERS / LOSERS — PDF TABLE FUNCTIONS
# ============================================================

def load_top_gainer_loser_data():
    """Load and prepare the same data used by top_least.py."""
    if not HISTORIC_STOCK_CSV_PATH.exists():
        raise FileNotFoundError(
            f"Historic stock CSV file not found: {HISTORIC_STOCK_CSV_PATH}\n"
            "Expected: data\\raw\\historic_stock_data\\historic_stock_data.csv"
        )

    stock_df = pd.read_csv(HISTORIC_STOCK_CSV_PATH)

    stock_df["Date"] = pd.to_datetime(
        stock_df["Date"],
        format="mixed",
        errors="coerce",
    )
    stock_df = stock_df.dropna(subset=["Date"])

    today = pd.Timestamp.today().normalize()

    stock_df = stock_df[
        stock_df["Date"].dt.normalize() <= today
    ].copy()

    latest_7_dates = (
        stock_df["Date"]
        .dt.normalize()
        .drop_duplicates()
        .nlargest(7)
    )

    filtered_stock_df = stock_df[
        stock_df["Date"].dt.normalize().isin(latest_7_dates)
    ].copy()

    columns_to_remove = [
        "S.No", "Conf.", "High", "Low", "Close - LTP", "Close - LTP %",
        "LTP", "VWAP", "Trans.", "Diff", "Range", "Diff %", "Range %",
        "VWAP %", "120 Days", "180 Days", "52 Weeks High", "52 Weeks Low",
        "date"
    ]

    filtered_stock_df = filtered_stock_df.drop(
        columns=columns_to_remove,
        errors="ignore",
    )

    filtered_stock_df = filtered_stock_df.sort_values(
        by="Date",
        ascending=False,
    )

    # Same calculation as top_least.py.
    filtered_stock_df["Pct Change"] = (
        (filtered_stock_df["Close"] - filtered_stock_df["Open"])
        / filtered_stock_df["Open"] * 100
    ).round(2)

    latest_dates = sorted(filtered_stock_df["Date"].unique())[-TOP_ANALYSIS_DATES:]

    return filtered_stock_df, latest_dates


def _build_top_metric_table(stock_df, latest_dates, metric):
    """
    Build one combined Gainer/Loser table for the requested metric.

    metric:
        pct       -> Pct Change
        volume    -> Vol
        turnover  -> Turnover
    """
    tables = []

    for current_date in latest_dates:
        date_df = stock_df[stock_df["Date"] == current_date].copy()

        gainers = date_df[date_df["Pct Change"] > 0].copy()
        losers = date_df[date_df["Pct Change"] < 0].copy()

        if metric == "pct":
            top_gainers = gainers.sort_values(
                "Pct Change", ascending=False
            ).head(TOP_N)
            top_losers = losers.sort_values(
                "Pct Change", ascending=True
            ).head(TOP_N)

            value_column = "Pct Change"
            gainer_value_header = "Gainer % Change"
            loser_value_header = "Loser % Change"

        elif metric == "volume":
            top_gainers = gainers.sort_values(
                "Vol", ascending=False
            ).head(TOP_N)
            top_losers = losers.sort_values(
                "Vol", ascending=False
            ).head(TOP_N)

            value_column = "Vol"
            gainer_value_header = "Gainer Volume"
            loser_value_header = "Loser Volume"

        elif metric == "turnover":
            top_gainers = gainers.sort_values(
                "Turnover", ascending=False
            ).head(TOP_N)
            top_losers = losers.sort_values(
                "Turnover", ascending=False
            ).head(TOP_N)

            value_column = "Turnover"
            gainer_value_header = "Gainer Turnover"
            loser_value_header = "Loser Turnover"

        else:
            raise ValueError(f"Unknown metric: {metric}")

        max_len = max(len(top_gainers), len(top_losers))

        gainer_rows = list(
            zip(
                top_gainers["Symbol"].tolist(),
                top_gainers[value_column].tolist(),
            )
        )
        loser_rows = list(
            zip(
                top_losers["Symbol"].tolist(),
                top_losers[value_column].tolist(),
            )
        )

        rows = [
            [
                current_date.strftime("%d %b"),
                "Gainers",
                "",
                "Losers",
                "",
            ]
        ]

        for i in range(max_len):
            gainer = gainer_rows[i] if i < len(gainer_rows) else ("", None)
            loser = loser_rows[i] if i < len(loser_rows) else ("", None)

            rows.append([
                str(i + 1),
                gainer[0],
                gainer[1],
                loser[0],
                loser[1],
            ])

        # Format metric values before creating the ReportLab table.
        for row_index in range(1, len(rows)):
            gainer_value = rows[row_index][2]
            loser_value = rows[row_index][4]

            if gainer_value is not None and gainer_value != "":
                if metric == "pct":
                    rows[row_index][2] = f"{float(gainer_value):+.2f}%"
                elif metric == "volume":
                    rows[row_index][2] = f"{float(gainer_value):,.0f}"
                else:
                    rows[row_index][2] = format_sector_turnover(gainer_value)

            if loser_value is not None and loser_value != "":
                if metric == "pct":
                    rows[row_index][4] = f"{float(loser_value):+.2f}%"
                elif metric == "volume":
                    rows[row_index][4] = f"{float(loser_value):,.0f}"
                else:
                    rows[row_index][4] = format_sector_turnover(loser_value)

        table = Table(
            rows,
            colWidths=[12 * mm, 39 * mm, 38 * mm, 39 * mm, 38 * mm],
            repeatRows=1,
        )

        # Date + group header.
        table.setStyle(TableStyle([
            ("SPAN", (0, 0), (0, 0)),
            ("SPAN", (1, 0), (2, 0)),
            ("SPAN", (3, 0), (4, 0)),
            ("BACKGROUND", (0, 0), (0, 0), colors.HexColor("#16324F")),
            ("BACKGROUND", (1, 0), (2, 0), colors.HexColor("#198754")),
            ("BACKGROUND", (3, 0), (4, 0), colors.HexColor("#C0392B")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("ALIGN", (0, 0), (-1, 0), "CENTER"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.5),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D8E0E8")),
            ("ALIGN", (0, 1), (0, -1), "CENTER"),
            ("ALIGN", (2, 1), (2, -1), "RIGHT"),
            ("ALIGN", (4, 1), (4, -1), "RIGHT"),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.HexColor("#F8FAFC")]),
        ]))

        # Explicit green/red formatting for all metric values.
        for row_index in range(1, len(rows)):
            table.setStyle(TableStyle([
                ("TEXTCOLOR", (2, row_index), (2, row_index),
                 colors.HexColor("#198754")),
                ("FONTNAME", (2, row_index), (2, row_index), "Helvetica-Bold"),
                ("TEXTCOLOR", (4, row_index), (4, row_index),
                 colors.HexColor("#C0392B")),
                ("FONTNAME", (4, row_index), (4, row_index), "Helvetica-Bold"),
            ]))

        tables.append(table)

    return tables


def create_top_gainer_loser_section(stock_df, latest_dates):
    """Create PDF flowables for the three top gainer/loser tables."""
    flowables = [
        Paragraph("Top Gainers & Losers", section_style),
        Paragraph(
            "Top 10 gaining and losing stocks for the latest available trading date",
            small_style,
        ),
        Spacer(1, 6),
    ]

    metric_info = [
        ("pct", "Top Gainers & Losers by % Change"),
        ("volume", "Top Gainers & Losers by Volume"),
        ("turnover", "Top Gainers & Losers by Turnover"),
    ]

    for metric, heading in metric_info:
        flowables.append(Paragraph(heading, section_style))

        metric_tables = _build_top_metric_table(
            stock_df,
            latest_dates,
            metric,
        )

        for i, metric_table in enumerate(metric_tables):
            flowables.append(metric_table)
            if i < len(metric_tables) - 1:
                flowables.append(Spacer(1, 5))

        flowables.append(Spacer(1, 8))

    return flowables


# ============================================================
# SECTOR NAME MATCHING
# ------------------------------------------------------------
# sector_data.csv column names (e.g. "Non_Life_Insurance",
# "Development_Bank") and the free-text "sector" column in
# historic_stock_data.csv (e.g. "Non-Life Insurance",
# "Development Bank", "Other", "Hotel and Tourism") are two
# independently-maintained naming schemes. sector_data.csv columns
# tend to carry the full official sub-index name (word order,
# "and"/"&", a trailing "Index" qualifier — e.g. "Banking Index",
# "Manufacturing And Processing"), while historic_stock_data.csv's
# "sector" column uses the short form ("Banking", "Manufacturing").
# The old logic only stripped non-alphanumeric characters, which
# fails on any of that: word order, stopwords, a boilerplate
# "Index" suffix, a plural ("Other" vs "Others"), or one side
# simply having an extra qualifying word. This block replaces that
# logic with normalization that is order/stopword/plural-insensitive,
# plus a token-containment tier for one-sided extra words, plus a
# fuzzy fallback — and a printed diagnostic any time a sector still
# can't be resolved, so a genuine data gap stays visible instead of
# silently producing an empty table.
# ============================================================
_SECTOR_STOPWORDS = {"and", "the", "of", "&", "index", "subindex", "sub"}

# Words whose presence on only one side must NOT be waved through by
# the containment tier below — "Life Insurance" and "Non-Life
# Insurance" differ by exactly one word ("non") and are genuinely
# different sectors, so containment matching must never bridge them.
_SECTOR_NEGATION_WORDS = {"non", "not"}

# Manual overrides: map a sector_data.csv-side name (as it will
# appear once the "_Open" suffix is stripped) directly to the
# exact label used in historic_stock_data.csv's "sector" column.
# Add an entry here if a sector still fails to match after the
# normalized/containment/fuzzy passes below — this always wins
# immediately.
SECTOR_NAME_ALIASES = {
    # "Non_Life_Insurance": "Non-Life Insurance",
    # "Others": "Other",
    # "Hotels_Tourism": "Hotel and Tourism",
}


def _sector_tokens(name):
    """Lowercase, drop punctuation/stopwords, fold simple plurals.
    Returns the list of remaining words (unsorted)."""
    name = str(name).strip().lower()
    name = name.replace("&", " and ")
    name = re.sub(r"[_\-]+", " ", name)
    name = re.sub(r"[^a-z0-9\s]", "", name)
    words = [w for w in name.split() if w not in _SECTOR_STOPWORDS]
    words = [w[:-1] if w.endswith("s") and len(w) > 3 else w for w in words]
    return words


def _normalize_sector_name(name):
    """Word-order-independent normalized form, for exact comparison
    after tokenizing (see _sector_tokens)."""
    return " ".join(sorted(_sector_tokens(name)))


def _containment_match(target_words, candidate_words):
    """True if the smaller token set is fully contained in the
    larger one and the two sets don't differ by a negation word
    (so 'Manufacturing' <-> 'Manufacturing Processing' is allowed,
    but 'Life Insurance' <-> 'Non-Life Insurance' is not)."""
    if not target_words or not candidate_words:
        return False
    smaller, larger = (
        (target_words, candidate_words)
        if len(target_words) <= len(candidate_words)
        else (candidate_words, target_words)
    )
    if not smaller.issubset(larger):
        return False
    if (larger - smaller) & _SECTOR_NEGATION_WORDS:
        return False
    return True


def match_sector_name(sector_name, available_sector_values):
    """
    Resolve a sector_data.csv-side sector name to the matching raw
    label used in historic_stock_data.csv's 'sector' column.

    Tries, in order: manual alias, exact match, normalized
    (order/stopword/plural-insensitive) match, then a fuzzy
    fallback. Returns the matched raw label, or None with a
    printed diagnostic if nothing clears the fuzzy-match bar.
    """
    sector_name_clean = str(sector_name).strip()
    available_sector_values = [str(v).strip() for v in available_sector_values]

    if sector_name_clean in SECTOR_NAME_ALIASES:
        alias = SECTOR_NAME_ALIASES[sector_name_clean]
        if alias in available_sector_values:
            return alias

    for val in available_sector_values:
        if val == sector_name_clean:
            return val

    target_norm = _normalize_sector_name(sector_name_clean)
    normalized_map = {val: _normalize_sector_name(val) for val in available_sector_values}

    for val, norm in normalized_map.items():
        if norm == target_norm:
            return val

    # Containment tier: handles one side having an extra qualifying
    # word, e.g. "Manufacturing And Processing" (sector_data.csv) vs
    # "Manufacturing" (historic_stock_data.csv). Among all candidates
    # where one token set contains the other (and they don't differ
    # by a negation word), keep the one with the highest word overlap.
    target_tokens = set(_sector_tokens(sector_name_clean))
    best_val, best_score = None, 0.0
    for val in available_sector_values:
        candidate_tokens = set(_sector_tokens(val))
        if not _containment_match(target_tokens, candidate_tokens):
            continue
        union = target_tokens | candidate_tokens
        score = len(target_tokens & candidate_tokens) / len(union) if union else 0.0
        if score > best_score:
            best_val, best_score = val, score
    if best_val is not None and best_score >= 0.4:
        return best_val

    close = difflib.get_close_matches(
        target_norm, list(normalized_map.values()), n=1, cutoff=0.72
    )
    if close:
        for val, norm in normalized_map.items():
            if norm == close[0]:
                print(
                    f"[sector-match] '{sector_name_clean}' fuzzy-matched to "
                    f"'{val}' (normalized '{target_norm}' ~ '{close[0]}')"
                )
                return val

    print(
        f"[sector-match] WARNING: no match found for sector "
        f"'{sector_name_clean}'. Available stock sectors: "
        f"{sorted(set(available_sector_values))}"
    )
    return None


def create_sector_top_gainer_loser_section(
    stock_df,
    sector,
    latest_stock_date,
):
    """
    Create the three stock-level Top Gainers & Losers tables for ONE sector.

    The stock source is historic_stock_data.csv, which contains the
    sector column. Only rows for the requested sector and the latest
    available stock trading date are used.

    The ranking logic intentionally matches top_least.py:
      - % Change: rank by Pct Change
      - Volume: rank by Volume among gainers/losers
      - Turnover: rank by Turnover among gainers/losers
    """
    sector_name = str(sector).strip()

    # The sector names in the sector summary source (sector_data.csv
    # columns, underscore-joined) and the stock-level source
    # (historic_stock_data.csv's free-text "sector" column) are two
    # independently-maintained naming schemes. Resolve the sector_data
    # side to whichever raw label is actually used in stock_df.
    stock_sector = stock_df["sector"].astype(str).str.strip()
    unique_stock_sectors = stock_sector.unique().tolist()

    matched_sector_label = match_sector_name(sector_name, unique_stock_sectors)

    if matched_sector_label is None:
        sector_mask = pd.Series(False, index=stock_df.index)
    else:
        sector_mask = stock_sector.eq(matched_sector_label)

    sector_latest_df = stock_df[
        sector_mask
        & (stock_df["Date"].dt.normalize() == pd.Timestamp(latest_stock_date).normalize())
    ].copy()

    flowables = [
        Spacer(1, 10),
        Paragraph(
            f"{sector_name.replace('_', ' ')} — Top Gainers & Losers",
            section_style,
        ),
        Paragraph(
            f"Latest available trading date: "
            f"{pd.Timestamp(latest_stock_date):%d %b %Y}",
            small_style,
        ),
        Spacer(1, 5),
    ]

    if sector_latest_df.empty:
        flowables.append(
            Paragraph(
                "No stock-level data available for this sector on the latest trading date.",
                small_style,
            )
        )
        return flowables

    metric_info = [
        ("pct", "Top 10 Gainers & Losers by % Change"),
        ("volume", "Top 10 Gainers & Losers by Volume"),
        ("turnover", "Top 10 Gainers & Losers by Turnover"),
    ]

    for metric, heading in metric_info:
        flowables.append(Paragraph(heading, section_style))

        metric_tables = _build_top_metric_table(
            sector_latest_df,
            [pd.Timestamp(latest_stock_date).normalize()],
            metric,
        )

        for metric_table in metric_tables:
            flowables.append(metric_table)

        flowables.append(Spacer(1, 8))

    return flowables


# ============================================================
# 5. Build report
# ============================================================
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Create the PDF.
doc = SimpleDocTemplate(
    str(OUTPUT_PDF),
    pagesize=A4,
    rightMargin=15 * mm,
    leftMargin=15 * mm,
    topMargin=14 * mm,
    bottomMargin=17 * mm,
)

story = []

story += [
    Paragraph("NEPSE Market Summary", title_style),
    Paragraph(
        f"Daily market snapshot • {TODAY:%A, %d %B %Y}",
        subtitle_style,
    ),
    Spacer(1, 7),
    Paragraph("Latest Trading Session", section_style),
]

latest_date = latest["Date"].strftime("%d %b %Y")

kpis = Table([[
    kpi_card(
        "NEPSE Index",
        f"{latest['NEPSE_Close']:,.2f}",
        latest_date,
    ),
    kpi_card(
        "Daily % Change",
        f"{latest['NEPSE_Pct Change']:+.2f}%",
        f"{latest['NEPSE_Point_Change']:+.2f} points",
    ),
    kpi_card(
        "Turnover",
        money_bn(latest["NEPSE_Turnover"]),
        latest_date,
    ),
    kpi_card(
        "Intraday Range",
        f"{latest['Intraday_Range_%']:.2f}%",
        f"{latest['Intraday_Range_Points']:.2f} points",
    ),
]], colWidths=[44 * mm] * 4)

kpis.setStyle(TableStyle([
    ("LEFTPADDING", (0, 0), (-1, -1), 2),
    ("RIGHTPADDING", (0, 0), (-1, -1), 2),
    ("TOPPADDING", (0, 0), (-1, -1), 2),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
]))

story += [kpis, Spacer(1, 8)]

direction = "declined" if latest["NEPSE_Pct Change"] < 0 else "advanced"

story.append(Paragraph(
    f"<b>Market read:</b> NEPSE {direction} to "
    f"<b>{latest['NEPSE_Close']:,.2f}</b>, recording a "
    f"<b>{latest['NEPSE_Pct Change']:+.2f}%</b> move "
    f"({latest['NEPSE_Point_Change']:+.2f} points). "
    f"Turnover stood at <b>{money_bn(latest['NEPSE_Turnover'])}</b>.",
    ParagraphStyle(
        "Highlight",
        parent=small_style,
        fontSize=9.5,
        leading=14,
        textColor=colors.HexColor("#344054"),
        backColor=colors.HexColor("#F8FAFC"),
        borderPadding=8,
    ),
))

story += [
    Spacer(1, 8),
    Image(str(CHART_PATH), width=178 * mm, height=71 * mm),
    Paragraph("Recent-period Indicators", section_style),
]

stats = [
    ["Metric", "Value", "Interpretation"],
    ["Daily volatility", f"{daily_volatility:.2f}%", "Std. deviation of daily NEPSE % changes"],
    ["Average daily return", f"{average_return:+.2f}%", "Mean daily NEPSE % change"],
    ["Average intraday range", f"{average_intraday_range:.2f}%", "Average high–low range vs. open"],
]

stats_table = Table(
    stats,
    colWidths=[58 * mm, 35 * mm, 85 * mm],
)

stats_table.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#16324F")),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
    ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D8E0E8")),
    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ("TOPPADDING", (0, 0), (-1, -1), 6),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
]))

story.append(stats_table)
story.append(PageBreak())

story += [
    Paragraph("NEPSE Daily Market Table", title_style),
    Paragraph(
        f"Trading sessions covered: "
        f"{nepse['Date'].min():%d %b %Y} – {nepse['Date'].max():%d %b %Y}",
        subtitle_style,
    ),
    Spacer(1, 8),
]

table_data = [[
    "Date", "Open", "High", "Low", "Close",
    "Point Chg.", "% Chg.", "Turnover"
]]

for _, r in nepse.sort_values("Date", ascending=False).iterrows():
    table_data.append([
        r["Date"].strftime("%d %b"),
        f"{r['NEPSE_Open']:,.2f}",
        f"{r['NEPSE_High']:,.2f}",
        f"{r['NEPSE_Low']:,.2f}",
        f"{r['NEPSE_Close']:,.2f}",
        f"{r['NEPSE_Point_Change']:+,.2f}",
        f"{r['NEPSE_Pct Change']:+.2f}%",
        f"{r['NEPSE_Turnover'] / 1e9:.2f}B",
    ])

daily_table = Table(
    table_data,
    colWidths=[25*mm, 21*mm, 21*mm, 21*mm, 21*mm, 25*mm, 22*mm, 27*mm],
    repeatRows=1,
)

daily_table_style = [
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#16324F")),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
    ("FONTSIZE", (0, 0), (-1, -1), 7.5),
    ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D8E0E8")),
    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
    ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
    ("ALIGN", (0, 0), (0, -1), "LEFT"),
    ("TOPPADDING", (0, 0), (-1, -1), 7),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
]

# Make the entire row red whenever NEPSE % Change is negative.
for row_index, pct_change in enumerate(nepse.sort_values("Date", ascending=False)["NEPSE_Pct Change"], start=1):
    if pd.notna(pct_change) and float(pct_change) < 0:
        daily_table_style.append(
            ("TEXTCOLOR", (0, row_index), (-1, row_index), colors.HexColor("#C0392B"))
        )

daily_table.setStyle(TableStyle(daily_table_style))

story.append(daily_table)

# ============================================================
# TOP GAINERS / LOSERS
# ------------------------------------------------------------
# Placed directly below the NEPSE Daily Market Table.
# ============================================================
top_stock_df, top_latest_dates = load_top_gainer_loser_data()
story.append(Spacer(1, 12))
story.extend(
    create_top_gainer_loser_section(
        top_stock_df,
        top_latest_dates,
    )
)

story.append(Spacer(1, 4))
story.append(Paragraph("Key Observations", section_style))

observations = [
    f"The latest available trading session is {latest_date}.",
    f"NEPSE closed at {latest['NEPSE_Close']:,.2f}, with a {latest['NEPSE_Pct Change']:+.2f}% session move.",
    f"Turnover was {money_bn(latest['NEPSE_Turnover'])}.",
    f"Average daily return was {average_return:+.2f}% and daily volatility was {daily_volatility:.2f}%.",
]

for text in observations:
    story.append(Paragraph(f"• {text}", small_style))
    story.append(Spacer(1, 3))


# ============================================================
# ADDITIONAL SECTOR ANALYSIS SECTION
# ------------------------------------------------------------
# Added from sector_analysis.ipynb.
# The existing NEPSE summary report is retained with the requested point-change correction.
# ============================================================
sector_data, sector_names = load_sector_analysis_data()

story.append(PageBreak())
story.append(Paragraph("NEPSE Sector Analysis", title_style))
story.append(Paragraph(
    f"Individual sector performance • Latest {SECTOR_RECENT_DAYS} trading sessions",
    subtitle_style,
))
story.append(Spacer(1, 8))

for sector_position, sector in enumerate(sector_names):
    # The sector summary table/chart and the stock-level Top Gainers /
    # Losers tables are deliberately generated together. This means:
    #
    #   Hydropower
    #       -> Hydropower summary table
    #       -> Hydropower chart
    #       -> Hydropower Top 10 Gainers/Losers (% Change)
    #       -> Hydropower Top 10 Gainers/Losers (Volume)
    #       -> Hydropower Top 10 Gainers/Losers (Turnover)
    #
    #   Banking
    #       -> Banking summary table
    #       -> Banking chart
    #       -> Banking Top 10 Gainers/Losers ...
    #
    # The two analyses remain on their original data sources.
    sector_section = create_sector_report_section(
        sector_data,
        sector,
        stock_df=top_stock_df,
        latest_stock_date=top_latest_dates[0],
    )
    story.extend(sector_section)

    # One separate page for every sector. The page break is added only
    # after ALL content belonging to the current sector.
    if sector_position < len(sector_names) - 1:
        story.append(PageBreak())


doc.build(story, onFirstPage=footer, onLaterPages=footer)

if not OUTPUT_PDF.exists():
    raise RuntimeError(f"PDF generation finished but file was not created: {OUTPUT_PDF}")

print(f"Created: {OUTPUT_PDF.resolve()}")