"""
NEPSE Daily Summary Report
Generates: YYYY-MM-DD-nepse_summary.pdf

Run from the analysis folder/project environment where the original
CSV path from nepse_analysis.ipynb is available.
"""

from pathlib import Path
from datetime import date, datetime
import re
import json
import difflib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image,
    PageBreak, KeepTogether,
)
from reportlab.platypus.tableofcontents import TableOfContents
from reportlab.pdfgen import canvas as pdfcanvas
from pypdf import PdfReader, PdfWriter
import io

# ============================================================
# 1. Configuration
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]

CSV_PATH = PROJECT_ROOT / "data" / "raw" / "market_summary" / "market_summary.csv"

OUTPUT_DIR = PROJECT_ROOT / "reports"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TODAY = date.today()
OUTPUT_PDF = OUTPUT_DIR / f"{TODAY:%Y-%m-%d}-nepse_summary.pdf"
OUTPUT_HTML = OUTPUT_DIR / f"{TODAY:%Y-%m-%d}-nepse_summary.html"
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

# Sector-level stock tables are intentionally more compact than the
# market-wide ones (see create_sector_stock_snapshot_section): each
# sector consolidates gainers/losers/volume/turnover into ONE ranked
# table instead of three, so it uses a smaller N than the market-wide
# TOP_N above.
SECTOR_TOP_N = 20

# How many stocks to list on each side of the market-wide 52-Week
# Distance Analysis section (nearing high / nearing low).
WEEK52_WATCHLIST_N = 16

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
# 2.5 Chart rendering helpers (shared by NEPSE + sector charts)
# ------------------------------------------------------------
# Fixes:
#   - trailing "Index"/"SubIndex" doubling in sector chart titles
#   - first annotation overlapping the chart title (top margin)
#   - consecutive annotations overlapping each other (auto-stagger)
#   - directional shaded fill under the trend line
# ============================================================

_TRAILING_INDEX_RE = re.compile(r"\s*(sub\s*index|subindex|index)\s*$", re.IGNORECASE)


def clean_index_title(name):
    """Turn a raw sector/column name into a display title with any
    trailing 'Index' / 'SubIndex' qualifier stripped, so callers can
    safely append their own ' — ...' suffix without doubling the word
    (e.g. avoids 'Development Bank Index Index')."""
    display = str(name).replace("_", " ").strip()
    display = _TRAILING_INDEX_RE.sub("", display).strip()
    return display


def render_trend_chart(x_values, y_values, pct_values, title, ylabel, chart_path):
    """
    Render a line chart of index level + % change annotations, shared
    by the NEPSE-wide chart and every per-sector chart.

    - Adds top headroom above the highest point/annotation so nothing
      collides with the chart title.
    - Auto-staggers the vertical offset of % change labels whenever
      two consecutive points sit close together in value.
    - Shades the area under the line green/red depending on whether
      the series rose or fell over the period.
    """
    y_arr = np.asarray(pd.to_numeric(pd.Series(y_values), errors="coerce"), dtype=float)
    finite_y = y_arr[np.isfinite(y_arr)]

    fig, ax = plt.subplots(figsize=(10.5, 4.2), dpi=180)

    line_color = "#16324F"
    ax.plot(x_values, y_values, marker="o", linewidth=2.5, color=line_color, zorder=3)

    # Directional shaded fill under the line.
    if len(finite_y) >= 2:
        net_change = finite_y[-1] - finite_y[0]
        fill_color = "#198754" if net_change >= 0 else "#C0392B"
        y_span = finite_y.max() - finite_y.min()
        fill_floor = finite_y.min() - (y_span * 0.15 if y_span > 0 else finite_y.min() * 0.02)
        ax.fill_between(
            x_values, y_values, fill_floor,
            color=fill_color, alpha=0.08, zorder=1,
        )

    # Auto-stagger % change annotations when consecutive points are
    # close together in value, so labels don't overlap each other.
    y_span = (finite_y.max() - finite_y.min()) if len(finite_y) > 1 else 0
    stagger_threshold = y_span * 0.035 if y_span > 0 else 0

    prev_y = None
    stagger_toggle = False
    for x_val, y_val, pct in zip(x_values, y_values, pct_values):
        if pd.isna(y_val) or pd.isna(pct):
            prev_y = y_val
            continue
        close_to_prev = (
            prev_y is not None and pd.notna(prev_y)
            and abs(float(y_val) - float(prev_y)) <= stagger_threshold
        )
        stagger_toggle = (not stagger_toggle) if close_to_prev else False
        vertical_offset = 10 + (13 if stagger_toggle else 0)
        ax.annotate(
            f"{pct:+.2f}%",
            (x_val, y_val),
            xytext=(0, vertical_offset),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            zorder=4,
        )
        prev_y = y_val

    ax.set_title(title, fontsize=14, fontweight="bold", loc="left", pad=16)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Top margin: extend the y-axis above the highest point so the
    # tallest (possibly staggered) annotation never collides with the
    # title text above the axes.
    if len(finite_y) > 0:
        y_min, y_max = ax.get_ylim()
        axis_span = (y_max - y_min) if y_max > y_min else max(abs(y_max), 1.0)
        ax.set_ylim(y_min, y_max + axis_span * 0.22)

    fig.autofmt_xdate()
    fig.savefig(chart_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ============================================================
# 3. Chart
# ============================================================
render_trend_chart(
    nepse["Date"],
    nepse["NEPSE_Close"],
    nepse["NEPSE_Pct Change"],
    title="NEPSE Index — Recent Trading Sessions",
    ylabel="NEPSE Index",
    chart_path=CHART_PATH,
)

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

empty_note_style = ParagraphStyle(
    "EmptyNote",
    parent=small_style,
    fontName="Helvetica-Oblique",
    fontSize=8,
    textColor=colors.HexColor("#98A2B3"),
    spaceBefore=1,
)


sector_toc_style = ParagraphStyle(
    "SectorTOCEntry",
    parent=styles["Normal"],
    fontSize=10.5,
    leading=15,
    textColor=colors.HexColor("#16324F"),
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
    canvas.drawString(15 * mm, 7 * mm, "NEPSE Market Summary · Prepared by Anish Tiwari")
    canvas.drawRightString(
        PAGE_W - 15 * mm,
        7 * mm,
        f"Report date: {TODAY:%d %b %Y}",
    )
    # Page number is stamped separately by stamp_page_numbers() once
    # the total page count is known (see below); this centered slot
    # is left free here so it sits alongside the existing footer text.
    canvas.restoreState()


def stamp_page_numbers(pdf_path, total_pages):
    """Overlay 'Page X of Y' onto every page of an already-built PDF
    (item 10), without re-running reportlab's layout engine.

    NOTE on how this used to work, and why it changed: the total page
    count isn't known until the whole document has been laid out, so
    drawing "Page X of Y" needs either (a) deferring the page-number
    draw until the end, or (b) laying the document out twice. Both
    were tried and both broke something:

    - Deferring via a buffering canvas (saving each page's state on
      showPage() and only calling the REAL showPage() at save() time)
      broke the sector-page bookmarks/TOC links (item 9): reportlab
      only assigns a page its real, addressable page reference when
      the real Canvas.showPage() runs. Deferring that meant every
      canvas.bookmarkPage() call made during layout (see
      ReportDocTemplate.afterFlowable below) pointed at whatever page
      was still "current" -- effectively always the first page -- so
      every TOC entry opened at the top of the report.
    - Running doc.multiBuild() a second time (once to learn the page
      count, once to draw it) fixed that, but re-running the layout
      engine on the same story a second time isn't guaranteed to
      reproduce identical page breaks: the table of contents starts
      each run from a different internal state (empty vs. already
      resolved), which very slightly changes how much space it takes
      up on page 1, which can cascade into different page breaks
      later in the report. That's what caused the
      "Flowable ... too large on page 6" crash -- a chart image that
      was only just fitting under pass 1's page breaks no longer fit
      once pass 2 shifted things by a hair.

    Laying the document out exactly ONCE (so page breaks are decided
    a single time, and bookmarks are correct because the canvas
    finalizes each page for real) and then stamping the page-number
    text onto the finished PDF as a separate step avoids both
    problems. This requires the `pypdf` package (`pip install pypdf`)."""
    reader = PdfReader(str(pdf_path))
    writer = PdfWriter()
    writer.append(reader)  # carries over bookmarks/outline/links as-is

    for i, page in enumerate(writer.pages, start=1):
        buf = io.BytesIO()
        c = pdfcanvas.Canvas(buf, pagesize=A4)
        c.setFont("Helvetica", 7.5)
        c.setFillColor(colors.HexColor("#98A2B3"))
        c.drawCentredString(PAGE_W / 2, 7 * mm, f"Page {i} of {total_pages}")
        c.save()
        buf.seek(0)
        page.merge_page(PdfReader(buf).pages[0])

    with open(pdf_path, "wb") as f:
        writer.write(f)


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


def compute_sector_breadth(sector_data, sector_names):
    """
    Item 7/8 helper: latest-session % change per sector, plus overall
    advancers/decliners/unchanged counts across all sectors — used for
    the page-1 market-breadth summary and the sector heatmap/ranked
    list at the start of the Sector Analysis section.
    """
    if sector_data.empty:
        return {"advancers": 0, "decliners": 0, "unchanged": 0, "ranked": []}

    latest_row = sector_data.iloc[-1]
    ranked = []
    for sector in sector_names:
        col = f"{sector}_Pct_Change"
        if col not in sector_data.columns:
            continue
        val = pd.to_numeric(latest_row.get(col), errors="coerce")
        if pd.notna(val):
            ranked.append((sector, float(val)))

    advancers = sum(1 for _, v in ranked if v > 0)
    decliners = sum(1 for _, v in ranked if v < 0)
    unchanged = sum(1 for _, v in ranked if v == 0)
    ranked.sort(key=lambda item: item[1], reverse=True)

    return {
        "advancers": advancers,
        "decliners": decliners,
        "unchanged": unchanged,
        "ranked": ranked,
    }


def build_market_breadth_flowables(breadth):
    """Item 7: page-1 market-breadth summary + top-3/bottom-3 sector
    mini-table, filling the unused white space below the Recent-period
    Indicators table."""
    ranked = breadth["ranked"]
    flowables = [Paragraph("Sector Market Breadth", section_style)]

    breadth_table = Table(
        [[
            kpi_card("Advancing Sectors", str(breadth["advancers"]), "vs. previous close"),
            kpi_card("Declining Sectors", str(breadth["decliners"]), "vs. previous close"),
            kpi_card("Unchanged Sectors", str(breadth["unchanged"]), "vs. previous close"),
        ]],
        colWidths=[58 * mm] * 3,
    )
    breadth_table.setStyle(TableStyle([
        ("LEFTPADDING", (0, 0), (-1, -1), 2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    flowables += [breadth_table, Spacer(1, 10)]

    if ranked:
        top3 = ranked[:3]
        bottom3 = list(reversed(ranked[-3:])) if len(ranked) >= 3 else list(reversed(ranked))

        mini_rows = [["Top Performing Sectors", "% Chg.", "Bottom Performing Sectors", "% Chg."]]
        for i in range(max(len(top3), len(bottom3))):
            best = top3[i] if i < len(top3) else None
            worst = bottom3[i] if i < len(bottom3) else None
            mini_rows.append([
                clean_index_title(best[0]) if best else "—",
                f"{best[1]:+.2f}%" if best else "—",
                clean_index_title(worst[0]) if worst else "—",
                f"{worst[1]:+.2f}%" if worst else "—",
            ])

        mini_table = Table(mini_rows, colWidths=[65 * mm, 22 * mm, 65 * mm, 22 * mm])
        mini_style = [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#16324F")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D8E0E8")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ("ALIGN", (1, 1), (1, -1), "RIGHT"),
            ("ALIGN", (3, 1), (3, -1), "RIGHT"),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]
        for row_index in range(1, len(mini_rows)):
            mini_style.append(("TEXTCOLOR", (1, row_index), (1, row_index), colors.HexColor("#198754")))
            mini_style.append(("TEXTCOLOR", (3, row_index), (3, row_index), colors.HexColor("#C0392B")))
        mini_table.setStyle(TableStyle(mini_style))
        flowables.append(mini_table)

    return flowables


def build_sector_heatmap_table(ranked):
    """Item 8: compact ranked-bar/heatmap list of all sectors by %
    change, shown at the start of the Sector Analysis section before
    the individual per-sector pages."""
    rows = [["Sector", "% Change"]]
    for sector, pct in ranked:
        rows.append([clean_index_title(sector), f"{pct:+.2f}%"])

    table = Table(rows, colWidths=[128 * mm, 42 * mm], repeatRows=1)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#16324F")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D8E0E8")),
        ("ALIGN", (1, 1), (1, -1), "RIGHT"),
        ("TOPPADDING", (0, 0), (-1, -1), 5.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5.5),
    ]

    max_abs = max((abs(pct) for _, pct in ranked), default=0) or 1.0
    for row_index, (_, pct) in enumerate(ranked, start=1):
        intensity = min(abs(pct) / max_abs, 1.0)
        if pct > 0:
            bg = colors.Color(0.85 - 0.30 * intensity, 0.94 - 0.10 * intensity, 0.85 - 0.30 * intensity)
            text_color = colors.HexColor("#198754")
        elif pct < 0:
            bg = colors.Color(0.97 - 0.10 * intensity, 0.85 - 0.30 * intensity, 0.85 - 0.30 * intensity)
            text_color = colors.HexColor("#C0392B")
        else:
            bg = colors.HexColor("#F1F3F5")
            text_color = colors.HexColor("#667085")
        style.append(("BACKGROUND", (0, row_index), (-1, row_index), bg))
        style.append(("TEXTCOLOR", (1, row_index), (1, row_index), text_color))
        style.append(("FONTNAME", (1, row_index), (1, row_index), "Helvetica-Bold"))

    table.setStyle(TableStyle(style))
    return table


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

    # Sector names in sector_data.csv often already end in "Index" or
    # "SubIndex" (e.g. "Development_Bank_Index"); strip that before
    # appending our own " — Recent Trading Sessions" suffix so titles
    # don't double up (e.g. "Development Bank Index Index").
    sector_display_name = clean_index_title(sector)

    render_trend_chart(
        dates,
        close_values,
        pct_values,
        title=f"{sector_display_name} Index — Recent Trading Sessions",
        ylabel="Index",
        chart_path=chart_path,
    )

    # Item 13: replace the redundant italic caption ("Recent sector
    # performance" just restates the heading above it) with a quick
    # advancers/decliners breadth stat for this sector's constituent
    # stocks on the latest available trading date, when available.
    breadth_caption = "Recent sector performance"
    if stock_df is not None and latest_stock_date is not None:
        stock_sector_series = stock_df["sector"].astype(str).str.strip()
        matched_label = match_sector_name(
            str(sector).strip(), stock_sector_series.unique().tolist()
        )
        if matched_label is not None:
            day_df = stock_df[
                stock_sector_series.eq(matched_label)
                & (stock_df["Date"].dt.normalize() == pd.Timestamp(latest_stock_date).normalize())
            ]
            if not day_df.empty:
                advancers = int((day_df["Pct Change"] > 0).sum())
                decliners = int((day_df["Pct Change"] < 0).sum())
                breadth_caption = f"{advancers} advancers · {decliners} decliners"

    flowables = [
        Paragraph(
            f"{sector.replace('_', ' ')} — Sector Analysis",
            section_style,
        ),
        Paragraph(
            breadth_caption,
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
            create_sector_stock_snapshot_section(
                stock_df,
                sector,
                latest_stock_date,
            )
        )

    return flowables


# ============================================================
# STOCK-LEVEL MARKET BREADTH
# ------------------------------------------------------------
# Advancers / decliners / unchanged counts among the individual
# stocks on the latest trading date — distinct from the sector-index
# breadth on page 1 (which counts how many of the 13 sector indices
# rose/fell). Shown as a stat card directly above every Top Gainers &
# Losers section, market-wide and per sector, with the leading
# advancing/declining script (symbol) called out in each chip. A
# styled "no data" card (same footprint) is used instead when a
# sector has no matching stock-level rows, so every sector page keeps
# the same look rather than only some sectors showing a card.
# ============================================================
def compute_stock_breadth(day_df, pct_col="Pct Change", symbol_col="Symbol"):
    """Advancing / declining / unchanged stock counts for one
    trading day's stock-level rows, plus the top-moving script (symbol)
    on each side."""
    df = day_df.copy()
    df[pct_col] = pd.to_numeric(df[pct_col], errors="coerce")
    df = df.dropna(subset=[pct_col])

    gainers = df[df[pct_col] > 0]
    losers = df[df[pct_col] < 0]
    unchanged = df[df[pct_col] == 0]

    top_advancer = None
    if not gainers.empty and symbol_col in gainers.columns:
        row = gainers.loc[gainers[pct_col].idxmax()]
        top_advancer = (str(row[symbol_col]), float(row[pct_col]))

    top_decliner = None
    if not losers.empty and symbol_col in losers.columns:
        row = losers.loc[losers[pct_col].idxmin()]
        top_decliner = (str(row[symbol_col]), float(row[pct_col]))

    return {
        "advancers": len(gainers),
        "decliners": len(losers),
        "unchanged": len(unchanged),
        "total": len(df),
        "top_advancer": top_advancer,
        "top_decliner": top_decliner,
    }


def _breadth_chip(label, value, color_hex, sub=None):
    """One colored stat chip (Advancing/Declining/Unchanged), styled
    like the page-1 sector-breadth KPI cards but compact enough to
    repeat above every Top Gainers & Losers section. `sub` is an
    optional script-reader line (e.g. 'Top: SYMBOL +4.32%')."""
    content = [
        Paragraph(label.upper(), ParagraphStyle(
            "ChipLabel", parent=small_style, fontSize=6.8,
            textColor=colors.HexColor("#667085"),
        )),
        Spacer(1, 1),
        Paragraph(str(value), ParagraphStyle(
            "ChipValue",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=15,
            textColor=colors.HexColor(color_hex),
        )),
        Spacer(1, 2),
        Paragraph(sub if sub else "&nbsp;", ParagraphStyle(
            "ChipSub", parent=small_style, fontSize=6.6,
            fontName="Helvetica-Bold",
            textColor=colors.HexColor("#475467"),
        )),
    ]
    chip = Table([[content]], colWidths=[42 * mm], rowHeights=[19.5 * mm])
    chip.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F5F8FB")),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#D8E0E8")),
        ("LINEBEFORE", (0, 0), (0, -1), 2.4, colors.HexColor(color_hex)),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    return chip


def build_stock_breadth_card(breadth):
    """Three-chip market-breadth card (Advancing/Declining/Unchanged
    stocks), styled like the page-1 sector-breadth cards, with the
    leading script (symbol) called out on the Advancing/Declining
    chips and the total-traded count called out on the Unchanged
    chip — everything self-contained inside the boxes."""
    adv_sub = None
    if breadth["top_advancer"]:
        sym, pct = breadth["top_advancer"]
        adv_sub = f"Top: {sym} {pct:+.2f}%"

    dec_sub = None
    if breadth["top_decliner"]:
        sym, pct = breadth["top_decliner"]
        dec_sub = f"Top: {sym} {pct:+.2f}%"

    unch_sub = f"Total: {breadth['total']} traded"

    row = Table(
        [[
            _breadth_chip("Advancing", breadth["advancers"], "#198754", sub=adv_sub),
            _breadth_chip("Declining", breadth["decliners"], "#C0392B", sub=dec_sub),
            _breadth_chip("Unchanged", breadth["unchanged"], "#667085", sub=unch_sub),
        ]],
        colWidths=[42.5 * mm] * 3,
    )
    row.setStyle(TableStyle([
        ("LEFTPADDING", (0, 0), (-1, -1), 2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    return [row]


def build_no_data_breadth_card(
    message="No stock-level data available for this sector on the latest trading date.",
):
    """Same width/height footprint as build_stock_breadth_card, shown
    instead of it when a sector has no matching stock-level rows for
    the latest date — so every sector page keeps the same 'pro' look
    rather than the breadth card only appearing on some sectors."""
    content = [Paragraph(message, ParagraphStyle(
        "NoDataChip", parent=small_style, fontSize=8.5,
        fontName="Helvetica-Oblique",
        textColor=colors.HexColor("#98A2B3"),
        alignment=TA_CENTER,
    ))]
    chip = Table([[content]], colWidths=[42.5 * 3 * mm], rowHeights=[19.5 * mm])
    chip.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F5F8FB")),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#D8E0E8")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    return [chip]


# ============================================================
# TOP GAINERS / LOSERS — PDF TABLE FUNCTIONS
# ------------------------------------------------------------
# Column handling fix:
# The previous version dropped LTP, VWAP, Trans., Range %, and
# 52 Weeks High/Low at load time -- before any of the report's
# analytical sections could use them. Nothing downstream ever
# referenced those columns after the drop, so this was silent data
# loss. Only genuinely low-value columns are dropped now (S.No,
# Conf. -- confirmed to be an unrelated confidence score, Close -
# LTP / Close - LTP %, 120/180 Days, Range, a stray lowercase
# "date" duplicate). LTP/VWAP/Trans./Range %/52-week fields are
# kept in the working DataFrame; whether they're *displayed* is a
# per-table decision made in the table-building functions below,
# not at load time.
#
# Volume Ratio fix:
# Volume Ratio (today's volume vs. a 20-day average) needs more
# than the 7-day display window to mean anything. This version
# computes the rolling 20-day average volume per symbol from the
# FULL historic file first, and only trims to the display window
# afterward -- so it's a genuine 20-session average, not an
# artifact of whatever window the report happens to display.
# ============================================================

_STOCK_COLUMNS_TO_DROP = [
    "S.No", "Conf.", "Close - LTP", "Close - LTP %",
    "Range", "120 Days", "180 Days", "date",
]


def _compute_stock_derived_metrics(stock_df):
    """Add LTP vs VWAP %, Volume Ratio (20-day), 52W Position %, and
    a non-advisory Activity Signal to the full (untrimmed) stock
    history. Must run before the frame is trimmed to the display
    window so Volume Ratio has real history to average over."""
    df = stock_df.sort_values(["Symbol", "Date"]).copy()

    ltp = pd.to_numeric(df.get("LTP"), errors="coerce")
    vwap = pd.to_numeric(df.get("VWAP"), errors="coerce")
    vol = pd.to_numeric(df.get("Vol"), errors="coerce")
    wk_high = pd.to_numeric(df.get("52 Weeks High"), errors="coerce")
    wk_low = pd.to_numeric(df.get("52 Weeks Low"), errors="coerce")

    # LTP vs VWAP % -- guard against zero/NaN VWAP.
    df["LTP_vs_VWAP_Pct"] = np.where(
        vwap.notna() & (vwap != 0) & ltp.notna(),
        (ltp - vwap) / vwap * 100,
        np.nan,
    )

    # 20-day average volume per symbol, computed on full history so
    # it's a genuine trailing 20-session window, not an artifact of
    # whatever display window the caller later trims to.
    if "Vol" in df.columns:
        df["Avg_Volume_20D"] = (
            pd.to_numeric(df["Vol"], errors="coerce")
            .groupby(df["Symbol"])
            .transform(lambda s: s.rolling(20, min_periods=5).mean())
        )
        df["Volume_Ratio"] = np.where(
            df["Avg_Volume_20D"].notna() & (df["Avg_Volume_20D"] != 0) & vol.notna(),
            vol / df["Avg_Volume_20D"],
            np.nan,
        )
    else:
        df["Avg_Volume_20D"] = np.nan
        df["Volume_Ratio"] = np.nan

    # 52W Position % -- guard against a zero/NaN 52-week range.
    wk_range = wk_high - wk_low
    df["Week52_Position_Pct"] = np.where(
        wk_high.notna() & wk_low.notna() & (wk_range != 0) & ltp.notna(),
        (ltp - wk_low) / wk_range * 100,
        np.nan,
    )

    # Distance from 52W High/Low % -- how far the current price sits
    # below the 52-week high, and above the 52-week low. Used directly
    # (as raw %, folded with the actual price) in the dedicated
    # 52-Week Distance Analysis section and shown as raw price levels
    # in the sector Top Movers table.
    df["Distance_From_High_Pct"] = np.where(
        wk_high.notna() & (wk_high != 0) & ltp.notna(),
        (wk_high - ltp) / wk_high * 100,
        np.nan,
    )
    df["Distance_From_Low_Pct"] = np.where(
        wk_low.notna() & (wk_low != 0) & ltp.notna(),
        (ltp - wk_low) / wk_low * 100,
        np.nan,
    )

    def _position_label(row):
        pos = row["Week52_Position_Pct"]
        if pd.isna(pos):
            return "—"
        if pos >= 80:
            dist = row["Distance_From_High_Pct"]
            return f"Near High (-{dist:.0f}%)" if pd.notna(dist) else "Near High"
        if pos <= 20:
            dist = row["Distance_From_Low_Pct"]
            return f"Near Low (+{dist:.0f}%)" if pd.notna(dist) else "Near Low"
        return f"Mid ({pos:.0f}%)"

    df["Week52_Position_Label"] = df.apply(_position_label, axis=1)

    # Simple rule-based Activity Signal. Analytical labels only --
    # never "Buy"/"Sell", per the report's guidance.
    pct_change = pd.to_numeric(df.get("Diff %"), errors="coerce")
    signal_input = pd.DataFrame({
        "_pct": pct_change,
        "Volume_Ratio": df["Volume_Ratio"],
        "Week52_Position_Pct": df["Week52_Position_Pct"],
    })

    def _signal(row):
        pct = row["_pct"]
        vr = row["Volume_Ratio"]
        wk_pos = row["Week52_Position_Pct"]
        if pd.notna(wk_pos) and wk_pos >= 95:
            return "Near 52W High"
        if pd.notna(wk_pos) and wk_pos <= 5:
            return "Near 52W Low"
        if pd.notna(vr) and vr >= 2.0:
            return "High Volume"
        if pd.notna(pct) and pct >= 4:
            return "Strong Up"
        if pd.notna(pct) and pct <= -4:
            return "Strong Down"
        if pd.notna(pct) and pct > 0:
            return "Up"
        if pd.notna(pct) and pct < 0:
            return "Down"
        return "Neutral"

    df["Activity_Signal"] = signal_input.apply(_signal, axis=1)

    return df


def load_top_gainer_loser_data():
    """Load and prepare stock-level data for the Top Gainers/Losers,
    Top Volume, Top Turnover, and stock-breadth sections."""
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

    stock_df = stock_df.drop(columns=_STOCK_COLUMNS_TO_DROP, errors="ignore")

    # Derived metrics need real trailing volume/52-week history, so
    # they're computed on the FULL loaded history before the frame
    # is trimmed to the display window below.
    stock_df = _compute_stock_derived_metrics(stock_df)

    latest_7_dates = (
        stock_df["Date"]
        .dt.normalize()
        .drop_duplicates()
        .nlargest(7)
    )

    filtered_stock_df = stock_df[
        stock_df["Date"].dt.normalize().isin(latest_7_dates)
    ].copy()

    filtered_stock_df = filtered_stock_df.sort_values(
        by="Date",
        ascending=False,
    )

    # Same calculation as top_least.py.
    filtered_stock_df["Pct Change"] = filtered_stock_df["Diff %"]

    latest_dates = sorted(filtered_stock_df["Date"].unique())[-TOP_ANALYSIS_DATES:]

    return filtered_stock_df, latest_dates


def _pct_color(value):
    """Green/red/grey text color for a % change value."""
    if value is None or pd.isna(value):
        return colors.HexColor("#98A2B3")
    return colors.HexColor("#198754") if float(value) >= 0 else colors.HexColor("#C0392B")


def _turnover_heat_color(value, min_val, max_val):
    """Pale-to-strong green background scaled by where `value` sits
    between min_val and max_val -- the highest turnover in the table
    gets the deepest green, the lowest gets the palest, everything
    else is interpolated in between. Text stays black/legible across
    the whole range since the top end stops short of a very dark
    green."""
    if max_val <= min_val:
        frac = 1.0
    else:
        frac = (float(value) - min_val) / (max_val - min_val)
    frac = max(0.0, min(1.0, frac))
    low = colors.HexColor("#EAF7EE")   # palest green (lowest turnover)
    high = colors.HexColor("#4CAF50")  # strongest green (highest turnover)
    return colors.Color(
        low.red + (high.red - low.red) * frac,
        low.green + (high.green - low.green) * frac,
        low.blue + (high.blue - low.blue) * frac,
    )


def _build_gainer_loser_table(stock_df, latest_dates):
    """
    Build the combined Top Gainers | Top Losers table, ranked by %
    Change (Sections 2+3 of the spec, shown as one compact two-panel
    table rather than two separate full-width tables -- this stays
    directional by design since gainers/losers is inherently a split
    concept, unlike Volume/Turnover below).

    Each side shows Symbol, LTP, and % Change so a reader has price
    context alongside the move, not just a bare symbol + number.
    """
    tables = []

    for current_date in latest_dates:
        date_df = stock_df[stock_df["Date"] == current_date].copy()

        gainers = date_df[date_df["Pct Change"] > 0].copy()
        losers = date_df[date_df["Pct Change"] < 0].copy()

        top_gainers = gainers.sort_values("Pct Change", ascending=False).head(TOP_N)
        top_losers = losers.sort_values("Pct Change", ascending=True).head(TOP_N)

        max_len = max(len(top_gainers), len(top_losers))

        gainer_rows = list(zip(
            top_gainers["Symbol"].tolist(),
            top_gainers.get("LTP", pd.Series(dtype=float)).tolist() if "LTP" in top_gainers else [None] * len(top_gainers),
            top_gainers["Pct Change"].tolist(),
        ))
        loser_rows = list(zip(
            top_losers["Symbol"].tolist(),
            top_losers.get("LTP", pd.Series(dtype=float)).tolist() if "LTP" in top_losers else [None] * len(top_losers),
            top_losers["Pct Change"].tolist(),
        ))

        header_row0 = [current_date.strftime("%d %b"), "Top Gainers", "", "", "Top Losers", "", ""]
        header_row1 = ["#", "Symbol", "LTP", "% Chg.", "Symbol", "LTP", "% Chg."]
        rows = [header_row0, header_row1]

        empty_gainer_rows, empty_loser_rows = [], []

        for i in range(max_len):
            has_gainer = i < len(gainer_rows)
            has_loser = i < len(loser_rows)
            g_sym, g_ltp, g_pct = gainer_rows[i] if has_gainer else ("—", None, None)
            l_sym, l_ltp, l_pct = loser_rows[i] if has_loser else ("—", None, None)

            row_number = len(rows)
            if not has_gainer:
                empty_gainer_rows.append(row_number)
            if not has_loser:
                empty_loser_rows.append(row_number)

            rows.append([
                str(i + 1),
                g_sym,
                f"{float(g_ltp):,.2f}" if pd.notna(g_ltp) else "—",
                f"{float(g_pct):+.2f}%" if pd.notna(g_pct) else "—",
                l_sym,
                f"{float(l_ltp):,.2f}" if pd.notna(l_ltp) else "—",
                f"{float(l_pct):+.2f}%" if pd.notna(l_pct) else "—",
            ])

        if max_len == 0:
            empty_gainer_rows.append(2)
            empty_loser_rows.append(2)
            rows.append(["—", "—", "—", "—", "—", "—", "—"])

        table = Table(
            rows,
            colWidths=[10 * mm, 26 * mm, 22 * mm, 24 * mm, 26 * mm, 22 * mm, 24 * mm],
            repeatRows=2,
        )

        table_style = [
            ("SPAN", (0, 0), (0, 1)),
            ("SPAN", (1, 0), (3, 0)),
            ("SPAN", (4, 0), (6, 0)),
            ("BACKGROUND", (0, 0), (0, 1), colors.HexColor("#16324F")),
            ("BACKGROUND", (1, 0), (3, 0), colors.HexColor("#198754")),
            ("BACKGROUND", (4, 0), (6, 0), colors.HexColor("#C0392B")),
            ("BACKGROUND", (1, 1), (3, 1), colors.HexColor("#EAF6EF")),
            ("BACKGROUND", (4, 1), (6, 1), colors.HexColor("#FBEDEA")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("TEXTCOLOR", (0, 1), (-1, 1), colors.HexColor("#16324F")),
            ("FONTNAME", (0, 0), (-1, 1), "Helvetica-Bold"),
            ("ALIGN", (0, 0), (-1, 1), "CENTER"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.5),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D8E0E8")),
            ("ALIGN", (0, 2), (0, -1), "CENTER"),
            ("ALIGN", (2, 2), (3, -1), "RIGHT"),
            ("ALIGN", (5, 2), (6, -1), "RIGHT"),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("ROWBACKGROUNDS", (0, 2), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ]

        empty_gainer_set, empty_loser_set = set(empty_gainer_rows), set(empty_loser_rows)
        grey = colors.HexColor("#98A2B3")

        for row_index in range(2, len(rows)):
            if row_index in empty_gainer_set:
                table_style += [
                    ("TEXTCOLOR", (1, row_index), (3, row_index), grey),
                    ("FONTNAME", (1, row_index), (3, row_index), "Helvetica-Oblique"),
                ]
            else:
                table_style += [
                    ("TEXTCOLOR", (3, row_index), (3, row_index), colors.HexColor("#198754")),
                    ("FONTNAME", (3, row_index), (3, row_index), "Helvetica-Bold"),
                ]

            if row_index in empty_loser_set:
                table_style += [
                    ("TEXTCOLOR", (4, row_index), (6, row_index), grey),
                    ("FONTNAME", (4, row_index), (6, row_index), "Helvetica-Oblique"),
                ]
            else:
                table_style += [
                    ("TEXTCOLOR", (6, row_index), (6, row_index), colors.HexColor("#C0392B")),
                    ("FONTNAME", (6, row_index), (6, row_index), "Helvetica-Bold"),
                ]

        table.setStyle(TableStyle(table_style))

        note = None
        if len(gainer_rows) == 0 and len(loser_rows) > 0:
            note = "No advancing stocks today."
        elif len(loser_rows) == 0 and len(gainer_rows) > 0:
            note = "No declining stocks today."
        elif len(gainer_rows) == 0 and len(loser_rows) == 0:
            note = "No advancing or declining stocks today."

        tables.append((table, note))

    return tables


# Column configs for the single full-width Top Volume / Top Turnover
# tables. Each entry: (header, cell-formatter). "value" is always the
# ranking metric itself (Volume or Turnover); the other columns give
# context (price move, price level, transaction count) without
# excluding non-mover stocks the way the old gainer/loser-only split
# used to (see fix note on _build_top_ranked_table below).
_RANKED_TABLE_COLUMNS = {
    "volume": {
        "sort_col": "Vol",
        "ascending": False,
        "heading_value": "Volume",
        "columns": [
            ("Symbol", "Symbol", lambda v: str(v)),
            ("Volume", "Vol", lambda v: f"{float(v):,.0f}" if pd.notna(v) else "—"),
            ("% Chg.", "Pct Change", lambda v: f"{float(v):+.2f}%" if pd.notna(v) else "—"),
            ("LTP", "LTP", lambda v: f"{float(v):,.2f}" if pd.notna(v) else "—"),
            ("Turnover", "Turnover", lambda v: format_sector_turnover(v)),
            ("Trans.", "Trans.", lambda v: f"{int(v):,}" if pd.notna(v) else "—"),
        ],
        "widths": [10, 24, 30, 24, 24, 30, 26],
    },
    "turnover": {
        "sort_col": "Turnover",
        "ascending": False,
        "heading_value": "Turnover",
        "columns": [
            ("Symbol", "Symbol", lambda v: str(v)),
            ("Turnover", "Turnover", lambda v: format_sector_turnover(v)),
            ("% Chg.", "Pct Change", lambda v: f"{float(v):+.2f}%" if pd.notna(v) else "—"),
            ("Volume", "Vol", lambda v: f"{float(v):,.0f}" if pd.notna(v) else "—"),
            ("Trans.", "Trans.", lambda v: f"{int(v):,}" if pd.notna(v) else "—"),
        ],
        "widths": [10, 24, 34, 24, 34, 30],
    },
}


def _build_top_ranked_table(stock_df, latest_dates, metric):
    """
    Build a single full-width Top-N table ranked by Volume or
    Turnover across ALL traded stocks for the date (Sections 4/5 of
    the spec).

    Bug fix: the previous version reused the pct-change gainer/loser
    split for these tables, ranking Volume/Turnover only WITHIN the
    gainers subset and WITHIN the losers subset separately. That
    silently excluded any flat/unchanged stock from ever appearing in
    a Top Volume or Top Turnover table, even if it was the single
    highest-volume stock traded that day. This version ranks across
    every traded stock, direction included via a colored % Chg.
    column, so it can't miss the actual top mover on that metric.
    """
    config = _RANKED_TABLE_COLUMNS[metric]
    tables = []

    for current_date in latest_dates:
        date_df = stock_df[stock_df["Date"] == current_date].copy()
        date_df[config["sort_col"]] = pd.to_numeric(date_df[config["sort_col"]], errors="coerce")
        top_df = date_df.dropna(subset=[config["sort_col"]]).sort_values(
            config["sort_col"], ascending=config["ascending"]
        ).head(TOP_N)

        header = ["#"] + [h for h, _, _ in config["columns"]]
        rows = [header]
        pct_col_index = next(
            (i + 1 for i, (h, src, _) in enumerate(config["columns"]) if src == "Pct Change"),
            None,
        )

        pct_values = []
        for rank, (_, row) in enumerate(top_df.iterrows(), start=1):
            cells = [str(rank)]
            for _, src_col, fmt in config["columns"]:
                cells.append(fmt(row.get(src_col)))
            rows.append(cells)
            pct_values.append(row.get("Pct Change"))

        if len(rows) == 1:
            rows.append(["—"] + ["—"] * len(config["columns"]))
            pct_values.append(None)

        col_widths = [w * mm for w in config["widths"]]
        table = Table(rows, colWidths=col_widths, repeatRows=1)

        table_style = [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#16324F")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.5),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D8E0E8")),
            ("ALIGN", (0, 0), (0, -1), "CENTER"),
            ("ALIGN", (2, 1), (-1, -1), "RIGHT"),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ]

        if pct_col_index is not None:
            for row_index, pct_val in enumerate(pct_values, start=1):
                table_style.append((
                    "TEXTCOLOR", (pct_col_index, row_index), (pct_col_index, row_index),
                    _pct_color(pct_val),
                ))
                table_style.append((
                    "FONTNAME", (pct_col_index, row_index), (pct_col_index, row_index),
                    "Helvetica-Bold",
                ))

        table.setStyle(TableStyle(table_style))

        note = None
        if len(rows) == 2 and rows[1][1] == "—":
            note = f"No stock-level {config['heading_value'].lower()} data for this date."

        tables.append((table, note))

    return tables


def build_stock_observations(stock_df, latest_dates):
    """
    Data-driven, factual bullets for the latest trading date, drawn
    from historic_stock_data.csv's derived metrics (Volume Ratio,
    52W Position %). Market-wide only -- not repeated per sector, to
    avoid bloating all 13 sector pages with the same kind of note.
    Purely descriptive; no investment advice.
    """
    if not latest_dates:
        return []

    latest_day_df = stock_df[stock_df["Date"] == latest_dates[-1]].copy()
    if latest_day_df.empty:
        return []

    bullets = []

    vol_df = latest_day_df.dropna(subset=["Vol"])
    if not vol_df.empty:
        top_vol = vol_df.loc[pd.to_numeric(vol_df["Vol"], errors="coerce").idxmax()]
        bullets.append(
            f"The highest-volume stock was {top_vol['Symbol']} with "
            f"{float(top_vol['Vol']):,.0f} shares traded."
        )

    turnover_df = latest_day_df.dropna(subset=["Turnover"])
    if not turnover_df.empty:
        top_turnover = turnover_df.loc[pd.to_numeric(turnover_df["Turnover"], errors="coerce").idxmax()]
        bullets.append(
            f"The highest-turnover stock was {top_turnover['Symbol']} at "
            f"{format_sector_turnover(top_turnover['Turnover'])}."
        )

    if "Volume_Ratio" in latest_day_df.columns:
        unusual = latest_day_df[pd.to_numeric(latest_day_df["Volume_Ratio"], errors="coerce") >= 2.0]
        if not unusual.empty:
            symbols = ", ".join(sorted(unusual["Symbol"].astype(str).unique())[:8])
            more = "" if len(unusual["Symbol"].unique()) <= 8 else ", among others"
            bullets.append(
                f"Unusually high volume (2x+ the 20-day average) was observed in "
                f"{symbols}{more}."
            )

    # Near-52-week-high/low stocks are NOT repeated here as a bullet
    # list -- they get their own dedicated, compact "52-Week Distance
    # Analysis" section (build_52week_distance_section) right after
    # this Key Observations block, so the same information isn't
    # shown twice in two different formats.

    return bullets


def build_52week_distance_section(stock_df, latest_dates):
    """
    Compact, market-wide-only analytical section (Sections 1-2 of the
    52-week request): two short side-by-side watchlists -- stocks
    nearest their 52-week high, and stocks nearest their 52-week low
    -- using Distance from 52W High/Low % to rank them.

    This is deliberately the ONE place in the report that surfaces
    raw 52-week distance figures as a standalone %; the sector-level
    Top Movers table instead shows the actual 52W High/Low price
    directly, without a separate distance figure.
    """
    if not latest_dates:
        return []

    latest_day_df = stock_df[stock_df["Date"] == latest_dates[-1]].copy()
    if latest_day_df.empty:
        return []

    def _watchlist(df, distance_col, ascending, label, price_col, gap_sign):
        sub = df.dropna(subset=[distance_col]).copy()
        sub[distance_col] = pd.to_numeric(sub[distance_col], errors="coerce")
        sub = sub.sort_values(distance_col, ascending=ascending).head(WEEK52_WATCHLIST_N)
        rows = [["Symbol", "LTP", label, "% Chg."]]
        pct_rows = []
        for _, r in sub.iterrows():
            ltp_val = r.get("LTP")
            pct_val = r.get("Pct Change")
            price_val = pd.to_numeric(r.get(price_col), errors="coerce")
            dist_val = r[distance_col]
            price_cell = (
                f"{price_val:,.2f} ({gap_sign}{dist_val:.1f}%)"
                if pd.notna(price_val) and pd.notna(dist_val) else "—"
            )
            rows.append([
                str(r["Symbol"]),
                f"{float(ltp_val):,.2f}" if pd.notna(ltp_val) else "—",
                price_cell,
                f"{float(pct_val):+.2f}%" if pd.notna(pct_val) else "—",
            ])
            pct_rows.append(pct_val)
        if len(rows) == 1:
            rows.append(["—", "—", "—", "—"])
            pct_rows.append(None)
        return rows, pct_rows

    # The price cell folds the actual 52-week high/low level in with
    # the gap (e.g. "1,245.00 (-3.2%)") so the table shows what the
    # 52-week price actually is, not just a bare distance percentage.
    high_rows, high_pcts = _watchlist(
        latest_day_df, "Distance_From_High_Pct", ascending=True,
        label="52W High (Gap)", price_col="52 Weeks High", gap_sign="-",
    )
    low_rows, low_pcts = _watchlist(
        latest_day_df, "Distance_From_Low_Pct", ascending=True,
        label="52W Low (Gap)", price_col="52 Weeks Low", gap_sign="+",
    )

    def _mini_table(rows, pct_rows, header_bg):
        widths = [20 * mm, 18 * mm, 30 * mm, 18 * mm]
        table = Table(rows, colWidths=widths, repeatRows=1)
        style = [
            ("BACKGROUND", (0, 0), (-1, 0), header_bg),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.5),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D8E0E8")),
            ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ]
        for row_index, pct_val in enumerate(pct_rows, start=1):
            style.append(("TEXTCOLOR", (3, row_index), (3, row_index), _pct_color(pct_val)))
            style.append(("FONTNAME", (3, row_index), (3, row_index), "Helvetica-Bold"))
        table.setStyle(TableStyle(style))
        return table

    high_table = _mini_table(high_rows, high_pcts, colors.HexColor("#16324F"))
    low_table = _mini_table(low_rows, low_pcts, colors.HexColor("#16324F"))

    combined = Table(
        [[
            Table(
                [[Paragraph("Nearing 52-Week High", section_style)], [Spacer(1, 3)], [high_table]],
                colWidths=[88 * mm],
            ),
            Table(
                [[Paragraph("Nearing 52-Week Low", section_style)], [Spacer(1, 3)], [low_table]],
                colWidths=[88 * mm],
            ),
        ]],
        colWidths=[90 * mm, 90 * mm],
    )
    combined.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))

    return [
        KeepTogether([
            Paragraph("52-Week Distance Analysis", section_style),
            Paragraph(
                "Stocks closest to their 52-week high and low on the latest trading "
                "date, with the actual 52-week price shown alongside the gap.",
                small_style,
            ),
            Spacer(1, 5),
            combined,
        ])
    ]


def create_top_gainer_loser_section(stock_df, latest_dates):
    """Create PDF flowables for the three top gainer/loser tables."""
    flowables = [
        Paragraph("Top Gainers & Losers", section_style),
        Paragraph(
            "Top 10 gaining and losing stocks for the latest available trading date",
            small_style,
        ),
        Spacer(1, 5),
    ]

    # Market breadth for the latest trading date, shown just above the
    # gainer/loser tables.
    latest_day_df = stock_df[stock_df["Date"] == latest_dates[-1]]
    flowables.extend(build_stock_breadth_card(compute_stock_breadth(latest_day_df)))
    flowables.append(Spacer(1, 6))

    flowables.append(Paragraph("Top Gainers & Losers (% Change)", section_style))
    for i, (gl_table, note) in enumerate(_build_gainer_loser_table(stock_df, latest_dates)):
        flowables.append(gl_table)
        if note:
            flowables.append(Spacer(1, 2))
            flowables.append(Paragraph(note, empty_note_style))
        flowables.append(Spacer(1, 5))
    flowables.append(Spacer(1, 3))

    for metric, heading in [("volume", "Top Volume"), ("turnover", "Top Turnover")]:
        flowables.append(Paragraph(heading, section_style))
        for i, (ranked_table, note) in enumerate(_build_top_ranked_table(stock_df, latest_dates, metric)):
            flowables.append(ranked_table)
            if note:
                flowables.append(Spacer(1, 2))
                flowables.append(Paragraph(note, empty_note_style))
            flowables.append(Spacer(1, 5))
        flowables.append(Spacer(1, 3))

    flowables.extend(build_52week_distance_section(stock_df, latest_dates))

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


def create_sector_stock_snapshot_section(
    stock_df,
    sector,
    latest_stock_date,
):
    """
    Consolidated, single-table stock-level section for ONE sector.

    Replaces three previously-separate tables (Top Gainers & Losers,
    Top Volume, Top Turnover) that -- repeated across all 13 sectors
    -- largely showed the same handful of stocks sorted three
    different ways (confirmed by inspecting the prior report's text:
    most sectors' Volume and Turnover tables contained the exact same
    symbols as the % Change table, just re-ordered). Kept instead:

      - the stock breadth card (advancing/declining/unchanged)
      - a one-line "highest volume / highest turnover" callout, so
        that decision-useful fact survives without a full extra table
      - ONE ranked "Top Movers" table (sorted by |% Change|) with
        LTP, % Change, Volume, Turnover, and the actual 52-week
        high/low price all in the same row per stock

    Market-wide tables (create_top_gainer_loser_section) deliberately
    stay at full depth with separate Gainers/Losers, Volume, and
    Turnover tables plus the dedicated 52-Week Distance Analysis --
    that's the intended visual/structural difference between
    market-wide and per-sector depth.
    """
    sector_name = str(sector).strip()

    # Sector-name resolution between sector_data.csv's underscore-
    # joined column names and historic_stock_data.csv's free-text
    # "sector" column -- unchanged from the existing matcher.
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
            f"{sector_name.replace('_', ' ')} — Stock Snapshot",
            section_style,
        ),
        Paragraph(
            f"Latest available trading date: "
            f"{pd.Timestamp(latest_stock_date):%d %b %Y}",
            small_style,
        ),
        Spacer(1, 4),
    ]

    if sector_latest_df.empty:
        flowables.extend(build_no_data_breadth_card())
        return flowables

    flowables.extend(build_stock_breadth_card(compute_stock_breadth(sector_latest_df)))
    flowables.append(Spacer(1, 5))

    # One-line volume/turnover leaders -- preserves the "who traded
    # most / whose turnover was highest" answer that the old separate
    # Top Volume and Top Turnover tables gave, without a full table
    # each. Computed from ALL of this sector's stocks for the day,
    # not just the Top Movers subset below.
    leader_bits = []
    vol_df = sector_latest_df.dropna(subset=["Vol"]) if "Vol" in sector_latest_df else pd.DataFrame()
    turnover_df = sector_latest_df.dropna(subset=["Turnover"]) if "Turnover" in sector_latest_df else pd.DataFrame()
    if not vol_df.empty:
        top_vol = vol_df.loc[pd.to_numeric(vol_df["Vol"], errors="coerce").idxmax()]
        leader_bits.append(
            f"Highest volume: <b>{top_vol['Symbol']}</b> ({float(top_vol['Vol']):,.0f} shares)"
        )
    if not turnover_df.empty:
        top_turn = turnover_df.loc[pd.to_numeric(turnover_df["Turnover"], errors="coerce").idxmax()]
        leader_bits.append(
            f"Highest turnover: <b>{top_turn['Symbol']}</b> "
            f"({format_sector_turnover(top_turn['Turnover'])})"
        )
    if leader_bits:
        flowables.append(Paragraph(" &nbsp;·&nbsp; ".join(leader_bits), small_style))
        flowables.append(Spacer(1, 6))

    flowables.append(Paragraph("Top Movers", section_style))

    movers_df = sector_latest_df.copy()
    movers_df["Pct Change"] = pd.to_numeric(movers_df["Pct Change"], errors="coerce")
    movers_df = movers_df.dropna(subset=["Pct Change"])
    movers_df["_abs_pct"] = movers_df["Pct Change"].abs()
    movers_df = movers_df.sort_values("_abs_pct", ascending=False).head(SECTOR_TOP_N)

    if movers_df.empty:
        flowables.append(Paragraph(
            "No stock-level price-move data available for this sector today.",
            empty_note_style,
        ))
        return flowables

    header = ["#", "Symbol", "LTP", "% Chg.", "Volume", "Turnover", "52W High", "52W Low"]
    rows = [header]
    pct_values = []
    turnover_values = []
    for rank, (_, row) in enumerate(movers_df.iterrows(), start=1):
        ltp_val = row.get("LTP")
        vol_val = row.get("Vol")
        turnover_val = pd.to_numeric(row.get("Turnover"), errors="coerce")
        wk_high = pd.to_numeric(row.get("52 Weeks High"), errors="coerce")
        wk_low = pd.to_numeric(row.get("52 Weeks Low"), errors="coerce")
        rows.append([
            str(rank),
            str(row["Symbol"]),
            f"{float(ltp_val):,.2f}" if pd.notna(ltp_val) else "—",
            f"{float(row['Pct Change']):+.2f}%",
            f"{float(vol_val):,.0f}" if pd.notna(vol_val) else "—",
            format_sector_turnover(row.get("Turnover")),
            f"{wk_high:,.2f}" if pd.notna(wk_high) else "—",
            f"{wk_low:,.2f}" if pd.notna(wk_low) else "—",
        ])
        pct_values.append(row["Pct Change"])
        turnover_values.append(turnover_val)

    col_widths = [8 * mm, 20 * mm, 20 * mm, 18 * mm, 22 * mm, 24 * mm, 20 * mm, 20 * mm]
    table = Table(rows, colWidths=col_widths, repeatRows=1)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#16324F")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D8E0E8")),
        ("ALIGN", (0, 0), (0, -1), "CENTER"),
        ("ALIGN", (2, 1), (-1, -1), "RIGHT"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
    ]
    for row_index, pct_val in enumerate(pct_values, start=1):
        style.append(("TEXTCOLOR", (3, row_index), (3, row_index), _pct_color(pct_val)))
        style.append(("FONTNAME", (3, row_index), (3, row_index), "Helvetica-Bold"))

    # Turnover column (index 5): shade each cell green, scaled by that
    # stock's turnover relative to the others in THIS table -- highest
    # turnover gets the deepest green, lowest gets the palest, so size
    # is readable at a glance without covering up the printed figure.
    valid_turnovers = [v for v in turnover_values if pd.notna(v)]
    if valid_turnovers:
        t_min, t_max = min(valid_turnovers), max(valid_turnovers)
        for row_index, t_val in enumerate(turnover_values, start=1):
            if pd.notna(t_val):
                style.append((
                    "BACKGROUND", (5, row_index), (5, row_index),
                    _turnover_heat_color(t_val, t_min, t_max),
                ))

    table.setStyle(TableStyle(style))
    flowables.append(table)

    return flowables


# ============================================================
# 5. Build report
# ============================================================
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load sector data early (before the story is built) so the page-1
# market-breadth summary (item 7) and the sector heatmap (item 8) can
# both draw on it.
sector_data, sector_names = load_sector_analysis_data()
sector_breadth = compute_sector_breadth(sector_data, sector_names)


class ReportDocTemplate(SimpleDocTemplate):
    """SimpleDocTemplate subclass that records a table-of-contents
    entry (with page number) every time a per-sector heading is drawn,
    so the TOC (item 9) can be resolved via multiBuild's repeated
    passes.

    Each entry is also bound to a PDF bookmark (canvas.bookmarkPage)
    keyed to the sector, and that key is passed as the 4th element of
    the TOCEntry tuple. ReportLab's TableOfContents renders that key
    as an internal `<a href="#key">` link automatically, which is
    what makes each TOC row clickable and jump straight to that
    sector's page. An outline/bookmark entry is added too, so the
    same navigation shows up in the PDF viewer's sidebar."""

    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph) and flowable.style.name == section_style.name:
            text = flowable.getPlainText()
            if text.endswith("— Sector Analysis"):
                sector_label = text.replace("— Sector Analysis", "").strip()
                key = "toc_" + re.sub(r"[^a-zA-Z0-9]+", "_", sector_label).strip("_").lower()
                self.canv.bookmarkPage(key)
                self.canv.addOutlineEntry(sector_label, key, level=0)
                self.notify("TOCEntry", (0, sector_label, self.page, key))


# Create the PDF.
doc = ReportDocTemplate(
    str(OUTPUT_PDF),
    pagesize=A4,
    rightMargin=15 * mm,
    leftMargin=15 * mm,
    topMargin=14 * mm,
    bottomMargin=17 * mm,
)

toc = TableOfContents()
toc.levelStyles = [sector_toc_style]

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

# Item 7: market breadth summary + top-3/bottom-3 sector mini-table,
# filling the unused white space below the indicators table.
story.append(Spacer(1, 10))
story.extend(build_market_breadth_flowables(sector_breadth))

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
observations += build_stock_observations(top_stock_df, top_latest_dates)

for text in observations:
    story.append(Paragraph(f"• {text}", small_style))
    story.append(Spacer(1, 3))


# ============================================================
# ADDITIONAL SECTOR ANALYSIS SECTION
# ------------------------------------------------------------
# Added from sector_analysis.ipynb.
# The existing NEPSE summary report is retained with the requested point-change correction.
# ============================================================
story.append(PageBreak())

# Table of contents, one entry per sector with its page number,
# placed directly above the Sector Analysis section so readers land
# on it right before jumping into individual sector pages.
story.append(Paragraph("Table of Contents", title_style))
story.append(Paragraph("Click any sector to jump straight to its analysis.", subtitle_style))
story.append(Spacer(1, 10))
story.append(toc)
story.append(PageBreak())

story.append(Paragraph("NEPSE Sector Analysis", title_style))
story.append(Paragraph(
    f"Individual sector performance • Latest {SECTOR_RECENT_DAYS} trading sessions",
    subtitle_style,
))
story.append(Spacer(1, 8))

# Item 8: compact ranked heatmap/bar list of every sector's latest %
# change, shown before diving into the 13 individual sector pages.
if sector_breadth["ranked"]:
    story.append(Paragraph("Sector Performance at a Glance", section_style))
    story.append(Spacer(1, 3))
    story.append(build_sector_heatmap_table(sector_breadth["ranked"]))
    story.append(Spacer(1, 6))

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

    # A gap between sectors instead of a full page break -- keeps
    # each sector visually separated without forcing a new page (and
    # the extra blank space that comes with it) every time, which
    # cuts down the report's total page count / file size.
    if sector_position < len(sector_names) - 1:
        story.append(Spacer(1, 60 * mm))


# Lay the document out exactly once, with a plain (non-buffering)
# canvas so every canvas.bookmarkPage() call in
# ReportDocTemplate.afterFlowable lands on its real, correctly
# finalized page (see stamp_page_numbers()'s docstring for why a
# second layout pass isn't used here).
doc.multiBuild(story, onFirstPage=footer, onLaterPages=footer, canvasmaker=pdfcanvas.Canvas)
total_pages = doc.page

if not OUTPUT_PDF.exists():
    raise RuntimeError(f"PDF generation finished but file was not created: {OUTPUT_PDF}")

# Stamp "Page X of Y" onto the finished PDF now that total_pages is
# known, without touching the already-decided page breaks/bookmarks.
stamp_page_numbers(OUTPUT_PDF, total_pages)

print(f"Created: {OUTPUT_PDF.resolve()}")
# ============================================================
# 6. HTML REPORT GENERATION
# ------------------------------------------------------------
# Everything below reuses the DataFrames, module-level variables and
# helper functions already computed above for the PDF (nepse, latest,
# daily_volatility, average_return, average_intraday_range,
# sector_data, sector_names, sector_breadth, top_stock_df,
# top_latest_dates, observations, money_bn, clean_index_title,
# format_sector_turnover, match_sector_name, compute_stock_breadth,
# _RANKED_TABLE_COLUMNS, TOP_N, SECTOR_TOP_N, WEEK52_WATCHLIST_N).
#
# No analytical value is recalculated here in a different way than
# the PDF above -- these functions call the exact same pandas
# filter/sort/rank operations, just returning plain Python
# dicts/lists (JSON-serializable) instead of ReportLab flowables, so
# a Top Gainer, Top Volume leader, sector ranking, etc. in the HTML
# is guaranteed to match the PDF for the same input CSVs.
# ============================================================


def _safe_num(value):
    """Convert to a plain JSON-safe float, or None for NaN/invalid."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if f != f:  # NaN check without importing math
        return None
    return f


def extract_gainers_losers(stock_df, latest_date):
    """Same ranking as _build_gainer_loser_table, as plain rows."""
    date_df = stock_df[stock_df["Date"] == latest_date].copy()
    date_df["Pct Change"] = pd.to_numeric(date_df["Pct Change"], errors="coerce")

    gainers = date_df[date_df["Pct Change"] > 0].sort_values(
        "Pct Change", ascending=False
    ).head(TOP_N)
    losers = date_df[date_df["Pct Change"] < 0].sort_values(
        "Pct Change", ascending=True
    ).head(TOP_N)

    def _row(r, rank):
        return {
            "rank": rank,
            "symbol": str(r["Symbol"]),
            "sector": str(r.get("sector", "")).strip(),
            "ltp": _safe_num(r.get("LTP")),
            "pct": _safe_num(r.get("Pct Change")),
            "volume": _safe_num(r.get("Vol")),
            "turnover": _safe_num(r.get("Turnover")),
            "trans": _safe_num(r.get("Trans.")),
        }

    gainer_rows = [_row(r, i + 1) for i, (_, r) in enumerate(gainers.iterrows())]
    loser_rows = [_row(r, i + 1) for i, (_, r) in enumerate(losers.iterrows())]
    return gainer_rows, loser_rows


def extract_top_ranked(stock_df, latest_date, metric):
    """Same ranking as _build_top_ranked_table (volume/turnover), as plain rows."""
    config = _RANKED_TABLE_COLUMNS[metric]
    date_df = stock_df[stock_df["Date"] == latest_date].copy()
    date_df[config["sort_col"]] = pd.to_numeric(date_df[config["sort_col"]], errors="coerce")
    top_df = date_df.dropna(subset=[config["sort_col"]]).sort_values(
        config["sort_col"], ascending=config["ascending"]
    ).head(TOP_N)

    rows = []
    for i, (_, r) in enumerate(top_df.iterrows()):
        rows.append({
            "rank": i + 1,
            "symbol": str(r["Symbol"]),
            "sector": str(r.get("sector", "")).strip(),
            "value": _safe_num(r.get(config["sort_col"])),
            "pct": _safe_num(r.get("Pct Change")),
            "ltp": _safe_num(r.get("LTP")),
            "volume": _safe_num(r.get("Vol")),
            "turnover": _safe_num(r.get("Turnover")),
            "trans": _safe_num(r.get("Trans.")),
        })
    return rows


def extract_week52(stock_df, latest_date):
    """Same ranking as build_52week_distance_section, as plain rows."""
    latest_day_df = stock_df[stock_df["Date"] == latest_date].copy()

    def _watchlist(distance_col, price_col):
        sub = latest_day_df.dropna(subset=[distance_col]).copy()
        sub[distance_col] = pd.to_numeric(sub[distance_col], errors="coerce")
        sub = sub.sort_values(distance_col, ascending=True).head(WEEK52_WATCHLIST_N)
        rows = []
        for _, r in sub.iterrows():
            rows.append({
                "symbol": str(r["Symbol"]),
                "sector": str(r.get("sector", "")).strip(),
                "ltp": _safe_num(r.get("LTP")),
                "pct": _safe_num(r.get("Pct Change")),
                "price": _safe_num(r.get(price_col)),
                "distance": _safe_num(r.get(distance_col)),
                "wk_high": _safe_num(r.get("52 Weeks High")),
                "wk_low": _safe_num(r.get("52 Weeks Low")),
            })
        return rows

    return {
        "high": _watchlist("Distance_From_High_Pct", "52 Weeks High"),
        "low": _watchlist("Distance_From_Low_Pct", "52 Weeks Low"),
    }


def extract_sector_details(sector_df, sector_names_list, stock_df, latest_stock_date, ranked_breadth):
    """Per-sector payload: same summary/chart source (sector_data.csv)
    and same stock-level matching (match_sector_name) as
    create_sector_report_section / create_sector_stock_snapshot_section."""
    rank_map = {name: i + 1 for i, (name, _) in enumerate(ranked_breadth)}
    stock_sector_series = stock_df["sector"].astype(str).str.strip()
    unique_stock_sectors = stock_sector_series.unique().tolist()

    sectors_out = []
    for sector in sector_names_list:
        close_col = f"{sector}_Close"
        pct_col = f"{sector}_Pct_Change"
        turnover_col = f"{sector}_Turnover"

        dates = sector_df["Date"]
        close_values = pd.to_numeric(sector_df.get(close_col), errors="coerce")
        pct_values = pd.to_numeric(sector_df.get(pct_col), errors="coerce")
        turnover_values = pd.to_numeric(sector_df.get(turnover_col), errors="coerce")

        latest_close = _safe_num(close_values.iloc[-1]) if len(close_values) else None
        latest_pct = _safe_num(pct_values.iloc[-1]) if len(pct_values) else None
        latest_turnover = _safe_num(turnover_values.iloc[-1]) if len(turnover_values) else None

        matched_label = match_sector_name(str(sector).strip(), unique_stock_sectors)

        adv = dec = unch = 0
        movers = []
        leader_volume = None
        leader_turnover = None

        if matched_label is not None:
            day_df = stock_df[
                stock_sector_series.eq(matched_label)
                & (stock_df["Date"].dt.normalize() == pd.Timestamp(latest_stock_date).normalize())
            ].copy()

            if not day_df.empty:
                breadth = compute_stock_breadth(day_df)
                adv, dec, unch = breadth["advancers"], breadth["decliners"], breadth["unchanged"]

                vol_df = day_df.dropna(subset=["Vol"]) if "Vol" in day_df else pd.DataFrame()
                turn_df = day_df.dropna(subset=["Turnover"]) if "Turnover" in day_df else pd.DataFrame()

                if not vol_df.empty:
                    top_vol = vol_df.loc[pd.to_numeric(vol_df["Vol"], errors="coerce").idxmax()]
                    leader_volume = {"symbol": str(top_vol["Symbol"]), "volume": _safe_num(top_vol["Vol"])}
                if not turn_df.empty:
                    top_turn = turn_df.loc[pd.to_numeric(turn_df["Turnover"], errors="coerce").idxmax()]
                    leader_turnover = {"symbol": str(top_turn["Symbol"]), "turnover": _safe_num(top_turn["Turnover"])}

                movers_df = day_df.copy()
                movers_df["Pct Change"] = pd.to_numeric(movers_df["Pct Change"], errors="coerce")
                movers_df = movers_df.dropna(subset=["Pct Change"])
                movers_df["_abs_pct"] = movers_df["Pct Change"].abs()
                movers_df = movers_df.sort_values("_abs_pct", ascending=False).head(SECTOR_TOP_N)

                for _, r in movers_df.iterrows():
                    movers.append({
                        "symbol": str(r["Symbol"]),
                        "ltp": _safe_num(r.get("LTP")),
                        "pct": _safe_num(r.get("Pct Change")),
                        "volume": _safe_num(r.get("Vol")),
                        "turnover": _safe_num(r.get("Turnover")),
                        "wk_high": _safe_num(r.get("52 Weeks High")),
                        "wk_low": _safe_num(r.get("52 Weeks Low")),
                    })

        sectors_out.append({
            "key": re.sub(r"[^a-zA-Z0-9]+", "_", str(sector)).strip("_").lower(),
            "raw": str(sector),
            "name": clean_index_title(sector),
            "index_level": latest_close,
            "pct_change": latest_pct,
            "turnover": latest_turnover,
            "rank": rank_map.get(sector),
            "advancers": adv,
            "decliners": dec,
            "unchanged": unch,
            "chart": {
                "dates": [d.strftime("%d %b") for d in dates],
                "close": [_safe_num(v) for v in close_values],
                "pct": [_safe_num(v) for v in pct_values],
            },
            "movers": movers,
            "leader_volume": leader_volume,
            "leader_turnover": leader_turnover,
        })

    return sectors_out


def extract_scanner_stocks(stock_df, latest_date):
    """Full stock universe for the latest date -- backs the Market
    Scanner (Activity_Signal filters) and the Global Stock Search."""
    day_df = stock_df[stock_df["Date"] == latest_date].copy()
    out = []
    for _, r in day_df.iterrows():
        out.append({
            "symbol": str(r["Symbol"]),
            "sector": str(r.get("sector", "")).strip(),
            "ltp": _safe_num(r.get("LTP")),
            "pct": _safe_num(r.get("Pct Change")),
            "volume": _safe_num(r.get("Vol")),
            "turnover": _safe_num(r.get("Turnover")),
            "trans": _safe_num(r.get("Trans.")),
            "vwap": _safe_num(r.get("VWAP")),
            "wk_high": _safe_num(r.get("52 Weeks High")),
            "wk_low": _safe_num(r.get("52 Weeks Low")),
            "volume_ratio": _safe_num(r.get("Volume_Ratio")),
            "signal": str(r.get("Activity_Signal", "Neutral")),
        })
    return out

def build_report_payload():
    """Assemble the single JSON payload consumed by the HTML/JS layer.
    Every figure here traces back to the same DataFrames used for the
    PDF above -- nothing is invented and nothing is recomputed with
    different logic."""

    latest_stock_date = top_latest_dates[-1]
    latest_day_stock_df = top_stock_df[top_stock_df["Date"] == latest_stock_date]

    nepse_sorted = nepse.sort_values("Date")

    kpis = [
        {
            "label": "NEPSE Index",
            "value": f"{latest['NEPSE_Close']:,.2f}",
            "note": latest_date,
            "positive": None,
        },
        {
            "label": "Point Change",
            "value": f"{latest['NEPSE_Point_Change']:+,.2f}",
            "note": f"{latest['NEPSE_Pct Change']:+.2f}%",
            "positive": bool(latest["NEPSE_Point_Change"] >= 0),
        },
        {
            "label": "Percentage Change",
            "value": f"{latest['NEPSE_Pct Change']:+.2f}%",
            "note": f"{latest['NEPSE_Point_Change']:+,.2f} pts",
            "positive": bool(latest["NEPSE_Pct Change"] >= 0),
        },
        {
            "label": "Turnover",
            "value": money_bn(latest["NEPSE_Turnover"]),
            "note": latest_date,
            "positive": None,
        },
        {
            "label": "Intraday Range",
            "value": f"{latest['Intraday_Range_%']:.2f}%",
            "note": f"{latest['Intraday_Range_Points']:.2f} pts",
            "positive": None,
        },
        {
            "label": "Daily Volatility",
            "value": f"{daily_volatility:.2f}%",
            "note": "Std. deviation of daily % change",
            "positive": None,
        },
        {
            "label": "Average Daily Return",
            "value": f"{average_return:+.2f}%",
            "note": "Mean daily NEPSE % change",
            "positive": bool(average_return >= 0),
        },
        {
            "label": "Avg. Intraday Range",
            "value": f"{average_intraday_range:.2f}%",
            "note": "Average high-low range vs. open",
            "positive": None,
        },
    ]

    daily_rows = []
    for _, r in nepse.sort_values("Date", ascending=False).iterrows():
        daily_rows.append({
            "date": r["Date"].strftime("%d %b %Y"),
            "date_sort": r["Date"].strftime("%Y-%m-%d"),
            "open": _safe_num(r["NEPSE_Open"]),
            "high": _safe_num(r["NEPSE_High"]),
            "low": _safe_num(r["NEPSE_Low"]),
            "close": _safe_num(r["NEPSE_Close"]),
            "point_chg": _safe_num(r["NEPSE_Point_Change"]),
            "pct_chg": _safe_num(r["NEPSE_Pct Change"]),
            "turnover": _safe_num(r["NEPSE_Turnover"]),
        })

    nepse_chart = {
        "dates": [d.strftime("%d %b") for d in nepse_sorted["Date"]],
        "close": [_safe_num(v) for v in nepse_sorted["NEPSE_Close"]],
        "pct": [_safe_num(v) for v in nepse_sorted["NEPSE_Pct Change"]],
        "open": [_safe_num(v) for v in nepse_sorted["NEPSE_Open"]],
        "high": [_safe_num(v) for v in nepse_sorted["NEPSE_High"]],
        "low": [_safe_num(v) for v in nepse_sorted["NEPSE_Low"]],
        "turnover": [_safe_num(v) for v in nepse_sorted["NEPSE_Turnover"]],
    }

    stock_breadth_data = compute_stock_breadth(latest_day_stock_df)
    stock_breadth_json = {
        "advancers": stock_breadth_data["advancers"],
        "decliners": stock_breadth_data["decliners"],
        "unchanged": stock_breadth_data["unchanged"],
        "total": stock_breadth_data["total"],
        "top_advancer": stock_breadth_data["top_advancer"],
        "top_decliner": stock_breadth_data["top_decliner"],
    }

    sector_breadth_json = {
        "advancers": sector_breadth["advancers"],
        "decliners": sector_breadth["decliners"],
        "unchanged": sector_breadth["unchanged"],
        "ranked": [
            {"sector": clean_index_title(s), "pct": v}
            for s, v in sector_breadth["ranked"]
        ],
    }

    gainers, losers = extract_gainers_losers(top_stock_df, latest_stock_date)
    top_volume = extract_top_ranked(top_stock_df, latest_stock_date, "volume")
    top_turnover = extract_top_ranked(top_stock_df, latest_stock_date, "turnover")
    week52 = extract_week52(top_stock_df, latest_stock_date)
    sectors_json = extract_sector_details(
        sector_data, sector_names, top_stock_df, latest_stock_date, sector_breadth["ranked"]
    )
    scanner_stocks = extract_scanner_stocks(top_stock_df, latest_stock_date)

    payload = {
        "meta": {
            "title": "NEPSE Market Summary",
            "subtitle": f"Daily Market Intelligence",
            "report_date": f"{TODAY:%d %B %Y}",
            "report_date_long": f"{TODAY:%A, %d %B %Y}",
            "prepared_by": "Anish Tiwari",
            "latest_session": latest_date,
            "stock_session": pd.Timestamp(latest_stock_date).strftime("%d %b %Y"),
            "generated_at": datetime.now().strftime("%d %b %Y, %H:%M"),
            "sessions_covered": (
                f"{nepse['Date'].min():%d %b %Y} - {nepse['Date'].max():%d %b %Y}"
            ),
        },
        "kpis": kpis,
        "market_read": {
            "direction": direction,
            "close": _safe_num(latest["NEPSE_Close"]),
            "pct_change": _safe_num(latest["NEPSE_Pct Change"]),
            "point_change": _safe_num(latest["NEPSE_Point_Change"]),
            "turnover": _safe_num(latest["NEPSE_Turnover"]),
            "turnover_display": money_bn(latest["NEPSE_Turnover"]),
        },
        "indicators": {
            "daily_volatility": _safe_num(daily_volatility),
            "average_return": _safe_num(average_return),
            "average_intraday_range": _safe_num(average_intraday_range),
        },
        "nepse_chart": nepse_chart,
        "daily_table": daily_rows,
        "sector_breadth": sector_breadth_json,
        "stock_breadth": stock_breadth_json,
        "gainers": gainers,
        "losers": losers,
        "top_volume": top_volume,
        "top_turnover": top_turnover,
        "week52": week52,
        "sectors": sectors_json,
        "scanner_stocks": scanner_stocks,
        "observations": observations,
    }
    return payload

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>NEPSE Market Summary</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/plotly.js/2.29.1/plotly.min.js"></script>
<style>
:root{
  --bg:#F5F7FA; --surface:#FFFFFF; --surface-2:#F8FAFC; --border:#E2E8F0;
  --text:#16324F; --text-muted:#667085; --text-faint:#98A2B3;
  --accent:#16324F; --accent-2:#2C5580;
  --green:#198754; --green-bg:#EAF6EF; --red:#C0392B; --red-bg:#FBEDEA;
  --shadow:0 1px 2px rgba(16,24,40,.06),0 1px 3px rgba(16,24,40,.08);
  --radius:10px; --nav-h:60px;
}
[data-theme="dark"]{
  --bg:#0B1220; --surface:#111A2B; --surface-2:#0F1729; --border:#22304A;
  --text:#E7ECF3; --text-muted:#93A1B8; --text-faint:#647089;
  --accent:#5B9BD5; --accent-2:#7FB3E8;
  --green:#3DDC84; --green-bg:#0F2A1E; --red:#FF6B6B; --red-bg:#2C1414;
  --shadow:0 1px 2px rgba(0,0,0,.4);
}
*{box-sizing:border-box;}
html{scroll-behavior:smooth;scroll-padding-top:calc(var(--nav-h) + 12px);}
body{
  margin:0; background:var(--bg); color:var(--text);
  font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
  font-size:14px; line-height:1.5; -webkit-font-smoothing:antialiased;
}
a{color:var(--accent-2);}
.container{max-width:1240px;margin:0 auto;padding:0 20px;}
.pos{color:var(--green)!important;} .neg{color:var(--red)!important;}
.chip-pos{background:var(--green-bg);color:var(--green);} .chip-neg{background:var(--red-bg);color:var(--red);}
.mono{font-variant-numeric:tabular-nums;}

/* ---------- Top bar / nav ---------- */
#topnav{
  position:sticky; top:0; z-index:100; background:var(--surface);
  border-bottom:1px solid var(--border); height:var(--nav-h);
}
#topnav .container{display:flex; align-items:center; justify-content:space-between; height:100%; gap:16px;}
.brand{font-weight:800; font-size:15px; letter-spacing:.02em; white-space:nowrap;}
.brand span{color:var(--text-muted); font-weight:500;}
#navlinks{display:flex; gap:2px; overflow-x:auto; flex:1; scrollbar-width:none;}
#navlinks::-webkit-scrollbar{display:none;}
#navlinks a{
  white-space:nowrap; padding:8px 12px; border-radius:8px; font-size:12.5px; font-weight:600;
  color:var(--text-muted); text-decoration:none; transition:.15s;
}
#navlinks a:hover, #navlinks a.active{background:var(--surface-2); color:var(--accent);}
.navtools{display:flex; align-items:center; gap:8px;}
.icon-btn{
  border:1px solid var(--border); background:var(--surface-2); color:var(--text);
  width:34px; height:34px; border-radius:8px; display:flex; align-items:center; justify-content:center;
  cursor:pointer; font-size:15px;
}
.icon-btn:hover{border-color:var(--accent-2);}
#menuToggle{display:none;}

/* ---------- Header ---------- */
header.report-header{
  background:linear-gradient(180deg,var(--surface) 0%, var(--bg) 100%);
  border-bottom:1px solid var(--border); padding:28px 0 20px;
}
.eyebrow{font-size:12px; font-weight:700; letter-spacing:.08em; color:var(--text-muted); text-transform:uppercase;}
h1.report-title{font-size:30px; margin:4px 0 2px; letter-spacing:-.02em;}
.report-sub{color:var(--text-muted); font-size:14px; margin-bottom:14px;}
.header-meta{display:flex; flex-wrap:wrap; gap:22px; font-size:12.5px; color:var(--text-muted);}
.header-meta b{color:var(--text); font-weight:700;}

/* ---------- Sections / cards ---------- */
section{padding:34px 0;}
section h2{font-size:19px; margin:0 0 4px; letter-spacing:-.01em;}
.section-desc{color:var(--text-muted); font-size:13px; margin:0 0 18px;}
.card{
  background:var(--surface); border:1px solid var(--border); border-radius:var(--radius);
  box-shadow:var(--shadow); padding:18px;
}
.grid{display:grid; gap:14px;}
.grid-4{grid-template-columns:repeat(4,1fr);}
.grid-3{grid-template-columns:repeat(3,1fr);}
.grid-2{grid-template-columns:repeat(2,1fr);}
@media(max-width:1024px){.grid-4{grid-template-columns:repeat(2,1fr);} .grid-3{grid-template-columns:repeat(2,1fr);}}
@media(max-width:640px){.grid-4,.grid-3,.grid-2{grid-template-columns:1fr;}}

/* ---------- KPI cards ---------- */
.kpi{position:relative; overflow:hidden;}
.kpi .lbl{font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:.05em; color:var(--text-muted);}
.kpi .val{font-size:24px; font-weight:800; margin:6px 0 4px; letter-spacing:-.02em;}
.kpi .note{font-size:12px; color:var(--text-faint);}
.kpi .icon{position:absolute; right:14px; top:14px; font-size:18px; opacity:.5;}

/* exec summary */
.exec-card{display:flex; gap:18px; align-items:flex-start; flex-wrap:wrap;}
.exec-badge{
  flex-shrink:0; width:56px; height:56px; border-radius:14px; display:flex; align-items:center; justify-content:center;
  font-size:24px; font-weight:800;
}
.exec-text{flex:1; min-width:240px; font-size:15px; line-height:1.6;}
.exec-text b{font-weight:800;}

/* ---------- Tables ---------- */
.table-tools{display:flex; gap:10px; margin-bottom:10px; flex-wrap:wrap; align-items:center;}
.search-input{
  flex:1; min-width:160px; padding:8px 12px; border-radius:8px; border:1px solid var(--border);
  background:var(--surface-2); color:var(--text); font-size:13px;
}
.table-wrap{overflow-x:auto; border:1px solid var(--border); border-radius:10px;}
table.data-table{width:100%; border-collapse:collapse; font-size:12.5px; min-width:520px;}
table.data-table thead th{
  position:sticky; top:0; background:var(--accent); color:#fff; text-align:left;
  padding:10px 12px; font-weight:700; white-space:nowrap; cursor:pointer; user-select:none; font-size:11.5px;
  text-transform:uppercase; letter-spacing:.03em;
}
table.data-table thead th .arrow{opacity:.55; margin-left:4px; font-size:10px;}
table.data-table td{padding:8px 12px; border-bottom:1px solid var(--border); white-space:nowrap;}
table.data-table td.num, table.data-table th.num{text-align:right; font-variant-numeric:tabular-nums;}
table.data-table tbody tr:hover{background:var(--surface-2);}
table.data-table tbody tr:nth-child(even){background:color-mix(in srgb, var(--surface-2) 45%, transparent);}
.pagination{display:flex; gap:6px; justify-content:flex-end; margin-top:10px; align-items:center; font-size:12px; color:var(--text-muted);}
.pagination button{
  border:1px solid var(--border); background:var(--surface); color:var(--text); border-radius:6px;
  width:28px; height:28px; cursor:pointer;
}
.pagination button:disabled{opacity:.35; cursor:default;}
.empty-note{padding:14px; text-align:center; color:var(--text-faint); font-style:italic; font-size:12.5px;}

/* ---------- breadth ---------- */
.breadth-stat{display:flex; flex-direction:column; gap:2px; padding:14px; border-radius:10px; border:1px solid var(--border);}
.breadth-stat .n{font-size:22px; font-weight:800;}
.breadth-stat.adv{border-left:4px solid var(--green);}
.breadth-stat.dec{border-left:4px solid var(--red);}
.breadth-stat.unc{border-left:4px solid var(--text-faint);}

/* ---------- sector nav / heatmap ---------- */
#sectorFilterBar{display:flex; gap:8px; flex-wrap:wrap; margin-bottom:16px;}
.chip-btn{
  border:1px solid var(--border); background:var(--surface); color:var(--text-muted); font-size:12.5px;
  font-weight:600; padding:7px 14px; border-radius:999px; cursor:pointer; transition:.15s;
}
.chip-btn:hover{border-color:var(--accent-2);}
.chip-btn.active{background:var(--accent); border-color:var(--accent); color:#fff;}

/* sector detail card */
.sector-card{margin-bottom:18px; scroll-margin-top:calc(var(--nav-h) + 14px);}
.sector-card-head{display:flex; justify-content:space-between; align-items:flex-start; gap:12px; flex-wrap:wrap; margin-bottom:10px;}
.sector-card-head h3{margin:0; font-size:16px;}
.sector-card-head .rank-badge{
  font-size:11px; font-weight:700; color:var(--text-muted); background:var(--surface-2);
  border:1px solid var(--border); padding:3px 9px; border-radius:999px;
}
.sector-stats{display:flex; gap:22px; flex-wrap:wrap; margin-bottom:12px; font-size:12.5px;}
.sector-stats div span{display:block; color:var(--text-faint); font-size:10.5px; text-transform:uppercase; letter-spacing:.04em;}
.sector-stats div b{font-size:15px;}
.leader-line{font-size:12.5px; color:var(--text-muted); margin:8px 0 4px;}

/* 52w position bar */
.pos-bar{position:relative; height:6px; background:var(--border); border-radius:3px; margin:4px 0; min-width:80px;}
.pos-bar i{position:absolute; top:-3px; width:2px; height:12px; background:var(--accent); border-radius:1px;}

/* scanner */
#scannerFilterBar{display:flex; gap:8px; flex-wrap:wrap; margin-bottom:16px;}

/* search results */
#searchResults{margin-top:10px; display:none;}
.search-result-row{
  display:flex; justify-content:space-between; padding:9px 12px; border:1px solid var(--border);
  border-radius:8px; margin-bottom:6px; background:var(--surface); font-size:13px; cursor:pointer;
}
.search-result-row:hover{border-color:var(--accent-2);}

/* observations */
.obs-list{list-style:none; margin:0; padding:0; display:flex; flex-direction:column; gap:10px;}
.obs-list li{
  padding:12px 14px; border-radius:8px; background:var(--surface-2); border:1px solid var(--border);
  font-size:13px; position:relative; padding-left:30px;
}
.obs-list li:before{content:"\\2022"; position:absolute; left:12px; color:var(--accent-2); font-weight:900;}

/* footer / back to top */
footer{padding:26px 0 50px; text-align:center; color:var(--text-faint); font-size:12px; border-top:1px solid var(--border); margin-top:20px;}
#backToTop{
  position:fixed; right:20px; bottom:20px; width:42px; height:42px; border-radius:50%;
  background:var(--accent); color:#fff; border:none; cursor:pointer; font-size:16px; box-shadow:var(--shadow);
  display:none; z-index:90;
}

/* collapsible mobile nav */
@media(max-width:860px){
  #navlinks{
    display:none; position:absolute; top:var(--nav-h); left:0; right:0; background:var(--surface);
    flex-direction:column; border-bottom:1px solid var(--border); padding:8px; max-height:70vh; overflow-y:auto;
  }
  #navlinks.open{display:flex;}
  #menuToggle{display:flex;}
  .brand span{display:none;}
}
@media print{
  .no-print{display:none!important;}
  html{scroll-behavior:auto;}
  body{background:#fff; color:#000;}
  section{padding:14px 0; break-inside:avoid;}
  .card{box-shadow:none; border:1px solid #ccc;}
  #topnav{position:static;}
  a{color:#000; text-decoration:none;}
}
</style>
</head>
<body>

<nav id="topnav">
  <div class="container">
    <div class="brand">NEPSE MARKET SUMMARY <span>&middot; Daily Intelligence</span></div>
    <div id="navlinks" class="no-print">
      <a href="#overview">Overview</a>
      <a href="#market-summary">Market Summary</a>
      <a href="#breadth">Breadth</a>
      <a href="#gainers-losers">Gainers/Losers</a>
      <a href="#volume">Volume</a>
      <a href="#turnover">Turnover</a>
      <a href="#week52">52-Week</a>
      <a href="#sector-performance">Sector Performance</a>
      <a href="#sector-analysis">Sector Analysis</a>
      <a href="#scanner">Scanner</a>
      <a href="#insights">Insights</a>
    </div>
    <div class="navtools no-print">
      <button class="icon-btn" id="menuToggle" title="Menu">&#9776;</button>
      <button class="icon-btn" id="themeToggle" title="Toggle theme">&#9789;</button>
    </div>
  </div>
</nav>

<header class="report-header" id="overview">
  <div class="container">
    <div class="eyebrow">NEPSE Market Summary</div>
    <h1 class="report-title">Daily Market Intelligence</h1>
    <div class="report-sub" id="hdrSubtitle"></div>
    <div class="header-meta">
      <div>Report date: <b id="hdrDate">-</b></div>
      <div>Prepared by: <b id="hdrPrep">-</b></div>
      <div>Latest trading session: <b id="hdrSession">-</b></div>
      <div>Last updated: <b id="hdrUpdated">-</b></div>
    </div>
  </div>
</header>

<main class="container">

  <section id="market-summary">
    <h2>Executive Market Summary</h2>
    <p class="section-desc">The day's market condition at a glance.</p>
    <div class="card exec-card" id="execCard"></div>
    <div class="grid grid-4" id="kpiGrid" style="margin-top:16px;"></div>
  </section>

  <section id="chart-section">
    <h2>Market Performance</h2>
    <p class="section-desc">NEPSE index over recent trading sessions. Hover for detail; drag to zoom, double-click to reset.</p>
    <div class="card"><div id="nepseChart" style="width:100%; height:420px;"></div></div>
    <div class="grid grid-3" style="margin-top:14px;">
      <div class="card"><div class="lbl" style="font-size:11px;font-weight:700;color:var(--text-muted);text-transform:uppercase;">Daily Volatility</div><div class="val" id="indVol" style="font-size:20px;font-weight:800;margin-top:6px;">-</div><div class="note" style="font-size:12px;color:var(--text-faint);">Std. deviation of daily % change</div></div>
      <div class="card"><div class="lbl" style="font-size:11px;font-weight:700;color:var(--text-muted);text-transform:uppercase;">Average Daily Return</div><div class="val" id="indRet" style="font-size:20px;font-weight:800;margin-top:6px;">-</div><div class="note" style="font-size:12px;color:var(--text-faint);">Mean daily NEPSE % change</div></div>
      <div class="card"><div class="lbl" style="font-size:11px;font-weight:700;color:var(--text-muted);text-transform:uppercase;">Average Intraday Range</div><div class="val" id="indRange" style="font-size:20px;font-weight:800;margin-top:6px;">-</div><div class="note" style="font-size:12px;color:var(--text-faint);">Average high-low range vs. open</div></div>
    </div>
    <div class="card" style="margin-top:14px;">
      <h3 style="margin-top:0;font-size:14px;">NEPSE Daily Market Table</h3>
      <div id="dailyTableRoot"></div>
    </div>
  </section>

  <section id="breadth">
    <h2>Market Breadth</h2>
    <p class="section-desc">Advancing vs. declining, at both the stock level and the sector-index level.</p>
    <div class="grid grid-2">
      <div class="card">
        <h3 style="margin-top:0;font-size:14px;">Stock Breadth (latest session)</h3>
        <div id="stockBreadthChart" style="width:100%;height:220px;"></div>
        <div class="grid grid-3" id="stockBreadthStats" style="margin-top:10px;"></div>
      </div>
      <div class="card">
        <h3 style="margin-top:0;font-size:14px;">Sector Breadth (latest session)</h3>
        <div id="sectorBreadthChart" style="width:100%;height:220px;"></div>
        <div class="grid grid-3" id="sectorBreadthStats" style="margin-top:10px;"></div>
      </div>
    </div>
  </section>

  <section id="gainers-losers">
    <h2>Top Gainers &amp; Losers</h2>
    <p class="section-desc">Top 10 gaining and losing stocks for the latest available trading date.</p>
    <div class="grid grid-2">
      <div class="card">
        <h3 style="margin-top:0;font-size:14px;color:var(--green);">Top Gainers</h3>
        <div id="gainersTableRoot"></div>
      </div>
      <div class="card">
        <h3 style="margin-top:0;font-size:14px;color:var(--red);">Top Losers</h3>
        <div id="losersTableRoot"></div>
      </div>
    </div>
  </section>

  <section id="volume">
    <h2>Top Volume</h2>
    <p class="section-desc">Stocks with the highest traded volume on the latest session.</p>
    <div class="card"><div id="volumeChart" style="width:100%;height:340px;"></div></div>
    <div class="card" style="margin-top:14px;"><div id="volumeTableRoot"></div></div>
  </section>

  <section id="turnover">
    <h2>Top Turnover</h2>
    <p class="section-desc">Stocks with the highest traded turnover on the latest session.</p>
    <div class="card"><div id="turnoverChart" style="width:100%;height:340px;"></div></div>
    <div class="card" style="margin-top:14px;"><div id="turnoverTableRoot"></div></div>
  </section>

  <section id="week52">
    <h2>52-Week Analysis</h2>
    <p class="section-desc">Stocks nearest their 52-week high and low, with position on the 52-week range.</p>
    <div class="grid grid-2">
      <div class="card">
        <h3 style="margin-top:0;font-size:14px;">Nearing 52-Week High</h3>
        <div id="week52HighRoot"></div>
      </div>
      <div class="card">
        <h3 style="margin-top:0;font-size:14px;">Nearing 52-Week Low</h3>
        <div id="week52LowRoot"></div>
      </div>
    </div>
  </section>

  <section id="sector-performance">
    <h2>Sector Performance</h2>
    <p class="section-desc">All sectors ranked by latest-session % change.</p>
    <div class="card"><div id="sectorHeatmapChart" style="width:100%;"></div></div>
  </section>

  <section id="sector-analysis">
    <h2>Detailed Sector Analysis</h2>
    <p class="section-desc">Select a sector to jump to its detailed breakdown.</p>
    <div id="sectorFilterBar" class="no-print"></div>
    <div id="sectorSections"></div>
  </section>

  <section id="scanner">
    <h2>Market Scanner</h2>
    <p class="section-desc">Filter the full stock universe by activity signal.</p>
    <div id="scannerFilterBar" class="no-print"></div>
    <div class="card"><div id="scannerTableRoot"></div></div>
  </section>

  <section id="stock-search">
    <h2>Global Stock Search</h2>
    <p class="section-desc">Search for a symbol to see its latest snapshot.</p>
    <div class="card">
      <input type="text" id="globalSearch" class="search-input" placeholder="e.g. NABIL" autocomplete="off">
      <div id="searchResults"></div>
    </div>
  </section>

  <section id="insights">
    <h2>Market Insights</h2>
    <p class="section-desc">Key observations from the latest session. Descriptive only &mdash; not investment advice.</p>
    <ul class="obs-list" id="obsList"></ul>
  </section>

</main>

<footer class="no-print">
  <div id="footerText"></div>
</footer>

<button id="backToTop" class="no-print" title="Back to top">&#8593;</button>

<script type="application/json" id="report-data">__REPORT_DATA_JSON__</script>
<script>
__REPORT_JS__
</script>
</body>
</html>
"""

REPORT_JS = r"""
const DATA = JSON.parse(document.getElementById('report-data').textContent);

/* ---------------- formatting helpers ---------------- */
function fmtNum(v, d){ d = (d===undefined)?2:d; return (v===null||v===undefined||isNaN(v)) ? '\u2014' : Number(v).toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d}); }
function fmtInt(v){ return (v===null||v===undefined||isNaN(v)) ? '\u2014' : Math.round(v).toLocaleString('en-US'); }
function fmtPct(v){ return (v===null||v===undefined||isNaN(v)) ? '\u2014' : (v>=0?'+':'') + Number(v).toFixed(2)+'%'; }
function fmtMoney(v){
  if(v===null||v===undefined||isNaN(v)) return '\u2014';
  const av = Math.abs(v);
  if(av>=1e9) return (v/1e9).toFixed(2)+'B';
  if(av>=1e6) return (v/1e6).toFixed(2)+'M';
  if(av>=1e3) return (v/1e3).toFixed(2)+'K';
  return v.toFixed(2);
}
function pctClass(v){ if(v===null||v===undefined||isNaN(v)) return ''; return v>=0?'pos':'neg'; }
function escapeHtml(s){ return String(s).replace(/[&<>"']/g, c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }

/* ---------------- generic sortable/searchable table ---------------- */
function DataTable(root, opts){
  const columns = opts.columns, rows = opts.rows, pageSize = opts.pageSize || 10, search = opts.search !== false;
  const state = { page:0, sortKey: opts.defaultSortKey || null, sortDir: opts.defaultSortDir || -1, query:'' };

  function filteredRows(){
    let r = rows;
    if(state.query){
      const q = state.query.toLowerCase();
      r = r.filter(row => columns.some(c => String(c.text(row)).toLowerCase().includes(q)));
    }
    if(state.sortKey){
      const col = columns.find(c=>c.key===state.sortKey);
      r = r.slice().sort((a,b)=>{
        let av = col.sort ? col.sort(a) : col.text(a);
        let bv = col.sort ? col.sort(b) : col.text(b);
        if(av===null||av===undefined||Number.isNaN(av)) av = -Infinity;
        if(bv===null||bv===undefined||Number.isNaN(bv)) bv = -Infinity;
        if(av<bv) return -1*state.sortDir;
        if(av>bv) return 1*state.sortDir;
        return 0;
      });
    }
    return r;
  }

  function render(){
    const all = filteredRows();
    const totalPages = Math.max(1, Math.ceil(all.length/pageSize));
    state.page = Math.min(state.page, totalPages-1);
    const pageRows = all.slice(state.page*pageSize, state.page*pageSize+pageSize);

    let html = '';
    if(search){
      html += `<div class="table-tools"><input class="search-input" placeholder="Search ${rows.length} rows..." value="${escapeHtml(state.query)}" data-role="search"></div>`;
    }
    html += '<div class="table-wrap"><table class="data-table"><thead><tr>';
    columns.forEach(c=>{
      let arrow = '';
      if(state.sortKey===c.key) arrow = `<span class="arrow">${state.sortDir===1?'\u25B2':'\u25BC'}</span>`;
      html += `<th class="${c.num?'num':''}" data-key="${c.key}">${c.label}${arrow}</th>`;
    });
    html += '</tr></thead><tbody>';
    if(pageRows.length===0){
      html += `<tr><td colspan="${columns.length}"><div class="empty-note">No data available.</div></td></tr>`;
    }
    pageRows.forEach(row=>{
      html += '<tr>';
      columns.forEach(c=>{
        const cls = (c.num?'num ':'') + (c.cellClass ? c.cellClass(row) : '');
        html += `<td class="${cls}">${c.text(row)}</td>`;
      });
      html += '</tr>';
    });
    html += '</tbody></table></div>';
    if(totalPages>1){
      html += `<div class="pagination"><span>Page ${state.page+1} of ${totalPages} &middot; ${all.length} rows</span>
        <button data-act="prev" ${state.page===0?'disabled':''}>&lsaquo;</button>
        <button data-act="next" ${state.page===totalPages-1?'disabled':''}>&rsaquo;</button></div>`;
    }
    root.innerHTML = html;

    const searchInput = root.querySelector('[data-role="search"]');
    if(searchInput){
      searchInput.addEventListener('input', e=>{ state.query = e.target.value; state.page=0; render(); });
      searchInput.focus(); searchInput.setSelectionRange(state.query.length, state.query.length);
    }
    root.querySelectorAll('thead th').forEach(th=>{
      th.addEventListener('click', ()=>{
        const key = th.getAttribute('data-key');
        if(state.sortKey===key){ state.sortDir *= -1; } else { state.sortKey = key; state.sortDir = 1; }
        render();
      });
    });
    const prevBtn = root.querySelector('[data-act="prev"]');
    const nextBtn = root.querySelector('[data-act="next"]');
    if(prevBtn) prevBtn.addEventListener('click', ()=>{ state.page--; render(); });
    if(nextBtn) nextBtn.addEventListener('click', ()=>{ state.page++; render(); });
  }
  render();
}

/* ---------------- chart theme + registry ---------------- */
const THEME_COLORS = {
  light:{bg:'#FFFFFF', grid:'#E2E8F0', text:'#16324F', muted:'#667085', green:'#198754', red:'#C0392B', accent:'#16324F'},
  dark:{bg:'#111A2B', grid:'#22304A', text:'#E7ECF3', muted:'#93A1B8', green:'#3DDC84', red:'#FF6B6B', accent:'#5B9BD5'}
};
function currentTheme(){ return document.documentElement.getAttribute('data-theme')||'light'; }
const chartRegistry = new Map();
function safeDraw(id, fn){
  try { fn(); }
  catch(e){
    console.error('Chart render failed for ' + id, e);
    const el = document.getElementById(id);
    if(el) el.innerHTML = '<div class="empty-note">Chart unavailable (charting library did not load - check your internet connection).</div>';
  }
}
function registerChart(id, drawFn){ chartRegistry.set(id, drawFn); safeDraw(id, drawFn); }
function redrawAllCharts(){ chartRegistry.forEach((fn,id)=>safeDraw(id, fn)); }

function baseLayout(extra){
  const t = THEME_COLORS[currentTheme()];
  return Object.assign({
    margin:{l:55,r:20,t:10,b:40}, paper_bgcolor:'transparent', plot_bgcolor:'transparent',
    font:{color:t.muted, size:12}, showlegend:false,
    xaxis:{gridcolor:t.grid, color:t.muted, zeroline:false},
    yaxis:{gridcolor:t.grid, color:t.muted, zeroline:false},
    hoverlabel:{bgcolor:t.bg,bordercolor:t.grid,font:{color:t.text}}
  }, extra||{});
}
const PLOTLY_CONFIG = {responsive:true, displaylogo:false, modeBarButtonsToRemove:['lasso2d','select2d']};

function drawLineChart(divId, dates, values, pct){
  registerChart(divId, ()=>{
    const t = THEME_COLORS[currentTheme()];
    const netUp = values.filter(v=>v!==null).length>1 ? (values[values.length-1] >= values.find(v=>v!==null)) : true;
    const lineColor = t.accent;
    const fillColor = netUp ? t.green : t.red;
    const trace = {
      x:dates, y:values, mode:'lines+markers', type:'scatter', fill:'tozeroy',
      line:{color:lineColor,width:2.5, shape:'spline'}, marker:{size:6, color:lineColor},
      fillcolor: fillColor + '18',
      customdata:pct, hovertemplate:'%{x}<br>Value: %{y:,.2f}<br>Change: %{customdata:+.2f}%<extra></extra>'
    };
    const yVals = values.filter(v=>v!==null && v!==undefined);
    const yMin = Math.min(...yVals), yMax = Math.max(...yVals);
    const pad = (yMax-yMin)*0.15 || yMax*0.02 || 1;
    Plotly.newPlot(divId, [trace], baseLayout({yaxis:{gridcolor:t.grid,color:t.muted,range:[yMin-pad, yMax+pad*1.6]}}), PLOTLY_CONFIG);
  });
}

function drawBarChart(divId, x, y, colors_){
  registerChart(divId, ()=>{
    const t = THEME_COLORS[currentTheme()];
    const trace = { x:x, y:y, type:'bar', marker:{color: colors_ || t.accent} };
    Plotly.newPlot(divId, [trace], baseLayout({}), PLOTLY_CONFIG);
  });
}

function drawHBarChart(divId, y, x, colors_, height){
  registerChart(divId, ()=>{
    const t = THEME_COLORS[currentTheme()];
    const trace = { x:x, y:y, type:'bar', orientation:'h', marker:{color: colors_} };
    const layout = baseLayout({
      margin:{l:150,r:30,t:10,b:35},
      yaxis:{gridcolor:t.grid, color:t.muted, automargin:true},
      xaxis:{gridcolor:t.grid, color:t.muted, zeroline:true, zerolinecolor:t.grid}
    });
    document.getElementById(divId).style.height = (height || (Math.max(240, y.length*26+60))) + 'px';
    Plotly.newPlot(divId, [trace], layout, PLOTLY_CONFIG);
  });
}

function drawDonut(divId, labels, values, colors_){
  registerChart(divId, ()=>{
    const t = THEME_COLORS[currentTheme()];
    const trace = { labels:labels, values:values, type:'pie', hole:0.62, marker:{colors:colors_}, textinfo:'value', textfont:{color:'#fff'} };
    Plotly.newPlot(divId, [trace], baseLayout({margin:{l:10,r:10,t:10,b:10}, legend:{orientation:'h', font:{color:t.muted}}}), Object.assign({},PLOTLY_CONFIG,{displayModeBar:false}));
  });
}

/* ---------------- header / meta ---------------- */
function renderHeader(){
  document.title = 'NEPSE Market Summary - ' + DATA.meta.report_date;
  document.getElementById('hdrSubtitle').textContent = DATA.meta.report_date_long;
  document.getElementById('hdrDate').textContent = DATA.meta.report_date;
  document.getElementById('hdrPrep').textContent = DATA.meta.prepared_by;
  document.getElementById('hdrSession').textContent = DATA.meta.latest_session;
  document.getElementById('hdrUpdated').textContent = DATA.meta.generated_at;
  document.getElementById('footerText').innerHTML =
    `NEPSE Market Summary &middot; Prepared by ${escapeHtml(DATA.meta.prepared_by)} &middot; Report date: ${escapeHtml(DATA.meta.report_date)} &middot; Generated ${escapeHtml(DATA.meta.generated_at)}`;
}

/* ---------------- KPI cards ---------------- */
const KPI_ICONS = {
  'NEPSE Index':'\u25C9', 'Point Change':'\u0394', 'Percentage Change':'%',
  'Turnover':'\u20A8', 'Intraday Range':'\u2195', 'Daily Volatility':'\u26A1',
  'Average Daily Return':'\u2211', 'Avg. Intraday Range':'\u2195'
};
function renderKPIs(){
  const grid = document.getElementById('kpiGrid');
  grid.innerHTML = DATA.kpis.map(k=>{
    const cls = k.positive===null ? '' : (k.positive ? 'pos' : 'neg');
    return `<div class="card kpi">
      <span class="icon">${KPI_ICONS[k.label]||'\u25CF'}</span>
      <div class="lbl">${escapeHtml(k.label)}</div>
      <div class="val ${cls}">${escapeHtml(k.value)}</div>
      <div class="note">${escapeHtml(k.note)}</div>
    </div>`;
  }).join('');
}

/* ---------------- executive summary ---------------- */
function renderExec(){
  const m = DATA.market_read;
  const up = m.direction === 'advanced';
  document.getElementById('execCard').innerHTML = `
    <div class="exec-badge" style="background:${up?'var(--green-bg)':'var(--red-bg)'};color:${up?'var(--green)':'var(--red)'};">${up?'\u25B2':'\u25BC'}</div>
    <div class="exec-text">
      NEPSE <b>${m.direction}</b> to <b>${fmtNum(m.close)}</b>, recording a
      <b class="${pctClass(m.pct_change)}">${fmtPct(m.pct_change)}</b> move
      (<b class="${pctClass(m.point_change)}">${fmtNum(m.point_change,2)}</b> points).
      Turnover stood at <b>${escapeHtml(m.turnover_display)}</b> on the session of
      <b>${escapeHtml(DATA.meta.latest_session)}</b>.
    </div>`;
}

/* ---------------- NEPSE chart + indicators + daily table ---------------- */
function renderMarketChart(){
  const c = DATA.nepse_chart;
  drawLineChart('nepseChart', c.dates, c.close, c.pct);
  document.getElementById('indVol').textContent = fmtNum(DATA.indicators.daily_volatility)+'%';
  document.getElementById('indRet').textContent = fmtPct(DATA.indicators.average_return);
  document.getElementById('indRet').className = 'val ' + pctClass(DATA.indicators.average_return);
  document.getElementById('indRange').textContent = fmtNum(DATA.indicators.average_intraday_range)+'%';

  DataTable(document.getElementById('dailyTableRoot'), {
    pageSize: 10, search:false,
    defaultSortKey:'date_sort', defaultSortDir:-1,
    columns:[
      {key:'date_sort', label:'Date', text:r=>r.date, sort:r=>r.date_sort},
      {key:'open', label:'Open', num:true, text:r=>fmtNum(r.open), sort:r=>r.open},
      {key:'high', label:'High', num:true, text:r=>fmtNum(r.high), sort:r=>r.high},
      {key:'low', label:'Low', num:true, text:r=>fmtNum(r.low), sort:r=>r.low},
      {key:'close', label:'Close', num:true, text:r=>fmtNum(r.close), sort:r=>r.close},
      {key:'point_chg', label:'Point Chg.', num:true, text:r=>fmtNum(r.point_chg), sort:r=>r.point_chg, cellClass:r=>pctClass(r.point_chg)},
      {key:'pct_chg', label:'% Chg.', num:true, text:r=>fmtPct(r.pct_chg), sort:r=>r.pct_chg, cellClass:r=>pctClass(r.pct_chg)},
      {key:'turnover', label:'Turnover', num:true, text:r=>fmtMoney(r.turnover), sort:r=>r.turnover},
    ],
    rows: DATA.daily_table
  });
}

/* ---------------- breadth ---------------- */
function breadthStatHtml(label, n, cls){
  return `<div class="breadth-stat ${cls}"><div class="n">${n}</div><div style="font-size:11px;color:var(--text-muted);text-transform:uppercase;">${label}</div></div>`;
}
function renderBreadth(){
  const sb = DATA.sector_breadth, kb = DATA.stock_breadth;
  drawDonut('stockBreadthChart', ['Advancing','Declining','Unchanged'], [kb.advancers, kb.decliners, kb.unchanged],
    [THEME_COLORS[currentTheme()].green, THEME_COLORS[currentTheme()].red, THEME_COLORS[currentTheme()].muted]);
  drawDonut('sectorBreadthChart', ['Advancing','Declining','Unchanged'], [sb.advancers, sb.decliners, sb.unchanged],
    [THEME_COLORS[currentTheme()].green, THEME_COLORS[currentTheme()].red, THEME_COLORS[currentTheme()].muted]);

  document.getElementById('stockBreadthStats').innerHTML =
    breadthStatHtml('Advancing', kb.advancers, 'adv') + breadthStatHtml('Declining', kb.decliners, 'dec') + breadthStatHtml('Unchanged', kb.unchanged, 'unc');
  document.getElementById('sectorBreadthStats').innerHTML =
    breadthStatHtml('Advancing', sb.advancers, 'adv') + breadthStatHtml('Declining', sb.decliners, 'dec') + breadthStatHtml('Unchanged', sb.unchanged, 'unc');
}

/* ---------------- gainers / losers ---------------- */
function stockCols(valueLabel, valueFn){
  return [
    {key:'rank', label:'#', num:true, text:r=>r.rank, sort:r=>r.rank},
    {key:'symbol', label:'Symbol', text:r=>`<b>${escapeHtml(r.symbol)}</b>`, sort:r=>r.symbol},
    {key:'ltp', label:'LTP', num:true, text:r=>fmtNum(r.ltp), sort:r=>r.ltp},
    {key:'pct', label:'% Chg.', num:true, text:r=>fmtPct(r.pct), sort:r=>r.pct, cellClass:r=>pctClass(r.pct)},
    {key:'volume', label:'Volume', num:true, text:r=>fmtInt(r.volume), sort:r=>r.volume},
    {key:'turnover', label:'Turnover', num:true, text:r=>fmtMoney(r.turnover), sort:r=>r.turnover},
    {key:'trans', label:'Trans.', num:true, text:r=>fmtInt(r.trans), sort:r=>r.trans},
  ];
}
function renderGainersLosers(){
  DataTable(document.getElementById('gainersTableRoot'), { pageSize:10, search:true, columns: stockCols(), rows: DATA.gainers });
  DataTable(document.getElementById('losersTableRoot'), { pageSize:10, search:true, columns: stockCols(), rows: DATA.losers });
}

/* ---------------- volume / turnover ---------------- */
function renderRanked(kind){
  const rows = kind==='volume' ? DATA.top_volume : DATA.top_turnover;
  const chartId = kind==='volume' ? 'volumeChart' : 'turnoverChart';
  const tableId = kind==='volume' ? 'volumeTableRoot' : 'turnoverTableRoot';
  const t = THEME_COLORS[currentTheme()];
  const top = rows.slice(0,10);
  drawBarChart(chartId, top.map(r=>r.symbol), top.map(r=>r.value), t.accent);

  const cols = [
    {key:'rank', label:'#', num:true, text:r=>r.rank, sort:r=>r.rank},
    {key:'symbol', label:'Symbol', text:r=>`<b>${escapeHtml(r.symbol)}</b>`, sort:r=>r.symbol},
    {key:'value', label: kind==='volume'?'Volume':'Turnover', num:true, text:r=> kind==='volume' ? fmtInt(r.value) : fmtMoney(r.value), sort:r=>r.value},
    {key:'pct', label:'% Chg.', num:true, text:r=>fmtPct(r.pct), sort:r=>r.pct, cellClass:r=>pctClass(r.pct)},
    {key:'ltp', label:'LTP', num:true, text:r=>fmtNum(r.ltp), sort:r=>r.ltp},
    {key: kind==='volume'?'turnover':'volume', label: kind==='volume'?'Turnover':'Volume', num:true,
      text:r=> kind==='volume' ? fmtMoney(r.turnover) : fmtInt(r.volume), sort:r=> kind==='volume'?r.turnover:r.volume},
    {key:'trans', label:'Trans.', num:true, text:r=>fmtInt(r.trans), sort:r=>r.trans},
  ];
  DataTable(document.getElementById(tableId), { pageSize:10, search:true, columns:cols, rows: rows });
}

/* ---------------- 52-week analysis ---------------- */
function week52Table(root, rows, label){
  if(!rows.length){ root.innerHTML = '<div class="empty-note">No 52-week data available.</div>'; return; }
  let html = '<div class="table-wrap"><table class="data-table"><thead><tr>' +
    `<th>Symbol</th><th class="num">LTP</th><th>${label}</th><th class="num">% Chg.</th><th>Position</th></tr></thead><tbody>`;
  rows.forEach(r=>{
    let pos = null;
    if(r.wk_high!==null && r.wk_low!==null && r.wk_high>r.wk_low && r.ltp!==null){
      pos = Math.max(0, Math.min(100, (r.ltp - r.wk_low) / (r.wk_high - r.wk_low) * 100));
    }
    const posBar = pos===null ? '\u2014' :
      `<div class="pos-bar"><i style="left:calc(${pos}% - 1px);"></i></div>`;
    html += `<tr><td><b>${escapeHtml(r.symbol)}</b></td><td class="num">${fmtNum(r.ltp)}</td>
      <td class="num">${fmtNum(r.price)} (${r.distance>=0?'-':'+'}${fmtNum(Math.abs(r.distance),1)}%)</td>
      <td class="num ${pctClass(r.pct)}">${fmtPct(r.pct)}</td><td>${posBar}</td></tr>`;
  });
  html += '</tbody></table></div>';
  root.innerHTML = html;
}
function renderWeek52(){
  week52Table(document.getElementById('week52HighRoot'), DATA.week52.high, '52W High');
  week52Table(document.getElementById('week52LowRoot'), DATA.week52.low, '52W Low');
}

/* ---------------- sector performance heatmap ---------------- */
function renderSectorHeatmap(){
  const ranked = DATA.sector_breadth.ranked.slice().sort((a,b)=>a.pct-b.pct); // ascending for horizontal bar (top = highest)
  const t = THEME_COLORS[currentTheme()];
  const colors_ = ranked.map(r=> r.pct>=0 ? t.green : t.red);
  drawHBarChart('sectorHeatmapChart', ranked.map(r=>r.sector), ranked.map(r=>r.pct), colors_, Math.max(280, ranked.length*30+60));
}

/* ---------------- sector filter + detail sections ---------------- */
let activeSectorKey = 'all';
function renderSectorFilterBar(){
  const bar = document.getElementById('sectorFilterBar');
  let html = `<button class="chip-btn active" data-key="all">All</button>`;
  DATA.sectors.forEach(s=>{ html += `<button class="chip-btn" data-key="${s.key}">${escapeHtml(s.name)}</button>`; });
  bar.innerHTML = html;
  bar.querySelectorAll('.chip-btn').forEach(btn=>{
    btn.addEventListener('click', ()=>{
      bar.querySelectorAll('.chip-btn').forEach(b=>b.classList.remove('active'));
      btn.classList.add('active');
      const key = btn.getAttribute('data-key');
      activeSectorKey = key;
      if(key==='all'){ document.getElementById('sector-analysis').scrollIntoView({behavior:'smooth'}); }
      else { document.getElementById('sector-'+key).scrollIntoView({behavior:'smooth'}); }
    });
  });
}
function renderSectorSections(){
  const root = document.getElementById('sectorSections');
  root.innerHTML = DATA.sectors.map(s=>`
    <div class="card sector-card" id="sector-${s.key}">
      <div class="sector-card-head">
        <h3>${escapeHtml(s.name)}</h3>
        <span class="rank-badge">Rank #${s.rank||'-'} of ${DATA.sectors.length}</span>
      </div>
      <div class="sector-stats">
        <div><span>Index Level</span><b>${fmtNum(s.index_level)}</b></div>
        <div><span>% Change</span><b class="${pctClass(s.pct_change)}">${fmtPct(s.pct_change)}</b></div>
        <div><span>Turnover</span><b>${fmtMoney(s.turnover)}</b></div>
        <div><span>Advancers</span><b class="pos">${s.advancers}</b></div>
        <div><span>Decliners</span><b class="neg">${s.decliners}</b></div>
        <div><span>Unchanged</span><b>${s.unchanged}</b></div>
      </div>
      <div id="sectorChart_${s.key}" style="width:100%;height:260px;"></div>
      <div class="leader-line">
        ${s.leader_volume ? `Highest volume: <b>${escapeHtml(s.leader_volume.symbol)}</b> (${fmtInt(s.leader_volume.volume)} shares)` : ''}
        ${s.leader_turnover ? ` &nbsp;&middot;&nbsp; Highest turnover: <b>${escapeHtml(s.leader_turnover.symbol)}</b> (${fmtMoney(s.leader_turnover.turnover)})` : ''}
      </div>
      <h4 style="font-size:13px;margin:14px 0 8px;">Top Movers</h4>
      <div id="sectorMovers_${s.key}"></div>
    </div>
  `).join('');

  DATA.sectors.forEach(s=>{
    drawLineChart('sectorChart_'+s.key, s.chart.dates, s.chart.close, s.chart.pct);
    const moversRoot = document.getElementById('sectorMovers_'+s.key);
    if(!s.movers.length){
      moversRoot.innerHTML = '<div class="empty-note">No stock-level data available for this sector on the latest trading date.</div>';
      return;
    }
    DataTable(moversRoot, {
      pageSize:8, search:true,
      columns:[
        {key:'symbol', label:'Symbol', text:r=>`<b>${escapeHtml(r.symbol)}</b>`, sort:r=>r.symbol},
        {key:'ltp', label:'LTP', num:true, text:r=>fmtNum(r.ltp), sort:r=>r.ltp},
        {key:'pct', label:'% Chg.', num:true, text:r=>fmtPct(r.pct), sort:r=>r.pct, cellClass:r=>pctClass(r.pct)},
        {key:'volume', label:'Volume', num:true, text:r=>fmtInt(r.volume), sort:r=>r.volume},
        {key:'turnover', label:'Turnover', num:true, text:r=>fmtMoney(r.turnover), sort:r=>r.turnover},
        {key:'wk_high', label:'52W High', num:true, text:r=>fmtNum(r.wk_high), sort:r=>r.wk_high},
        {key:'wk_low', label:'52W Low', num:true, text:r=>fmtNum(r.wk_low), sort:r=>r.wk_low},
      ],
      rows: s.movers
    });
  });
}

/* ---------------- market scanner ---------------- */
let scannerFilter = 'All';
function refreshScanner(){
  const rows = scannerFilter==='All' ? DATA.scanner_stocks : DATA.scanner_stocks.filter(r=>r.signal===scannerFilter);
  DataTable(document.getElementById('scannerTableRoot'), {
    pageSize:15, search:true,
    columns:[
      {key:'symbol', label:'Symbol', text:r=>`<b>${escapeHtml(r.symbol)}</b>`, sort:r=>r.symbol},
      {key:'sector', label:'Sector', text:r=>escapeHtml(r.sector), sort:r=>r.sector},
      {key:'ltp', label:'LTP', num:true, text:r=>fmtNum(r.ltp), sort:r=>r.ltp},
      {key:'pct', label:'% Chg.', num:true, text:r=>fmtPct(r.pct), sort:r=>r.pct, cellClass:r=>pctClass(r.pct)},
      {key:'volume', label:'Volume', num:true, text:r=>fmtInt(r.volume), sort:r=>r.volume},
      {key:'turnover', label:'Turnover', num:true, text:r=>fmtMoney(r.turnover), sort:r=>r.turnover},
      {key:'volume_ratio', label:'Vol. Ratio', num:true, text:r=>r.volume_ratio!==null?fmtNum(r.volume_ratio,2)+'x':'\u2014', sort:r=>r.volume_ratio},
      {key:'signal', label:'Signal', text:r=>`<span style="font-size:11px;font-weight:700;">${escapeHtml(r.signal)}</span>`, sort:r=>r.signal},
    ],
    rows: rows
  });
}
function renderScanner(){
  const signals = ['All', ...new Set(DATA.scanner_stocks.map(r=>r.signal))];
  const bar = document.getElementById('scannerFilterBar');
  bar.innerHTML = signals.map(s=>`<button class="chip-btn ${s==='All'?'active':''}" data-sig="${escapeHtml(s)}">${escapeHtml(s)}</button>`).join('');
  bar.querySelectorAll('.chip-btn').forEach(btn=>{
    btn.addEventListener('click', ()=>{
      bar.querySelectorAll('.chip-btn').forEach(b=>b.classList.remove('active'));
      btn.classList.add('active');
      scannerFilter = btn.getAttribute('data-sig');
      refreshScanner();
    });
  });
  refreshScanner();
}

/* ---------------- global search ---------------- */
function renderGlobalSearch(){
  const input = document.getElementById('globalSearch');
  const results = document.getElementById('searchResults');
  input.addEventListener('input', ()=>{
    const q = input.value.trim().toUpperCase();
    if(!q){ results.style.display='none'; results.innerHTML=''; return; }
    const matches = DATA.scanner_stocks.filter(r=>r.symbol.toUpperCase().includes(q)).slice(0,20);
    if(!matches.length){ results.style.display='block'; results.innerHTML = '<div class="empty-note">No matching symbol found in the latest session.</div>'; return; }
    results.style.display='block';
    results.innerHTML = matches.map(r=>`
      <div class="search-result-row">
        <span><b>${escapeHtml(r.symbol)}</b> &nbsp;<span style="color:var(--text-faint);">${escapeHtml(r.sector)}</span></span>
        <span>LTP ${fmtNum(r.ltp)} &nbsp; <span class="${pctClass(r.pct)}">${fmtPct(r.pct)}</span> &nbsp; Vol ${fmtInt(r.volume)} &nbsp; ${escapeHtml(r.signal)}</span>
      </div>`).join('');
  });
}

/* ---------------- observations ---------------- */
function renderObservations(){
  document.getElementById('obsList').innerHTML = DATA.observations.map(o=>`<li>${escapeHtml(o)}</li>`).join('');
}

/* ---------------- theme ---------------- */
function initTheme(){
  const saved = localStorage.getItem('nepse-theme');
  if(saved) document.documentElement.setAttribute('data-theme', saved);
  document.getElementById('themeToggle').addEventListener('click', ()=>{
    const cur = document.documentElement.getAttribute('data-theme')==='dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', cur);
    localStorage.setItem('nepse-theme', cur);
    redrawAllCharts();
  });
}

/* ---------------- nav / mobile menu / back to top ---------------- */
function initNav(){
  const links = document.querySelectorAll('#navlinks a');
  const sections = Array.from(links).map(a=>document.querySelector(a.getAttribute('href'))).filter(Boolean);
  const observer = new IntersectionObserver((entries)=>{
    entries.forEach(entry=>{
      if(entry.isIntersecting){
        links.forEach(l=>l.classList.remove('active'));
        const match = document.querySelector(`#navlinks a[href="#${entry.target.id}"]`);
        if(match) match.classList.add('active');
      }
    });
  }, {rootMargin:'-40% 0px -55% 0px'});
  sections.forEach(s=>observer.observe(s));

  const menuToggle = document.getElementById('menuToggle');
  const navlinks = document.getElementById('navlinks');
  menuToggle.addEventListener('click', ()=>navlinks.classList.toggle('open'));
  links.forEach(l=>l.addEventListener('click', ()=>navlinks.classList.remove('open')));

  const backBtn = document.getElementById('backToTop');
  window.addEventListener('scroll', ()=>{ backBtn.style.display = window.scrollY>400 ? 'block' : 'none'; });
  backBtn.addEventListener('click', ()=>window.scrollTo({top:0, behavior:'smooth'}));
}

/* ---------------- boot ---------------- */
function safeCall(fn, label){
  try { fn(); }
  catch(e){ console.error(label + ' failed', e); }
}
function boot(){
  safeCall(renderHeader, 'renderHeader');
  safeCall(renderKPIs, 'renderKPIs');
  safeCall(renderExec, 'renderExec');
  safeCall(renderMarketChart, 'renderMarketChart');
  safeCall(renderBreadth, 'renderBreadth');
  safeCall(renderGainersLosers, 'renderGainersLosers');
  safeCall(()=>renderRanked('volume'), 'renderRanked(volume)');
  safeCall(()=>renderRanked('turnover'), 'renderRanked(turnover)');
  safeCall(renderWeek52, 'renderWeek52');
  safeCall(renderSectorHeatmap, 'renderSectorHeatmap');
  safeCall(renderSectorFilterBar, 'renderSectorFilterBar');
  safeCall(renderSectorSections, 'renderSectorSections');
  safeCall(renderScanner, 'renderScanner');
  safeCall(renderGlobalSearch, 'renderGlobalSearch');
  safeCall(renderObservations, 'renderObservations');
  safeCall(initTheme, 'initTheme');
  safeCall(initNav, 'initNav');
}
document.addEventListener('DOMContentLoaded', boot);
"""

def generate_html_report():
    """Build the interactive HTML report from the same processed
    DataFrames used above for the PDF, and write it to OUTPUT_HTML."""
    payload = build_report_payload()
    payload_json = json.dumps(payload, allow_nan=False)

    html = HTML_TEMPLATE.replace("__REPORT_DATA_JSON__", payload_json)
    html = html.replace("__REPORT_JS__", REPORT_JS)

    OUTPUT_HTML.write_text(html, encoding="utf-8")

    if not OUTPUT_HTML.exists():
        raise RuntimeError(f"HTML generation finished but file was not created: {OUTPUT_HTML}")

    print(f"Created: {OUTPUT_HTML.resolve()}")


try:
    generate_html_report()
except Exception as exc:  # noqa: BLE001 - keep the already-built PDF intact either way
    print(f"WARNING: HTML report generation failed ({exc!r}); the PDF above was still created successfully.")
