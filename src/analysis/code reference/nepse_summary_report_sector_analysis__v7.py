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
    # Page number is drawn by NumberedCanvas.draw_page_number() once the
    # total page count is known (see below); this centered slot is
    # reserved for it here so it sits alongside the existing footer text.
    canvas.restoreState()


class NumberedCanvas(pdfcanvas.Canvas):
    """Canvas that adds 'Page X of Y' to every page's footer once the
    total page count is known (item 10). Works with SimpleDocTemplate's
    multiBuild by buffering each page and stamping it during save()."""

    def __init__(self, *args, **kwargs):
        pdfcanvas.Canvas.__init__(self, *args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_page_number(total_pages)
            pdfcanvas.Canvas.showPage(self)
        pdfcanvas.Canvas.save(self)

    def _draw_page_number(self, total_pages):
        self.saveState()
        self.setFont("Helvetica", 7.5)
        self.setFillColor(colors.HexColor("#98A2B3"))
        self.drawCentredString(
            PAGE_W / 2, 7 * mm,
            f"Page {self._pageNumber} of {total_pages}",
        )
        self.restoreState()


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
            create_sector_top_gainer_loser_section(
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
        "LTP", "VWAP", "Trans.", "Range", "Range %",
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
    filtered_stock_df["Pct Change"] = filtered_stock_df["Diff %"]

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

        # Cells with no corresponding stock (fewer than TOP_N gainers
        # or losers, or zero on one side) render as an em dash in grey
        # rather than blank white space. Track which rows are dashes
        # so the styling pass below can grey/italicize them instead of
        # applying gainer/loser value formatting and green/red color.
        empty_gainer_rows = []
        empty_loser_rows = []

        for i in range(max_len):
            has_gainer = i < len(gainer_rows)
            has_loser = i < len(loser_rows)
            gainer_symbol, gainer_value = gainer_rows[i] if has_gainer else ("—", None)
            loser_symbol, loser_value = loser_rows[i] if has_loser else ("—", None)

            row_number = len(rows)
            if not has_gainer:
                empty_gainer_rows.append(row_number)
            if not has_loser:
                empty_loser_rows.append(row_number)

            rows.append([
                str(i + 1),
                gainer_symbol,
                gainer_value,
                loser_symbol,
                loser_value,
            ])

        if max_len == 0:
            # Both sides empty for this date — keep a single placeholder
            # row instead of a header-only table that looks broken.
            empty_gainer_rows.append(1)
            empty_loser_rows.append(1)
            rows.append(["—", "—", None, "—", None])

        # Format metric values before creating the ReportLab table.
        for row_index in range(1, len(rows)):
            gainer_value = rows[row_index][2]
            loser_value = rows[row_index][4]

            if gainer_value is not None:
                if metric == "pct":
                    rows[row_index][2] = f"{float(gainer_value):+.2f}%"
                elif metric == "volume":
                    rows[row_index][2] = f"{float(gainer_value):,.0f}"
                else:
                    rows[row_index][2] = format_sector_turnover(gainer_value)
            else:
                rows[row_index][2] = "—"

            if loser_value is not None:
                if metric == "pct":
                    rows[row_index][4] = f"{float(loser_value):+.2f}%"
                elif metric == "volume":
                    rows[row_index][4] = f"{float(loser_value):,.0f}"
                else:
                    rows[row_index][4] = format_sector_turnover(loser_value)
            else:
                rows[row_index][4] = "—"

        table = Table(
            rows,
            colWidths=[12 * mm, 39 * mm, 38 * mm, 39 * mm, 38 * mm],
            repeatRows=1,
        )

        table_style = [
            # Date + group header.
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
        ]

        empty_gainer_set = set(empty_gainer_rows)
        empty_loser_set = set(empty_loser_rows)
        grey = colors.HexColor("#98A2B3")

        # Explicit green/red formatting for real values; grey/italic
        # em dashes for cells with no corresponding stock.
        for row_index in range(1, len(rows)):
            if row_index in empty_gainer_set:
                table_style += [
                    ("TEXTCOLOR", (1, row_index), (2, row_index), grey),
                    ("FONTNAME", (1, row_index), (2, row_index), "Helvetica-Oblique"),
                ]
            else:
                table_style += [
                    ("TEXTCOLOR", (2, row_index), (2, row_index), colors.HexColor("#198754")),
                    ("FONTNAME", (2, row_index), (2, row_index), "Helvetica-Bold"),
                ]

            if row_index in empty_loser_set:
                table_style += [
                    ("TEXTCOLOR", (3, row_index), (4, row_index), grey),
                    ("FONTNAME", (3, row_index), (4, row_index), "Helvetica-Oblique"),
                ]
            else:
                table_style += [
                    ("TEXTCOLOR", (4, row_index), (4, row_index), colors.HexColor("#C0392B")),
                    ("FONTNAME", (4, row_index), (4, row_index), "Helvetica-Bold"),
                ]

        table.setStyle(TableStyle(table_style))

        # A short note when one whole side is empty for this date, so
        # it reads as real market data rather than a missing-data bug.
        note = None
        if len(gainer_rows) == 0 and len(loser_rows) > 0:
            note = "No advancing stocks in this sector today."
        elif len(loser_rows) == 0 and len(gainer_rows) > 0:
            note = "No declining stocks in this sector today."
        elif len(gainer_rows) == 0 and len(loser_rows) == 0:
            note = "No advancing or declining stocks in this sector today."

        tables.append((table, note))

    return tables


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

        for i, (metric_table, note) in enumerate(metric_tables):
            flowables.append(metric_table)
            if note:
                flowables.append(Spacer(1, 2))
                flowables.append(Paragraph(note, empty_note_style))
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
        Spacer(1, 4),
    ]

    if sector_latest_df.empty:
        flowables.extend(build_no_data_breadth_card())
        return flowables

    # Market breadth for this sector, shown just above its
    # gainer/loser tables.
    flowables.extend(build_stock_breadth_card(compute_stock_breadth(sector_latest_df)))
    flowables.append(Spacer(1, 6))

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

        for metric_table, note in metric_tables:
            flowables.append(metric_table)
            if note:
                flowables.append(Spacer(1, 2))
                flowables.append(Paragraph(note, empty_note_style))

        flowables.append(Spacer(1, 8))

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
    passes."""

    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph) and flowable.style.name == section_style.name:
            text = flowable.getPlainText()
            if text.endswith("— Sector Analysis"):
                sector_label = text.replace("— Sector Analysis", "").strip()
                self.notify("TOCEntry", (0, sector_label, self.page))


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
story.append(Paragraph("Jump straight to any sector's analysis.", subtitle_style))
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

    # One separate page for every sector. The page break is added only
    # after ALL content belonging to the current sector.
    if sector_position < len(sector_names) - 1:
        story.append(PageBreak())


doc.multiBuild(story, onFirstPage=footer, onLaterPages=footer, canvasmaker=NumberedCanvas)

if not OUTPUT_PDF.exists():
    raise RuntimeError(f"PDF generation finished but file was not created: {OUTPUT_PDF}")

print(f"Created: {OUTPUT_PDF.resolve()}")