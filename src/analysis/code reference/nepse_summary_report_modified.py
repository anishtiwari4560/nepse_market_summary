"""
NEPSE Daily Summary Report
Generates: YYYY-MM-DD-nepse_summary.pdf

Run from the analysis folder/project environment where the original
CSV path from nepse_analysis.ipynb is available.
"""

from pathlib import Path
from datetime import date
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
# Each sector is reported separately — sectors are NOT combined.
# ============================================================
SECTOR_CSV_PATH = PROJECT_ROOT / "data" / "raw" / "sector_summary" / "sector_data.csv"
SECTOR_RECENT_DAYS = 7
SECTOR_CHART_DIR = OUTPUT_DIR / "sector_report_charts"
SECTOR_CHART_DIR.mkdir(parents=True, exist_ok=True)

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


def create_sector_report_section(sector_df, sector):
    """
    Create the PDF section for ONE sector.

    Layout:
        Row 1 -> short summary table
        Row 2 -> index level chart
        Row 3 -> percentage-change chart

    Every sector gets its own page/section.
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
    pct_x, pct_y = smooth_xy(
        x, pct_values.to_numpy(dtype=float)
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
    # ROW 2 + ROW 3 — CREATE ONE IMAGE CONTAINING BOTH CHARTS
    # --------------------------------------------------------
    chart_path = SECTOR_CHART_DIR / f"{sector}_report.png"

    fig, (ax_index, ax_pct) = plt.subplots(
        2, 1,
        figsize=(10.5, 6.2),
        dpi=180,
        gridspec_kw={"height_ratios": [1, 1]},
    )

    # ROW 2 — Index level
    ax_index.scatter(
        x, close_values, s=25, zorder=3, label="Daily close"
    )
    ax_index.plot(
        index_x, index_y, linewidth=2.2, label="Index level"
    )
    ax_index.set_title(
        f"{sector.replace('_', ' ')} — Index Level",
        fontsize=12,
        fontweight="bold",
        loc="left",
    )
    ax_index.set_ylabel("Index Level")
    ax_index.set_xticks(x)
    ax_index.set_xticklabels(
        dates.dt.strftime("%d %b"), rotation=45, ha="right"
    )
    ax_index.grid(axis="y", linestyle="--", alpha=0.25)
    ax_index.spines["top"].set_visible(False)
    ax_index.spines["right"].set_visible(False)
    ax_index.legend(fontsize=7)

    # ROW 3 — Percentage change
    ax_pct.axhline(0, linewidth=1, linestyle="--")
    ax_pct.scatter(
        x, pct_values, s=25, zorder=3, label="Daily % change"
    )
    ax_pct.plot(
        pct_x, pct_y, linewidth=2.2, label="% change"
    )
    ax_pct.set_title(
        f"{sector.replace('_', ' ')} — Percentage Change",
        fontsize=12,
        fontweight="bold",
        loc="left",
    )
    ax_pct.set_ylabel("Change (%)")
    ax_pct.set_xticks(x)
    ax_pct.set_xticklabels(
        dates.dt.strftime("%d %b"), rotation=45, ha="right"
    )
    ax_pct.grid(axis="y", linestyle="--", alpha=0.25)
    ax_pct.spines["top"].set_visible(False)
    ax_pct.spines["right"].set_visible(False)
    ax_pct.legend(fontsize=7)

    fig.tight_layout()
    fig.savefig(
        chart_path,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)

    # Keep the table + both charts together as one sector section.
    return [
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
        Image(str(chart_path), width=178 * mm, height=105 * mm),
    ]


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
        f"{latest.get('NEPSE_Point Change', 0):+.2f} points",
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
    f"({latest.get('NEPSE_Point Change', 0):+.2f} points). "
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
        f"{r.get('NEPSE_Point Change', 0):+,.2f}",
        f"{r['NEPSE_Pct Change']:+.2f}%",
        f"{r['NEPSE_Turnover'] / 1e9:.2f}B",
    ])

daily_table = Table(
    table_data,
    colWidths=[25*mm, 21*mm, 21*mm, 21*mm, 21*mm, 25*mm, 22*mm, 27*mm],
    repeatRows=1,
)

daily_table.setStyle(TableStyle([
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
]))

story.append(daily_table)
story.append(Spacer(1, 12))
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
# The existing NEPSE summary report above is kept unchanged.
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
    sector_section = create_sector_report_section(
        sector_data,
        sector,
    )
    story.extend(sector_section)

    # One separate page for every sector.
    if sector_position < len(sector_names) - 1:
        story.append(PageBreak())


doc.build(story, onFirstPage=footer, onLaterPages=footer)

if not OUTPUT_PDF.exists():
    raise RuntimeError(f"PDF generation finished but file was not created: {OUTPUT_PDF}")

print(f"Created: {OUTPUT_PDF.resolve()}")