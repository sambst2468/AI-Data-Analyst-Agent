import io
import json
import logging
import re
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, StyleSheet1, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    CondPageBreak,
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from app.formatting import format_number, format_table_for_display
from app.schemas.answer import AnswerHistoryItem
from app.schemas.dataset import CleaningMetadata, DatasetProfile

_FONTS_DIR = Path(__file__).resolve().parent / "fonts"
_FONT_REGULAR = "DejaVuSans"
_FONT_BOLD = "DejaVuSans-Bold"
_MAX_PDF_TABLE_ROWS = 20
_MAX_PDF_TABLE_COLS = 8
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SECTION_MIN_HEIGHT_PT = 120.0
_ANALYSIS_START_MIN_HEIGHT_PT = 140.0
_SQL_BLOCK_MIN_HEIGHT_PT = 160.0

logger = logging.getLogger("app.reports")

ChartRenderer = Callable[[dict[str, Any]], bytes]


def _draw_page_footer(pdf_canvas: Any, _doc: Any) -> None:
    pdf_canvas.saveState()
    pdf_canvas.setFont(_FONT_REGULAR, 8)
    pdf_canvas.setFillColor(colors.HexColor("#4b5563"))
    page_text = f"Page {pdf_canvas.getPageNumber()}"
    pdf_canvas.drawRightString(float(letter[0]) - 0.65 * inch, 0.4 * inch, page_text)
    pdf_canvas.restoreState()


def ensure_unicode_fonts() -> None:
    """Register bundled DejaVu Sans fonts idempotently for Unicode PDF rendering."""
    registered = set(pdfmetrics.getRegisteredFontNames())
    regular_path = _FONTS_DIR / "DejaVuSans.ttf"
    bold_path = _FONTS_DIR / "DejaVuSans-Bold.ttf"
    if not regular_path.exists() or not bold_path.exists():
        raise RuntimeError(f"Bundled Unicode fonts are missing in {_FONTS_DIR}.")

    if _FONT_REGULAR not in registered:
        pdfmetrics.registerFont(TTFont(_FONT_REGULAR, str(regular_path)))
    if _FONT_BOLD not in registered:
        pdfmetrics.registerFont(TTFont(_FONT_BOLD, str(bold_path)))
    registerFontFamily(_FONT_REGULAR, normal=_FONT_REGULAR, bold=_FONT_BOLD)


def escape_pdf_text(value: Any, *, preserve_newlines: bool = False) -> str:
    """Escape text for ReportLab Paragraph XML while preserving characters safely."""
    cleaned = _CONTROL_CHARS_RE.sub(" ", str(value))
    escaped = xml_escape(cleaned)
    if preserve_newlines:
        return escaped.replace("\r\n", "\n").replace("\r", "\n").replace("\n", "<br/>")
    return " ".join(escaped.splitlines())


def render_plotly_chart_png(chart_payload: dict[str, Any]) -> bytes:
    """Render a Plotly figure dict to PNG bytes using Kaleido/Chrome in a child process."""
    script = (
        "import sys, plotly.io as pio; "
        "fig = pio.from_json(sys.stdin.read()); "
        "sys.stdout.buffer.write(pio.to_image(fig, format='png', width=800, height=450, scale=2))"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        input=json.dumps(chart_payload).encode("utf-8"),
        capture_output=True,
        timeout=60,
        check=True,
    )
    return completed.stdout


def _build_styles() -> dict[str, ParagraphStyle]:
    base_styles: StyleSheet1 = getSampleStyleSheet()
    normal = ParagraphStyle(
        "ReportBody",
        parent=base_styles["Normal"],
        fontName=_FONT_REGULAR,
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#1f2937"),
        spaceAfter=4,
    )
    heading1 = ParagraphStyle(
        "ReportTitle",
        parent=base_styles["Heading1"],
        fontName=_FONT_BOLD,
        fontSize=16,
        leading=20,
        textColor=colors.HexColor("#111827"),
        spaceAfter=6,
        keepWithNext=True,
    )
    heading2 = ParagraphStyle(
        "ReportSection",
        parent=base_styles["Heading2"],
        fontName=_FONT_BOLD,
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#111827"),
        spaceBefore=10,
        spaceAfter=4,
        keepWithNext=True,
    )
    muted = ParagraphStyle(
        "ReportMuted",
        parent=normal,
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor("#4b5563"),
    )
    label = ParagraphStyle(
        "ReportLabel",
        parent=muted,
        fontName=_FONT_BOLD,
        textColor=colors.HexColor("#374151"),
        keepWithNext=True,
    )
    code_style = ParagraphStyle(
        "ReportCode",
        parent=normal,
        fontName=_FONT_REGULAR,
        fontSize=8.0,
        leading=11,
        backColor=colors.HexColor("#f3f4f6"),
        borderPadding=4,
        splitLongWords=True,
    )
    cell_style = ParagraphStyle(
        "ReportTableCell",
        parent=normal,
        fontSize=8.0,
        leading=10.5,
        spaceAfter=0,
        splitLongWords=True,
    )
    cell_header = ParagraphStyle(
        "ReportTableHeader",
        parent=cell_style,
        fontName=_FONT_BOLD,
        textColor=colors.HexColor("#111827"),
    )
    return {
        "title": heading1,
        "section": heading2,
        "body": normal,
        "muted": muted,
        "label": label,
        "code": code_style,
        "cell": cell_style,
        "cell_header": cell_header,
    }


def _compute_col_widths(
    columns: list[str],
    formatted_rows: list[list[str]],
    usable_width: float,
) -> list[float]:
    weights: list[float] = []
    for idx, col in enumerate(columns):
        cell_lengths = [len(col)] + [
            min(len(row[idx]), 40) for row in formatted_rows if idx < len(row)
        ]
        weights.append(float(max(6, max(cell_lengths))))
    total_weight = sum(weights) or float(len(columns))
    return [usable_width * (weight / total_weight) for weight in weights]


def _extract_iqr_bounds_note(assumptions: list[str], answer_text: str) -> str | None:
    for item in assumptions:
        if item.lower().startswith("normal iqr bounds"):
            return item
    match = re.search(r"outside the usual range of ([^:]+):", answer_text)
    if match:
        return f"Normal IQR range: {match.group(1)}"
    return None


def _build_result_table(
    columns: list[str],
    rows: list[list[Any]],
    styles: dict[str, ParagraphStyle],
    usable_width: float,
    *,
    bounds_note: str | None = None,
) -> list[Any]:
    if not columns or not rows:
        return []

    formatted_cols, formatted_rows = format_table_for_display(columns, rows)
    display_cols = formatted_cols[:_MAX_PDF_TABLE_COLS]
    display_rows = [row[:_MAX_PDF_TABLE_COLS] for row in formatted_rows[:_MAX_PDF_TABLE_ROWS]]

    table_data: list[list[Paragraph]] = [
        [Paragraph(escape_pdf_text(col), styles["cell_header"]) for col in display_cols]
    ]
    for row in display_rows:
        padded_row = list(row) + [""] * max(0, len(display_cols) - len(row))
        table_data.append(
            [
                Paragraph(escape_pdf_text(cell), styles["cell"])
                for cell in padded_row[: len(display_cols)]
            ]
        )

    col_widths = _compute_col_widths(display_cols, display_rows, usable_width)
    table = Table(table_data, colWidths=col_widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e5e7eb")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d1d5db")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )

    block: list[Any] = []
    if bounds_note:
        block.append(Paragraph(escape_pdf_text(bounds_note), styles["label"]))
    block.append(table)

    notes: list[str] = []
    if len(rows) > _MAX_PDF_TABLE_ROWS:
        notes.append(f"Showing first {_MAX_PDF_TABLE_ROWS} of {len(rows):,} rows.")
    if len(columns) > _MAX_PDF_TABLE_COLS:
        notes.append(f"Showing first {_MAX_PDF_TABLE_COLS} of {len(columns):,} columns.")
    if notes:
        block.append(Spacer(1, 3))
        block.append(Paragraph(escape_pdf_text(" ".join(notes)), styles["muted"]))
    return [KeepTogether(block)]


def build_pdf_report(
    *,
    output_path: Path,
    title: str,
    dataset_name: str,
    sheet_name: str | None,
    profile: DatasetProfile,
    cleaning_metadata: CleaningMetadata,
    answers: list[AnswerHistoryItem],
    generated_at: datetime | None = None,
    chart_renderer: ChartRenderer | None = None,
) -> Path:
    """Build a formatted, XML-escaped, Unicode-safe PDF report at output_path."""
    ensure_unicode_fonts()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    styles = _build_styles()
    renderer = chart_renderer or render_plotly_chart_png
    timestamp = (generated_at or datetime.now(UTC)).strftime("%Y-%m-%d %H:%M UTC")

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title=title,
    )
    frame_width = max(100.0, float(doc.width) - 12.0)

    story: list[Any] = [
        Paragraph(escape_pdf_text(title), styles["title"]),
        Paragraph(f"Generated: {escape_pdf_text(timestamp)}", styles["muted"]),
        Spacer(1, 8),
        CondPageBreak(_SECTION_MIN_HEIGHT_PT),
        Paragraph("Dataset Summary", styles["section"]),
    ]

    sheet_info = f" | Sheet: {escape_pdf_text(sheet_name)}" if sheet_name else ""
    summary_line = (
        f"File: {escape_pdf_text(dataset_name)}{sheet_info} | "
        f"Rows: {format_number(profile.rows)} | Columns: {format_number(profile.cols)} | "
        f"Exact duplicate rows: {format_number(profile.duplicate_rows)}"
    )
    story.append(Paragraph(summary_line, styles["body"]))

    col_summary = ", ".join(f"{col.name} ({col.inferred_type})" for col in profile.columns[:25])
    if len(profile.columns) > 25:
        col_summary = f"{col_summary}, ..."
    story.append(Paragraph(f"Columns: {escape_pdf_text(col_summary)}", styles["muted"]))

    story.append(CondPageBreak(_SECTION_MIN_HEIGHT_PT))
    story.append(Paragraph("Data Quality Notes", styles["section"]))
    quality_notes = [
        (
            f"{step.action} ({step.column}): {step.details}"
            if step.column
            else f"{step.action}: {step.details}"
        )
        for step in cleaning_metadata.steps
    ] + list(cleaning_metadata.warnings)
    if quality_notes:
        for note in quality_notes[:20]:
            story.append(Paragraph(f"- {escape_pdf_text(note)}", styles["body"]))
    else:
        story.append(
            Paragraph("No data quality warnings recorded during cleaning.", styles["body"])
        )

    story.append(CondPageBreak(_ANALYSIS_START_MIN_HEIGHT_PT))
    story.append(Paragraph("Analysis Results", styles["section"]))
    if not answers:
        story.append(Paragraph("No analysis results included.", styles["body"]))

    for idx, item in enumerate(answers, start=1):
        resp = item.response
        if idx > 1:
            story.append(CondPageBreak(_SECTION_MIN_HEIGHT_PT))
        answer_text = resp.text.strip() or "(No summary text)"
        story.append(Paragraph(f"Q{idx}: {escape_pdf_text(item.question)}", styles["section"]))
        story.append(
            Paragraph(escape_pdf_text(answer_text, preserve_newlines=True), styles["body"])
        )

        if resp.chart is not None:
            try:
                png_bytes = renderer(resp.chart)
                story.append(Spacer(1, 4))
                chart_width = min(frame_width, 6.2 * inch)
                chart_height = chart_width * 0.5625
                story.append(Image(io.BytesIO(png_bytes), width=chart_width, height=chart_height))
                story.append(Spacer(1, 4))
            except subprocess.CalledProcessError as exc:
                stderr_tail = (exc.stderr or b"").decode("utf-8", errors="replace").strip()[-500:]
                logger.warning(
                    "Chart image rendering failed (%s): %s",
                    exc.returncode,
                    stderr_tail or exc,
                )
                story.append(
                    Paragraph(
                        "Chart unavailable: chart image could not be rendered because Chrome or "
                        "Kaleido is unavailable in this environment.",
                        styles["muted"],
                    )
                )
            except Exception as exc:
                logger.warning("Chart image rendering failed; using fallback notice: %s", exc)
                story.append(
                    Paragraph(
                        "Chart unavailable: chart image could not be rendered because Chrome or "
                        "Kaleido is unavailable in this environment.",
                        styles["muted"],
                    )
                )

        if resp.columns and resp.rows:
            is_anom_table = "identifier" in resp.columns and "value" in resp.columns
            bounds_note = (
                _extract_iqr_bounds_note(resp.assumptions, resp.text) if is_anom_table else None
            )
            story.append(Spacer(1, 4))
            story.append(CondPageBreak(_SECTION_MIN_HEIGHT_PT))
            story.extend(
                _build_result_table(
                    resp.columns,
                    resp.rows,
                    styles,
                    frame_width,
                    bounds_note=bounds_note,
                )
            )

        if resp.code:
            story.append(Spacer(1, 4))
            story.append(CondPageBreak(_SQL_BLOCK_MIN_HEIGHT_PT))
            engine_label = escape_pdf_text((resp.engine or "query").upper())
            code_block = [
                Paragraph(f"Query ({engine_label}):", styles["label"]),
                Paragraph(escape_pdf_text(resp.code, preserve_newlines=True), styles["code"]),
            ]
            if len(resp.code.splitlines()) <= 25:
                story.append(KeepTogether(code_block))
            else:
                story.extend(code_block)

        if resp.assumptions:
            story.append(Spacer(1, 4))
            story.append(CondPageBreak(_SECTION_MIN_HEIGHT_PT))
            assumption_block = [Paragraph("Assumptions:", styles["label"])]
            for assumption in resp.assumptions:
                assumption_block.append(
                    Paragraph(f"- {escape_pdf_text(assumption)}", styles["body"])
                )
            story.append(KeepTogether(assumption_block))

        if resp.insights:
            story.append(Spacer(1, 4))
            story.append(CondPageBreak(_SECTION_MIN_HEIGHT_PT))
            insight_block = [Paragraph("Insights:", styles["label"])]
            for insight in resp.insights:
                itype = escape_pdf_text(str(insight.get("type", "observation")))
                itext = escape_pdf_text(str(insight.get("text", "")))
                insight_block.append(Paragraph(f"- [{itype}] {itext}", styles["body"]))
            story.append(KeepTogether(insight_block))

        story.append(Spacer(1, 8))

    story.append(CondPageBreak(_SECTION_MIN_HEIGHT_PT))
    story.append(
        KeepTogether(
            [
                Paragraph("Limitations", styles["section"]),
                Paragraph(
                    "All metrics and tables are computed strictly from the cleaned uploaded "
                    "dataset using read-only queries and deterministic statistical engines. Query "
                    "results are capped at 1,000 rows overall and PDF tables display up to 20 "
                    "rows per question. Observed patterns or anomalies reflect statistical "
                    "associations, not proven causation.",
                    styles["muted"],
                ),
            ]
        )
    )

    doc.build(story, onFirstPage=_draw_page_footer, onLaterPages=_draw_page_footer)
    return output_path
