"""Progress reports: self-contained HTML (Jinja2) and PDF (reportlab)."""

from __future__ import annotations

import base64
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from jinja2 import Environment, PackageLoader, select_autoescape
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from cpt import __version__
from cpt.pipeline import Assessment
from cpt.preprocessing import resize_to_width, save_image

logger = logging.getLogger(__name__)

_env = Environment(
    loader=PackageLoader("cpt", "templates"),
    autoescape=select_autoescape(["html", "j2"]),
    trim_blocks=True,
    lstrip_blocks=True,
)


@dataclass
class ReportFiles:
    html: Path
    pdf: Path
    current: Path
    panel: Path | None = None
    heatmap: Path | None = None


def _data_uri(image: np.ndarray, width: int = 640) -> str:
    ok, encoded = cv2.imencode(
        ".jpg", resize_to_width(image, width), [cv2.IMWRITE_JPEG_QUALITY, 85]
    )
    if not ok:
        raise ValueError("Could not encode image for the report")
    return "data:image/jpeg;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")


def report_context(
    assessment: Assessment,
    site_name: str | None = None,
    data_note: str | None = None,
    previous_report: str | None = None,
) -> dict[str, Any]:
    """Values used by both the HTML and the PDF templates."""
    result = assessment.result
    comparison = assessment.comparison
    return {
        "title": f"Progress report: site {site_name or result.site_id}",
        "site": site_name or result.site_id,
        "result": result,
        "estimate": result.estimate,
        "metrics": result.comparison,
        "data_note": data_note,
        "previous_report": previous_report,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "version": __version__,
        "current_uri": _data_uri(assessment.image),
        "panel_uri": _data_uri(comparison.panel(), 1440) if comparison else None,
    }


def render_html(context: dict[str, Any]) -> str:
    return _env.get_template("report.html.j2").render(**context)


def _pdf_table(rows: list[list[Any]], widths: list[float], style: ParagraphStyle) -> Table:
    data = [[Paragraph(str(cell), style) for cell in row] for row in rows]
    table = Table(data, colWidths=widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8edf2")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b8c2cc")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    return table


def render_pdf(
    context: dict[str, Any], path: Path, current_path: Path, panel_path: Path | None
) -> Path:
    """Write a PDF version of the report."""
    styles = getSampleStyleSheet()
    small = ParagraphStyle("small", parent=styles["BodyText"], fontSize=8, leading=10)
    result = context["result"]
    estimate = context["estimate"]
    metrics = context["metrics"]
    width = A4[0] - 30 * mm
    story: list[Any] = [Paragraph(context["title"], styles["Title"])]
    if context["data_note"]:
        story.append(Paragraph(f"<b>Note:</b> {context['data_note']}", styles["BodyText"]))
    story.append(
        Paragraph(
            f"Capture <b>{result.image_name}</b>, {result.captured_at:%Y-%m-%d %H:%M}. "
            f"Decision: <b>{result.decision.replace('_', ' ')}</b>. {result.message}",
            styles["BodyText"],
        )
    )
    if estimate is not None:
        percent = "n/a" if estimate.percent is None else f"{estimate.percent:.1f}%"
        story.append(
            Paragraph(
                f"Estimated completion: <b>{percent}</b> (approximate). Stage: "
                f"<b>{estimate.stage or 'unknown'}</b> ({estimate.stage_source}).",
                styles["Heading2"],
            )
        )
        for warning in estimate.warnings:
            story.append(Paragraph(f"Warning: {warning}", small))
    story.append(Spacer(1, 4 * mm))
    picture, picture_width = (panel_path, width) if panel_path else (current_path, width * 0.6)
    pixel_w, pixel_h = ImageReader(str(picture)).getSize()
    story.append(Image(str(picture), width=picture_width, height=picture_width * pixel_h / pixel_w))
    story.append(Spacer(1, 4 * mm))
    if metrics is not None:
        story.append(Paragraph("Comparison with the previous capture", styles["Heading3"]))
        rows = [
            ["Metric", "Value"],
            ["Alignment", f"{metrics.alignment_method} ({metrics.alignment_inliers} inliers)"],
            ["SSIM (eq. 5)", f"{metrics.ssim:.4f}"],
            ["Changed area", f"{metrics.change_ratio:.2%}"],
            [
                "Edge density (prev / curr)",
                f"{metrics.edge_density_previous:.4f} / {metrics.edge_density_current:.4f}",
            ],
            [
                "Template cells changed",
                f"{metrics.template_cells_changed} / {metrics.template_cells_total}",
            ],
            ["Changed regions", str(len(metrics.changed_regions))],
        ]
        story.append(_pdf_table(rows, [width * 0.4, width * 0.6], small))
    if estimate is not None:
        story.append(Paragraph("Rules", styles["Heading3"]))
        rows = [["Rule", "Fired", "Effect", "Explanation"]] + [
            [r.rule, "yes" if r.fired else "no", r.effect, r.explanation] for r in estimate.rules
        ]
        story.append(
            _pdf_table(rows, [width * 0.18, width * 0.08, width * 0.18, width * 0.56], small)
        )
    story.append(Spacer(1, 4 * mm))
    story.append(
        Paragraph(
            f"Generated {context['generated_at']} by construction-progress-tracker "
            f"{context['version']}. Percentages are rule-based approximations.",
            small,
        )
    )
    SimpleDocTemplate(
        str(path), pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, title=context["title"]
    ).build(story)
    return path


def write_report(
    assessment: Assessment,
    out_dir: str | Path,
    site_name: str | None = None,
    data_note: str | None = None,
) -> ReportFiles:
    """Write ``report.html``, ``report.pdf`` and the images they show into ``out_dir``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    current = save_image(out_dir / "current.jpg", resize_to_width(assessment.image, 640))
    panel = heatmap = None
    if assessment.comparison is not None:
        panel = save_image(out_dir / "comparison.jpg", assessment.comparison.panel())
        heatmap = save_image(out_dir / "heatmap.jpg", assessment.comparison.heatmap())
    context = report_context(assessment, site_name, data_note)
    html = out_dir / "report.html"
    html.write_text(render_html(context), encoding="utf-8")
    pdf = render_pdf(context, out_dir / "report.pdf", current, panel)
    logger.info("Report written to %s", out_dir)
    return ReportFiles(html=html, pdf=pdf, current=current, panel=panel, heatmap=heatmap)
