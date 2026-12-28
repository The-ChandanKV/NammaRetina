"""Standardized NammaRetina screening PDFs, using the same data as the web UI."""
from __future__ import annotations

from io import BytesIO
import logging
import os
import tempfile
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import CondPageBreak, Flowable, KeepTogether, SimpleDocTemplate, Paragraph, Table, TableStyle

from reporting import build_report_context, pdf_filename

logger = logging.getLogger(__name__)


# Match the live viewers. Grad-CAM uses JET, simulation uses a different scale,
# and LIME represents two directions rather than continuous intensity.
_GRADCAM = ("#000080", "#0000ff", "#00ffff", "#ffff00", "#ff0000", "#800000")
_SIMULATION = ("#0dcc8c", "#f28c14")


def _preview(source, label):
    """Decode now so a damaged optional image cannot abort document layout."""
    if source is None:
        return None
    try:
        with Image.open(source) as image:
            image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            stream = BytesIO()
            # Keep the small LIME region boundaries lossless.
            if label == "LIME":
                image.convert("RGB").save(stream, format="PNG")
            else:
                image.convert("RGB").save(stream, format="JPEG", quality=93, subsampling=0)
            stream.seek(0)
            return ImageReader(stream)
    except Exception:
        logger.warning("Could not embed %s", label)
        return None


class _ScanPair(Flowable):
    """Two full, aspect-preserving scans with labels and keys on the same page."""

    def __init__(self, left, right):
        super().__init__()
        self.height = 248
        self.views = [(label, _preview(source, label), caption)
                      for label, source, caption in (left, right)]

    def wrap(self, availWidth, availHeight):
        self.width = availWidth
        return self.width, self.height

    def _legend(self, label, width):
        canvas = self.canv
        canvas.setFillColor(colors.HexColor("#516770"))
        canvas.setFont("Helvetica", 8)
        if label == "Original scan":
            canvas.drawString(0, 38, "Retinal photograph without highlights")
        elif label == "LIME":
            for x, colour, symbol, meaning in (
                (0, "#00775c", "+", "Teal supports the grade"),
                (width / 2, "#bb3535", "-", "Red counts against it"),
            ):
                canvas.setFillColor(colors.HexColor(colour))
                canvas.circle(x + 5, 41, 5, fill=1, stroke=0)
                canvas.setFillColor(colors.white)
                canvas.setFont("Helvetica-Bold", 9)
                canvas.drawCentredString(x + 5, 38, symbol)
                canvas.setFillColor(colors.HexColor("#516770"))
                canvas.setFont("Helvetica", 8)
                canvas.drawString(x + 13, 38, meaning)
        else:
            gradcam = label == "Grad-CAM"
            canvas.drawString(0, 38, "Weaker response" if gradcam else "Lower attention")
            canvas.drawRightString(width, 38, "Stronger response" if gradcam else "Higher attention")
            canvas.saveState()
            path = canvas.beginPath()
            path.roundRect(67, 39, width - 139, 4, 2)
            canvas.clipPath(path, stroke=0)
            palette = _GRADCAM if gradcam else _SIMULATION
            canvas.linearGradient(67, 39, width - 72, 39, [colors.HexColor(c) for c in palette],
                                  positions=[0, .125, .375, .625, .875, 1] if gradcam else None)
            canvas.restoreState()

    def draw(self):
        canvas = self.canv
        width = (self.width - 20) / 2
        for index, (label, image, caption) in enumerate(self.views):
            canvas.saveState()
            canvas.translate(index * (width + 20), 0)
            canvas.setFillColor(colors.HexColor("#142f35"))
            canvas.setFont("Helvetica-Bold", 11)
            canvas.drawString(0, 234, label)
            if image:
                canvas.setFillColor(colors.HexColor("#090e10"))
                canvas.roundRect(0, 54, width, 170, 7, fill=1, stroke=0)
                canvas.drawImage(image, 0, 54, width, 170, preserveAspectRatio=True, anchor="c")
                self._legend(label, width)
            else:
                canvas.setFillColor(colors.HexColor("#eff4f4"))
                canvas.roundRect(0, 54, width, 170, 7, fill=1, stroke=0)
                canvas.setFillColor(colors.HexColor("#516770"))
                canvas.setFont("Helvetica", 9)
                canvas.drawCentredString(width / 2, 136, "Image unavailable for this examination.")
                caption = ("Generate LIME in Explain AI decision, then download the report again."
                           if label == "LIME" else "No image was available at export.")
            note = Paragraph(caption, ParagraphStyle("ScanNote", fontName="Helvetica", fontSize=9,
                             leading=11, textColor=colors.HexColor("#344d53")))
            _, height = note.wrap(width, 36)
            note.drawOn(canvas, 0, 29 - height)
            canvas.restoreState()


def generate_pdf(
    report_id: int, patient: dict, severity: int, severity_label: str,
    confidence: float, recommendation: str, llm_summary: str,
    heatmap_path: str | None = None, progression_graph_path: str | None = None,
    simulation_path: str | None = None, report_date: str | None = None,
    output_dir: str | None = None, report_context: dict | None = None,
    image_path: str | None = None, lime_png: bytes | None = None,
) -> str:
    """Render all eight report sections, including explicit missing-data states.

    Dynamic text is plain text, never ReportLab markup. Legacy callers remain
    supported; web callers supply the exact examination context shown on screen.
    Patient-wide progression graphs are intentionally not used in visit reports.
    """
    context = report_context or build_report_context({
        "report_id": report_id, "patient_id": patient.get("patient_id"),
        "severity": severity, "confidence": confidence,
        "recommendation": recommendation, "llm_summary": llm_summary,
        "date": report_date or datetime.now().strftime("%Y-%m-%d"),
    }, patient, [])
    report = context["report"]
    patient = context["patient"]
    out_dir = Path(output_dir or Path(__file__).resolve().parent / "reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / pdf_filename(report_id, report.get("patient_revision"), lime_png)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("NRTitle", parent=styles["Title"], fontSize=23,
                              textColor=colors.HexColor("#008b80"), alignment=TA_CENTER))
    styles.add(ParagraphStyle("NRBody", parent=styles["BodyText"], fontSize=9,
                              leading=13, spaceAfter=7, splitLongWords=True))
    styles.add(ParagraphStyle("NRSmall", parent=styles["NRBody"], fontSize=8, leading=11, spaceAfter=3,
                              textColor=colors.HexColor("#526476")))
    styles.add(ParagraphStyle("NRHeading", parent=styles["Heading2"], fontSize=12,
                              textColor=colors.HexColor("#008b80"), spaceBefore=9,
                              spaceAfter=5, keepWithNext=True))

    def text(value, small=False):
        value = "Not provided" if value is None or str(value).strip() == "" else str(value)
        return Paragraph(escape(value).replace("\n", "<br/>"), styles["NRSmall" if small else "NRBody"])

    width = A4[0] - 40 * mm
    elements = [Paragraph("NammaRetina", styles["NRTitle"]),
                text("AI-assisted diabetic retinopathy screening report"),
                text(f"Report #{report_id} | Examination: {report['date']} | Format v{context['format_version']}", True)]

    def heading(section_id):
        idx, title = next((i, title) for i, (key, title) in enumerate(context["sections"], 1) if key == section_id)
        elements.append(Paragraph(f"{idx:02d}. {escape(title)}", styles["NRHeading"]))

    def data_table(rows, header=False):
        cells = [[text(v, True) for v in row] for row in rows]
        columns = len(rows[0])
        table = Table(cells, colWidths=([38 * mm, width - 38 * mm] if columns == 2 else [width / columns] * columns),
                      hAlign="LEFT", repeatRows=1 if header else 0, splitInRow=1)
        table.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("BACKGROUND", (0, 0), (0 if not header else -1, -1 if not header else 0), colors.HexColor("#eef7f6")),
            ("LINEBELOW", (0, 0), (-1, -1), .3, colors.HexColor("#dfe7ef")),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        elements.append(table)

    heading("patient")
    data_table([(label, patient.get(key)) for label, key in [
        ("Patient ID", "patient_id"), ("Name", "name"), ("Age", "age"),
        ("Gender", "gender"), ("Diabetes history", "diabetes_history"),
    ]])
    for field, label in [("mrn", "Medical record number"), ("diabetes_type", "Diabetes type"),
                         ("diabetes_years", "Years with diabetes"), ("hba1c", "HbA1c (%)")]:
        if patient.get(field) is not None:
            elements.append(text(f"{label}: {patient[field]}"))
    elements.append(text(f"Eye: {report.get('eye') or 'Unspecified'} | Camera: {report.get('camera') or 'Unspecified'}"))
    if report.get("model_sha256"):
        elements.append(text(f"Model SHA-256: {report['model_sha256']}", True))
    heading("screening")
    data_table([
        ("Classification", report["severity_label"]),
        ("Grade", f"{report['severity']}/4" if report["model_used"] else "Unavailable"),
        ("Model confidence", f"{report['confidence_pct']:.1f}%" if report["model_used"] else "Unavailable"),
        ("Recorded change", context["progression_status"]),
    ])
    elements.append(text("Research only. The model can miss advanced disease. Review the scan independently. The confidence score applies only to this scan.", True))
    heading("interpretation")
    for item in context["interpretation"]:
        elements.append(text(item["label"] + ": " + item["text"]))
    heading("recommendation")
    elements.append(text(context["recommendation"]))
    elements.append(text("The responsible clinician should confirm the appropriate next step.", True))
    heading("history")
    elements.append(text(context["longitudinal"]["summary"]))
    if context["progression"]:
        if len(context["progression"]) > 1:
            from reportlab.graphics.shapes import Drawing, String, Line, Circle
            visits = context["progression"]
            chart = Drawing(width, 90)
            for grade in range(5):
                y = 17 + grade * 15
                chart.add(String(0, y - 3, str(grade), fontSize=8))
                chart.add(Line(15, y, width, y, strokeColor=colors.HexColor("#dfe7ef")))
            for i, visit in enumerate(visits):
                x = 16 + i * (width - 20) / (len(visits) - 1)
                y = 17 + visit["current_severity"] * 15
                if i:
                    chart.add(Line(last_x, last_y, x, y, strokeColor=colors.teal))
                chart.add(Circle(x, y, 2, fillColor=colors.teal, strokeColor=colors.teal))
                last_x, last_y = x, y
            elements.extend([text("Recorded grade by visit, oldest to newest", True), chart])
        data_table([("Report", "Date", "Grade", "Recorded change")] + [
            (f"#{row['report_id']}", row["date"], f"{row['current_severity']}/4", row["status"])
            for row in context["progression"]
        ], header=True)
    else:
        elements.append(text("No valid model predictions are available for comparison."))
    elements.append(text("Only examinations through this report are included. This is an observed history, not a clinical forecast.", True))
    # Keep the complete comparison together, even after long visit histories.
    elements.append(CondPageBreak(600))
    heading("imaging")
    elements.append(_ScanPair(
        ("Original scan", image_path, "Compare the scan with the highlighted views to see the underlying detail."),
        ("Grad-CAM", heatmap_path, "Warm colours show a stronger model response. They cannot confirm lesions or disease severity."),
    ))
    heading("simulation")
    elements.append(_ScanPair(
        ("LIME", BytesIO(lime_png) if lime_png else None,
         "LIME estimates how areas of the scan influenced the predicted grade by hiding different regions."),
        ("Simulation", simulation_path,
         "<b>Illustrative simulation only.</b> This remaps model attention. It does not predict future lesions or disease spread."),
    ))
    heading("supplemental")
    elements.append(text(context["llm_summary"] or "No supplementary AI explanation is stored for this examination."))
    elements.append(text("Supplementary AI text is stored narrative and requires clinician review. The standardized interpretation above is based on recorded examination fields.", True))
    review = context.get("review")
    if review:
        elements.append(text(f"Clinician attestation by {review['reviewer']} at {review['signed_at']}"))
        elements.append(text(review["note"]))
    else:
        elements.append(text("Unsigned screening report", True))
    # If a long history or narrative adds a page, keep the safety note intact.
    elements.append(KeepTogether([text(context["disclaimer"], True)]))

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#526476"))
        canvas.drawString(20 * mm, 10 * mm, f"NammaRetina | Report #{report_id} | Format v{context['format_version']}")
        canvas.drawRightString(A4[0] - 20 * mm, 10 * mm, f"Page {doc.page}")
        canvas.restoreState()

    # Publish a complete PDF atomically, even when requests overlap.
    fd, temporary = tempfile.mkstemp(prefix=f".report_{report_id}_", suffix=".pdf", dir=out_dir)
    os.close(fd)
    try:
        doc = SimpleDocTemplate(temporary, pagesize=A4, leftMargin=20 * mm,
                                rightMargin=20 * mm, topMargin=14 * mm, bottomMargin=17 * mm,
                                title=f"NammaRetina Report {report_id}", author="NammaRetina",
                                subject=f"Standardized screening report v{context['format_version']}")
        doc.build(elements, onFirstPage=footer, onLaterPages=footer)
        os.replace(temporary, pdf_path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    logger.info("Standardized PDF generated for report %s", report_id)
    return str(pdf_path)
