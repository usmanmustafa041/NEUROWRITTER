from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from ..db import Analysis


class PDFReportComponent:
    def generate(self, analysis: Analysis, destination: Path) -> Path:
        styles = getSampleStyleSheet()
        title = ParagraphStyle("Title2", parent=styles["Title"], textColor=colors.HexColor("#123B4A"), alignment=TA_CENTER)
        doc = SimpleDocTemplate(str(destination), pagesize=A4, rightMargin=22*mm, leftMargin=22*mm,
                                topMargin=18*mm, bottomMargin=18*mm)
        import json
        explanation = json.loads(analysis.explanation_json)
        rows = [
            ["EEG recording", analysis.recording.original_name],
            ["Generated", analysis.created_at.strftime("%Y-%m-%d %H:%M UTC")],
            ["Prediction", analysis.prediction],
            ["Confidence", f"{analysis.confidence * 100:.1f}%"],
            ["Explanation", analysis.explanation_method],
        ]
        table = Table(rows, colWidths=[42*mm, 115*mm])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (0,-1), colors.HexColor("#E9F2F2")),
            ("TEXTCOLOR", (0,0), (0,-1), colors.HexColor("#123B4A")),
            ("GRID", (0,0), (-1,-1), .4, colors.HexColor("#CBD9D9")),
            ("FONTNAME", (0,0), (0,-1), "Helvetica-Bold"),
            ("VALIGN", (0,0), (-1,-1), "TOP"), ("PADDING", (0,0), (-1,-1), 7),
        ]))
        feature_lines = [f"{x['feature']}: {x['weight']:+.3f}" for x in explanation["important_features"][:6]]
        story = [Paragraph("NeuroWriter", title), Paragraph("EEG Diagnostic Support Report", styles["Heading2"]),
                 Spacer(1, 5*mm), table, Spacer(1, 7*mm), Paragraph("LIME explanation summary", styles["Heading2"]),
                 Paragraph(explanation["summary"], styles["BodyText"]), Spacer(1, 3*mm),
                 Paragraph("<br/>".join(feature_lines), styles["BodyText"]), Spacer(1, 8*mm),
                 Paragraph("Clinical notice", styles["Heading2"]),
                 Paragraph("This output is decision support only. It is not a diagnosis, proof of causality, or treatment recommendation. A qualified clinician must interpret the original EEG.", styles["BodyText"])]
        doc.build(story)
        return destination

