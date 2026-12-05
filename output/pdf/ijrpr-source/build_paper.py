"""Build the editable IJRPR-style manuscript using ReportLab."""
import argparse
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Flowable, Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

ROOT = Path(__file__).resolve().parent
W, H = 595, 794
TEXT = 495
TITLE = "Q-ClassicalNN: A Hybrid Quantum-Classical Neural Network"
JOURNAL = "International Journal of Research Publication and Reviews"
FONT_DIR = Path("/System/Library/Fonts/Supplemental")
FONTS = {
    "Body": "Times New Roman.ttf", "BodyBold": "Times New Roman Bold.ttf",
    "BodyItalic": "Times New Roman Italic.ttf", "BodyBoldItalic": "Times New Roman Bold Italic.ttf",
}
if all((FONT_DIR / path).is_file() for path in FONTS.values()):
    for alias, filename in FONTS.items():
        pdfmetrics.registerFont(TTFont(alias, str(FONT_DIR / filename)))
    pdfmetrics.registerFontFamily("Body", normal="Body", bold="BodyBold",
                                  italic="BodyItalic", boldItalic="BodyBoldItalic")
    body, bold, italic, bolditalic = FONTS
else:
    body, bold, italic, bolditalic = "Times-Roman", "Times-Bold", "Times-Italic", "Times-BoldItalic"

styles = {
    "body": ParagraphStyle("body", fontName=body, fontSize=9.5, leading=12.8, alignment=TA_JUSTIFY,
                           spaceAfter=8),
    "h": ParagraphStyle("h", fontName=bold, fontSize=11, leading=13, spaceAfter=10),
    "s": ParagraphStyle("s", fontName=bolditalic, fontSize=10, leading=13,
                        spaceBefore=6, spaceAfter=8, keepWithNext=True),
    "title": ParagraphStyle("title", fontName=bold, fontSize=17, leading=20, spaceAfter=16),
    "authors": ParagraphStyle("authors", fontName=bolditalic, fontSize=12, leading=15, spaceAfter=9),
    "affiliation": ParagraphStyle("affiliation", fontName=italic, fontSize=8.5, leading=11, spaceAfter=6),
    "abstract": ParagraphStyle("abstract", fontName=body, fontSize=9, leading=11.8, alignment=TA_JUSTIFY),
    "eq": ParagraphStyle("eq", fontName=italic, fontSize=10, leading=14,
                         alignment=TA_CENTER, spaceAfter=8),
    "caption": ParagraphStyle("caption", fontName=bold, fontSize=8.6, leading=11,
                              spaceBefore=4, spaceAfter=7),
    "bullet": ParagraphStyle("bullet", fontName=body, fontSize=9.5, leading=12.4,
                             leftIndent=20, firstLineIndent=0, bulletIndent=11, spaceAfter=3),
    "ref": ParagraphStyle("ref", fontName=body, fontSize=9.0, leading=11.7,
                          leftIndent=16, firstLineIndent=-16, spaceAfter=4),
    "cell": ParagraphStyle("cell", fontName=body, fontSize=8.5, leading=11),
    "cellhead": ParagraphStyle("cellhead", fontName=bold, fontSize=8.5, leading=11),
}

TABLES = {
    "config": ("Table 1 - Summary of Experimental Configuration", [188, 101, 105, 101], [
        ("Experiment", "Training images", "Validation images", "Test images"),
        ("Binary MNIST hybrid / MLP", "2,000", "-", "1,000"),
        ("MNIST angle / pooled-linear models", "2,000", "-", "1,000"),
        ("MNIST reflection (30k training)", "30,000", "2,000", "1,000 / 10,000"),
        ("MNIST reflection (55k) / CNN", "55,000", "5,000", "10,000"),
        ("CIFAR-10 direct-pixel reflection / CNN", "45,000", "5,000", "10,000"),
        ("CIFAR-10 transfer, per binary task", "500", "200", "400"),
        ("CIFAR-10 transfer, ten classes", "2,500", "1,000", "2,000"),
    ]),
    "results": ("Table 2 - Reported Test Accuracy", [208, 111, 88, 88], [
        ("Experiment", "Quantum", "Classical", "Test images"),
        ("Binary MNIST, mean of three runs", "99.93%", "99.87% (MLP)", "1,000"),
        ("MNIST angle model / pooled linear", "34.30%", "81.70%", "1,000"),
        ("Full MNIST reflection / CNN", "88.96% exact / 88.49% sampled", "98.26%", "10,000"),
        ("CIFAR-10 direct pixels / CNN", "39.79% exact / 39.26% sampled", "54.18%", "10,000"),
        ("CIFAR-10 transfer, cats / dogs", "81.75%", "80.75%", "400"),
        ("CIFAR-10 transfer, planes / cars", "97.75%", "97.25%", "400"),
        ("CIFAR-10 transfer, ten classes", "36.10% original / 77.25% wide", "63.05%", "2,000"),
    ]),
    "timing": ("Table 3 - Reported Inference-Time Measurements", [248, 90, 90, 67], [
        ("CPU benchmark", "Quantum", "Classical", "Images"),
        ("Binary MNIST, saved single pass", "210.18 ms", "21.78 ms", "1,000"),
        ("Full MNIST, median of seven passes", "49.13 ms", "336.26 ms", "10,000"),
    ]),
}


class Rule(Flowable):
    def __init__(self, weight=.6, height=5):
        super().__init__()
        self.weight, self.height = weight, height

    def wrap(self, available_width, available_height):
        self.width = available_width
        return self.width, self.height

    def draw(self):
        self.canv.setLineWidth(self.weight)
        self.canv.line(0, self.height - self.weight, self.width, self.height - self.weight)


class Masthead(Flowable):
    def __init__(self):
        super().__init__()
        self.width, self.height = TEXT, 76

    def draw(self):
        canvas = self.canv
        canvas.drawImage(str(ROOT / "figures/ijrpr-masthead.jpg"), 1, 19, 52, 55,
                         preserveAspectRatio=True, mask="auto")
        canvas.setFont("Helvetica-Bold", 14)
        canvas.drawCentredString(278, 62, JOURNAL)
        canvas.setFont(body, 12)
        canvas.drawCentredString(278, 34, "Journal homepage: www.ijrpr.com   ISSN 2582-7421")


def header(canvas, doc):
    canvas.saveState()
    canvas.setFont(body, 7)
    canvas.drawCentredString(W / 2, H - 38, JOURNAL + "  |  Submission manuscript")
    if doc.page > 1:
        canvas.setFont(bold, 9)
        canvas.drawString(49, H - 38, str(doc.page))
        canvas.setLineWidth(.65)
        canvas.line(49, H - 48, W - 49, H - 48)
    canvas.restoreState()


def paragraph(text, name="body", **kwargs):
    return Paragraph(text, styles[name], **kwargs)


def make_table(key):
    caption, widths, rows = TABLES[key]
    cells = [[paragraph(value, "cellhead" if i == 0 else "cell") for value in row]
             for i, row in enumerate(rows)]
    table = Table(cells, colWidths=widths, hAlign="LEFT", repeatRows=1)
    table.setStyle(TableStyle([
        ("LINEABOVE", (0, 0), (-1, 0), .65, colors.black),
        ("LINEBELOW", (0, 0), (-1, 0), .45, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), .65, colors.black),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return KeepTogether([paragraph(caption, "caption"), table, Spacer(1, 9)])


def make_figure(value):
    file, caption, height = value.split("|")
    path = ROOT / "figures" / file
    width, native_height = ImageReader(str(path)).getSize()
    scale = min(TEXT / width, float(height) / native_height)
    image = Image(str(path), width * scale, native_height * scale)
    image.hAlign = "CENTER"
    return KeepTogether([image, paragraph(caption, "caption")])


def abstract_box(content):
    table = Table([[paragraph("A B S T R A C T", "caption")], [paragraph(content, "abstract")]],
                  colWidths=[TEXT - 42], hAlign="RIGHT")
    table.setStyle(TableStyle([
        ("LINEABOVE", (0, 0), (0, 0), .6, colors.black),
        ("LINEBELOW", (0, 0), (0, 0), .4, colors.black),
        ("LINEBELOW", (0, 1), (0, 1), .4, colors.black),
        ("LEFTPADDING", (0, 0), (0, -1), 0),
        ("RIGHTPADDING", (0, 0), (0, -1), 0),
        ("TOPPADDING", (0, 0), (0, -1), 7),
        ("BOTTOMPADDING", (0, 0), (0, -1), 7),
    ]))
    return table


def build(output):
    story = [Masthead()]
    for line in (ROOT / "manuscript.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        if not line.startswith("@"):
            story.append(paragraph(line))
            continue
        command, _, value = line[1:].partition(" ")
        if command == "page":
            story.append(PageBreak())
        elif command == "h":
            story.append(KeepTogether([Rule(1.4, 5), paragraph(value, "h")]))
        elif command == "fig":
            story.append(make_figure(value))
        elif command == "table":
            story.append(make_table(value))
        elif command == "abstract":
            story.extend([abstract_box(value), Spacer(1, 11)])
        elif command == "keywords":
            story.append(paragraph("<b>Keywords:</b> " + value))
        elif command == "affiliation":
            story.extend([paragraph(value, "affiliation"), Rule(), Spacer(1, 6)])
        elif command == "bullet":
            story.append(paragraph(value, "bullet", bulletText="•"))
        else:
            story.append(paragraph(value, command))
    doc = SimpleDocTemplate(str(output), pagesize=(W, H), leftMargin=44, rightMargin=44,
                            topMargin=55, bottomMargin=43, title=TITLE,
                            author="Bhamare Paksha, Singh Sakshi, Gangurde Nidhi, Chaudhari Sakshi",
                            subject="Research manuscript on Q-ClassicalNN and CIFAR-10 transfer learning")
    doc.build(story, onFirstPage=header, onLaterPages=header)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
