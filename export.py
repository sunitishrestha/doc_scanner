"""Save text as TXT, PDF, searchable PDF and DOCX."""
import io
from xml.sax.saxutils import escape

import cv2
from docx import Document
from PIL import Image
from pypdf import PdfReader, PdfWriter
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer


def _printable(line):
    """Drop control characters that break PDF and DOCX files."""
    return "".join(ch for ch in line if ch.isprintable())


def _latin(line):
    """The built-in PDF font only covers Western characters."""
    return _printable(line).encode("cp1252", "replace").decode("cp1252")


def save_txt(text, path):
    with open(path, "w", encoding="utf-8") as file:
        file.write(text)


def save_pdf(text, path):
    """A normal typed PDF. Long text wraps and flows onto new pages."""
    style = getSampleStyleSheet()["Normal"]
    story = []
    for line in text.splitlines():
        line = _latin(line)
        story.append(Paragraph(escape(line), style) if line.strip() else Spacer(1, 12))
    SimpleDocTemplate(str(path), pagesize=A4).build(story or [Spacer(1, 12)])


def save_docx(text, path):
    document = Document()
    for line in text.splitlines():
        document.add_paragraph(_printable(line))
    document.save(str(path))


def save_searchable_pdf(text, scan, path, boxes=None):
    """Scan picture with invisible text on top, so it can be searched.

    boxes = [(x, y, width, height), ...] in scan pixels, one per text line.
    Without matching boxes, the lines are spread down the page.
    """
    img_h, img_w = scan.shape[:2]
    page_w = A4[0]
    scale = page_w / img_w
    page_h = img_h * scale

    lines = [_latin(l) for l in text.splitlines() if l.strip()]
    if not boxes or len(boxes) != len(lines):
        step = img_h / (len(lines) + 1)
        boxes = [(img_w * 0.05, step * (i + 0.5), img_w * 0.9, step * 0.6)
                 for i in range(len(lines))]

    # Layer 1: the picture (ReportLab)
    if scan.ndim == 3:
        scan = cv2.cvtColor(scan, cv2.COLOR_BGR2RGB)
    picture = io.BytesIO()
    page = canvas.Canvas(picture, pagesize=(page_w, page_h))
    page.drawImage(ImageReader(Image.fromarray(scan)), 0, 0, page_w, page_h)
    page.save()

    # Layer 2: the invisible text (ReportLab)
    words = io.BytesIO()
    page = canvas.Canvas(words, pagesize=(page_w, page_h))
    for line, (x, y, w, h) in zip(lines, boxes):
        size = max(4, h * scale * 0.7)
        item = page.beginText(x * scale, page_h - (y + h * 0.75) * scale)
        item.setFont("Helvetica", size)
        item.setTextRenderMode(3)  # 3 = invisible
        item.setHorizScale(100 * w * scale / stringWidth(line, "Helvetica", size))
        item.textOut(line)
        page.drawText(item)
    page.showPage()
    page.save()

    # Overlay the two layers (pypdf)
    picture.seek(0)
    words.seek(0)
    writer = PdfWriter()
    base = writer.add_page(PdfReader(picture).pages[0])
    base.merge_page(PdfReader(words).pages[0])
    with open(path, "wb") as file:
        writer.write(file)