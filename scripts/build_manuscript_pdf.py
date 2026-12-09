"""Build the independent Phase I publications from Markdown and document-size figures."""

import argparse
import html
import os
import re
from io import BytesIO
from pathlib import Path

from PIL import Image as Bitmap
from pypdf import PdfReader, PdfWriter, Transformation
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Flowable,
    Image,
    KeepTogether,
    LongTable,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    TableStyle,
)

INK = colors.HexColor("#212830")
MUTED = colors.HexColor("#404b54")
RULE = colors.HexColor("#c8d2d9")
ACCENT = "#174c67"
MARGIN = 62
BODY_SIZE = 11.0
TABLE_SIZE = 10.25
CAPTION_SIZE = 10.0
PROFILES = {
    "manuscript": (
        "results/phase_i/report.md",
        "results/phase_i/manuscript.pdf",
        "Phase I manuscript",
        "PneumoniaMNIST classification robustness and predictive reliability",
    ),
    "technical": (
        "docs/technical-report.md",
        "docs/technical-report.pdf",
        "Technical report",
        "Reproducible biomedical experiment engineering",
    ),
    "supplement": (
        "results/phase_i/supplement.md",
        "results/phase_i/supplement.pdf",
        "Phase I scientific supplement",
        "Supporting tables, figures and evidence for the Phase I study",
    ),
}


def install_fonts(directory: Path):
    for name, filename in (
        ("TimesNewRoman", "times.ttf"),
        ("TimesNewRoman-Bold", "timesbd.ttf"),
        ("TimesNewRoman-Italic", "timesi.ttf"),
        ("TimesNewRoman-BoldItalic", "timesbi.ttf"),
    ):
        pdfmetrics.registerFont(TTFont(name, str(directory / filename)))
    pdfmetrics.registerFontFamily(
        "TimesNewRoman",
        normal="TimesNewRoman",
        bold="TimesNewRoman-Bold",
        italic="TimesNewRoman-Italic",
        boldItalic="TimesNewRoman-BoldItalic",
    )


def markup(source: str) -> str:
    source = html.escape(source, quote=False)
    source = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", source)
    source = re.sub(r"(?<!\*)\*([^*]+)\*", r"<i>\1</i>", source)
    source = re.sub(r"\x60([^\x60]+)\x60", r"\1", source)
    return re.sub(
        r"\[([^\]]+)\]\(([^)]+)\)",
        lambda match: (
            f'<a href="{html.escape(html.unescape(match[2]), quote=True)}" color="{ACCENT}">{match[1]}</a>'
            if match[2].startswith(("https://", "http://"))
            else match[1]
        ),
        source,
    )


class Publication(SimpleDocTemplate):
    def afterFlowable(self, item):
        if isinstance(item, Paragraph) and item.style.name == "Heading":
            title = item.getPlainText()
            self.canv.bookmarkPage(title)
            self.canv.addOutlineEntry(title, title, level=0)


class VectorFigure(Flowable):
    def __init__(self, path: Path, frame_width: float, placements: list):
        super().__init__()
        self.figure = PdfReader(path).pages[0]
        box = self.figure.mediabox
        self.scale = frame_width / float(box.width)
        if not 0.98 <= self.scale <= 1.02:
            raise ValueError(f"Figure must be laid out for the page width: {path.name}")
        self.width = frame_width
        self.height = float(box.height) * self.scale
        self.placements = placements

    def draw(self):
        left, bottom = self.canv.absolutePosition(0, 0)
        self.placements.append(
            (self.canv.getPageNumber() - 1, self.figure, self.scale, left, bottom)
        )


def styles():
    base = ParagraphStyle(
        "Body",
        fontName="TimesNewRoman",
        fontSize=BODY_SIZE,
        leading=14.45,
        textColor=INK,
        spaceAfter=8,
        allowWidows=0,
        allowOrphans=0,
    )
    return {
        "body": base,
        "heading": ParagraphStyle(
            "Heading",
            parent=base,
            fontName="TimesNewRoman-Bold",
            fontSize=15.0,
            leading=18,
            spaceBefore=12,
            spaceAfter=6,
            keepWithNext=True,
        ),
        "subheading": ParagraphStyle(
            "Subheading",
            parent=base,
            fontName="TimesNewRoman-Bold",
            fontSize=12.0,
            leading=15,
            spaceBefore=8,
            spaceAfter=4,
            keepWithNext=True,
        ),
        "title": ParagraphStyle(
            "Title",
            parent=base,
            fontName="TimesNewRoman-Bold",
            fontSize=25,
            leading=28.5,
            spaceAfter=12,
            alignment=TA_CENTER,
            keepWithNext=True,
        ),
        "byline": ParagraphStyle(
            "Byline",
            parent=base,
            alignment=TA_CENTER,
            spaceAfter=17,
            textColor=MUTED,
            keepWithNext=True,
        ),
        "caption": ParagraphStyle(
            "Caption",
            parent=base,
            fontSize=CAPTION_SIZE,
            leading=12.45,
            textColor=MUTED,
            spaceBefore=4,
            spaceAfter=10,
        ),
        "table_caption": ParagraphStyle(
            "Table caption",
            parent=base,
            fontSize=CAPTION_SIZE,
            leading=12.45,
            textColor=MUTED,
            keepWithNext=True,
            spaceBefore=5,
            spaceAfter=4,
        ),
        "reference": ParagraphStyle(
            "Reference",
            parent=base,
            fontSize=10.5,
            leading=13.0,
            firstLineIndent=-14,
            leftIndent=14,
            spaceAfter=6,
        ),
    }


def table(block: str, width: float, base: ParagraphStyle):
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in block.splitlines()]
    rules = rows.pop(1)
    if not all(len(row) == len(rules) for row in rows):
        raise ValueError("Each Markdown table row must have the same number of columns")
    left = [not rule.endswith(":") for rule in rules]
    lengths = [max(len(row[i]) for row in rows) for i in range(len(rules))]
    weights = [
        max(13, min(length, 54 if align else 23))
        for length, align in zip(lengths, left, strict=True)
    ]
    widths = [width * weight / sum(weights) for weight in weights]
    cells = []
    for index, row in enumerate(rows):
        cells.append(
            [
                Paragraph(
                    markup(value),
                    ParagraphStyle(
                        "Table cell",
                        parent=base,
                        fontSize=TABLE_SIZE,
                        leading=12.35,
                        fontName="TimesNewRoman-Bold" if index == 0 else "TimesNewRoman",
                        alignment=TA_LEFT if align else TA_RIGHT,
                        spaceAfter=0,
                    ),
                )
                for value, align in zip(row, left, strict=True)
            ]
        )
    layout = LongTable(cells, colWidths=widths, repeatRows=1, hAlign="LEFT")
    layout.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eaf0f3")),
                ("LINEABOVE", (0, 0), (-1, 0), 0.6, RULE),
                ("LINEBELOW", (0, 0), (-1, 0), 0.75, RULE),
                ("LINEBELOW", (0, -1), (-1, -1), 0.6, RULE),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f6f8f9")]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return layout


def figure(block, source, width, caption, placements):
    match = re.fullmatch(r"!\[([^\]]+)\]\(([^)]+)\)", block)
    if not match:
        raise ValueError(f"Malformed figure reference in {source.name}")
    image_path = source.parent / match[2]
    vector = image_path.with_suffix(".pdf")
    if vector.is_file():
        graphic = VectorFigure(vector, width, placements)
    else:
        with Bitmap.open(image_path) as bitmap:
            x, y = bitmap.size
        scale = min(width / x, 500 / y)
        graphic = Image(str(image_path), width=x * scale, height=y * scale)
    label = re.sub(r"^(Figure [A-Z]?\d+\.)", r"**\1**", match[1])
    return KeepTogether([graphic, Paragraph(markup(label), caption)])


def build(source: Path, destination: Path, fonts: Path, *, profile="manuscript"):
    install_fonts(fonts)
    contents = source.read_text(encoding="utf-8").strip()
    title = contents.splitlines()[0].removeprefix("# ")
    _, _, short_title, subject = PROFILES[profile]
    stream = BytesIO()
    document = Publication(
        stream,
        pagesize=letter,
        leftMargin=MARGIN,
        rightMargin=MARGIN,
        topMargin=57,
        bottomMargin=54,
        title=title,
        author="Josh Valentino",
        subject=subject,
    )
    width = document.width - 12
    style = styles()
    story, placements = [], []
    for block in re.split(r"\n\s*\n", contents):
        if block == "<!-- pagebreak -->":
            story.append(PageBreak())
        elif block.startswith("# "):
            story.append(Paragraph(markup(block[2:]), style["title"]))
        elif block.startswith("**Josh Valentino**"):
            story.append(Paragraph(markup(block), style["byline"]))
        elif block.startswith("## "):
            story.append(Paragraph(markup(block[3:]), style["heading"]))
        elif block.startswith("### "):
            story.append(Paragraph(markup(block[4:]), style["subheading"]))
        elif block.startswith("|"):
            story.extend((table(block, width, style["body"]), Spacer(1, 7)))
        elif block.startswith("!["):
            story.append(figure(block, source, width, style["caption"], placements))
        elif block.startswith("**Table "):
            story.append(Paragraph(markup(" ".join(block.splitlines())), style["table_caption"]))
        else:
            for line in re.split(r"\n(?=\d+\. )", block):
                kind = "reference" if re.match(r"^\d+\. ", line) else "body"
                story.append(Paragraph(markup(" ".join(line.splitlines())), style[kind]))

    def frame(canvas, _):
        canvas.setStrokeColor(RULE)
        canvas.line(MARGIN, 39, 612 - MARGIN, 39)
        canvas.setFillColor(MUTED)
        canvas.setFont("TimesNewRoman", 9)
        canvas.drawString(MARGIN, 25, short_title)
        canvas.drawRightString(612 - MARGIN, 25, str(canvas.getPageNumber()))

    document.build(story, onFirstPage=frame, onLaterPages=frame)
    base = PdfReader(stream)
    writer = PdfWriter(clone_from=base)
    for page, art, scale, x, y in placements:
        writer.pages[page].merge_transformed_page(
            art, Transformation().scale(scale).translate(x, y)
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as output:
        writer.write(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--destination", type=Path)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--technical", action="store_true")
    options.add_argument("--supplement", action="store_true")
    parser.add_argument(
        "--fonts", type=Path, default=Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    )
    args = parser.parse_args()
    profile = "technical" if args.technical else "supplement" if args.supplement else "manuscript"
    source, destination, _, _ = PROFILES[profile]
    build(
        args.source or Path(source),
        args.destination or Path(destination),
        args.fonts,
        profile=profile,
    )


if __name__ == "__main__":
    main()
