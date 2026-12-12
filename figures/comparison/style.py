"""Common vector drawing helpers. Layout units are points, measured from the top left."""

from io import BytesIO
from pathlib import Path

import fitz
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from catalog import GROUP, GROUPS, LABEL, PLOTS

W = 876
INK, SUB, GRID, MID = "#152F46", "#51687C", "#DFE7EB", "#ACC0CB"
TEAL, RUST, TIE = "#037E75", "#B94E25", "#B3C3CD"
BLUE, VIOLET, GOLD = "#426B99", "#835589", "#A56103"
COL = dict(zip(GROUPS, (BLUE, VIOLET, TEAL, GOLD)))
WHITE = "#FFFFFF"

for family, filename in [
    ("Latin", "segoeui.ttf"),
    ("LatinB", "segoeuib.ttf"),
    ("Han", "msyh.ttc"),
    ("HanB", "msyhbd.ttc"),
]:
    pdfmetrics.registerFont(TTFont(family, str(Path("C:/Windows/Fonts") / filename), subfontIndex=0))


class Panel:
    def __init__(self, height, width=W):
        self.h, self.w = height, width
        self.buf = BytesIO()
        self.c = Canvas(self.buf, pagesize=(width, height), invariant=1)
        self.c.setTitle("KV Cache | Algorithm comparison")

    def text(self, x, y, value, sz=11, color=INK, bold=False, align="left", limit=None):
        s = str(value)
        font = ("Latin" if s.isascii() else "Han") + ("B" if bold else "")
        width = pdfmetrics.stringWidth(s, font, sz)
        if limit and width > limit:
            raise ValueError((s, round(width, 1), limit))
        start = x - width * {"center": 0.5, "right": 1, "left": 0}[align]
        if start < -0.01 or start + width > self.w + 0.01 or y < sz / 2 or y > self.h - sz / 2:
            raise ValueError((s, x, y, width))
        self.c.setFont(font, sz)
        self.c.setFillColor(HexColor(color))
        self.c.drawString(start, self.h - y - sz * (0.335 if s.isascii() else 0.355), s)
        return width

    def mid(self, x, y, v, *args, **kwargs):
        return self.text(x, y, v, *args, **kwargs, align="center")

    def right(self, x, y, v, *args, **kwargs):
        return self.text(x, y, v, *args, **kwargs, align="right")

    def line(self, x, y, u, v, color=GRID, stroke=0.65):
        self.c.setStrokeColor(HexColor(color))
        self.c.setLineWidth(stroke)
        self.c.line(x, self.h - y, u, self.h - v)

    def rect(self, x, y, w, h, color):
        self.c.setFillColor(HexColor(color))
        self.c.rect(x, self.h - y - h, w, h, stroke=0, fill=1)

    def dot(self, x, y, r, color):
        self.c.setFillColor(HexColor(color))
        self.c.circle(x, self.h - y, r, stroke=0, fill=1)

    def legend(self, items, x=7, y=12):
        for color, word in items:
            self.rect(x, y - 4, 8, 8, color)
            x += self.text(x + 13, y, word, 10.5, SUB) + 31
        return x

    def groups(self, keys=GROUPS):
        self.text(7, 12, "行标", 10.5, SUB, True)
        return self.legend(((COL[k], k) for k in keys), x=39)

    def row(self, m, y, sz=11.5):
        color = COL[GROUP[m]]
        self.rect(7, y - 4, 3, 8, color)
        self.text(16, y, LABEL[m], sz, INK, True, limit=133)

    def pdf(self):
        self.c.showPage()
        self.c.save()
        return self.buf.getvalue()

    def save(self, slug):
        PLOTS.mkdir(exist_ok=True)
        name = PLOTS / slug
        name.with_suffix(".pdf").write_bytes(self.pdf())
        with fitz.open(name.with_suffix(".pdf")) as doc:
            doc[0].get_pixmap(dpi=300).save(str(name.with_suffix(".png")))
        return slug


def positions(names, first, step, gap=8):
    ys = {}
    y = first
    prev = None
    for name in names:
        if prev is not None and prev != GROUP[name]:
            y += gap
        ys[name] = y
        y += step
        prev = GROUP[name]
    return ys


def row_names(p, ys, step, sz=11.5):
    last = None
    for m, y in ys.items():
        if last is not None and y - last > step + 1:
            p.line(7, (last + y) / 2, W - 7, (last + y) / 2, MID, 0.8)
        p.row(m, y, sz)
        last = y


def dataset_headers(p, o, y, span=241):
    for i, s in enumerate(o.by_source):
        x = 151 + span * i
        p.text(x, y, s, 14, INK, True)
        p.right(x + span - 12, y, f"{len(o.by_source[s])} 个条件", 10, SUB)
        p.line(x, y + 12, x + span - 12, y + 12, MID)


def scale(p, top, bottom, fn, ticks, unit="", reference=None):
    for t in ticks:
        x = fn(t)
        p.line(x, top, x, bottom, MID if t == reference else GRID, 1.05 if t == reference else 0.65)
        p.mid(x, top - 11, f"{t:g}{unit}", 9.5, SUB, t == reference)
