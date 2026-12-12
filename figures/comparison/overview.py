"""All algorithms, log-scale comparison and absolute cumulative wait."""

from math import log10

from catalog import ALL, GROUP, SOURCES
from metrics import MDD, results
from style import COL, GRID, INK, SUB, W, Panel, dataset_headers, positions, row_names, scale

SLUG = "01_overview"


def draw():
    o = results()
    ys = positions(ALL, 91, 18)
    bottom = max(ys.values()) + 9
    p = Panel(bottom + 5)
    p.groups()
    p.right(W - 8, 12, "圆点越靠左，累计等待越少。竖线标出 MDD-Base 的 1 倍位置。", 10.5, SUB)
    p.text(7, 41, "方法", 12, INK, True)
    p.text(7, 69, "相对倍数采用对数轴", 10, SUB)
    dataset_headers(p, o, 41)
    for i, s in enumerate(SOURCES):
        x = 151 + 241 * i

        def loc(v):
            if not 0.75 < v < 120:
                raise ValueError(v)
            return x + 10 + 150 * log10(v / 0.75) / log10(120 / 0.75)

        for m, y in ys.items():
            p.line(x + 1, y, x + 163, y, GRID, 0.4)
        scale(p, 80, bottom, loc, [1, 3, 10, 30, 100], "×", 1)
        p.right(x + 229, 69, "累计秒数", 9.5, SUB)
        for m, y in ys.items():
            v = o.total[m][s]
            c = COL[GROUP[m]]
            end = loc(v / o.total[MDD][s])
            p.line(loc(1), y, end, y, c, 1.5)
            p.dot(end, y, 3.7, c)
            p.right(x + 229, y, f"{v:,.1f}", 11, INK, limit=61)
    row_names(p, ys, 18, 11)
    return p.save(SLUG)


if __name__ == "__main__":
    draw()
