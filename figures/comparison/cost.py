"""Separate observed planner time from changes in simulated J and P99."""

from math import log10

from catalog import ALL, GROUP
from metrics import results, MDD
from style import COL, GRID, INK, MID, RUST, SUB, TEAL, TIE, W, Panel, positions, row_names, scale

SLUG = "05_cost"


def draw():
    o = results()
    ys = positions(ALL, 91, 18)
    end = max(ys.values()) + 9
    p = Panel(end + 5)
    p.groups()
    p.text(445, 12, "条形图按条件计数", 10.5, SUB)
    p.legend([(TEAL, "胜"), (TIE, "平"), (RUST, "负")], 550)
    p.right(W - 7, 12, "均与 MDD-Base 比较", 10.5, SUB)
    p.text(7, 42, "方法", 12, INK, True)
    p.text(7, 69, "计时采用对数轴", 10, SUB)
    p.text(153, 42, "单次规划耗时", 12, INK, True)
    p.right(424, 42, "122 个条件", 10, SUB)
    p.line(153, 54, 424, 54, MID)
    p.right(424, 69, "毫秒 / 次", 9.5, SUB)

    def loc(v):
        if not 0.006 < v < 4:
            raise ValueError(v)
        return 154 + 218 * log10(v / 0.006) / log10(4 / 0.006)

    for y in ys.values():
        p.line(154, y, 371, y, GRID, 0.4)
    scale(p, 80, end, loc, [0.01, 0.03, 0.1, 0.3, 1, 3])
    for m, y in ys.items():
        c = COL[GROUP[m]]
        p.dot(loc(o.plan[m]), y, 3.6, c)
        p.right(424, y, f"{o.plan[m]:.3f}", 11, INK)
    for i, (key, name) in enumerate([("J_us", "总等待 J"), ("p99_us", "单次等待 P99")]):
        x = 445 + 220 * i
        p.text(x, 42, name, 12, INK, True)
        p.right(x + 201, 42, f"{len(o.active)} 个条件", 10, SUB)
        p.line(x, 54, x + 201, 54, MID)
        for j, (word, color) in enumerate(zip("胜平负", (TEAL, SUB, RUST))):
            p.mid(x + 142 + j * 26, 69, word, 10, color, True)
        scale(p, 80, end, lambda v: x + 5 + 3.9 * v, [0, 10, 20, 30])
        for m, y in ys.items():
            left = x + 5
            for j, (v, color) in enumerate(zip(o.pair(m, MDD, key), (TEAL, TIE, RUST))):
                p.rect(left, y - 4, 3.9 * v, 8, color)
                left += 3.9 * v
                p.mid(x + 142 + j * 26, y, v, 10.5, INK)
    row_names(p, ys, 18, 11)
    return p.save(SLUG)


if __name__ == "__main__":
    draw()
