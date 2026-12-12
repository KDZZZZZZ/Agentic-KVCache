"""Every non-trivial condition against the minimum J among the nine baselines."""

from itertools import groupby

from catalog import CANDIDATES, GROUPS, SOURCES
from metrics import BEST, results
from style import GRID, INK, MID, RUST, SUB, TEAL, W, Panel, positions, row_names

SLUG = "04_cases"


def mark(p, x, y, diff):
    if diff < 0:
        p.dot(x, y, 4.3, TEAL)
    elif diff > 0:
        for d in (-4, 4):
            p.line(x - 4, y - d, x + 4, y + d, RUST, 2)
    else:
        p.line(x - 4.5, y, x + 4.5, y, SUB, 1.8)


def draw():
    o = results()
    ys = positions(CANDIDATES, 148, 20)
    end = max(ys.values()) + 10
    p = Panel(end + 5)
    p.groups(GROUPS[2:])
    p.text(242, 12, "与每个条件下等待最少的外部基线比较", 10.5, SUB)
    for i, (diff, title) in enumerate([(-1, "胜"), (0, "平"), (1, "负")]):
        x = 480 + 52 * i
        mark(p, x, 12, diff)
        p.text(x + 10, 12, title, 10, SUB)
    p.right(W - 8, 12, "每列代表一个回放条件", 10.5, SUB)
    x = 153
    for s in SOURCES:
        left = x
        subset = [k for k in o.active if k[0] == s]
        for pack, keys in groupby(subset, lambda k: o.meta[k][0]):
            start = x
            for k in keys:
                _, n, cap, speed, *_ = o.meta[k]
                for j, number in enumerate((n, cap, speed)):
                    p.mid(x + 10, 83 + 18 * j, f"{number:g}", 9.7, SUB, limit=19)
                for m, y in ys.items():
                    mark(p, x + 10, y, o.j[m][k] - o.j[BEST][k])
                x += 20
            p.mid((x + start) / 2, 62, pack, 10.5, SUB, True)
            p.line(start + 2, 72, x - 2, 72, GRID)
            if x != left + 20 * len(subset):
                p.line(x, 56, x, end, MID, 0.7)
        p.mid((left + x) / 2, 40, f"{s}  ·  {len(subset)}", 13, INK, True)
        p.line(left, 51, x, 51, MID, 1)
        if s != SOURCES[-1]:
            p.line(x + 5, 31, x + 5, end, MID, 1.1)
        x += 10
    for y, label in [
        (40, "数据来源"),
        (62, "测试集"),
        (83, "并发数"),
        (101, "容量倍数"),
        (119, "读速倍数"),
    ]:
        p.text(7, y, label, 10.5, SUB)
    p.line(7, 133, W - 7, 133, MID)
    p.mid(825, 70, "条件数", 11, SUB, True)
    for j, (name, color) in enumerate(zip("胜平负", (TEAL, SUB, RUST))):
        x = 797 + 29 * j
        p.mid(x, 115, name, 10.5, color, True)
        for m, y in ys.items():
            p.mid(x, y, o.pair(m, BEST)[j], 11.5, color, True)
    row_names(p, ys, 20)
    return p.save(SLUG)


if __name__ == "__main__":
    draw()
