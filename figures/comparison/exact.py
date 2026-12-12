"""Compare static ordered costs against exhaustive OPT, not trace replay."""

from math import log10

from catalog import GROUP, GROUPS
from metrics import snapshot_stats
from style import COL, GRID, INK, MID, SUB, W, Panel, scale

SLUG = "06_exact"


def draw():
    scores = snapshot_stats()
    order = sorted(scores, key=lambda m: (-scores[m]["hits"], scores[m]["gap"]))
    ys = {m: 95 + 22 * i for i, m in enumerate(order)}
    end = max(ys.values()) + 11
    p = Panel(end + 6)
    p.groups(GROUPS[1:])
    p.right(W - 8, 12, "按最优命中次数降序排列，同分时累计差距小的在前。", 10.5, SUB)
    p.text(7, 42, "静态排序方法", 12, INK, True)
    p.text(7, 70, "共 900 个样例", 10, SUB)
    p.text(162, 42, "命中最优排序的比例", 12, INK, True)
    p.right(552, 42, "越高越好", 10.5, SUB)
    p.line(162, 54, 552, 54, MID)
    p.right(494, 70, "次数", 10, SUB)
    p.right(550, 70, "占比", 10, SUB)
    scale(p, 81, end, lambda v: 165 + v * 2.76, [0, 25, 50, 75, 100], "%")
    p.text(578, 42, "相对最优值的累计差距", 12, INK, True)
    p.right(867, 42, "越小越好", 10.5, SUB)
    p.line(578, 54, 867, 54, MID)
    p.right(867, 70, "时间单位", 9.5, SUB)

    def loc(v):
        if not 100 <= v <= 100000:
            raise ValueError(v)
        return 592 + (log10(v) - 2) * 67

    for y in ys.values():
        p.line(592, y, 793, y, GRID, 0.45)
    scale(p, 81, end, loc, [100, 1000, 10000, 100000])
    for m, y in ys.items():
        p.row(m, y)
        c = COL[GROUP[m]]
        r = scores[m]
        v = 100 * r["hits"] / r["n"]
        p.rect(165, y - 5, 2.76 * v, 10, c)
        p.right(494, y, r["hits"], 11.5, INK)
        p.right(550, y, f"{v:.1f}%", 11.5, INK, True)
        p.dot(loc(r["gap"]), y, 4, c)
        p.right(867, y, f"{r['gap']:,}", 11.5, INK)
    return p.save(SLUG)


if __name__ == "__main__":
    draw()
