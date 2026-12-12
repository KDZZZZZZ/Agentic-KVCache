"""Count paired wins and losses, keeping the two diagnostic columns separate."""

from catalog import BASES, CANDIDATES, GROUPS
from metrics import BEST, results
from style import INK, MID, SUB, W, WHITE, Panel, positions, row_names

SLUG = "03_head_to_head"
STEPS = [
    (-30, "#FAD9C9", "负多"),
    (0, "#ECF0F2", "持平"),
    (1, "#D6ECE7", "+1 至 9"),
    (10, "#A5D7D0", "+10 至 19"),
    (20, "#36857E", "+20 至 29"),
    (30, "#055852", "+30"),
]


def draw():
    o = results()
    ys = positions(CANDIDATES, 96, 22)
    p = Panel(max(ys.values()) + 16)
    p.groups(GROUPS[2:])
    p.text(256, 12, "净胜场", 10.5, SUB, True)
    p.legend([(color, s) for t, color, s in STEPS], 305)
    p.right(W - 8, 12, "每格为胜 / 负", 10.5, INK, True)
    p.text(7, 48, "自由排序版本", 12, INK, True)
    p.text(7, 70, f"共 {len(o.active)} 个有等待条件", 10, SUB)
    p.mid(438, 39, "9 个外部基线", 11, SUB, True)
    p.line(151, 50, 725, 50, MID)
    p.mid(803, 39, "补充对照", 11, SUB, True)
    p.line(741, 50, 866, 50, MID)
    for i, b in enumerate((*BASES, BEST, "MDD-Exact")):
        title = {
            "MDD-Base": ("MDD", "Base"),
            "A": ("LRU (A)",),
            "TripleKV-Oracle": ("TripleKV", "Oracle"),
            BEST: ("逐条件", "最优基线"),
            "MDD-Exact": ("MDD", "Exact"),
        }.get(b, (b,))
        x = 182 + 64 * i + (14 if i >= 9 else 0)
        for j, word in enumerate(title):
            p.mid(x, 67 + (j - (len(title) - 1) / 2) * 12, word, 10, INK, True, limit=62)
        for m, y in ys.items():
            w, _, loss = o.pair(m, b)
            net = w - loss
            color = next(c for threshold, c, _ in reversed(STEPS) if net >= threshold)
            p.rect(x - 31, y - 10, 62, 20, color)
            p.mid(x, y, f"{w} / {loss}", 11, WHITE if net >= 20 else INK, True)
    row_names(p, ys, 22)
    return p.save(SLUG)


if __name__ == "__main__":
    draw()
