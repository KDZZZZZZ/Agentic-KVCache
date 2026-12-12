"""Zoom in on all our candidates. Same percentage scale across all sources."""

from catalog import CANDIDATES, GROUPS, SOURCES
from metrics import results
from style import INK, RUST, SUB, TEAL, W, Panel, dataset_headers, positions, row_names, scale

SLUG = "02_gain"


def draw():
    o = results()
    ys = positions(CANDIDATES, 94, 21)
    bottom = max(ys.values()) + 11
    p = Panel(bottom + 4)
    p.groups(GROUPS[2:])
    p.right(
        W - 8,
        12,
        "相对 MDD-Base 的累计等待降幅（%）     正值表示等待减少，负值表示等待增加。",
        10.5,
        SUB,
    )
    p.text(7, 42, "自由排序版本", 12, INK, True)
    p.text(7, 70, "三列使用相同比例尺", 10, SUB)
    dataset_headers(p, o, 42)
    for i, s in enumerate(SOURCES):
        x = 151 + 241 * i

        def loc(v):
            if not -5 <= v <= 22:
                raise ValueError(v)
            return x + 10 + (v + 5) * 6.25

        scale(p, 81, bottom, loc, [-5, 0, 5, 10, 15, 20], reference=0)
        p.right(x + 229, 70, "降幅 (%)", 9.5, SUB)
        best = max(o.gain[m][s] for m in CANDIDATES)
        for m, y in ys.items():
            v = o.gain[m][s]
            c = TEAL if v >= 0 else RUST
            p.rect(min(loc(0), loc(v)), y - 5, abs(loc(v) - loc(0)), 10, c)
            p.right(
                x + 229, y, f"{v:+.2f}", 11.5, c if v == best or v < 0 else INK, v == best, limit=46
            )
    row_names(p, ys, 21)
    return p.save(SLUG)


if __name__ == "__main__":
    draw()
