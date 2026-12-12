"""Draw the ten-slot example from the archived snapshot."""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle


HERE = Path(__file__).resolve().parent
SNAPSHOT = HERE.parent / "experiments/kv-replay/kv_experiments/zero.json"
INK = "#1E3544"
SUBTLE = "#435D6A"
RULE = "#C2CDD2"
PALETTE = {
    "A": ("#DCEAF5", "#316B8B"),
    "B": ("#D8EDE5", "#236D5F"),
    "H": ("#F5E6D1", "#96602F"),
}


def plot():
    available = set(font_manager.get_font_names())
    families = ["Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei"]
    cjk_font = next((family for family in families if family in available), None)
    if cjk_font is None:
        raise RuntimeError("Install a Chinese font such as Noto Sans CJK SC to render the labels.")
    mpl.rcParams.update({"font.family": cjk_font, "text.color": INK, "hatch.linewidth": 1.05})

    data = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    a, b, h = data["jobs"]
    assert [job["id"] for job in (a, b, h)] == ["A", "B", "H"]
    capacity = data["capacity_pages"]
    delta = data["page_read_time"]
    kept = capacity - a["pages"] - b["pages"]
    needed = sum(job["pages"] for job in (a, b, h))
    assert [job["resident_pages"] for job in (a, b, h)] == [0, 0, capacity]
    assert a["need_time"] + a["use_time"] == b["need_time"]

    fig = plt.figure(figsize=(10.8, 4.45), facecolor="white")
    fig.text(.045, .925, "逐页读取的时间线", weight="bold", size=17)
    fig.text(.955, .93, f"每 {delta} 个时间单位读 1 页", ha="right", color=SUBTLE, size=12)

    timeline = fig.add_axes([.052, .575, .896, .295])
    timeline.set(xlim=(-.05, h["need_time"] + .05), ylim=(-.4, 1.0))
    timeline.axis("off")
    start = 0
    for job in (a, b, h):
        name = job["id"]
        count = job["pages"] - (kept if name == "H" else 0)
        end = start + count * delta
        assert end == job["need_time"]
        fill, edge = PALETTE[name]
        timeline.add_patch(Rectangle((start, .24), end-start, .64, facecolor=fill, edgecolor=edge))
        for page in range(1, count):
            x = start + page * delta
            timeline.plot([x, x], [.24, .33], color=edge, lw=.9)
        timeline.text((start+end)/2, .57, f"{name}   读取 {count} 页", ha="center", va="center",
                      size=14, color=edge, weight="bold")
        align = "right" if name == "H" else "center"
        timeline.text(end, .10, str(end), ha=align, va="top", size=12)
        timeline.text(end, -.15, f"{name} 返回", ha=align, va="top", size=11, color=SUBTLE)
        start = end
    timeline.text(0, .10, "0", ha="left", va="top", size=12)
    timeline.text(0, -.15, "快照起点", ha="left", va="top", size=11, color=SUBTLE)

    fig.add_artist(plt.Line2D([.045, .955], [.525, .525], transform=fig.transFigure, color=RULE, lw=.85))
    fig.text(.045, .435, f"时刻 {b['need_time']} 前一瞬的 {capacity} 个 DRAM 槽位", weight="bold", size=15)
    slots = fig.add_axes([.045, .233, .487, .157])
    slots.set(xlim=(0, capacity), ylim=(0, 1))
    slots.axis("off")
    cells = ["A"] * a["pages"] + ["B"] * b["pages"] + ["H"] * kept
    for i, name in enumerate(cells):
        fill, edge = PALETTE[name]
        in_flight = i == a["pages"] + b["pages"] - 1
        slots.add_patch(Rectangle((i+.045, .13), .91, .75, facecolor=fill, edgecolor=edge,
                                  linewidth=1, hatch="///" if in_flight else None))
        slots.text(i+.5, .51, name, ha="center", va="center", size=13, color=edge, weight="bold",
                   bbox={"facecolor":fill, "edgecolor":"none", "pad":.6} if in_flight else None)
    fig.text(.045, .170, "A 正在使用 4 页，B 已占 4 槽，H 保留 2 页。", size=11.8)
    fig.text(.045, .085, "斜线表示 B 的最后一页正在读取，槽位已预留。", size=10.5, color=SUBTLE)

    fig.text(.574, .435, "两种返回时刻对保留页数 K 的要求", weight="bold", size=15)
    table = fig.add_axes([.573, .055, .382, .325])
    table.set(xlim=(0, 1), ylim=(0, 1))
    table.axis("off")
    x_positions = (.11, .365, .62, .88)
    for x, label in zip(x_positions, ["H 返回", "带宽要求", "容量要求", "零等待"]):
        table.text(x, .86, label, ha="center", va="center", size=11, color=SUBTLE)
    table.plot([0, 1], [.69, .69], color=RULE, lw=.9)
    for y, deadline in ((.51, h["need_time"]), (.15, h["need_time"] - delta)):
        lower = needed - deadline // delta
        state = "可行" if lower <= kept else "不可行"
        for x, label in zip(x_positions, [deadline, f"K ≥ {lower}", f"K ≤ {kept}", state]):
            table.text(x, y, label, ha="center", va="center", size=12, weight="medium")

    fig.savefig(HERE / "retention-timeline.png", dpi=225, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot()
