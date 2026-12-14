"""Render the recorded post-return file-read backlog, sampled every 10 seconds."""
import csv
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.font_manager import fontManager
from matplotlib.lines import Line2D


def main():
    out = Path(__file__).parent / "results"
    with (out / "p3b_timeline.csv").open(encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    fonts = {f.name for f in fontManager.ttflist}
    mpl.rcParams["font.family"] = next(f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if f in fonts)
    mpl.rcParams["text.color"] = "#142742"
    fig = Figure(figsize=(12, 4.8), dpi=160, facecolor="white")
    fig.text(.055, .895, "工具到期后，仍在等自己开始读页的请求数", size=18, weight="bold")
    colors = ("#24569D", "#C1551B")
    lines = [Line2D([], [], color=c, lw=2.5, ls=ls) for c, ls in zip(colors, ("-", "--"))]
    fig.legend(lines, ["RF", "RF-Cut"], ncols=2, loc="upper right",
               bbox_to_anchor=(.97, .977), frameon=False, fontsize=11)
    for ix, (n, stop, top, tick) in enumerate(((512, 210, 180, 60), (1024, 450, 500, 120))):
        ax = fig.add_axes((.066+ix*.49, .226, .398, .518))
        ax.set_title(f"{n:,} 个会话", loc="left", fontsize=13, pad=11)
        ax.set_xlim(0, stop)
        ax.set_ylim(0, top)
        ax.set_xticks(range(0, stop+1, 30 if ix == 0 else 60))
        ax.set_yticks(range(0, top+1, 30 if ix == 0 else 100))
        ax.grid(axis="y", color="#dbe2eb", lw=.8)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors="#52647a", length=0, pad=6, labelsize=9)
        ax.axvline(tick, color="#939eaa", lw=1, ls=":")
        for label, color, style in zip(("Rank-Frontier", "RF-Cut"), colors, ("-", "--")):
            points = {int(r["seconds"]): int(r["waiting_get"]) for r in rows
                      if r["policy"] == label and int(r["size"]) == n}
            ax.plot(list(points), list(points.values()), color=color, lw=2.3, ls=style)
            ax.scatter(tick, points[tick], facecolor=color, edgecolor="white", s=45, zorder=3)
            ax.annotate(str(points[tick]), (tick, points[tick]), color=color, fontsize=11, weight="bold",
                        xytext=(-13, 9) if style == "-" else (4, -15), textcoords="offset points")
        ax.set_xlabel("距各自实验起点的时间（秒）", fontsize=9, color="#52647a", labelpad=7)
    fig.text(.055, .038, "P3b  ·  每 10 秒取样。两条线来自独立单波，纵轴刻度随会话规模变化。累计等待按原始事件逐笔计算。",
             size=9, color="#52647a")
    fig.savefig(out / "p3b_queue.png")


if __name__ == "__main__":
    main()
