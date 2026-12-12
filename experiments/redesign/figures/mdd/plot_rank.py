"""CPU P1 ranking, with raw sums printed next to a log-scale dot plot."""
import sys

from common import (DATASETS, DIM, INK, REDESIGN, RULE, cpu_rows, emit, header, label,
                    output, plt, rows_axis, style)

sys.path.insert(0, str(REDESIGN / "cpu"))
from run import PRIMARY  # noqa: E402


def main():
    dest = output()
    cells = cpu_rows()
    assert len(PRIMARY) == 10 and "MDD-Base" in PRIMARY
    totals = []
    for policy in PRIMARY:
        by_source = {s: sum(v[policy] for k, v in cells.items() if k[0] == s) for s in DATASETS}
        totals.append(dict(policy=policy, J_us=sum(by_source.values()),
                           **{s + "_us": v for s, v in by_source.items()}))
    totals.sort(key=lambda r: r["J_us"])
    n = len(totals)
    fig = plt.figure(figsize=(9.6, 4.6))
    ax = rows_axis(fig, [.206, .164, .275, .68], n)
    ax.set_xscale("log")
    ax.set_xlim(4800, 510000)
    ax.set_xticks([6000, 10000, 30000, 100000, 300000], ["6千", "1万", "3万", "10万", "30万"])
    ax.minorticks_off()
    ax.set_xlabel("累计额外等待 J（秒，对数轴）", labelpad=7)
    columns = [.593, .704, .851, .977]
    header(fig, .028, .915, "排名", align="left")
    header(fig, .18, .915, "CPU 方法")
    header(fig, .345, .915, "累计等待越低越好", align="center")
    for x, s in zip(columns, ("全部", *DATASETS)):
        count = len(cells) if s == "全部" else sum(k[0] == s for k in cells)
        header(fig, x, .937, s)
        fig.text(x, .889, f"{count} 个条件", ha="right", va="center", color=DIM, fontsize=8.5)
    for i, row in enumerate(totals):
        policy = row["policy"]
        color, marker = style(policy)
        emph = policy in ("MDD-Base", "Ours")
        weight = "bold" if emph else "normal"
        label(ax, .053, i, f"{i+1:02}", color=DIM, size=9)
        label(ax, .184, i, {"A": "按需 LRU", "Ours": "Ours 修订版"}.get(policy, policy),
              color=color if emph else INK, weight=weight, size=10)
        ax.plot(row["J_us"]/1e6, i, marker=marker, markersize=7.7 if emph else 5.3,
                markeredgecolor="white", markeredgewidth=.55, color=color, zorder=3)
        for j, (x, k) in enumerate(zip(columns, ("J_us", *(s+"_us" for s in DATASETS)))):
            label(ax, x, i, f"{row[k]/1e6:,.1f}", size=10, color=color if emph else INK,
                  weight="bold" if emph or not j else "normal")
        if i in (0, 2):
            ax.axhline(i+.5, xmin=-.655, xmax=2.80, color=RULE, linewidth=.65, clip_on=False)
    emit(fig, dest, "01_cpu_ranking", totals)


if __name__ == "__main__":
    main()
