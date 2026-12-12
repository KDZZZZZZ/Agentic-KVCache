"""Separate gross savings and extra wait under matched execution and return-order guard."""
from common import DATASETS, DIM, INK, RULE, RUST, TEAL, emit, header, label, output, plt, rows_axis, CPU, read
from plot_gaps import compare


def breakdown():
    pairs = [r for r in read(CPU / "matched.csv") if r["policy"] == "MDD-Exact+guard"]
    totals = {r["source"]: r for r in compare() if r["baseline"] == "MDD-Exact+guard"}
    records = []
    for source in (*DATASETS, "all"):
        diffs = [-int(r["Ours_minus_policy_us"]) for r in pairs if source in ("all", r["dataset"])]
        gain = sum(d for d in diffs if d > 0)
        cost = -sum(d for d in diffs if d < 0)
        r = totals[source]
        assert gain - cost == r["saved_us"] and len(diffs) == r["n"]
        records.append(dict(source=source, n=len(diffs), gross_saved_us=gain, gross_extra_us=cost,
                            net_saved_us=gain-cost, wins=r["wins"], ties=r["ties"], losses=r["losses"]))
    return records


def main():
    data = breakdown()
    fig = plt.figure(figsize=(9.6, 3.55))
    ax = rows_axis(fig, [.18, .188, .65, .675], len(data))
    ax.set_xlim(-176, 176)
    ax.set_xticks([-150, -100, -50, 0, 50, 100, 150])
    ax.axvline(0, color=DIM, linewidth=.8, zorder=2)
    header(fig, .155, .93, "Ours 胜 / 平 / 负")
    header(fig, .978, .93, "净节省（秒）")
    for x, txt, color in [(.363, "Ours 多等的时间", RUST), (.647, "Ours 少等的时间", TEAL)]:
        fig.text(x, .93, txt, ha="center", va="center", color=color, fontsize=10, weight="bold")
    ax.set_xlabel("相同重排、读序保护和返回序保底下的累计等待差（MDD-Exact − Ours，秒）", labelpad=6)
    for i, r in enumerate(data):
        total = r["source"] == "all"
        name = f"全部 {r['n']} 个条件" if total else r["source"]
        label(ax, .155, i-.125, name, weight="bold", size=10.1)
        label(ax, .155, i+.186, f"{r['wins']} / {r['ties']} / {r['losses']}", color=DIM, size=9.1)
        if total:
            ax.axhline(i-.5, xmin=-.24, xmax=1.225, color=RULE, linewidth=.65, clip_on=False)
        for seconds, color, hatch in [(-r["gross_extra_us"]/1e6, RUST, "///"),
                                      (r["gross_saved_us"]/1e6, TEAL, None)]:
            ax.barh(i, seconds, height=.48, color=color, hatch=hatch, linewidth=0, edgecolor="white", zorder=3)
            dx, align = (5, "left") if seconds > 0 else (-5, "right")
            ax.annotate(f"{seconds:+.2f}", (seconds, i), xytext=(dx, 0), textcoords="offset points",
                        ha=align, va="center", color=color, size=9.5, weight="bold" if total else "normal")
        label(ax, .978, i, f"{r['net_saved_us']/1e6:+.3f}", color=INK, weight="bold", size=10.5)
    emit(fig, output(), "02b_matched_balance", data)


if __name__ == "__main__":
    main()
