"""Waiting-time gap against MDD with increasingly matched controls."""
from collections import defaultdict

from common import (CPU, DATASETS, DIM, INK, RULE, RUST, TEAL, cpu_rows, emit, header,
                    key, label, output, plt, read, rows_axis)

CONTROLS = (
    ("main", "MDD-Base", "MDD-Base", "普通驻留"),
    ("main", "MDD-Exact", "MDD-Exact", "精确驻留"),
    ("matched", "MDD-Exact", "MDD-Exact", "重排 ＋ 读序保护"),
    ("matched", "MDD-Exact+guard", "MDD-Exact", "重排 ＋ 读序保护 ＋ 返回序保底"),
)


def compare():
    cells = cpu_rows()
    matched = defaultdict(dict)
    for r in read(CPU / "matched.csv"):
        row = matched[key(r)]
        assert r["policy"] not in row
        row[r["policy"]] = int(r["J_us"])
        assert cells[key(r)]["Ours"] - int(r["J_us"]) == int(r["Ours_minus_policy_us"])
    assert set(matched) == set(cells)
    assert all(matched[k]["Ours"] == r["Ours"] for k, r in cells.items())
    output_rows = []
    for arm, policy, _, _ in CONTROLS:
        table = cells if arm == "main" else matched
        for source in ("all", *DATASETS):
            pairs = [(v["Ours"], v[policy]) for k, v in table.items() if source in ("all", k[0])]
            ours, base = map(sum, zip(*pairs))
            output_rows.append(dict(protocol=arm, baseline=policy, source=source, n=len(pairs),
                                    ours_us=ours, baseline_us=base, saved_us=base-ours,
                                    saved_pct=100*(base-ours)/base,
                                    wins=sum(a < b for a, b in pairs), ties=sum(a == b for a, b in pairs),
                                    losses=sum(a > b for a, b in pairs), both_zero=sum(a == b == 0 for a, b in pairs)))
    return output_rows


def main():
    rows = compare()
    fig = plt.figure(figsize=(9.6, 3.35))
    ax = rows_axis(fig, [.251, .226, .251, .62], len(CONTROLS))
    ax.set_xlim(0, 18)
    ax.set_xticks([0, 5, 10, 15], ["0", "5", "10", "15"])
    ax.set_xlabel("修订版累计等待降幅（%）", labelpad=7)
    sources = [.63, .758, .858]
    header(fig, .026, .928, "对照方法", align="left")
    header(fig, .376, .928, f"全部 {rows[0]['n']} 个条件", align="center")
    for x, ds in zip(sources, DATASETS):
        header(fig, x, .928, ds, size=9.2)
    header(fig, .978, .928, "Ours 胜 / 平 / 负", size=8.8)
    for i, (_, _, name, sub) in enumerate(CONTROLS):
        r, *sources_data = rows[4*i:4*i+4]
        val = r["saved_pct"]
        label(ax, .026, i-.125, name, color=INK, weight="bold", align="left", size=10.2)
        label(ax, .026, i+.199, sub, size=8.8, color=DIM, align="left")
        ax.hlines(i, 0, val, color=TEAL, linewidth=2.2)
        ax.plot(val, i, "o", color=TEAL, markersize=6.4, clip_on=False)
        text = f"{val:.4f}%" if abs(val) < .1 else f"{val:.2f}%"
        ax.annotate(text, (val, i), xytext=(6, 0), textcoords="offset points", va="center",
                    color=TEAL, fontsize=10, weight="bold")
        for x, item in zip(sources, sources_data):
            gap = item["saved_pct"]
            label(ax, x, i, f"{gap:+.2f}%", size=9.8, color=RUST if gap < 0 else TEAL)
        label(ax, .978, i, f"{r['wins']} / {r['ties']} / {r['losses']}", weight="bold", size=9.4)
        if i != len(CONTROLS)-1:
            ax.axhline(i+.5, xmin=-.894, xmax=2.90, color=RULE, linewidth=.65, clip_on=False)
    fig.text(.98, .066, "正值表示 Ours 少等，负值表示 MDD 少等", ha="right", va="center",
             color=DIM, fontsize=9.2)
    emit(fig, output(), "02_mdd_controls", rows)


if __name__ == "__main__":
    main()
