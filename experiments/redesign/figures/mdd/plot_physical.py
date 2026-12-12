"""Rank the six original P3 methods separately from the later three-arm runs."""
import json
from math import isclose
from statistics import mean

from common import DIM, INK, REDESIGN, RULE, SLATE, emit, header, label, output, plt, read, rows_axis, style

PACKS = ("test1", "test2")


def load():
    resource = read(REDESIGN / "resource/results/summary.csv")
    gpu = [r for r in read(REDESIGN / "gpu/results/runs.csv") if r["phase"] == "formal"]
    trials = read(REDESIGN / "gpu/results/formal_summary.csv")
    assert len(resource) == len(gpu) == 24
    with (REDESIGN / "resource/results/runs.jsonl").open(encoding="utf-8") as f:
        raw = {(r["policy"], r["pack"], r["tier"]): r for r in map(json.loads, f)}
    assert len(raw) == 24
    for r in resource:
        trial = raw[r["policy"], r["pack"], r["tier"]]
        assert trial["recoveries"] == 12 and trial["J_us"] == int(r["J_us"])
    assert len(trials) == 6 and all(r["status"] == "complete" for r in resource)
    assert all(int(r["request_errors"]) == 0 and int(r["restores_measured"]) == 72 for r in gpu)
    assert all(int(r["read_pages"]) == 0 for r in resource if r["tier"] == "ample")
    controls = {r["policy"]: r for r in trials}
    panels = {}
    for name, source, roomy in [("P3a", resource, "ample"), ("P3b", gpu, "loose")]:
        values = {(r["policy"], r["pack"], r["tier"]): r for r in source}
        assert len(values) == 24 and set(controls) == {r["policy"] for r in source}
        records = []
        for method, summary in controls.items():
            obs = [values[method, p, t] for p in PACKS for t in (roomy, "tight")]
            if name == "P3a":
                times = [int(r["J_us"]) / 1e6 for r in obs]
                metric, aggregate = "sum_J", sum(times)
            else:
                times = [float(r["mean_return_to_first_ms"]) / 1000 for r in obs]
                metric, aggregate = "mean_return_to_first", mean(times)
                assert isclose(aggregate, float(summary["mean_return_to_first_ms"]) / 1000)
            records.append(dict(panel=name, policy=method, metric=metric, aggregate_s=aggregate,
                                test1_loose_s=times[0], test1_tight_s=times[1],
                                test2_loose_s=times[2], test2_tight_s=times[3]))
        panels[name] = sorted(records, key=lambda r: r["aggregate_s"])
    return panels


def plot_panel(fig, name, data, bottom):
    height = .304
    ax = rows_axis(fig, [.202, bottom, .26, height], len(data))
    ax.set_xlim(0, 40)
    ax.set_xticks([0, 10, 20, 30, 40])
    positions = [.546, .66, .765, .874, .977]
    is_file = name == "P3a"
    header(fig, .183, bottom+height+.045, "P3a  真实文件" if is_file else "P3b  单卡推理")
    header(fig, .333, bottom+height+.045, "总等待 J（秒）" if is_file else "返回至首词元（秒）", align="center")
    header(fig, positions[0], bottom+height+.045, "合计" if is_file else "均值")
    for j, pack in enumerate(PACKS):
        x1, x2 = positions[1+2*j:3+2*j]
        header(fig, (x1+x2)/2-.028, bottom+height+.067, pack, align="center")
        header(fig, x1, bottom+height+.024, "宽容量", size=8.6)
        header(fig, x2, bottom+height+.024, "紧容量", size=8.6)
    keys = ["aggregate_s", "test1_loose_s", "test1_tight_s", "test2_loose_s", "test2_tight_s"]
    lowest = {k: min(r[k] for r in data) for k in keys}
    for i, row in enumerate(data):
        method = row["policy"]
        display = {"A": "按需 LRU" if is_file else "原生 HiCache", "Ours": "Ours 首轮"}.get(method, method)
        color, _ = style(method)
        highlight = method in ("MDD-Exact", "Ours")
        ax.barh(i, row["aggregate_s"], height=.46, color=color if highlight else "#9AAFC2",
                hatch="///" if method == "MDD-Exact" else None, linewidth=0, edgecolor="white", zorder=3)
        label(ax, .183, i, display, weight="bold" if highlight else "normal", color=color if highlight else INK)
        label(ax, .043, i, str(i+1), color=DIM, size=9)
        for x, k in zip(positions, keys):
            places = 6 if is_file and "loose" in k else 3
            best = row[k] == lowest[k]
            label(ax, x, i, f"{row[k]:.{places}f}", size=9.6,
                  color=color if highlight else INK if best else SLATE, weight="bold" if best else "normal")
        if i < len(data)-1:
            ax.axhline(i+.5, xmin=1.08, xmax=2.98, color=RULE, lw=.48, clip_on=False)
    n = len(PACKS) * 2
    note = (f"每种方法 {n} 个条件，每个条件 12 次恢复。宽容量均无需读页。" if is_file else
            f"每种方法 {n} 个条件，每个条件 72 次恢复。均值包含排队、缓存处理和推理。")
    fig.text(.978, bottom-.046, note, ha="right", va="center", color=DIM, fontsize=8.9)


def main():
    tables = load()
    fig = plt.figure(figsize=(9.6, 7.55))
    plot_panel(fig, "P3a", tables["P3a"], .59)
    plot_panel(fig, "P3b", tables["P3b"], .103)
    fig.text(.028, .025, "每列最小值加粗。两种后端分别排名，时间指标的定义不同。",
             color=DIM, size=9.1)
    emit(fig, output(), "03_physical", tables["P3a"]+tables["P3b"])


if __name__ == "__main__":
    main()
