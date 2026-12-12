"""Render the M1 workload figure from aggregate records, without exposing session IDs."""

import csv
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter, StrMethodFormatter, NullLocator

HERE = Path(__file__).resolve().parent
DATA = HERE / "results"
INK, SUB, RULE = "#182F47", "#42586C", "#DBE3EA"
BLUE, GREEN, RUST = "#376996", "#007C76", "#A94E20"


def read(name):
    with (DATA / name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def render():
    series = read("copilot_5min.csv")
    summary = {r["series"]: r for r in read("copilot_summary.csv")}
    cdf = read("copilot_cdf.csv")
    profiles = read("local_profiles.csv")
    assert len(series) == 7 * 24 * 12
    plt.rcParams.update(
        {
            "font.family": ["Microsoft YaHei", "DejaVu Sans"],
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": SUB,
            "ytick.color": SUB,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#91A3B0",
            "axes.linewidth": 0.65,
            "pdf.fonttype": 42,
            "axes.unicode_minus": False,
            "legend.frameon": False,
            "axes.axisbelow": True,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
        }
    )
    fig = plt.figure(figsize=(12.6, 8.1), layout=None)
    grid = fig.add_gridspec(
        3,
        2,
        left=0.085,
        right=0.975,
        top=0.935,
        bottom=0.093,
        wspace=0.24,
        hspace=0.68,
        height_ratios=(0.72, 0.72, 1.48),
    )
    live, tools, cum, kv = (fig.add_subplot(x) for x in [grid[0, :], grid[1, :], grid[2, 0], grid[2, 1]])
    for ax in fig.axes:
        ax.grid(axis="y", linewidth=0.6, color=RULE)
        ax.tick_params(labelsize=10)

    def header(ax, letter, note):
        ax.text(
            0,
            1.095,
            letter,
            weight="bold",
            color=INK,
            transform=ax.transAxes,
            fontsize=11.5,
            va="bottom",
        )
        ax.text(1, 1.095, note, color=SUB, transform=ax.transAxes, fontsize=10, ha="right", va="bottom")

    x = (np.arange(len(series)) + 0.5) / 288
    for ax, k, c in [(live, "live", BLUE), (tools, "tools", GREEN)]:
        vals = np.asarray([float(r[k + "_mean"]) for r in series])
        top = int(summary[k]["peak"])
        peak_stamp = datetime.fromisoformat(summary[k]["first_peak_utc"])
        peak_x = (peak_stamp - datetime.fromisoformat(series[0]["start_utc"])).total_seconds() / 86400
        ax.plot(x, vals, color=c, lw=1.4)
        ax.scatter([peak_x], [top], color=c, s=26, zorder=4)
        ax.annotate(
            f"峰值 {top:,}",
            (peak_x, top),
            xytext=(-9 if peak_x > 5.6 else 9, 5),
            textcoords="offset points",
            ha="right" if peak_x > 5.6 else "left",
            va="center",
            fontsize=10,
            color=c,
            weight="bold",
        )
        ax.set(ylim=(0, top * 1.25), xlim=(0, 7), ylabel="会话数")
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.set_xticks(range(8), [f"6/{i}" for i in range(1, 9)])
        ax.grid(axis="x", color=RULE, lw=0.6)
    header(
        live,
        "A1   Copilot  ·  存续会话（含空闲）",
        "2026 年 6 月，UTC　｜　折线为 5 分钟均值，圆点为事件扫描峰值",
    )
    header(tools, "A2   Copilot  ·  工具批次执行中的会话", "同一会话内的并行批次只计一次")
    header(cum, "B   工具并发的时间分布", "Copilot 公开样本")
    for k, c, name, style in [
        ("tools", GREEN, "工具执行中", "-"),
        ("tools_without_llm", RUST, "工具执行中且无模型调用", "--"),
        ("tools_le60", BLUE, "只保留不超过 60 秒的工具区间", ":"),
    ]:
        pts = [r for r in cdf if r["series"] == k]
        cum.step(
            [int(r["n"]) for r in pts] + [int(summary["tools"]["peak"])],
            [float(r["cdf"]) for r in pts] + [1.0],
            where="post",
            lw=2,
            color=c,
            ls=style,
            label=name,
        )
    cum.axhline(0.5, color="#93A7B5", lw=0.8, ls=":")
    cum.set(
        xlabel="同时执行工具的会话数",
        ylabel="累计时间占比",
        ylim=(0, 1.04),
        xlim=(0, 1.03 * int(summary["tools"]["peak"])),
    )
    cum.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    cum.legend(loc="lower right", fontsize=9.8)
    header(kv, "C   同轮私有前缀需求", "合成分组　｜　实线为中位数，阴影至 P95")
    for src, c, marker in [
        ("TraceLab", RUST, "s"),
        ("FreeInference", GREEN, "o"),
        ("LMCache", BLUE, "^"),
    ]:
        rows = [r for r in profiles if r["dataset"] == src]
        n = [int(r["n"]) for r in rows]
        med = [float(r["p50_tokens"]) for r in rows]
        high = [float(r["p95_tokens"]) for r in rows]
        kv.fill_between(n, med, high, color=c, alpha=0.13, linewidth=0)
        kv.plot(n, med, marker=marker, lw=1.6, color=c, ms=4.6, label=src)
    kv.set(xscale="log", yscale="log", xlabel="每组不同会话数", ylabel="前缀总量（token 当量）")
    ticks = [2**i for i in range(8)]
    kv.set_xticks(ticks, [str(x) for x in ticks])
    kv.set_yticks([1e4, 1e5, 1e6, 1e7], ["1 万", "10 万", "100 万", "1,000 万"])
    kv.xaxis.set_minor_locator(NullLocator())
    kv.yaxis.set_minor_locator(NullLocator())
    kv.legend(loc="upper left", fontsize=9.5, handlelength=1.8)
    for ext, dpi in [("pdf", 300), ("png", 300)]:
        fig.savefig(DATA / f"m1.{ext}", dpi=dpi, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    render()
