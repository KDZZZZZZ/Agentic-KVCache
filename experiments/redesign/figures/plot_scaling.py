"""Render T2 using the positive-wait inputs at 64 pages per request."""
import argparse
import json
from collections import defaultdict
from statistics import median

from matplotlib import ticker

from plot_style import BLUE, GREY, HERE, ORANGE, plt, save


def load_values(raw_path, summary_path):
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    declared = {row["n"]: row["wall_ms"] for row in summary["rows"] if row["panel"] == "fixed_pages"}
    samples = defaultdict(dict)
    for line in raw_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["panel"] != "fixed_pages":
            continue
        n, seed = row["n"], row["seed"]
        if row["pages"] != 64 or row["zero_shortcut"] or seed in samples[n]:
            raise ValueError(f"unexpected fixed-pages input at N={n}, seed={seed}")
        if n <= summary["fresh_path_max_n"]:
            values = row["objectives_or_checksums"]
            if (values["fresh_path_FT"] != values["batch_path_FT"]
                    or row["all_child_path_values_compared"] != n * (n + 1) // 2):
                raise ValueError(f"unmatched path scores at N={n}, seed={seed}")
        samples[n][seed] = {
            method: median(r["wall_ms"] for r in reps) for method, reps in row["timings"].items()
        }
    if set(samples) != set(declared) or any(set(seeds) != set(summary["seeds"]) for seeds in samples.values()):
        raise ValueError("incomplete seed or size coverage")
    for n, seeds in samples.items():
        for method in ("fresh_path_FT", "batch_path_FT", "archived_complete", "final_complete"):
            if method in declared[n]:
                measured = median(s[method] for s in seeds.values())
                if abs(measured - declared[n][method]) > 0.00011:
                    raise ValueError(f"published median differs at N={n}, method={method}")
    return samples, summary


def series(ax, samples, sizes, method, label, color, marker, linestyle):
    groups = [[s[method] for s in samples[n].values()] for n in sizes]
    ax.fill_between(sizes, [min(v) for v in groups], [max(v) for v in groups],
                    alpha=.12, color=color, linewidth=0, zorder=1)
    ax.plot(sizes, [median(v) for v in groups], color=color, marker=marker, markersize=4.2,
            markerfacecolor="white", markeredgewidth=1.1, linewidth=1.45,
            linestyle=linestyle, label=label, zorder=2)


def render(raw, summary_path, output):
    samples, summary = load_values(raw, summary_path)
    all_sizes = sorted(samples)
    matched = [n for n in all_sizes if n <= summary["fresh_path_max_n"]]
    shown = [value for n, seeds in samples.items() for times in seeds.values()
             for method, value in times.items() if method in ("archived_complete", "final_complete")
             or (n in matched and method in ("fresh_path_FT", "batch_path_FT"))]
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.55, 3.03))
    fig.subplots_adjust(left=.08, right=.981, bottom=.25, top=.93, wspace=.38)
    for ax, sizes, ylabel, panel in (
        (left, matched, "Time to score a fixed path (ms)", "(a)"),
        (right, all_sizes, "Time to produce a plan (ms)", "(b)"),
    ):
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(sizes, labels=[str(n) for n in sizes], fontsize=8)
        ax.tick_params(length=3.2, pad=2.5)
        ax.yaxis.set_minor_locator(ticker.NullLocator())
        ax.set_ylim(min(shown) / 1.5, max(shown) * 1.8)
        ax.set_xlim(sizes[0] / 1.2, sizes[-1] * 1.21)
        ax.grid(axis="y", color="#d9dee0", linewidth=.5)
        ax.set_axisbelow(True)
        ax.set_xlabel("Concurrent requests")
        ax.set_ylabel(ylabel)
        ax.text(-.13, 1.012, panel, transform=ax.transAxes, fontweight="bold", fontsize=10)
    series(left, samples, matched, "fresh_path_FT", "Recompute each candidate", ORANGE, "s", "--")
    series(left, samples, matched, "batch_path_FT", "Incremental batch", BLUE, "o", "-")
    series(right, samples, all_sizes, "archived_complete", "Prior planner", ORANGE, "s", "--")
    series(right, samples, all_sizes, "final_complete", "Final planner", BLUE, "o", "-")
    for ax in (left, right):
        ax.legend(loc="upper left", bbox_to_anchor=(-.01, 1.01), frameon=False,
                  borderaxespad=.25, handlelength=2.15, fontsize=8)
    fig.text(.08, .053,
             f"64 pages/request. Points show medians across {len(summary['seeds'])} input seeds. Shading spans their range.",
             fontsize=8.2, color=GREY)
    save(fig, "t2_scaling", output)


if __name__ == "__main__":
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    theory = HERE.parent / "theory" / "results"
    parser.add_argument("--raw", type=Path, default=theory / "t2_scaling.jsonl")
    parser.add_argument("--summary", type=Path, default=theory / "t2_scaling.json")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    render(args.raw, args.summary, args.output)
