"""Render T2 fixed-order controls, including the large-page sweep."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from matplotlib import ticker

from plot_scaling import series
from plot_style import BLUE, GREY, HERE, INK, ORANGE, plt, save


def render(raw, summary_path, output):
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    expected = {(r["panel"], r["n"], r["pages"]): r["wall_ms"] for r in summary["rows"]}
    panels = {"small_vector_control": defaultdict(dict), "fixed_N": defaultdict(dict)}
    for line in raw.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        panel = row["panel"]
        if panel not in panels:
            continue
        n, pages, seed = row["n"], row["pages"], row["seed"]
        small = panel == "small_vector_control"
        x = n if small else pages
        methods = ["all_K", "endpoints"] + (["all_keep_vectors"] if small else [])
        obj = row["objectives_or_checksums"]
        if (len({obj[m] for m in methods}) != 1 or seed in panels[panel][x]
                or (small and pages != 16) or (not small and n != 32)):
            raise ValueError(f"mismatched fixed-order input at {panel}, N={n}, pages={pages}, seed={seed}")
        panels[panel][x][seed] = {m: median(v["wall_ms"] for v in row["timings"][m]) for m in methods}
    fig, axes = plt.subplots(1, 2, figsize=(7.55, 3.03))
    fig.subplots_adjust(left=.08, right=.98, bottom=.25, top=.92, wspace=.38)
    for ax, (panel, groups), letter in zip(axes, panels.items(), ("(a)", "(b)")):
        small = panel == "small_vector_control"
        sizes = sorted(groups)
        declared_sizes = {n if small else pages for name, n, pages in expected if name == panel}
        if set(groups) != declared_sizes:
            raise ValueError(f"missing sizes in {panel}")
        for x, seeds in groups.items():
            if set(seeds) != set(summary["seeds"]):
                raise ValueError(f"missing seed in {panel} at {x}")
            declared = expected[panel, x if small else 32, 16 if small else x]
            for m in next(iter(seeds.values())):
                if abs(median(s[m] for s in seeds.values()) - declared[m]) > .00011:
                    raise ValueError(f"published median differs in {panel} at {x} for {m}")
        ax.set_yscale("log")
        if not small:
            ax.set_xscale("log", base=2)
        ax.set_xticks(sizes, labels=[f"{n:,}" for n in sizes], fontsize=8)
        ax.tick_params(length=3.2, pad=2.5)
        ax.yaxis.set_minor_locator(ticker.NullLocator())
        ax.grid(axis="y", color="#d9dee0", linewidth=.5)
        ax.set_axisbelow(True)
        ax.set_xlabel("Concurrent requests (16 pages/request)" if small else "Pages per request (32 requests)")
        ax.set_ylabel("Fixed-order solve time (ms)")
        ax.text(-.13, 1.012, letter, transform=ax.transAxes, fontweight="bold", fontsize=10)
        if small:
            series(ax, groups, sizes, "all_keep_vectors", "All retention vectors", INK, "^", ":")
        series(ax, groups, sizes, "all_K", "All retention totals", ORANGE, "s", "--")
        series(ax, groups, sizes, "endpoints", "At most two endpoints", BLUE, "o", "-")
        values = [v for seeds in groups.values() for methods in seeds.values() for v in methods.values()]
        ax.set_ylim(min(values) / 1.8, max(values) * 2.5)
        ax.legend(loc="upper left", bbox_to_anchor=(-.01, 1.01), frameon=False, borderaxespad=.25,
                  handlelength=2, fontsize=8)
    fig.text(.08, .053,
             f"One fixed order per input. Points show medians across {len(summary['seeds'])} seeds. Shading spans their range.",
             fontsize=8.2, color=GREY)
    save(fig, "t2_fixed_order", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    theory = HERE.parent / "theory" / "results"
    parser.add_argument("--raw", type=Path, default=theory / "t2_scaling.jsonl")
    parser.add_argument("--summary", type=Path, default=theory / "t2_scaling.json")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    render(args.raw, args.summary, args.output)
