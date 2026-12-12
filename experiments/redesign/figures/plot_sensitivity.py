"""Paired concurrency and bandwidth sensitivity at frozen resource slices."""
import argparse
import csv
from pathlib import Path

from matplotlib.patches import Rectangle

from plot_paired_wait import CONTROLS, DISPLAY, TRACE_SOURCES, aggregate, completed_sources, paired_cells
from plot_style import GREY, HERE, INK, plt, save


def sensitivity_rows(directory):
    manifest, matched, skipped = paired_cells(directory)
    rows = []
    for name, levels in (("concurrency", sorted(manifest["concurrency"])), ("bandwidth", (.5, 1, 2))):
        for level in levels:
            def included(cell):
                _, n, cap, speed = cell
                if name == "concurrency":
                    return n == level and cap == .5 and speed == 1
                return n == 16 and cap == 1 and speed == level
            cells = [cell for cell in matched if included(cell)]
            omissions = sum(included(cell) for cell in skipped)
            for control in CONTROLS:
                rows.append(dict(dataset=manifest["dataset"], sweep=name, level=level, control=control,
                                 skipped_cells=omissions, **aggregate(cells, matched, control)))
    return rows


def signed_seconds(row):
    if not row["paired_cells"]:
        return "—", "#f0f2f2"
    us = row["saved_us"]
    if not us:
        return "0", "white"
    label = ("+" if us > 0 else "−") + f"{abs(us)/1e6:.3g}"
    return label, ("#dcebf0" if us > 0 else "#f6e4d8")


def render(results, output):
    rows = [r for directory in completed_sources(results) for r in sensitivity_rows(directory)]
    if not rows:
        raise ValueError("no completed trace datasets")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "p1_p2_sensitivity.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    source_names = [s for s in TRACE_SOURCES if any(r["dataset"] == s for r in rows)]
    lookup = {(r["dataset"], r["sweep"], r["level"], r["control"]): r for r in rows}
    nr = 2 * len(source_names)
    fig = plt.figure(figsize=(7.55, 1.46 + nr * .225))
    grid = fig.add_gridspec(1, 3, width_ratios=(1.78, 2.8, 2.1), left=.018, right=.985,
                            wspace=.12, top=.74, bottom=.24)
    labels, by_n, by_bw = [fig.add_subplot(grid[0, i]) for i in range(3)]
    labels.axis("off")
    for ax in (labels, by_n, by_bw):
        ax.set_ylim(nr - .5, -.5)
        ax.set_yticks([])
    labels.set_xlim(0, 1)
    for i, src in enumerate(source_names):
        labels.text(.00, 2*i+.5, src, va="center", ha="left", fontweight="bold", fontsize=9.25)
        for j, c in enumerate(CONTROLS):
            labels.text(1, 2*i+j, DISPLAY[c], ha="right", va="center", fontsize=8.8)
    for ax, sweep, label, condition in ((by_n, "concurrency", "Concurrent requests", "0.5× capacity, 1× transfer rate"),
                                        (by_bw, "bandwidth", "Transfer rate", "16 requests, 1× capacity")):
        levels = sorted({r["level"] for r in rows if r["sweep"] == sweep})
        ax.set_xlim(-.5, len(levels)-.5)
        ax.spines[:].set_visible(False)
        ax.set_xticks(range(len(levels)), [f"{x:g}" + ("×" if sweep == "bandwidth" else "") for x in levels])
        ax.tick_params(axis="x", labelsize=8.7, top=True, bottom=False, labeltop=True, labelbottom=False,
                       pad=2.5, length=0)
        ax.text(.5, 1.37, label, transform=ax.transAxes, ha="center", va="bottom", fontweight="bold", fontsize=9.8)
        ax.text(.5, 1.21, condition, transform=ax.transAxes, ha="center", va="bottom", fontsize=8.2, color=GREY)
        for i, src in enumerate(source_names):
            for j, c in enumerate(CONTROLS):
                y = 2*i+j
                for x, level in enumerate(levels):
                    entry = lookup.get((src, sweep, level, c))
                    txt, fill = signed_seconds(entry) if entry is not None else ("—", "#f0f2f2")
                    ax.add_patch(Rectangle((x-.49, y-.475), .98, .95, linewidth=.45,
                                           edgecolor="#dfe2e3", facecolor=fill))
                    ax.text(x, y, txt, ha="center", va="center", fontsize=9, color=INK)
        for i in range(1, len(source_names)):
            ax.axhline(2*i-.5, color="#99a2a7", lw=.65)
    fig.text(.018, .120, "Entries give seconds saved by Ours relative to the listed control, summed over the held-out packs.",
             fontsize=8.2, color=GREY)
    fig.text(.018, .061, "Positive values favor Ours. Zero means equal total wait. A dash marks an unavailable condition.",
             fontsize=8.2, color=GREY)
    save(fig, "p1_p2_sensitivity", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE.parent / "cpu" / "results")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    render(args.results, args.output)
