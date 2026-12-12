"""Render paired CPU replay results at the baseline transfer rate of each dataset."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from matplotlib import ticker
from matplotlib.lines import Line2D

from plot_style import BLUE, GREY, HERE, INK, ORANGE, plt, save


CONTROLS = ("MDD-Base", "Marginal")
TRACE_SOURCES = ("LMCache", "FreeInference", "TraceLab")
DISPLAY = {"MDD-Base": "MDD", "Marginal": "Marginal"}
COLORS = {"MDD-Base": BLUE, "Marginal": ORANGE}
MARKERS = {"MDD-Base": "o", "Marginal": "s"}


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def key(row):
    return row["pack"], int(row["concurrency"]), float(row["capacity_multiple"]), float(row["speed_multiple"])


def paired_cells(directory):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    name = manifest["dataset"]
    packs = sorted(p for p in manifest["splits"] if p != "cal")
    capacities = sorted(manifest["capacity_multiples"])
    scheduled = {(p, n, c, speed) for p in packs for n in manifest["concurrency"] for c in capacities
                 for speed in ((.5, 1, 2) if (n, c) == (16, 1) else (1,))}
    skipped = {key(r) for r in read_csv(directory / "skipped.csv")}
    eligible = scheduled - skipped
    matched = defaultdict(dict)
    for row in read_csv(directory / "paired.csv"):
        control = row["control"]
        if row["subject"] != "Ours" or control not in CONTROLS:
            continue
        cell = key(row)
        ours, base = int(row["subject_J_us"]), int(row["control_J_us"])
        expected_page_us = max(1, round(manifest["baseline_page_us"] / cell[3]))
        if (row["dataset"] != name or int(row["page_us"]) != expected_page_us
                or control in matched[cell] or min(ours, base) < 0
                or ours - base != int(row["delta_J_us"])):
            raise ValueError(f"invalid pair at {name}, {cell}, {control}")
        matched[cell][control] = (ours, base, int(row["capacity_pages"]))
    if set(matched) != eligible or not skipped <= scheduled:
        raise ValueError(f"{name}: eligible and skipped cells do not partition the frozen grid")
    for cell, values in matched.items():
        if set(values) != set(CONTROLS):
            raise ValueError(f"missing comparator at {name}, {cell}")
        if len({(v[0], v[2]) for v in values.values()}) != 1:
            raise ValueError(f"Ours or capacity changed across comparators at {name}, {cell}")
    return manifest, matched, skipped


def aggregate(cells, matched, control):
    pairs = [matched[cell][control][:2] for cell in cells]
    ours = sum(a for a, b in pairs)
    base = sum(b for a, b in pairs)
    return dict(paired_cells=len(cells), heldout_packs=",".join(sorted({c[0] for c in cells})),
                concurrencies=",".join(str(n) for n in sorted({c[1] for c in cells})),
                sum_ours_us=ours, sum_control_us=base, saved_us=base-ours,
                wins=sum(a < b for a, b in pairs), losses=sum(a > b for a, b in pairs),
                positive_ties=sum(a == b > 0 for a, b in pairs), both_zero=sum(a == b == 0 for a, b in pairs))


def capacity_rows(directory):
    manifest, matched, skipped = paired_cells(directory)
    result = []
    for cap in sorted(manifest["capacity_multiples"]):
        cells = sorted(c for c in matched if c[2:] == (cap, 1))
        for control in CONTROLS:
            result.append(dict(dataset=manifest["dataset"], capacity_multiple=cap, control=control,
                               skipped_cells=sum(c[2:] == (cap, 1) for c in skipped),
                               **aggregate(cells, matched, control)))
    return result


def format_seconds(microseconds):
    seconds = microseconds / 1e6
    if not seconds:
        return "0"
    if abs(seconds) < 1:
        return f"{seconds:.3g}"
    return f"{seconds:,.1f}"


def counts(row):
    return " / ".join(str(row[k]) for k in ("wins", "losses", "positive_ties", "both_zero"))


def completed_sources(results):
    for manifest in sorted(results.glob("*/manifest.json")):
        directory = manifest.parent
        if json.loads(manifest.read_text(encoding="utf-8"))["dataset"] not in TRACE_SOURCES:
            continue
        if not (directory / "paired.csv").is_file() or not (directory / "summary.csv").is_file():
            print(f"Skipping {directory.name}: paired summary has not been published")
            continue
        yield directory


def render(results, output):
    rows = [r for directory in completed_sources(results) for r in capacity_rows(directory)]
    if not rows:
        raise ValueError("no completed paired runs")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "p1_p2_capacity.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    groups = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        groups[row["dataset"]][row["capacity_multiple"]][row["control"]] = row
    names = [name for name in TRACE_SOURCES if name in groups]
    row_units = sum(1.25 + len(groups[n]) for n in names)
    fig = plt.figure(figsize=(7.55, 1.32 + .205 * row_units))
    grid = fig.add_gridspec(1, 3, width_ratios=[3.05, 2.45, 1.95], left=.025, right=.985,
                            top=.868, bottom=.151, wspace=.12)
    totals, gain, outcomes = [fig.add_subplot(grid[0, i]) for i in range(3)]
    for ax in (totals, gain, outcomes):
        ax.set_ylim(row_units - .38, -.12)
        ax.set_yticks([])
    for ax in (totals, outcomes):
        ax.set_xlim(0, 1)
        ax.axis("off")

    def heading(ax, x, y, label, align="center", color=INK):
        ax.text(x, y, label, transform=ax.transAxes, ha=align, va="bottom", color=color,
                fontsize=9.2, fontweight="bold", clip_on=False)

    heading(totals, .625, 1.09, "Cumulative wait (s)")
    heading(totals, .01, 1.015, "Capacity", "left")
    columns = (.438, .704, .996)
    for x, name, color in zip(columns, ("Ours", "MDD", "Marginal"), (INK, BLUE, ORANGE)):
        heading(totals, x, 1.015, name, "right", color)
    heading(gain, .5, 1.09, "Wait saved by Ours (s)")
    heading(outcomes, .5, 1.09, "Paired cells  W / L / T / Z")
    outcome_columns = (.24, .76)
    for x, c in zip(outcome_columns, CONTROLS):
        heading(outcomes, x, 1.015, DISPLAY[c], color=COLORS[c])
    legend = [Line2D([], [], ls="", marker=MARKERS[c], markersize=4.5, markeredgecolor=COLORS[c],
                     markerfacecolor="white", label=DISPLAY[c]) for c in CONTROLS]
    gain.legend(handles=legend, frameon=False, loc="lower center", bbox_to_anchor=(.5, .995),
                borderaxespad=0, handletextpad=.18, labelspacing=.1, columnspacing=.75, ncol=2, fontsize=8.3)
    extent = max(abs(r["saved_us"]) / 1e6 for r in rows) or 1
    locator = ticker.MaxNLocator(nbins=4, symmetric=True, steps=[1, 2, 2.5, 5, 10])
    ticks = locator.tick_values(-extent, extent)
    gain.set_xlim(ticks[0] * 1.03, ticks[-1] * 1.03)
    gain.set_xticks(ticks)
    gain.tick_params(axis="x", labelsize=8, length=2.7, pad=2)
    gain.spines["left"].set_visible(False)
    gain.axvline(0, linewidth=.8, color="#8d969c", zorder=0)
    gain.grid(axis="x", linewidth=.45, color="#e1e5e6")
    gain.set_axisbelow(True)
    next_y = 0
    for name in names:
        totals.text(.015, next_y+.1, name, ha="left", va="center", fontsize=9.6, fontweight="bold")
        for idx, (cap, controls) in enumerate(sorted(groups[name].items())):
            y = next_y + 1.03 + idx
            totals.text(.055, y, f"{cap:g}×", ha="left", va="center", fontsize=9)
            mdd, marginal = [controls[c] for c in CONTROLS]
            has_data = bool(mdd["paired_cells"])
            sums = (mdd["sum_ours_us"], mdd["sum_control_us"], marginal["sum_control_us"])
            for x, value in zip(columns, sums):
                totals.text(x, y, format_seconds(value) if has_data else "—", ha="right", va="center",
                            fontsize=8.8, color=INK if value or not has_data else GREY)
            for c, shift, x in zip(CONTROLS, (-.19, .19), outcome_columns):
                entry = controls[c]
                outcomes.text(x, y, counts(entry) if has_data else "—", ha="center", va="center",
                              fontsize=8.7)
                if not has_data:
                    continue
                delta = entry["saved_us"] / 1e6
                gain.plot([0, delta], [y+shift, y+shift], color=COLORS[c], linewidth=1.05)
                gain.plot(delta, y+shift, marker=MARKERS[c], markersize=4, markerfacecolor="white",
                          markeredgecolor=COLORS[c], markeredgewidth=1.0)
                if delta:
                    offset = -4 if delta > .6 * ticks[-1] else 4
                    label = ("+" if delta > 0 else "−") + format_seconds(abs(entry["saved_us"]))
                    gain.annotate(label, (delta, y+shift), (offset, 0), textcoords="offset points",
                                  ha="right" if offset < 0 else "left", va="center", fontsize=7,
                                  color=COLORS[c], bbox=dict(facecolor="white", edgecolor="none", pad=.1))
        next_y += 1.25 + len(groups[name])
        if name != names[-1]:
            for ax in (totals, gain, outcomes):
                ax.axhline(next_y - .55, color="#d4dadd", linewidth=.55, zorder=0, clip_on=False)
    fig.text(.026, .057,
             "W / L / T / Z = lower wait for Ours / higher / equal positive / both zero. Positive seconds favor Ours.",
             fontsize=8.15, color=GREY)
    fig.text(.026, .025,
             "Baseline transfer rate per source. Each held-out pack is reused across capacities and nested request counts.",
             fontsize=8.15, color=GREY)
    save(fig, "p1_p2_capacity", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE.parent / "cpu" / "results")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    render(args.results, args.output)
