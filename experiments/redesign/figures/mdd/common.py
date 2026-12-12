"""Data checks and print settings shared by the MDD comparisons."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REDESIGN = HERE.parents[1]
CPU = REDESIGN / "cpu/results/refresh"
DATASETS = ("LMCache", "FreeInference", "TraceLab")

sys.path.insert(0, str(HERE.parent))
from plot_style import INK, plt, save  # noqa: E402, F401
from matplotlib import font_manager, transforms  # noqa: E402

TEAL, RUST = "#006D64", "#A34410"
SLATE, DIM, RULE = "#415972", "#4C5B6B", "#D3DAE1"
FONT = next((n for n in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC",
                          "PingFang SC", "SimHei")
             if n in font_manager.get_font_names()), None)
if not FONT:
    raise RuntimeError("A Simplified Chinese font is required for the figure labels")
plt.rcParams.update({"font.family": [FONT, "DejaVu Sans"], "font.size": 10,
                     "xtick.labelsize": 9, "axes.labelsize": 10, "axes.unicode_minus": False})


def output():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=HERE)
    dest = cli.parse_args().output
    dest.mkdir(exist_ok=True, parents=True)
    return dest


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def emit(fig, dest, name, records):
    with (dest / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    save(fig, name, dest)
    print(name, len(records), "records")


def key(r):
    return (r["dataset"], r["pack"], int(r["concurrency"]), float(r["capacity_multiple"]),
            int(r["capacity_pages"]), float(r["speed_multiple"]), int(r["page_us"]))


def cpu_rows():
    """Pair by the complete resource condition and check against each frozen cell."""
    cells = defaultdict(dict)
    for dataset in DATASETS:
        folder = CPU / dataset.lower()
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        policies = set(manifest["policies"])
        for r in read(folder / "runs.csv"):
            row = cells[key(r)]
            assert r["dataset"] == dataset and r["policy"] not in row
            row[r["policy"]] = int(r["J_us"])
        files = list((folder / "cells").glob("*.json"))
        assert len(files) + len(read(folder / "skipped.csv")) == 44
        for file in files:
            cell = json.loads(file.read_text(encoding="utf-8"))
            row = cells[key(cell["case"])]
            assert set(row) == policies
            assert row == {p: v["J_us"] for p, v in cell["runs"].items()}
    assert len(cells) == 122
    return cells


def style(policy):
    if policy == "Ours":
        return TEAL, "o"
    if policy.startswith("MDD"):
        return RUST, "D"
    return SLATE, "s"


def rows_axis(fig, rect, n):
    ax = fig.add_axes(rect)
    ax.set_ylim(n - .5, -.5)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(DIM)
    ax.tick_params(axis="x", length=3, pad=4, colors=DIM)
    ax.grid(axis="x", color=RULE, linewidth=.6, zorder=0, linestyle=(0, (2, 3)))
    return ax


def label(ax, x, y, value, *, color=INK, weight="normal", size=10, align="right"):
    trans = transforms.blended_transform_factory(ax.figure.transFigure, ax.transData)
    return ax.text(x, y, value, ha=align, va="center", color=color, fontsize=size, weight=weight,
                   transform=trans, clip_on=False)


def header(fig, x, y, value, align="right", size=9.5):
    fig.text(x, y, value, ha=align, va="center", fontsize=size, color=DIM, weight="bold")
