"""Print settings shared by the two redesign figures."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


HERE = Path(__file__).resolve().parent
BLUE = "#165477"
ORANGE = "#a04818"
INK = "#17232b"
GREY = "#646c72"

plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.labelcolor": INK,
    "axes.edgecolor": GREY,
    "axes.linewidth": 0.65,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "text.color": INK,
    "pdf.fonttype": 42,
})


def save(fig, basename, output):
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / f"{basename}.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(output / f"{basename}.png", dpi=300, facecolor="white")
    plt.close(fig)
