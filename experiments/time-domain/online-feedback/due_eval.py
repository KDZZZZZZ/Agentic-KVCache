"""Direct online replays. The two 24-session grids are evaluated after freezing."""

import argparse

from risk_eval import run

GRIDS = {
    "due_folds": ("crossfit", "conditional", "partitions"),
    "due_history": ("observed",),
    "due_exact": ("reserve",),
    "due_extra": ("extra24", "conditional24"),
    "exchange": ("crossfit", "conditional", "partitions", "observed", "reserve"),
    "exchange_extra": ("extra24", "conditional24"),
    "confirm": ("confirm32", "conditional32"),
    "parents": ("confirm32", "conditional32"),
    "tie": (
        "observed",
        "partitions",
        "crossfit",
        "conditional",
        "confirm32",
        "conditional32",
    ),
}
GRIDS["adjacent"] = GRIDS["tie"]
NAMES = ("Due-Plain", "Due-Short", "Due-Robust")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("grid", choices=GRIDS)
    key = parser.parse_args().grid
    names: tuple[str, ...]
    if key == "tie":
        names = ("Tie-Release",)
    elif key == "adjacent":
        names = ("Tie-Adjacent",)
    elif key == "confirm":
        names = ("Due-Exchange", "Due-Short", "Robust-Cut")
    elif key == "parents":
        names = ("Cut-Online", "Cut-Reserve")
    elif key.startswith("exchange"):
        names = ("Due-Exchange",)
    else:
        names = NAMES
    run(key, names, GRIDS[key])
