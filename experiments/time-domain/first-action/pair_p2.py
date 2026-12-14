"""Pair the three plug-ins with archived P2b controls without changing P2b.

For closed-loop comparisons the 260 decisions are cached by P1c + P1d.
For same-state comparisons only the plug-ins' independent orders are new.
"""

import argparse
import csv
from pathlib import Path
import sys

LAB = Path(__file__).resolve().parents[2] / "lab"
sys.path.insert(0, str(LAB))
import bench  # noqa: E402
import engine as e  # noqa: E402
import formal  # noqa: E402
import matrix  # noqa: E402

NAMES = ("Rank-Reserve", "Rank-Now", "Rank-Frontier")
CONTROLS = {"matched": "5e882be5b683", "same-state": "2ef1de42332f"}


def pair(kind, workers, dry):
    folder = LAB / "results" / ("formal-" + kind) / CONTROLS[kind]
    manifest = matrix.read(folder / "manifest.json")
    if any(e.sha(folder / k) != v for k, v in manifest["files"].items()):
        raise ValueError("changed P2 controls")
    all_tasks, skip = formal.grid(kind, additions=formal.plans(NAMES))
    candidates = {k: v for k, v in all_tasks.items() if v[0]["method"] in NAMES}
    if len(candidates) != (260 if kind == "matched" else 1560) * len(NAMES):
        raise ValueError("wrong protocol")
    frozen = {}
    with (folder / "runs.csv").open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            k = row["record"]
            spec = all_tasks[k][0]
            if (
                k in frozen
                or e.digest(spec["case"]) != row["condition"]
                or spec["method"] != row["method"]
            ):
                raise ValueError("mismatched P2 record")
            fields = ("ordered_J_us",) if kind == "same-state" else e.METRICS
            frozen[k] = (
                row["origin"],
                {
                    v: float(row[v]) if v == "plan_cpu_ms" else int(row[v])
                    for v in fields
                },
            )
    if frozen.keys() != all_tasks.keys() - candidates.keys():
        raise ValueError("P2 controls missing or changed")
    if kind == "matched" and any(
        not (LAB / "cache" / (k + ".json")).is_file() for k in candidates
    ):
        raise ValueError("run P1c and P1d first")
    scores = matrix.evaluate(candidates, LAB / "cache", workers, dry)
    if not dry:
        report = bench.report(all_tasks, skip, frozen | scores, "rank-" + kind)
        print(report, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--jobs", type=int, default=2)
    cli.add_argument("--dry-run", action="store_true")
    opts = cli.parse_args()
    formal.check_selection()
    for kind in CONTROLS:
        pair(kind, opts.jobs, opts.dry_run)
