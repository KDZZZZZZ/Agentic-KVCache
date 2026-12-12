"""Post-selection search quality check at the original P1a resources.

Uses the complete 12-session grid for each declared method. No data from
this supplement feeds back into the locked choice or the main ablations.
"""

import argparse
import csv

import bench
import engine as e
import formal
import matrix

POLICIES = ("MDD-Base", "Ours", "MDD-Guard", "Return-2", "Return-Guide", "Return-W3", "HotBeam-W3")


def run(jobs, dry):
    formal.check_selection()
    tasks, skipped = {}, []
    for name in formal.DATA:
        path = formal.HOLD / f"{name}.json.gz"
        if e.sha(path) != matrix.read(formal.HOLD / f"{name}.manifest.json")["file_sha256"]:
            raise ValueError("Holdout drift")
        args = argparse.Namespace(
            data=[str(path)],
            n=[12],
            pack=None,
            turn=[0],
            capacity=[0.55, 0.9, 1.25],
            speed=[5.0, 1.0, 0.5],
            matched=False,
            legacy_grid=False,
            batch=16,
        )
        part, skip = matrix.expand(args, formal.plans(POLICIES))
        tasks.update(part)
        skipped.extend(skip)
    if len(tasks) != 81 * len(POLICIES) or skipped:
        raise ValueError("Expected all P1a conditions")
    results = matrix.evaluate(tasks, e.LAB / "cache", jobs, dry=dry)
    if dry:
        return
    target = bench.report(tasks, skipped, results, "supplement-search")

    def key(r):
        return tuple(r[col] for col in ["dataset", "pack", "capacity", "delta", "method"])

    with (e.LAB / "transfer/results/ba60ff8747c1/runs.csv").open(encoding="utf8") as f:
        reference = {
            key(r): r["J_us"]
            for r in csv.DictReader(f)
            if r["protocol"] == "P1a" and r["batch"] == "16" and r["method"] in POLICIES
        }
    with (target / "runs.csv").open(encoding="utf8") as f:
        actual = {key(r): r["J_us"] for r in csv.DictReader(f) if key(r) in reference}
    if len(reference) != 162 or reference != actual:
        raise ValueError("P1a controls do not match")
    print(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    run(args.jobs, args.dry_run)
