"""Reproduce the paper's LMCache snapshot feasibility table (Python 3.12)."""

import argparse
import csv
import json
import sys
from collections import Counter
from contextlib import chdir
from pathlib import Path


def classify(jobs, order, page_us, jointly_feasible):
    if all(size == hot for size, hot, _, _ in jobs):
        return "all_resident"
    if any((size - hot) * page_us > deadline for size, hot, deadline, _ in jobs):
        return "individual_deadline_missed"

    read_time = 0
    for index in order:
        size, hot, deadline, _ = jobs[index]
        read_time += (size - hot) * page_us
        if read_time > deadline:
            return "shared_bandwidth_conflict"
    return "jointly_feasible_with_reads" if jointly_feasible else "finite_capacity_conflict"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_root = Path(__file__).resolve().parent / "kv-replay" / "kv_experiments"
    parser.add_argument("archive", nargs="?", type=Path, default=default_root)
    root = parser.parse_args().archive.resolve()
    # Reuse the frozen experiment's snapshot construction without writing into it.
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root))
    from e2 import load, one_snapshot, shape
    from page import fixed

    with chdir(root):
        packs = load()  # The archived loader reads frozen/turns.csv relative to its cwd.
    config = json.loads((root / "results/cpu_config.json").read_text(encoding="utf-8"))
    sessions = {pack: shape(rows, config["service_us_by_bucket"])
                for pack, rows in packs.items() if pack != "cal"}
    counts = Counter()
    conditions = set()
    with (root / "results/e2.csv").open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            if (row["stage"], row["policy"], row["retention"], row["batch"]) != (
                "snapshot", "D", "force", "1"
            ) or float(row["u_factor"]) != 1:
                continue

            pack = row["pack"]
            parallelism, turn, capacity, page_us = (
                int(row[key]) for key in ("concurrency", "snapshot_turn", "capacity", "page_us")
            )
            condition = (pack, parallelism, turn, capacity, page_us)
            if condition in conditions:
                raise ValueError(f"Duplicate snapshot condition {condition}")
            conditions.add(condition)
            _, jobs, _ = one_snapshot(sessions[pack][:parallelism], turn, capacity)
            order = sorted(range(len(jobs)), key=lambda i: jobs[i][2])
            feasible = fixed(jobs, capacity, order, page_us).cost == 0
            if feasible != (int(row["J_us"]) == 0):
                raise ValueError(f"Solver and single-page replay disagree for {condition}")
            counts[classify(jobs, order, page_us, feasible)] += 1

    conflicts = counts["shared_bandwidth_conflict"] + counts["finite_capacity_conflict"]
    print(json.dumps({
        "categories": dict(counts),
        "snapshot_conditions": len(conditions),
        "individually_feasible_with_reads": conflicts + counts["jointly_feasible_with_reads"],
        "cannot_all_resume_on_time_among_these": conflicts,
    }, indent=2))


if __name__ == "__main__":
    main()
