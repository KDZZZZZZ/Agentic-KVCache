"""Count Rank-Frontier's branches on the locked P1a-d decisions, without timing.

Run after the formal reports. Reject a reconstruction unless every deterministic
outcome matches the registered plugin. This diagnostic creates no benchmark rows.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1] / "lab"
sys.path.insert(0, str(LAB))

sys.path.insert(0, str(LAB / "closed_loop"))
import replay  # noqa: E402
import bench  # noqa: E402
import engine as e  # noqa: E402
import matrix  # noqa: E402

NAME = "Rank-Frontier"
PLUGIN = LAB / "planners" / (NAME + ".py")
REPORTS = {
    "P1a": "transfer/results/5dced12457c6",
    "P1b": "transfer/results/5dced12457c6",
    "P1c": "results/formal-p1c/f9c16abf17bd",
    "P1d": "results/formal-p1d/40c2a30c6faa",
}
CHECK = tuple(k for k in e.METRICS if k != "plan_cpu_ms")


def key(panel, row):
    return (
        panel,
        row["dataset"],
        row["pack"],
        int(row["n"]),
        float(row["cap_x"]),
        float(row["speed_x"]),
    )


def tasks():
    histories = {}
    for panel, directory in REPORTS.items():
        root = LAB / directory
        manifest = matrix.read(root / "manifest.json")
        if e.sha(root / "runs.csv") != manifest["files"]["runs.csv"]:
            raise ValueError("different P1 results")
        sources = manifest["sources"][NAME]
        if any(e.sha(e.ROOT / p) != h for p, h in sources.items()):
            raise ValueError("registered planner changed")
        with (root / "runs.csv").open(encoding="utf8", newline="") as stream:
            for row in csv.DictReader(stream):
                if (
                    row["method"] == NAME
                    and row["batch"] == "16"
                    and row["turn"] == "0"
                    and row.get("protocol", panel) == panel
                ):
                    k = key(panel, row)
                    if k in histories:
                        raise ValueError("duplicate RF condition")
                    histories[k] = row
    for case, path, _ in replay.holdout("all"):
        row = histories.pop(key(case["panel"], case))
        if any(int(row[k]) != case[k] for k in ("capacity", "delta")):
            raise ValueError("wrong resources")
        yield case, path, row
    if histories:
        raise ValueError("unexpected RF rows")


def observe(task):
    case, path, saved = task
    _, packs = e.dataset(path, case["data_sha256"])
    seq = packs[case["pack"]][: case["n"]]
    rf = e.plugin(PLUGIN, e.sha(PLUGIN))
    batch = rf.rank_first.BATCH
    counts = dict.fromkeys(
        (
            "plans",
            "no_miss",
            "missing",
            "multi_missing",
            "cross_batch",
            "fit_frontier",
            "fit_reserve_only",
            "insufficient_capacity",
            "contended_frontier",
            "returned_competition",
            "frontier_competition",
            "earliest_fits",
            "earliest_fits_protected",
            "earliest_fits_competing",
            "earliest_fits_different_head",
            "earliest_fits_later_completion",
            "no_returned_miss",
        ),
        0,
    )

    def observe_choice(_policy, jobs, capacity, delta):
        items = tuple(jobs)
        action = rf.decide(items, capacity, delta)
        counts["plans"] += 1
        missing = [n - r for n, r, _, _ in items if n > r]
        if not missing:
            counts["no_miss"] += 1
            return action
        counts["missing"] += 1
        counts["multi_missing"] += len(missing) >= 2
        counts["returned_competition"] += (
            sum(n > r and w == 0 for n, r, w, _ in items) >= 2
        )
        # Observational only. Count whether the earliest solo recovery itself
        # could finish within one batch, even if some other reader could not.
        tau = min(max(w, (n - r) * delta) for n, r, w, _ in items if n > r)
        ranked = [
            (n - r, n, i) for i, (n, r, w, _) in enumerate(items) if n > r and w <= tau
        ]
        x, size, h = min(ranked)
        paid = sum(r for n, r, w, _ in items if n == r and w <= tau)
        counts["no_returned_miss"] += not any(n > r and w == 0 for n, r, w, _ in items)
        if x <= batch:
            counts["earliest_fits"] += 1
            if paid + size + batch <= capacity:
                counts["earliest_fits_protected"] += 1
                if len(missing) >= 2:
                    counts["earliest_fits_competing"] += 1
                    i = next(i for i in action.order if items[i][0] > items[i][1])
                    n, r, w, _ = items[i]
                    counts["earliest_fits_different_head"] += i != h
                    counts["earliest_fits_later_completion"] += (
                        max(w, (n - r) * delta) > tau
                    )
        if max(missing) > batch:
            counts["cross_batch"] += 1
        else:
            cohort = rf.frontier(items, delta)
            proposed = rf.rank_first.atomic(cohort, capacity, delta)
            if proposed is not None:
                if proposed != action:
                    raise ValueError("mismatched RF action")
                counts["fit_frontier"] += 1
                counts["contended_frontier"] += len(missing) >= 2
                counts["frontier_competition"] += (
                    sum(n > r and w == 0 for n, r, w, _ in cohort) >= 2
                )
            elif rf.rank_first.atomic(items, capacity, delta) is not None:
                counts["fit_reserve_only"] += 1
            else:
                counts["insufficient_capacity"] += 1
        return action

    with patch.object(e.simulator, "decide", observe_choice):
        out = e.simulator.simulate(
            seq,
            case["capacity"],
            case["delta"],
            "Ours",
            batch=16,
            profile="paired",
            mode="soft",
            respect_order=True,
            refresh_on_return=True,
        )
    if any(out[k] != int(saved[k]) for k in CHECK) or counts["plans"] != out["replans"]:
        raise ValueError(("unmatched reconstruction", case))
    if counts["missing"] != sum(
        counts[k]
        for k in (
            "cross_batch",
            "fit_frontier",
            "fit_reserve_only",
            "insufficient_capacity",
        )
    ):
        raise ValueError("unaccounted missing plan")
    return dict(**case, **counts, record=saved["record"], J_us=out["J_us"])


def main(workers):
    cases = list(tasks())
    if len(cases) != 665:
        raise ValueError("incomplete P1")
    cases.sort(key=lambda v: (-v[0]["n"], v[0]["panel"]))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(observe, cases))
    rows.sort(key=lambda r: key(r["panel"], r))
    out = HERE / "results" / "p1_branches.csv"
    bench.write_csv(out, rows)
    for panel in REPORTS:
        print(
            panel,
            {
                k: sum(r[k] for r in rows if r["panel"] == panel)
                for k in tuple(rows[0])[list(rows[0]).index("plans") : -2]
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=3)
    main(cli.parse_args().workers)
