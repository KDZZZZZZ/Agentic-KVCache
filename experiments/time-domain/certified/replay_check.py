"""Paired six-turn replay of Ours and strict relocation descent on the old CPU grid."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

from relocate import descend
from time_solver import solve_with_prefixes
import replay_trials as rt

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
OPTIONS = dict(**rt.OPTIONS, refresh_on_return=True, respect_order=True)


def cases():
    # replay_trials.tasks references the first version. Use the pinned refresh
    # grid, whose simulator and Ours are both the current implementations.
    lock = json.loads(
        (HERE.parents[1] / "lab" / "frozen.json").read_text(encoding="utf8")
    )
    sources = [
        rt.CPU / p for p in ("run.py", "fixed_order.py", "scheduling_variants.py")
    ]
    sources.append(rt.HERE.parent / "prefix-study" / "prefix_solver.py")
    sources.extend(
        rt.cpu.ARCHIVE / p
        for p in ("simulator.py", "policies.py", "paper_policies.py", "page.py")
    )
    for ds, count in rt.DATASETS.items():
        data = rt.CPU.parent / "data" / (ds + ".json.gz")
        folder = rt.CPU / "results" / "refresh" / ds
        runs, manifest = folder / "runs.csv", folder / "manifest.json"
        for path in (data, runs, manifest):
            assert rt.digest(path) == lock[path.relative_to(HERE.parents[2]).as_posix()]
        info = json.loads(manifest.read_text(encoding="utf8"))
        assert info["source_sha256"] == {p.name: rt.digest(p) for p in sources}
        assert info["batch"] == OPTIONS["batch"] and info[
            "dataset_sha256"
        ] == rt.digest(data)
        doc, packs = rt.cpu.load_dataset(data)
        keys = set()
        with runs.open(encoding="utf8", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["policy"] != "Ours":
                    continue
                pack, n = row["pack"], int(row["concurrency"])
                key = rt.cpu.cell_key(
                    pack,
                    n,
                    float(row["capacity_multiple"]),
                    float(row["speed_multiple"]),
                )
                assert (
                    row["dataset"] == doc["dataset"]
                    and key not in keys
                    and pack != "cal"
                )
                keys.add(key)
                sessions = packs[pack][:n]
                assert len(sessions) == n and all(len(s) == 6 for s in sessions)
                yield key, sessions, row
        assert len(keys) == count


def run(task):
    index, (key, sessions, ref) = task
    cap, delta = int(ref["capacity_pages"]), int(ref["page_us"])
    passes = trials = improved = decisions = 0

    def decide(policy, jobs, capacity, page_us):
        nonlocal passes, trials, improved, decisions
        assert policy == "Ours"
        plan = solve_with_prefixes(jobs, capacity, page_us)
        if relocate:
            seed = plan
            plan, steps, tested = descend(jobs, capacity, page_us, seed)
            assert plan.cost <= seed.cost
            decisions += 1
            passes += steps
            trials += tested
            improved += plan.cost < seed.cost
        return rt.Decision(plan.order, plan.keep, (0,) * len(jobs))

    # Both arms dispatch through the same adapter. Rotate which one runs first.
    results = {}
    with patch.object(rt.simulator, "decide", decide):
        for relocate in (True, False) if index % 2 else (False, True):
            out = rt.simulator.simulate(sessions, cap, delta, **OPTIONS)
            out.pop("events")
            results[relocate] = out
    original, moved = results[False], results[True]
    for field, value in original.items():
        if field not in rt.TIMINGS:
            assert value == type(value)(ref[field]), (key, field, value, ref[field])
    assert moved["peak_pages"] <= cap and moved["replans"] == decisions
    assert moved["recoveries"] == original["recoveries"] == len(sessions) * 6
    if not improved:
        assert all(moved[k] == v for k, v in original.items() if k not in rt.TIMINGS)
    return dict(
        dataset=ref["dataset"],
        cell=key,
        n=len(sessions),
        capacity_pages=cap,
        page_us=delta,
        delta_J_us=moved["J_us"] - original["J_us"],
        delta_p99_us=moved["p99_us"] - original["p99_us"],
        delta_reads=moved["read_pages"] - original["read_pages"],
        improved_plans=improved,
        passes=passes,
        exact_trials=trials,
        **{"ours_" + k: v for k, v in original.items()},
        **{"relocate_" + k: v for k, v in moved.items()},
    )


def summarize(rows):
    for ds in [*dict.fromkeys(r["dataset"] for r in rows), "all"]:
        group = [r for r in rows if ds == "all" or ds == r["dataset"]]
        total = sum(r["ours_J_us"] for r in group)
        delta = [r["delta_J_us"] for r in group]
        p99 = [r["delta_p99_us"] for r in group]
        yield dict(
            dataset=ds,
            cases=len(group),
            ours_us=total,
            relocate_us=total + sum(delta),
            reduction_fraction=-sum(delta) / total if total else "",
            wins=sum(x < 0 for x in delta),
            ties=delta.count(0),
            losses=sum(x > 0 for x in delta),
            p99_lower=sum(x < 0 for x in p99),
            p99_equal=p99.count(0),
            p99_higher=sum(x > 0 for x in p99),
            delta_reads=sum(r["delta_reads"] for r in group),
            **{
                k: sum(r[k] for r in group)
                for k in (
                    "ours_replans",
                    "relocate_replans",
                    "improved_plans",
                    "passes",
                    "exact_trials",
                    "ours_plan_cpu_ms",
                    "relocate_plan_cpu_ms",
                )
            },
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    planner = HERE / "relocate.py"
    initial = rt.digest(planner)
    tasks = list(cases())
    # Start the largest active cases first to avoid stragglers.
    tasks.sort(key=lambda t: -float(t[2]["plan_cpu_ms"]))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = []
        for i, row in enumerate(pool.map(run, enumerate(tasks)), 1):
            rows.append(row)
            if i % 20 == 0:
                print(f"{i}/{len(tasks)} pairs verified", flush=True)
    rows.sort(key=lambda r: (r["dataset"], r["cell"]))
    assert len(rows) == 122
    assert initial == rt.digest(planner), "Relocation code changed during replay"
    OUT.mkdir(exist_ok=True)
    rt.cpu.write_csv(OUT / "replay_cells.csv", rows)
    rt.cpu.write_csv(OUT / "replay_summary.csv", list(summarize(rows)))
    print(f"{len(rows)} paired replays, all Ours non-timing fields reproduced.")
