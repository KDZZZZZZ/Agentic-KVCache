"""Rotate three planners in one process on the same closed-loop conditions."""

import csv
from statistics import median
from unittest.mock import patch

from replay_check import OUT, OPTIONS, cases, rt, solve_with_prefixes
from relocate import descend, improve

METHODS = ("Ours", "Relocate-1", "Relocate")


def measure():
    with (OUT / "controls_cells.csv").open(encoding="utf8", newline="") as f:
        reference = {(r["dataset"], r["cell"]): r for r in csv.DictReader(f)}
    for index, (key, sessions, ref) in enumerate(cases()):
        row = reference.pop((ref["dataset"], key))
        cap, d = int(row["capacity_pages"]), int(row["page_us"])

        def decide(policy, jobs, capacity, delta):
            assert policy == "Ours"
            seed = solve_with_prefixes(jobs, capacity, delta)
            if name == "Relocate":
                plan = descend(jobs, capacity, delta, seed)[0]
            elif name == "Relocate-1":
                plan = improve(jobs, capacity, delta, seed, limit=1)[0]
            else:
                plan = seed
            return rt.Decision(plan.order, plan.keep, (0,) * len(jobs))

        samples: dict[str, list[float]] = {name: [] for name in METHODS}
        with patch.object(rt.simulator, "decide", decide):
            for rep in range(3):
                offset = (index + rep) % len(METHODS)
                for name in METHODS[offset:] + METHODS[:offset]:
                    run = rt.simulator.simulate(sessions, cap, d, **OPTIONS)
                    for k in ("J_us", "p99_us", "read_pages", "replans"):
                        assert run[k] == int(row[name + "_" + k])
                    samples[name].append(run["plan_cpu_ms"])
        for method, times in samples.items():
            yield dict(
                dataset=ref["dataset"],
                cell=key,
                method=method,
                ms_1=times[0],
                ms_2=times[1],
                ms_3=times[2],
                median_ms=median(times),
            )
    assert not reference


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    rows = list(measure())
    assert len(rows) == 366
    rt.cpu.write_csv(OUT / "timing.csv", rows)
    for method in METHODS:
        print(method, sum(row["median_ms"] for row in rows if row["method"] == method))
