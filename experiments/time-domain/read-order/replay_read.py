"""Paired legacy six-turn trials including tail waits, which lab does not export."""

import csv
from statistics import median
from unittest.mock import patch

from chain_read import HERE, improve, project, solve as chain, solve_with_prefixes
from read_guard import solve as guard
from replay_check import OPTIONS, OUT, cases, rt

RESULTS = HERE / "results"


def run(repeats):
    with (OUT / "controls_cells.csv").open(encoding="utf8", newline="") as stream:
        refs = {(r["dataset"], r["cell"]): r for r in csv.DictReader(stream)}
    methods = ("Ours", "Relocate-1", "Read-only", "Chain-Read", "Read-Guard")
    metrics = ("J_us", "p99_us", "read_pages", "replans")
    for ix, (key, sessions, ref) in enumerate(cases()):
        reference = refs.pop((ref["dataset"], key))
        cap, d = int(ref["capacity_pages"]), int(ref["page_us"])
        assert (int(reference["capacity_pages"]), int(reference["page_us"])) == (cap, d)
        stats: dict[str, dict] = {}
        times: dict[str, list[float]] = {name: [] for name in methods}

        def decide(policy, jobs, capacity, delta):
            assert policy == "Ours"
            if name == "Chain-Read":
                plan = chain(jobs, capacity, delta)
            elif name == "Read-Guard":
                plan = guard(jobs, capacity, delta)
            else:
                plan = solve_with_prefixes(jobs, capacity, delta)
                if name == "Relocate-1":
                    plan = improve(jobs, capacity, delta, plan, limit=1)[0]
                if name == "Read-only":
                    plan = project(jobs, capacity, delta, plan)
            return rt.Decision(plan.order, plan.keep, (0,) * len(jobs))

        with patch.object(rt.simulator, "decide", decide):
            for trial in range(repeats):
                offset = (ix + trial) % len(methods)
                for name in methods[offset:] + methods[:offset]:
                    out = rt.simulator.simulate(sessions, cap, d, **OPTIONS)
                    assert out["peak_pages"] <= cap and out["recoveries"] == 6 * len(
                        sessions
                    )
                    result = {k: out[k] for k in metrics}
                    if name in ("Ours", "Relocate-1"):
                        assert all(
                            result[k] == int(reference[name + "_" + k]) for k in metrics
                        )
                    assert result == stats.setdefault(name, result)
                    times[name].append(out["plan_cpu_ms"])
        for name in methods:
            yield dict(
                dataset=ref["dataset"],
                cell=key,
                method=name,
                **stats[name],
                median_ms=median(times[name]),
                times_ms=times[name],
            )
    assert not refs


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use standard Python without -O")
    RESULTS.mkdir(exist_ok=True)
    rows = list(run(3))
    assert len(rows) == 610
    rt.cpu.write_csv(RESULTS / "legacy.csv", rows)
    for name in dict.fromkeys(r["method"] for r in rows):
        group = [r for r in rows if r["method"] == name]
        print(name, sum(r["J_us"] for r in group), sum(r["median_ms"] for r in group))
