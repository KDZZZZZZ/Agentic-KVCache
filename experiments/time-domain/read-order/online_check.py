"""Paired CPU replay on calibration traces. No holdout or future-turn planner input."""

import csv
from functools import partial
from pathlib import Path
import sys
from time import perf_counter_ns
from statistics import median
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "lab"))
import quick_eval as q  # noqa: E402

e = q.e
OUT = HERE / "results"
METHODS = ("Ours", "Lazy-Prefix", "Endpoint-Front", "Endpoint-Path")
STRESS = (16, 24, 40, 48)


def planners():
    registry = q.candidates()
    methods = {"Ours": partial(e.methods.decide, "Ours")}
    for name in METHODS[1:]:
        p = registry[name]
        methods[name] = e.plugin(p, e.sha(p)).decide
    return methods


def write(name, rows):
    OUT.mkdir(exist_ok=True)
    with (OUT / name).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def rotated(i):
    start = i % len(METHODS)
    return METHODS[start:] + METHODS[:start]


def timing(methods):
    cal, d = q.selection.calibration("copilot")
    cap = round(e.cpu.calibrated_capacity(cal, 128) * 0.5)
    state = [s[5] for s in cal[:128]]
    hot = e.simulator.warm([s.pages for s in state], cap)
    args = tuple((s.pages, r, s.gap, s.estimate) for s, r in zip(state, hot)), cap, d
    for trial in range(-1, 12):
        choices = {}
        for name in rotated(trial):
            start = perf_counter_ns()
            decision = methods[name](*args)
            ns = perf_counter_ns() - start
            choices[name] = decision
            if trial >= 0:
                jobs, cap, d = args
                cost = e.page.fixed(jobs, cap, decision.order, d).cost
                yield dict(trial=trial, method=name, ns=ns, F_us=cost)
        assert choices["Lazy-Prefix"] == choices["Ours"]


def paired(methods, sizes, controls):
    for source in q.selection.SOURCES:
        cal, d = q.selection.calibration(source)
        for n in sizes:
            assert len(cal) >= n
            for x in q.selection.RULE["capacities"]:
                cap = round(e.cpu.calibrated_capacity(cal, n) * x)
                records = {}
                # Keep timing separate from the equality assertion.
                calls: dict[str, list] = {method: [] for method in METHODS}
                for name in rotated(n + round(x * 4)):
                    durations: list[int] = []
                    planner = methods[name]

                    def decide(policy, jobs, capacity, delta):
                        assert policy == "Ours"
                        t = perf_counter_ns()
                        result = planner(jobs, capacity, delta)
                        durations.append(perf_counter_ns() - t)
                        if name in ("Lazy-Prefix", "Ours"):
                            calls[name].append((tuple(jobs), capacity, delta, result))
                        return result

                    with patch.object(e.simulator, "decide", decide):
                        out = e.simulator.simulate(
                            cal[:n],
                            cap,
                            d,
                            policy="Ours",
                            batch=16,
                            profile="paired",
                            mode="soft",
                            respect_order=True,
                            refresh_on_return=True,
                        )
                    assert out["recoveries"] == 6 * n and out["peak_pages"] <= cap
                    assert len(durations) == out["replans"]
                    records[name] = {
                        key: out[key]
                        for key in (
                            "J_us",
                            "p99_us",
                            "read_pages",
                            "replans",
                            "recoveries",
                        )
                    }
                    durations.sort()
                    yield dict(
                        data=source,
                        n=n,
                        cap_x=x,
                        capacity=cap,
                        delta=d,
                        method=name,
                        **records[name],
                        sum_ns=sum(durations),
                        median_ns=median(durations),
                        p95_ns=durations[(95 * len(durations) - 1) // 100],
                        max_ns=durations[-1],
                    )
                assert calls["Ours"] == calls["Lazy-Prefix"]
                assert records["Ours"] == records["Lazy-Prefix"]
                if n in q.selection.RULE["n"]:
                    assert controls[source, n, x, "Ours"] == records["Ours"]["J_us"]


def report(rows):
    def key(r):
        return r["data"], r["n"], r["cap_x"]

    refs = {key(r): r for r in rows if r["method"] == "Ours"}
    for name in METHODS:
        group = [r for r in rows if r["method"] == name]
        saved = [refs[key(r)]["J_us"] - r["J_us"] for r in group]
        print(
            name,
            "J_us",
            sum(r["J_us"] for r in group),
            "saved",
            sum(saved),
            "wins/ties/losses",
            sum(t > 0 for t in saved),
            saved.count(0),
            sum(t < 0 for t in saved),
            "worst",
            min(saved),
            "plans",
            sum(r["replans"] for r in group),
            "max case p95 ms",
            max(r["p95_ns"] for r in group) / 1e6,
            flush=True,
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use standard Python without -O")
    q.selection.verify_lock()
    methods = planners()
    rows = list(timing(methods))
    write("online_timing.csv", rows)
    for name in METHODS:
        print(
            name,
            "median ms",
            median(r["ns"] for r in rows if r["method"] == name) / 1e6,
        )
    for label, sizes in [("cal", q.selection.RULE["n"]), ("stress", STRESS)]:
        rows = list(paired(methods, sizes, q.references()))
        write(f"online_{label}.csv", rows)
        report(rows)
