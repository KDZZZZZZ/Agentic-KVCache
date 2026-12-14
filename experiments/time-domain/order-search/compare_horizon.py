"""Paired CPU calibration and first-read diagnostics for the registered plugins."""

import sys
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "lab"))
import quick_eval as lab  # noqa: E402

e = lab.e
BASE = "Dynasearch-1T"
WINDOW = "Dynasearch-1T-H"
FIRST = "Dynasearch-1T-H-First"
METHODS = ("Ours", BASE, WINDOW, FIRST)


def planners():
    paths = lab.candidates()
    result = {"Ours": partial(e.methods.decide, "Ours")}
    for name in METHODS[1:]:
        path = paths[name]
        result[name] = e.plugin(path, e.sha(path)).decide
    return result


def conditions():
    original = [(n, x) for n in (12, 32) for x in (0.5, 0.75, 1.0)]
    nearby = [(16, 0.5), (16, 0.75), (24, 0.5), (24, 0.75), (32, 0.45), (32, 0.55)]
    for source in lab.selection.SOURCES:
        cal, delta = lab.selection.calibration(source)
        for panel, offset, sizes in (
            ("cal", 0, original),
            ("nearby", 0, nearby),
            ("offset32", 32, original),
        ):
            for n, x in sizes:
                traces = cal[offset : offset + n]
                if len(traces) != n:
                    raise ValueError(f"Not enough calibration sessions for {panel}")
                cap = round(e.cpu.calibrated_capacity(cal, n) * x)
                yield panel, source, x, traces, cap, delta


def replay(choose, traces, cap, delta, audit=None, *, freeze_keep=False):
    changes = 0

    def decision(_policy, jobs, capacity, step):
        nonlocal changes
        args = tuple(jobs), capacity, step
        p = choose(*args)
        if audit is not None:
            # Compare decisions on the exact same snapshot, even after trajectories diverge.
            q = audit(*args)
            if freeze_keep and (p.keep != q.keep or p.delay != q.delay):
                raise ValueError(
                    "First-read adjustment changed retention or read gates"
                )
            changes += p.order != q.order
        return p

    with patch.object(e.simulator, "decide", decision):
        result = e.simulator.simulate(
            traces,
            cap,
            delta,
            "Ours",
            batch=16,
            mode="soft",
            profile="paired",
            respect_order=True,
            refresh_on_return=True,
        )
    if result["recoveries"] != len(traces) * 6 or result["peak_pages"] > cap:
        raise ValueError("Incomplete or infeasible replay")
    return result, changes


def paired_rows(methods):
    controls = lab.references()
    for panel, source, x, traces, cap, delta in conditions():
        n = len(traces)
        row = dict(panel=panel, data=source, n=n, cap_x=x, capacity=cap, delta=delta)
        for name, choose in methods.items():
            audit = {WINDOW: methods[BASE], FIRST: methods[WINDOW]}.get(name)
            result, changes = replay(
                choose, traces, cap, delta, audit, freeze_keep=name == FIRST
            )
            row[name] = result["J_us"]
            if audit:
                row[name + "_changes"] = changes
                row[name + "_plans"] = result["replans"]
                row[name + "_reads"] = result["read_pages"]
                row[name + "_evicted"] = result["evicted_pages"]
        if panel == "cal" and row["Ours"] != controls[source, n, x, "Ours"]:
            raise ValueError("Calibration control changed")
        yield row


def timed(methods):
    """Rotate the four methods so each occupies every position twice."""
    cal, d = lab.selection.calibration("copilot")
    cap = round(e.cpu.calibrated_capacity(cal, 128) * 0.5)
    turns = [session[5] for session in cal[:128]]
    warm = e.simulator.warm([t.pages for t in turns], cap)
    jobs = tuple((t.pages, r, t.gap, t.estimate) for t, r in zip(turns, warm))
    for choose in methods.values():
        choose(jobs, cap, d)
    for repeat in range(2 * len(methods)):
        i = repeat % len(methods)
        for name in METHODS[i:] + METHODS[:i]:
            start = perf_counter_ns()
            choice = methods[name](jobs, cap, d)
            elapsed = (perf_counter_ns() - start) / 1e6
            ordered = e.page.fixed(jobs, cap, choice.order, d).cost
            yield dict(repeat=repeat + 1, name=name, ms=elapsed, F_us=ordered)


def main():
    lab.selection.verify_lock()
    methods = planners()
    times = list(timed(methods))
    rows = list(paired_rows(methods))
    folder = HERE / "results"
    folder.mkdir(exist_ok=True)
    lab.bench.write_csv(folder / "horizon.csv", rows)
    lab.bench.write_csv(folder / "horizon_timing.csv", times)
    for name in methods:
        print(name, "median ms", median(t["ms"] for t in times if t["name"] == name))
    for panel in ("cal", "nearby", "offset32"):
        group = [r for r in rows if r["panel"] == panel]
        print(
            panel, "six-turn wait in us", {n: sum(r[n] for r in group) for n in methods}
        )


if __name__ == "__main__":
    main()
