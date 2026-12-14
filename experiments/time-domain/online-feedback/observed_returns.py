"""A separate timing-information ablation. Only already observed gaps are stored."""

import inspect
from unittest.mock import patch

from validate_batch import e, planners, q, report, trial, write
from validate_reserve import cases


def remaining(returned, elapsed, previous_gap, pages, delta):
    """Cold-start with a full transfer, then repeat the last completed gap."""
    if returned:
        return 0
    prior = pages * delta if previous_gap is None else previous_gap
    return max(delta, prior - elapsed)


def observed_simulator(forecast=remaining):
    # Alter only the w field passed into the planner. The event clock still
    # generates actual tool-return notifications. Never edit the locked source.
    src = inspect.getsource(e.simulator.simulate)
    replacements = {
        "turn=[0]*len(traces);": (
            "opened=[0]*len(traces);previous=[None]*len(traces)\n    turn=[0]*len(traces);"
        ),
        "due[i]=now+nxt.gap": (
            "assert due[i]<=now\n                        "
            "previous[i]=due[i]-opened[i];opened[i]=now\n                        due[i]=now+nxt.gap"
        ),
        "hot[i],max(0,due[i]-now),traces": (
            "hot[i],remaining(due[i]<=now,now-opened[i],previous[i],n[i],delta),traces"
        ),
    }
    for old, new in replacements.items():
        if src.count(old) != 1:
            raise ValueError(f"Simulator changed at {old!r}")
        src = src.replace(old, new)

    # trial installs the requested plugin on the original module at call time.
    def dispatch(*args):
        return e.simulator.decide(*args)

    env = dict(vars(e.simulator), remaining=forecast, decide=dispatch)
    exec(compile(src, "<observed_returns>", "exec"), env)
    return env["simulate"]


def compare():
    names = ("Ours", "Batch-Reserve", "Batch-Cut", "Batch-Full")
    choices = planners(names)
    observed = observed_simulator()
    for source in q.selection.SOURCES:
        cal, d = q.selection.calibration(source)
        for group, start, traces, sizes in cases(source, cal):
            n = len(traces)
            selected = names if group in ("screen", "scale") else names[:2]
            for x in sizes:
                cap = round(e.cpu.calibrated_capacity(cal, n) * x)
                for name in selected:
                    with patch.object(e.simulator, "simulate", observed):
                        row = trial(choices[name], traces, cap, d)
                    if name == "Ours":
                        baseline = row["J_us"]
                    yield dict(
                        group=group,
                        data=source,
                        start=start,
                        n=n,
                        cap_x=x,
                        capacity=cap,
                        delta=d,
                        method=name,
                        **row,
                        saved_us=baseline - row["J_us"],
                    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use standard Python without -O")
    q.selection.verify_lock()
    rows = list(compare())
    assert len(rows) == 324 * 2 + 54 * 2
    summary = list(report(rows))
    write("observed_replays.csv", rows)
    write("observed_summary.csv", summary)
    for r in summary:
        print(
            r["group"],
            r["method"],
            r["J_us"],
            r["saved_us"],
            r["wins"],
            r["ties"],
            r["losses"],
        )
