"""Retrospective first-read trigger ablations, on the 108 history partitions only."""

from random import Random
from unittest.mock import patch

from audit_pairs import results
from observed_returns import observed_simulator
from reserve import Decision, reserve, solve
from validate_batch import e, q, report, trial, write


def trigger(jobs, capacity, delta, rule):
    seed = solve(jobs, capacity, delta)
    keep = reserve(jobs, seed)
    if keep != seed.keep:
        first = next(j for j in seed.order if jobs[j][0] > jobs[j][1])
        n, r, w, _ = jobs[first]
        allowed = {
            "due": w == 0,
            "early": w > 0,
            "urgent": w <= min(n - r, 16) * delta,
        }
        if not allowed[rule]:
            keep = seed.keep
    return Decision(seed.order, keep, (0,) * len(jobs))


def compare():
    sim = observed_simulator()
    packs = {s: q.selection.calibration(s)[0] for s in q.selection.SOURCES}
    for key, rs in results().items():
        if key[0] != "partitions":
            continue
        _, label, source, seed, n, x, cap, d = key
        subset = Random(seed).sample(list(packs[source]), 64)
        traces = subset[:24] if n == 24 else subset[24:]
        for name in ("due", "early", "urgent"):

            def choose(jobs, m, delta, rule=name):
                return trigger(jobs, m, delta, rule)

            with patch.object(e.simulator, "simulate", sim):
                row = trial(choose, traces, cap, d)
            yield dict(
                group=label,
                data=source,
                start=seed,
                n=n,
                cap_x=x,
                capacity=cap,
                delta=d,
                method=name,
                **row,
                saved_us=int(rs["Ours"]["J_us"]) - row["J_us"],
            )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use standard Python without -O")
    q.selection.verify_lock()
    rows = list(compare())
    assert len(rows) == 108 * 3
    write("arrival_replays.csv", rows)
    write("arrival_summary.csv", list(report(rows)))
