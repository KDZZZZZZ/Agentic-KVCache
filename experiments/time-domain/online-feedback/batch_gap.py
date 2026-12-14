"""Pair soft-protection variants at each Ours plan on the original calibration packs.

Plan, turn and session IDs are zero-based. diff_batch is one-based. Each diff
contains [[start_us, session, turn, pages], [[victim, turn, pages], ...]].
"""

import csv
from itertools import zip_longest
import json

from action_gap import HERE, bench, compare, e, physical, replay, selection, windows

PAIRS = (
    ("Ours", "Batch-Cut"),
    ("Ours", "Batch-Unlocked"),
    ("Batch-Cut", "Batch-Unlocked"),
    ("Ours", "Batch-Full"),
    ("Ours", "Batch-Reserve"),
    ("Batch-Cut", "Batch-Full"),
    ("Batch-Full", "Batch-Reserve"),
)


class NextPlan(Exception):
    """Stop the diagnostic replay before choosing a second decision."""


def intervene(seq, cap, delta, decisions, baseline, k, start, candidate):
    choices = iter(decisions[:k] + [candidate])

    def choose(policy, jobs, capacity, step):
        choice = next(choices, None)
        if choice is None:
            raise NextPlan
        return choice

    try:
        branch = replay(seq, cap, delta, choose)["events"]
    except NextPlan as stop:
        # simulate() only returns its log on normal completion. Inspect the
        # interrupted frame offline, after the candidate has finished executing.
        tb = stop.__traceback__
        while tb and tb.tb_frame.f_code is not e.simulator.simulate.__code__:
            tb = tb.tb_next
        if not tb:
            raise
        branch = tb.tb_frame.f_locals["log"]
        del tb
    if branch[:start] != baseline[:start] or branch[start] != dict(
        baseline[start], keep=candidate.keep
    ):
        raise ValueError("Counterfactual history or intervention snapshot changed")
    return physical(branch[start:])


def checked(jobs, m, delta, original, choice):
    # page.fixed reoptimizes K. Evaluate the actual cutoff to check attainability.
    actual = e.page._at_k(
        jobs, m, choice.order, delta, sum(choice.keep), original.L, original.U
    )
    if (
        actual is None
        or actual.keep != choice.keep
        or actual.order != original.order
        or actual.cost != original.cost
        or actual.starts != original.starts
        or any(choice.delay)
    ):
        raise ValueError("Candidate failed to realize the original ordered plan")
    return actual


def first_evict(actions):
    return next(((read[0], drops) for read, drops in actions if drops), None)


def condition(seq, cap, delta, labels, planners, expected):
    decisions = []

    def record(policy, jobs, capacity, step):
        p = e.methods.decide(policy, jobs, capacity, step)
        decisions.append(p)
        return p

    result = replay(seq, cap, delta, record)
    if (result["J_us"], result["replans"]) != expected or result["recoveries"] != len(
        seq
    ) * 6:
        raise ValueError("Ours replay differs from locked cal")
    events = result["events"]
    for k, ((start, end), seed) in enumerate(
        zip(windows(events), decisions, strict=True)
    ):
        snapshot = events[start]
        jobs, m = tuple(snapshot["jobs"]), snapshot["cap"]
        original = e.page.fixed(jobs, m, seed.order, delta)
        if original.keep != seed.keep or any(seed.delay):
            raise ValueError("Unexpected Ours plan")
        cache = {seed.keep: physical(events[start:end])}
        plans = {"Ours": original}
        for name, planner in planners.items():
            p = planner.decide(jobs, m, delta)
            plans[name] = checked(jobs, m, delta, original, p)
            if p.keep not in cache:
                cache[p.keep] = intervene(
                    seq, cap, delta, decisions, events, k, start, p
                )
        for ref, name in PAIRS:
            left, right = plans[ref], plans[name]
            a, b = cache[left.keep], cache[right.keep]
            row = dict(
                **labels,
                reference=ref,
                method=name,
                plan=k,
                at_us=snapshot["at"],
                M=m,
                F_us=left.cost,
                trial_us=right.cost,
                L=original.L,
                U=original.U,
                K=left.K,
                trial_K=right.K,
                keep=left.keep != right.keep,
                due_cut=any(
                    x != y and j[2] == 0 for x, y, j in zip(left.keep, right.keep, jobs)
                ),
                first_evict=first_evict(a) != first_evict(b),
                **compare(a, b),
                diff_batch="",
                base_diff="",
                trial_diff="",
            )
            for rank, (x, y) in enumerate(zip_longest(a, b), 1):
                if x != y:
                    row.update(
                        diff_batch=rank,
                        base_diff=json.dumps(x),
                        trial_diff=json.dumps(y),
                    )
                    break
            yield row


def main():
    selection.verify_lock()
    with (selection.ROOT / "calibration.csv").open(encoding="utf8") as src:
        controls = {
            (r["data"], int(r["n"]), float(r["cap_x"])): (
                int(r["J_us"]),
                int(r["replans"]),
            )
            for r in csv.DictReader(src)
            if r["method"] == "Ours"
        }
    planners = {}
    for name in dict.fromkeys(name for _, name in PAIRS):
        path = e.LAB / "planners" / f"{name}.py"
        planners[name] = e.plugin(path, e.sha(path))
    rows, summary = [], []
    for data in selection.SOURCES:
        cal, delta = selection.calibration(data)
        for n in selection.RULE["n"]:
            for x in selection.RULE["capacities"]:
                cap = round(e.cpu.calibrated_capacity(cal, n) * x)
                labels = dict(data=data, n=n, cap_x=x, capacity=cap, delta=delta)
                group = list(
                    condition(
                        cal[:n],
                        cap,
                        delta,
                        labels,
                        planners,
                        controls.pop((data, n, x)),
                    )
                )
                rows.extend(group)
                for ref, name in PAIRS:
                    sample = [
                        r for r in group if (r["reference"], r["method"]) == (ref, name)
                    ]
                    counts = {
                        key: sum(r[key] for r in sample)
                        for key, v in sample[0].items()
                        if type(v) is bool
                    }
                    summary.append(
                        dict(
                            **labels,
                            reference=ref,
                            method=name,
                            plans=len(sample),
                            **counts,
                        )
                    )
                print(
                    data,
                    n,
                    x,
                    [(r["keep"], r["action"]) for r in summary[-len(PAIRS) :]],
                    flush=True,
                )
    if controls:
        raise ValueError("Unmatched control")
    folder = HERE / "results"
    folder.mkdir(exist_ok=True)
    bench.write_csv(
        folder / "batch_gap_snapshots.csv",
        [
            {key: int(v) if type(v) is bool else v for key, v in row.items()}
            for row in rows
        ],
    )
    bench.write_csv(folder / "batch_gap_summary.csv", summary)


if __name__ == "__main__":
    main()
