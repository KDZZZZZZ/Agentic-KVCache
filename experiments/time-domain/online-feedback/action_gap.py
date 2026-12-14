"""Single-decision interventions on the locked Ours calibration trajectory."""

from itertools import zip_longest
import json
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "lab"))
import bench  # noqa: E402
import engine as e  # noqa: E402
import quick_eval  # noqa: E402
import select_main as selection  # noqa: E402


def replay(seq, cap, delta, choose):
    with patch.object(e.simulator, "decide", choose):
        return e.simulator.simulate(
            seq,
            cap,
            delta,
            "Ours",
            batch=selection.RULE["batch"],
            profile="paired",
            mode="soft",
            refresh_on_return=True,
            respect_order=True,
            actions=True,
            trace_plans=True,
        )


def windows(events):
    starts = [k for k, event in enumerate(events) if event["event"] == "plan"]
    return list(zip(starts, starts[1:] + [len(events)]))


def intervene(seq, cap, delta, decisions, events, index, start, candidate):
    # Replaying the exact prefix also restores hidden LRU, locks and return timers.
    calls = 0

    def choose(policy, jobs, capacity, step):
        nonlocal calls
        k = calls
        calls += 1
        if k < index:
            return decisions[k]
        if k == index:
            if (events[start]["jobs"], events[start]["cap"], delta) != (
                jobs,
                capacity,
                step,
            ):
                raise ValueError("Intervention snapshot changed")
            return candidate
        # Only needed to finish simulate(). All events from this call onward are discarded.
        return e.methods.decide("EDD-Exact", jobs, capacity, step)

    branch = replay(seq, cap, delta, choose)["events"]
    left, right = windows(branch)[index]
    if left != start or branch[:left] != events[:start]:
        raise ValueError("Intervention history changed")
    for key in ("pending", "at", "jobs", "cap"):
        if branch[left][key] != events[start][key]:
            raise ValueError("Intervention identity changed")
    return branch[left:right]


def physical(events):
    # One action contains the accepted read and its simultaneous victim set.
    batches, drops = [], []
    for ev in events:
        if ev["event"] == "evict":
            drops.append((ev["i"], ev["turn"], ev["pages"]))
        elif ev["event"] == "read_start":
            batches.append(
                ((ev["at"], ev["i"], ev["turn"], ev["pages"]), tuple(sorted(drops)))
            )
            drops.clear()
    if drops:
        raise ValueError("Eviction without read")
    return batches


def compare(base, trial):
    def reads(actions):
        return [read for read, _ in actions]

    def evictions(actions):
        return [(read[0], drops) for read, drops in actions if drops]

    return dict(
        first_read=reads(base[:1]) != reads(trial[:1]),
        first_batch=base[:1] != trial[:1],
        read=reads(base) != reads(trial),
        evict=evictions(base) != evictions(trial),
        action=base != trial,
    )


def condition(seq, cap, delta, labels, planners, expected):
    decisions = []

    def record(policy, jobs, capacity, step):
        decision = e.methods.decide(policy, jobs, capacity, step)
        decisions.append(decision)
        return decision

    out = replay(seq, cap, delta, record)
    events = out["events"]
    if out["J_us"] != expected or out["recoveries"] != len(seq) * 6:
        raise ValueError("Ours replay differs from locked cal")
    for k, ((start, end), seed) in enumerate(
        zip(windows(events), decisions, strict=True)
    ):
        snapshot = events[start]
        jobs, m = tuple(snapshot["jobs"]), snapshot["cap"]
        original = e.page.fixed(jobs, m, seed.order, delta)
        base = physical(events[start:end])
        cache = {(seed.order, seed.keep, seed.delay): base}
        choices = []
        for name, planner in planners.items():
            p = planner.decide(jobs, m, delta)
            trial = e.page.fixed(jobs, m, p.order, delta)
            key = p.order, p.keep, p.delay
            if trial.keep != p.keep or trial.cost > original.cost or any(p.delay):
                raise ValueError("Unexpected planner output")
            if key not in cache:
                cache[key] = physical(
                    intervene(seq, cap, delta, decisions, events, k, start, p)
                )
            choices.append((name, p, trial.cost, cache[key]))

        def missing(p):
            return next((i for i in p.order if jobs[i][0] > jobs[i][1]), None)

        for name, p, cost, actions in choices:
            row = dict(
                **labels,
                method=name,
                plan=k,
                at_us=snapshot["at"],
                pending=len(jobs),
                M=m,
                F_us=original.cost,
                trial_us=cost,
                positive=original.cost > 0,
                improved=cost < original.cost,
                order=p.order != seed.order,
                keep=p.keep != seed.keep,
                missing=missing(seed) != missing(p),
                **compare(base, actions),
                paths_differ=choices[0][1] != choices[1][1],
            )
            row.update(
                base_batches=len(base),
                trial_batches=len(actions),
                diff_batch="",
                base_diff="",
                trial_diff="",
            )
            for rank, (a, b) in enumerate(zip_longest(base, actions), 1):
                if a != b:
                    row.update(
                        diff_batch=rank,
                        base_diff=json.dumps(a),
                        trial_diff=json.dumps(b),
                    )
                    break
            yield row


def main():
    selection.verify_lock()
    controls = quick_eval.references()
    planners = {}
    for name in ("Endpoint-Path", "Rank-Path"):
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
                        controls[data, n, x, "Ours"],
                    )
                )
                rows.extend(group)
                for name in planners:
                    sample = [r for r in group if r["method"] == name]
                    counts = {
                        key: sum(r[key] for r in sample)
                        for key, v in sample[0].items()
                        if type(v) is bool
                    }
                    summary.append(
                        dict(**labels, method=name, plans=len(sample), **counts)
                    )
                print(
                    data,
                    n,
                    x,
                    summary[-1]["improved"],
                    summary[-1]["action"],
                    flush=True,
                )
    folder = HERE / "results"
    folder.mkdir(exist_ok=True)
    bench.write_csv(
        folder / "action_snapshots.csv",
        [
            {key: int(v) if type(v) is bool else v for key, v in row.items()}
            for row in rows
        ],
    )
    bench.write_csv(folder / "action_summary.csv", summary)


if __name__ == "__main__":
    main()
