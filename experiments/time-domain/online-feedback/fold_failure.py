"""Attribute the largest Cut-Online loss under historical return forecasts.

The reference CSV selects a case for analysis only. The online callbacks see
just the current snapshot. All event, plan and session indices start at zero.
"""

import csv
import json
from dataclasses import replace
from itertools import zip_longest
from unittest.mock import patch

from action_gap import physical, windows
from crossfit import bucket, parameters
from observed_returns import observed_simulator
from validate_batch import OUT, e, planners, q, write

BASE, CHILD = "Ours", "Cut-Online"


def case():
    with (OUT / "crossfit_replays.csv").open(encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    worst = min(
        (r for r in rows if r["method"] == CHILD), key=lambda r: int(r["saved_us"])
    )
    keys = ("data", "start", "n", "cap_x", "fold", "delta", "capacity")
    refs = {r["method"]: r for r in rows if all(r[k] == worst[k] for k in keys)}
    cal, delta = q.selection.calibration(worst["data"])
    start, n = int(worst["start"]), int(worst["n"])
    half = len(cal) // 2
    fold = int(worst["fold"])
    assert n == 32 and fold * half <= start <= (1 + fold) * half - n
    m, estimates = parameters(cal[:half] if fold else cal[half:])
    traces = [
        [replace(t, estimate=estimates[bucket(t.pages)]) for t in seq]
        for seq in cal[start : start + n]
    ]
    cap = round(m * float(worst["cap_x"]))
    assert (cap, delta, str(estimates)) == (
        int(worst["capacity"]),
        int(worst["delta"]),
        worst["estimates"],
    )
    return traces, cap, delta, refs


def recoveries(out):
    by_turn: dict[tuple[int, int], dict[str, int]] = {}
    for ev in out["events"]:
        if ev["event"] not in ("read_start", "evict", "resume", "release"):
            continue
        key = ev["i"], ev["turn"]
        row = by_turn.setdefault(key, dict(read_start=0, evict=0))
        if ev["event"] in ("read_start", "evict"):
            row[ev["event"]] += ev["pages"]
        elif ev["event"] == "resume":
            row.update(
                due_us=ev["due"], resume_us=ev["at"], wait_us=ev["at"] - ev["due"]
            )
        else:
            row["release_us"] = ev["at"]
    for col, metric in (
        ("wait_us", "J_us"),
        ("evict", "evicted_pages"),
        ("read_start", "read_pages"),
    ):
        assert sum(r[col] for r in by_turn.values()) == out[metric]
    return by_turn


def early_snapshot(jobs, order):
    """The original first missing request returns now. No event log is read."""
    first = next((i for i in order if jobs[i][0] > jobs[i][1]), None)
    altered = list(jobs)
    if first is not None:
        n, r, _, u = jobs[first]
        altered[first] = n, r, 0, u
    return altered


def compare():
    traces, cap, d, refs = case()
    sim = observed_simulator()
    choices = planners([BASE, CHILD])
    scheduled: list[tuple] = []
    changes = []

    def run(limit, check_early=False):
        pos = 0

        def choose(policy, jobs, m, delta):
            nonlocal pos
            k = pos
            pos += 1
            state = (tuple(jobs), m, delta)
            if check_early:
                base, child = (choices[name](*state) for name in (BASE, CHILD))
                if child == base:
                    return base
                early = early_snapshot(jobs, base.order)
                old, new = (
                    e.page.fixed(early, m, p.order, delta) for p in (base, child)
                )
                return child if new.cost <= old.cost else base
            if limit is None:
                base, child = (choices[name](*state) for name in (BASE, CHILD))
                scheduled.append((state, child))
                if child != base:
                    changes.append((k, base, child))
                return child
            if k < limit:
                assert scheduled[k][0] == state
                return scheduled[k][1]
            return choices[BASE](*state)

        with patch.object(e.simulator, "decide", choose):
            out = sim(
                traces,
                cap,
                d,
                BASE,
                batch=16,
                profile="paired",
                mode="soft",
                actions=True,
                trace_plans=True,
                respect_order=True,
                refresh_on_return=True,
            )
        assert out["peak_pages"] <= cap and out["recoveries"] == 6 * len(traces)
        return out

    final, before = run(None), run(0)
    for method, out in ((BASE, before), (CHILD, final)):
        for metric in ("J_us", "read_pages", "evicted_pages", "replans"):
            assert out[metric] == int(refs[method][metric])
    rows, plans, turns = [], [], []
    for k, base, child in changes:
        after = run(k + 1)
        left, right = before["events"], after["events"]
        a, b = windows(left)[k]
        x, y = windows(right)[k]
        assert a == x and left[:a] == right[:x]
        header = left[a]
        pending = header["pending"]
        order = [pending[i] for i in child.order]
        assert dict(header, order=order, keep=child.keep, i=order[0]) == right[x]
        first = next(
            (
                (u, v)
                for u, v in zip_longest(physical(left[a:b]), physical(right[x:y]))
                if u != v
            ),
            (None, None),
        )
        jobs, m, _ = scheduled[k][0]
        early = early_snapshot(jobs, base.order)
        gain = before["J_us"] - after["J_us"]
        row = dict(
            data=refs[BASE]["data"],
            start=refs[BASE]["start"],
            cap=cap,
            delta=d,
            plan=k,
            at_us=header["at"],
            M=m,
            before_us=before["J_us"],
            after_us=after["J_us"],
            saved_us=gain,
            extra_reads=after["read_pages"] - before["read_pages"],
            base_diff=json.dumps(first[0]),
            child_diff=json.dumps(first[1]),
        )
        for method, choice in (("base", base), ("child", child)):
            p = e.page.fixed(jobs, m, choice.order, d)
            assert p.keep == choice.keep
            wait, starts, _ = e.page.replay(jobs, m, p.order, p.keep, d)
            alt = e.page.fixed(early, m, p.order, d)
            fixed = e.page._at_k(early, m, p.order, d, p.K, alt.L, alt.U)
            assert fixed is not None and fixed.keep == p.keep
            metrics = dict(
                F=p.cost,
                I=wait,
                L=p.L,
                U=p.U,
                K=p.K,
                early_F=alt.cost,
                early_K=alt.K,
                early_original_K_F=fixed.cost,
            )
            row.update({f"{method}_{col}": v for col, v in metrics.items()})
            for rank, i in enumerate(p.order):
                n, r, w, u = jobs[i]
                plans.append(
                    dict(
                        plan=k,
                        method=method,
                        rank=rank,
                        session=pending[i],
                        n=n,
                        r=r,
                        w_us=w,
                        u_hat_us=u,
                        keep=p.keep[i],
                        ordered_us=p.starts[i],
                        immediate_us=starts[i],
                    )
                )
        assert row["base_F"] > row["child_F"] and row["base_K"] <= row["child_K"]
        rows.append(row)
        if gain:
            old, new = recoveries(before), recoveries(after)
            assert old.keys() == new.keys()
            for key in sorted(old):
                if old[key] != new[key]:
                    turns.append(
                        dict(
                            plan=k,
                            session=key[0],
                            turn=key[1],
                            saved_us=old[key]["wait_us"] - new[key]["wait_us"],
                            **{
                                f"{label}_{field}": value
                                for label, tab in (("base", old), ("child", new))
                                for field, value in tab[key].items()
                            },
                        )
                    )
        before = after
    assert before["J_us"] == final["J_us"]
    assert (
        sum(r["saved_us"] for r in rows)
        == sum(r["saved_us"] for r in turns)
        == int(refs[CHILD]["saved_us"])
    )
    write("fold_failure_switch.csv", rows)
    write("fold_failure_plans.csv", plans)
    write("fold_failure_turns.csv", turns)
    guarded = run(0, check_early=True)
    write(
        "fold_failure_guard.csv",
        [
            dict(
                method=name,
                **{
                    field: out[field]
                    for field in (
                        "J_us",
                        "read_pages",
                        "p99_us",
                        "evicted_pages",
                        "replans",
                        "recoveries",
                    )
                },
            )
            for name, out in (
                (BASE, run(0)),
                (CHILD, final),
                ("early_snapshot", guarded),
            )
        ],
    )
    print(
        len(rows),
        sum(r["saved_us"] for r in rows),
        min(rows, key=lambda r: r["saved_us"]),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use standard Python without -O")
    q.selection.verify_lock()
    compare()
