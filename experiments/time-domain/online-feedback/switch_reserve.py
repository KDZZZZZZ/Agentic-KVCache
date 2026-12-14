"""Decompose the largest positive and negative observed-gap changes vs the parent.

Use the child through plan k, then return to the parent. Differences between
consecutive switch points are effects of one decision on a common input. This
is an offline attribution experiment. It is never called by a planner.
"""

import json
from itertools import zip_longest
from random import Random
from unittest.mock import patch

from action_gap import physical, windows
from audit_pairs import results
from observed_returns import observed_simulator
from validate_batch import e, planners, q, write
from validate_reserve import cases

BASE, CHILD = "Cut-Online", "Cut-Reserve"


def traces_for(key):
    protocol, group, source, start, n, _, _, d = key
    cal, delta = q.selection.calibration(source)
    assert delta == d
    if protocol == "partitions":
        chunk = Random(start).sample(list(cal), 64)
        return chunk[:24] if n == 24 else chunk[24:]
    return next(
        tr for g, s, tr, _ in cases(source, cal) if (g, s, len(tr)) == (group, start, n)
    )


def explain(key, expected, base_name=BASE, child_name=CHILD):
    sim = observed_simulator()
    traces = traces_for(key)
    cap, d = key[-2:]
    choices = planners([base_name, child_name])
    prefix: list[tuple[tuple, object]] = []
    changes = []

    def run(through):
        pos = 0

        def choose(policy, jobs, m, delta):
            nonlocal pos
            k = pos
            pos += 1
            state = (tuple(jobs), m, delta)
            if through is not None:
                if k < through:
                    assert state == prefix[k][0]
                    return prefix[k][1]
                return choices[base_name](*state)
            parent = choices[base_name](*state)
            child = choices[child_name](*state)
            assert parent.delay == child.delay
            if child_name == CHILD:
                assert parent.order == child.order
            prefix.append((state, child))
            if parent.keep != child.keep or parent.order != child.order:
                changes.append((k, parent, child))
            return child

        with patch.object(e.simulator, "decide", choose):
            return sim(
                traces,
                cap,
                d,
                "Ours",
                batch=16,
                mode="soft",
                profile="paired",
                actions=True,
                trace_plans=True,
            )

    final = run(None)
    before = run(0)
    assert final["J_us"] == int(expected[child_name]["J_us"])
    assert before["J_us"] == int(expected[base_name]["J_us"])
    for k, parent, child in changes:
        after = run(k + 1)
        left, right = before["events"], after["events"]
        a, b = windows(left)[k]
        x, y = windows(right)[k]
        assert a == x and left[:a] == right[:x]
        ids = left[a]["pending"]
        child_order = [ids[i] for i in child.order]
        head = child_order[0]
        turn = sum(ev["event"] == "release" and ev["i"] == head for ev in left[:a])
        assert (
            dict(left[a], keep=child.keep, order=child_order, i=head, turn=turn)
            == right[x]
        )
        details = {}
        if parent.order != child.order:
            jobs, m, _ = prefix[k][0]
            for label, plan in (("old", parent), ("new", child)):
                i = next(i for i in plan.order if jobs[i][0] > jobs[i][1])
                p = e.page.fixed(jobs, m, plan.order, d)
                assert p.keep == plan.keep
                early = tuple((n, r, 0, u) for n, r, _, u in jobs)
                now = e.page._at_k(early, m, p.order, d, p.K, p.L, p.U)
                details.update(
                    {
                        label + "_first": ids[i],
                        label + "_missing": jobs[i][0] - jobs[i][1],
                        label + "_w_us": jobs[i][2],
                        label + "_F_us": p.cost,
                        label + "_zero_us": now.cost,
                        label + "_due_us": sum(
                            t for t, j in zip(p.starts, jobs) if not j[2]
                        ),
                    }
                )
        first = next(
            (
                (p, c)
                for p, c in zip_longest(physical(left[a:b]), physical(right[x:y]))
                if p != c
            ),
            (None, None),
        )
        yield dict(
            data=key[2],
            group=key[1],
            seed=key[3],
            n=key[4],
            cap_x=key[5],
            plan=k,
            at_us=left[a]["at"],
            M=left[a]["cap"],
            K=sum(parent.keep),
            new_K=sum(child.keep),
            before_us=before["J_us"],
            after_us=after["J_us"],
            saved_us=before["J_us"] - after["J_us"],
            extra_reads=after["read_pages"] - before["read_pages"],
            base_diff=json.dumps(first[0]),
            child_diff=json.dumps(first[1]),
            **details,
        )
        before = after
    assert before["J_us"] == final["J_us"]


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use standard Python without -O")
    q.selection.verify_lock()
    grid = results()
    ordered = sorted(
        (int(rs[BASE]["J_us"]) - int(rs[CHILD]["J_us"]), key)
        for key, rs in grid.items()
        if key[0] in ("observed", "partitions")
    )
    rows = []
    for saved, key in (ordered[-1], ordered[0]):
        sample = list(explain(key, grid[key]))
        assert sum(row["saved_us"] for row in sample) == saved
        rows.extend(sample)
        print(key, saved, len(sample), flush=True)
    write("reserve_switch.csv", rows)
