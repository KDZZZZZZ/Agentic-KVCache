"""Retrospective prefix switches for Copilot cal 256 at half capacity.

Plan, session, turn and read indices start at zero. At each changed plan, both
branches use the same Tie-Release history and then the same Ours continuation.
The saved waiting times telescope along this path, not over independent trials.
"""

from collections import Counter
import csv
from functools import lru_cache
from itertools import zip_longest
import json

from action_gap import physical, windows
from fold_failure import recoveries
import high_replay as high
from validate_batch import OUT, e, planners, q, write

BASE, CHILD = "Ours", "Tie-Release"
N, SCALE = 256, 0.5


def check_reference(row, cap, d):
    name = row["method"]
    path = OUT / "high" / f"native_{N}_{SCALE}_{name}.csv"
    with path.open(encoding="utf8") as stream:
        (ref,) = csv.DictReader(stream)
    actual = dict(
        data="copilot", n=N, cap_x=SCALE, capacity=cap, delta=d, impl="native", **row
    )
    assert actual.keys() == ref.keys()
    for key, value in actual.items():
        if key not in ("plan_cpu_ms", "plan_p95_us", "replay_wall_ms"):
            assert str(value) == ref[key], (name, key, value, ref[key])


def step(before, after, k, d):
    left, right = before["events"], after["events"]
    a, b = windows(left)[k][0], windows(right)[k][0]
    assert a == b and left[:a] == right[:b]
    prior, candidate = left[a], right[b]
    assert dict(prior, order=candidate["order"]) == candidate
    ids, jobs, m = prior["pending"], prior["jobs"], prior["cap"]
    old, new = (
        e.page.fixed(jobs, m, [ids.index(s) for s in plan["order"]], d)
        for plan in (prior, candidate)
    )
    assert old.keep == new.keep == prior["keep"] and old.cost == new.cost
    rank = next(i for i, j in enumerate(old.order) if jobs[j][0] > jobs[j][1])
    h, g = old.order[rank : rank + 2]
    swapped = list(old.order)
    swapped[rank : rank + 2] = [g, h]
    assert tuple(swapped) == new.order
    missing = jobs[h][0] - jobs[h][1]
    assert missing == jobs[g][0] - jobs[g][1] > 0
    assert jobs[h][2] == jobs[g][2] == 0 and jobs[h][0] < jobs[g][0]

    old_turn, new_turn = recoveries(before), recoveries(after)
    assert old_turn.keys() == new_turn.keys()
    differences = Counter(
        old_turn[t]["wait_us"] - new_turn[t]["wait_us"] for t in old_turn
    )
    saved = before["J_us"] - after["J_us"]
    assert sum(dt * count for dt, count in differences.items()) == saved
    old_reads, new_reads = physical(left[a:]), physical(right[b:])
    # The final exchange needs two batches per request. Skip both complete
    # requests before attributing any further mismatch to a secondary effect.
    batches = (missing + 15) // 16
    pair_end = 2 * batches
    for reads, pair in ((old_reads, (h, g)), (new_reads, (g, h))):
        for pos, i in enumerate(pair):
            part = reads[pos * batches : (pos + 1) * batches]
            assert all(r[0][1] == ids[i] for r in part)
            assert sum(r[0][3] for r in part) == missing
    secondary = next(
        (
            (i, x, y)
            for i, (x, y) in enumerate(zip_longest(old_reads, new_reads))
            if i >= pair_end and x != y
        ),
        None,
    )
    if k == 73:
        assert (ids[h], ids[g], missing) == (219, 195, 2)
        assert [r[0][1] for r in old_reads[:2]] == [ids[h], ids[g]]
        assert [r[0][1] for r in new_reads[:2]] == [ids[g], ids[h]]
        assert all(r[1] == ((160, 0, 2),) for r in old_reads[:2] + new_reads[:2])
        assert secondary is not None and secondary[0] == 109
        assert differences[14 * d] == 128 and differences[0] == 1372
    return dict(
        data="copilot",
        n=N,
        cap_x=SCALE,
        delta=d,
        plan=k,
        at_us=prior["at"],
        planning_cap=m,
        K=old.K,
        F_us=old.cost,
        rank=rank,
        h=ids[h],
        g=ids[g],
        h_pages=jobs[h][0],
        g_pages=jobs[g][0],
        h_use_estimate_us=jobs[h][3],
        g_use_estimate_us=jobs[g][3],
        missing=missing,
        before_us=before["J_us"],
        after_us=after["J_us"],
        saved_us=saved,
        extra_reads=after["read_pages"] - before["read_pages"],
        extra_evictions=after["evicted_pages"] - before["evicted_pages"],
        extra_replans=after["replans"] - before["replans"],
        wins=sum(c for v, c in differences.items() if v > 0),
        ties=differences[0],
        losses=sum(c for v, c in differences.items() if v < 0),
        saved_us_counts=json.dumps(dict(sorted(differences.items()))),
        base_first=json.dumps(old_reads[:pair_end]),
        child_first=json.dumps(new_reads[:pair_end]),
        later_difference=json.dumps(secondary),
    )


def compare():
    q.selection.verify_lock()
    cal, d = q.selection.calibration("copilot")
    traces = cal[:N]
    cap = round(e.cpu.calibrated_capacity(cal, N) * SCALE)
    sim = high.observed_simulator()
    child = planners([CHILD])[CHILD]
    original = lru_cache(maxsize=3300)(high.original)
    prefix: list[tuple] = []
    changes: list[int] = []

    def run(limit):
        pos = 0
        output = {}

        def choose(jobs, capacity, delta):
            nonlocal pos
            k = pos
            pos += 1
            state = (jobs, capacity, delta)
            if limit is None:
                decision = child(*state)
                prefix.append((state, decision))
                if original(*state) != decision:
                    changes.append(k)
                return decision
            if k < limit:
                assert state == prefix[k][0]
                return prefix[k][1]
            return original(*state)

        def capture(*args, **kwargs):
            output.update(sim(*args, **kwargs, actions=True, trace_plans=True))
            return output

        method = CHILD if limit is None else BASE
        row = high.measure(method, choose, capture, traces, cap, d, native=True)
        if limit is None or limit == 0:
            check_reference(row, cap, d)
        return output

    final = run(None)
    before = run(0)
    baseline = before["J_us"]
    rows = []
    for k in changes:
        after = run(k + 1)
        rows.append(step(before, after, k, d))
        before = after
    assert before["events"] == final["events"]
    assert changes == [73, 102, 120, 137, 175]
    assert sum(r["saved_us"] for r in rows) == baseline - final["J_us"] == 18_600_824
    return rows


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use standard Python without -O")
    records = compare()
    write("tie_switch.csv", records)
    for row in records:
        print(row["plan"], row["saved_us"], row["wins"], row["ties"], row["losses"])
