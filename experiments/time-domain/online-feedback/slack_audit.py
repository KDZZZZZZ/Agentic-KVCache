"""Reproduce the 1,024-session win and verify new, separately seeded replays."""

import argparse
from random import Random
from unittest.mock import patch

import clock_prefix
from high_replay import measure, observed_simulator, single
from pressure_eval import aggregate, e, q, read, write
from validate_batch import planners

SEEDS = range(25121601, 25121605)
NAME = "Clock-Slack"


def switches():
    seed, n, x = 1729013, 1024, 0.5
    cal, delta = q.selection.calibration("copilot")
    traces = list(cal)
    Random(seed).shuffle(traces)
    cap = round(e.cpu.calibrated_capacity(cal, n) * x)
    solve = clock_prefix.solve
    choose = planners((NAME,))[NAME]
    original = None
    events = []
    calls = 0

    def record(*args):
        nonlocal original
        original = solve(*args)
        return original

    def monitor(jobs, m, d):
        nonlocal calls
        calls += 1
        action = choose(jobs, m, d)
        assert original is not None
        if action.order != original.order:
            trial = clock_prefix.page.fixed(jobs, m, action.order, d)
            h, g = (
                next(i for i in p.order if jobs[i][0] > jobs[i][1])
                for p in (original, trial)
            )
            old, new = (
                clock_prefix.page.replay(jobs, m, p.order, p.keep, d)
                for p in (original, trial)
            )
            assert original.K == trial.K and trial.keep == original.keep
            assert all(a <= b for a, b in zip(trial.starts, original.starts))
            assert all(a <= b for a, b in zip(new[1], old[1]))
            events.append(
                dict(
                    seed=seed,
                    decision=calls,
                    pending=len(jobs),
                    capacity=m,
                    delta=d,
                    old_missing=jobs[h][0] - jobs[h][1],
                    new_missing=jobs[g][0] - jobs[g][1],
                    remaining_us=jobs[h][2],
                    K=original.K,
                    crossed=original.order.index(g) - original.order.index(h) - 1,
                    F_saved_us=original.cost - trial.cost,
                    I_saved_us=old[0] - new[0],
                )
            )
        return action

    with patch.object(clock_prefix, "solve", record):
        run = measure(NAME, monitor, observed_simulator(), traces, cap, delta, True)
    reference = read(n, x, NAME, seed)
    for field in ("J_us", "read_pages", "p99_us", "replans", "plan_digest"):
        assert str(run[field]) == reference[field]
    assert events
    write("slack_switches.csv", events)
    print(events)


def audit():
    cal, d = q.selection.calibration("copilot")
    rows = []
    for seed in SEEDS:
        for x in (0.5, 0.75):
            ref, trial = (read(1024, x, m, seed) for m in ("Ours", NAME))
            assert (
                int(ref["capacity"])
                == int(trial["capacity"])
                == round(e.cpu.calibrated_capacity(cal, 1024) * x)
            )
            assert int(ref["delta"]) == int(trial["delta"]) == d
            same = ref["plan_digest"] == trial["plan_digest"]
            if same:
                assert all(
                    ref[k] == trial[k]
                    for k in (
                        "J_us",
                        "read_pages",
                        "replans",
                        "p99_us",
                        "evicted_pages",
                    )
                )
            rows.append(
                dict(
                    **trial,
                    same_decisions=int(same),
                    reference_us=ref["J_us"],
                    saved_us=int(ref["J_us"]) - int(trial["J_us"]),
                    extra_reads=int(trial["read_pages"]) - int(ref["read_pages"]),
                    p99_change_us=int(trial["p99_us"]) - int(ref["p99_us"]),
                )
            )
    write("slack_high.csv", rows)
    for x in (0.5, 0.75):
        print(aggregate(str(x), NAME, [r for r in rows if float(r["cap_x"]) == x], 4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--switches", action="store_true")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Use standard Python without -O")
    q.selection.verify_lock()
    if args.switches:
        switches()
    else:
        if args.replay:
            for seed in SEEDS:
                for x in (0.5, 0.75):
                    for m in ("Ours", NAME):
                        single(1024, x, m, seed=seed)
        audit()
