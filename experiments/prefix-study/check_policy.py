"""Compare the two-event ordering policies, with exact integer-time witnesses.

Run with python -B check_policy.py.  The slow reference recomputes every
one-child optimum from scratch.  It uses individual page slots rather than
the incremental evaluator or its grouped release cursors.
"""

import argparse
import json
import random
import sys
from collections import Counter
from heapq import heappop, heappush
from itertools import permutations
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "kv-replay" / "kv_experiments"))

import page
from oracle import oracle


def slow_child(jobs, capacity, delta, order):
    """Minimize total wait and last start separately over all retention totals."""
    best_cost = best_last = float("inf")
    for total in range(1 + sum(jobs[i][1] for i in order)):
        free_at = [0] * (capacity - total)
        remaining = total
        lane = last = cost = 0
        for i in order:
            size, resident, deadline, duration = jobs[i]
            keep = min(remaining, resident)
            remaining -= keep
            if len(free_at) < size - keep:
                break
            for _ in range(size - keep):
                lane = max(lane, heappop(free_at)) + delta
            last = max(last, lane, deadline)
            cost += last - deadline
            for _ in range(size):
                heappush(free_at, last + duration)
        else:
            best_cost = min(best_cost, cost)
            best_last = min(best_last, last)
    return best_cost, best_last


def slow_order(jobs, capacity, delta, exact_prefix=True, log=False):
    pending = [True] * len(jobs)
    indices = page._indices(jobs, delta)
    state = (0, 0, 0, [])
    prefix, decisions = [], []
    for _ in jobs:
        rows = list(page._candidates(jobs, pending, indices[1], capacity, delta, state))
        children = {}
        for i, optimistic, lane, slots in rows:
            if exact_prefix:
                cost, earliest = slow_child(jobs, capacity, delta, [*prefix, i])
            else:
                cost, earliest = None, optimistic
            size, _, deadline, duration = jobs[i]
            ready = (earliest, earliest + duration, max(lane, slots), deadline, size, i)
            children[i] = (cost, optimistic, ready)
        first = min(children, key=lambda i: children[i][2])
        release = min(children, key=lambda i: (children[i][2][1], children[i][2]))
        scores = {}
        for i in dict.fromkeys((first, release)):
            cost, optimistic, ready = children[i]
            after = page._next(jobs, state, i, optimistic)
            pending[i] = False
            individual = sum(row[1] for row in page._candidates(
                jobs, pending, indices[1], capacity, delta, after))
            ranked = page._batch_bound(jobs, pending, capacity, delta, after, indices)
            pending[i] = True
            term = cost + jobs[i][2] if exact_prefix else optimistic
            scores[i] = (term + max(individual, ranked), ready)
        winner = min(scores, key=scores.__getitem__)
        if log:
            considered = []
            for i, score in scores.items():
                cost, earliest = slow_child(jobs, capacity, delta, [*prefix, i])
                considered.append({"job": i, "F_exact": cost, "T_exact": earliest,
                                   "v": children[i][1], "event_time": children[i][2][0],
                                   "score": score[0]})
            decisions.append({
                "prefix": prefix.copy(), "candidates": [first, release],
                "selected": winner, "considered": considered,
            })
        prefix.append(winner)
        state = page._next(jobs, state, winner, children[winner][1])
        pending[winner] = False
    return tuple(prefix), decisions


def old_order(jobs, capacity, delta):
    return tuple(page.order_steps(jobs, capacity, delta))


def random_case(rng):
    capacity = rng.randint(2, 12)
    delta = rng.randint(2, 10)
    jobs, spare = [], capacity
    for _ in range(rng.randint(3, 8)):
        size = rng.randint(1, capacity)
        resident = rng.randint(0, min(size, spare))
        spare -= resident
        jobs.append((size, resident, rng.randint(0, 5 * capacity * delta),
                     rng.randint(0, 2 * capacity * delta)))
    rng.shuffle(jobs)
    return jobs, capacity, delta


def boundary_case(rng):
    """Two cold jobs crowd the pool; nearly tied later deadlines compete."""
    cap = rng.randint(2, 10)
    d = rng.randint(2, 8)
    a = rng.randint(1, cap - 1)
    b = rng.randint(1, cap - a)
    ceiling = cap - a - b
    h = rng.randint(ceiling + 1, cap)
    r = rng.randint(ceiling + 1, h)
    first = a * d
    second = (a + b) * d
    limit = second + (h - ceiling) * d
    other = rng.randint(1, cap)
    late = max(second, limit - rng.randint(0, d))
    jobs = [(a, 0, max(0, first + rng.choice((-1, 0, 0, 0))), b * d - rng.randrange(1, d)),
            (b, 0, max(0, second + rng.choice((-1, 0, 0, 0))), rng.randint(0, 2*d)),
            (h, r, late, rng.randrange(3*d + 1)),
            (other, rng.randint(0, min(other, cap-r)), max(second, late + rng.randrange(-d, d + 1)),
             rng.randrange(3*d + 1))]
    rng.shuffle(jobs)
    return jobs, cap, d


def plan_costs(jobs, capacity, delta, order):
    plan = page.fixed(jobs, capacity, order, delta)
    return {
        "order": list(order), "ordered_J": plan.cost, "keep": list(plan.keep),
        "ordered_starts": list(plan.starts),
        "asap_J": page.replay(jobs, capacity, order, plan.keep, delta)[0],
    }


def witness(jobs, capacity, delta):
    old, old_steps = slow_order(jobs, capacity, delta, False, log=True)
    new, new_steps = slow_order(jobs, capacity, delta, True, log=True)
    assert old == old_order(jobs, capacity, delta) and old != new
    e = sorted(range(len(jobs)), key=lambda i: jobs[i][2])
    edd_cost = page.fixed(jobs, capacity, e, delta).cost
    first = next(i for i,(x,y) in enumerate(zip(old,new)) if x != y)
    result = {"jobs": [list(job) for job in jobs], "capacity": capacity, "delta": delta,
              "EDD_J": edd_cost, "old": plan_costs(jobs, capacity, delta, old),
              "new": plan_costs(jobs, capacity, delta, new), "old_first_disagreement": old_steps[first],
              "new_first_disagreement": new_steps[first]}
    if len(jobs) <= 7:
        result["optimal_J"] = min(page.fixed(jobs, capacity, order, delta).cost
                                  for order in permutations(range(len(jobs))))
    if sum(j[0] for j in jobs) <= 12 and len(jobs) <= 5:
        page_opt = oracle(jobs, capacity, delta=delta)
        assert page_opt == result["optimal_J"]
        for plan in (result["old"], result["new"]):
            assert oracle(jobs, capacity, order=plan["order"], delta=delta) == plan["ordered_J"]
        for decision in (old_steps[first], new_steps[first]):
            for row in decision["considered"]:
                child = [jobs[i] for i in [*decision["prefix"], row["job"]]]
                assert oracle(child, capacity, order=range(len(child)), delta=delta) == row["F_exact"]
        result["page_oracle_optimal_J"] = page_opt
    return result


def direction(before, after):
    if after < before:
        return "improved"
    return "worsened" if after > before else "tied"


def run_study(seed, random_count, boundary_count, use_slow):
    if use_slow:
        def new_order(jobs, capacity, delta):
            return slow_order(jobs, capacity, delta, True)[0]
    else:
        from prefix_solver import exact_order
        new_order = exact_order
    samples = {}
    output = {
        "method": "Each synthetic case tests the ungated two-event order. The EDD exact zero-wait test gates the executed policy.",
        "reference": "All retention totals are checked with individual free-slot timestamps. Suffix lower bounds and tie rules are shared with archived page.py.",
        "compared_implementations": ["slow"] if use_slow else ["incremental", "slow"],
    }
    for name, make_case, count, stream in (
            ("random", random_case, random_count, seed),
            ("boundary", boundary_case, boundary_count, seed + 1)):
        rng = random.Random(stream)
        stats = Counter()
        ordered, asap, raw_pairs = Counter(), Counter(), Counter()
        for index in range(count):
            jobs, capacity, delta = make_case(rng)
            old = old_order(jobs, capacity, delta)
            new = tuple(new_order(jobs, capacity, delta))
            if not use_slow:
                reference_order = slow_order(jobs, capacity, delta, True)[0]
                if reference_order != new:
                    raise AssertionError((name, index, jobs, capacity, delta, reference_order, new))
                stats["matched_slow_order"] += 1
            deadline_order = sorted(range(len(jobs)), key=lambda i: jobs[i][2])
            zero = page.fixed(jobs, capacity, deadline_order, delta).cost == 0
            stats["zero_wait_early_exits"] += int(zero)
            if old == new:
                ordered["tied"] += 1
                asap["tied"] += 1
                continue
            stats["different_path"] += 1
            if zero:
                stats["different_but_bypassed_by_zero_check"] += 1
                ordered["tied"] += 1
                asap["tied"] += 1
                continue
            before = plan_costs(jobs, capacity, delta, old)
            after = plan_costs(jobs, capacity, delta, new)
            order_change = direction(before["ordered_J"], after["ordered_J"])
            asap_change = direction(before["asap_J"], after["asap_J"])
            ordered[order_change] += 1
            asap[asap_change] += 1
            raw_pairs[order_change, asap_change] += 1
            priority = (len(jobs), sum(j[0] for j in jobs), capacity, delta, max(j[2] for j in jobs))
            if asap_change not in samples or priority < samples[asap_change][0]:
                samples[asap_change] = priority, jobs, capacity, delta, name, index
        changes = ("improved", "tied", "worsened")
        output[name] = {
            "seed": stream, "cases": count, "different_path": stats["different_path"],
            "zero_wait_early_exits": stats["zero_wait_early_exits"],
            "different_but_bypassed_by_zero_check": stats["different_but_bypassed_by_zero_check"],
            "slow_orders_matched_against_incremental": stats["matched_slow_order"],
            "ordered_J_all_cases": {k: ordered[k] for k in changes},
            "asap_J_all_cases": {k: asap[k] for k in changes},
            "disagreements_after_zero_check": {
                o: {a: raw_pairs[o,a] for a in changes} for o in changes},
        }
    output["examples"] = {}
    for name, (_, jobs, capacity, delta, sample, index) in samples.items():
        case = witness(jobs, capacity, delta)
        assert tuple(case["new"]["order"]) == tuple(new_order(jobs, capacity, delta))
        case["sample"] = sample
        case["index_zero_based"] = index
        output["examples"][name] = case
    hand_checked = {
        "improves": ([(1,0,2,1),(1,0,4,4),(1,1,5,3),(1,1,6,1)], 2, 2, (5,4,4)),
        "worsens_strict_scores": ([(2,0,8,2),(1,0,12,1),(2,1,18,3),(1,0,19,1)],
                                  3, 4, (5,6,5)),
    }
    output["four_request_regressions_outside_sample_counts"] = {}
    for name, (jobs, capacity, delta, expected) in hand_checked.items():
        case = witness(jobs, capacity, delta)
        assert tuple(case["new"]["order"]) == tuple(new_order(jobs, capacity, delta))
        assert case["EDD_J"] > 0
        for metric in ("ordered_J", "asap_J"):
            assert (case["old"][metric], case["new"][metric], case["page_oracle_optimal_J"]) == expected
        output["four_request_regressions_outside_sample_counts"][name] = case
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--random", type=int, default=10000)
    parser.add_argument("--boundary", type=int, default=30000)
    parser.add_argument("--slow", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = run_study(args.seed, args.random, args.boundary, args.slow)
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, separators=(",", ":")))
