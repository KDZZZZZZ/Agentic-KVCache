"""Validate every extension on prescribed paths in the frozen and synthetic workloads."""

import csv
import json
import random
from collections import Counter
from contextlib import chdir
from pathlib import Path

from prefix_solver import ARCHIVE, PrefixEvaluator, exact_order, page
from e2 import load, one_snapshot, shape


OUTPUT = Path(__file__).with_name("workload_results.json")
SEED = 812617


def archived_small():
    with (ARCHIVE / "results/e1.csv").open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            jobs = [tuple(j) for j in json.loads(row["jobs"])]
            yield row["case"], jobs, int(row["capacity"]), int(row["page_ms"]), int(row["optimal_ms"])


def new_small():
    rng = random.Random(SEED)
    for case in range(1000):
        n = rng.randint(2, 9)
        sizes = [rng.randint(1, 5) for _ in range(n)]
        capacity = rng.randint(max(sizes), sum(sizes))
        delta = rng.randint(2, 8)
        free = capacity
        jobs = []
        for size in sizes:
            hot = rng.randint(0, min(size, free))
            free -= hot
            jobs.append((size, hot, rng.randint(0, n * delta * 2), rng.randint(0, delta * 5)))
        rng.shuffle(jobs)
        yield str(case), jobs, capacity, delta, None


def lmcache():
    with chdir(ARCHIVE):
        bundles = load()
    config = json.loads((ARCHIVE / "results/cpu_config.json").read_text(encoding="utf-8"))
    for pack, rows in bundles.items():
        if pack == "cal":
            continue
        sessions = shape(rows, config["service_us_by_bucket"])
        for n in (8, 12, 16, 20):
            for capacity in config["capacity"].values():
                for turn in range(6):
                    _, jobs, _ = one_snapshot(sessions[:n], turn, capacity)
                    for multiplier in (0.5, 1, 2):
                        delta = round(config["page_us"] / multiplier)
                        yield (pack, n, capacity, turn, delta), jobs, capacity, delta, None


def reference(jobs, capacity, delta, all_totals):
    """Fresh fixed-order solve for F. Find T independently of which plan minimizes F."""
    order = tuple(range(len(jobs)))
    best = page.fixed(jobs, capacity, order, delta)
    if all_totals:
        totals = range(sum(j[1] for j in jobs) + 1)
    elif best.L <= best.U:
        # This plan attains the componentwise lower bound.
        return best.cost, best.starts[-1]
    else:
        totals = (best.U, best.L)
    candidates = (page._at_k(jobs, capacity, order, delta, k, best.L, best.U) for k in totals)
    earliest = min(plan.starts[-1] for plan in candidates if plan is not None)
    return best.cost, earliest


def check_path(jobs, capacity, delta, order, all_totals, tally):
    state = PrefixEvaluator(jobs, capacity, delta)
    prefix = []
    remaining = set(range(len(jobs)))
    cumulative = 0
    for chosen in order:
        values = state.evaluate()
        if values.keys() != remaining:
            raise AssertionError(("missing or extra candidates", prefix))
        for i, child in values.items():
            reduced = [jobs[j] for j in (*prefix, i)]
            cost, earliest = reference(reduced, capacity, delta, all_totals)
            marginal = child.cost - state.cost
            due = jobs[i][2]
            if ((child.cost, child.earliest) != (cost, earliest)
                    or marginal < earliest - due
                    or not child.optimistic <= earliest < child.optimistic + delta):
                raise AssertionError(dict(prefix=prefix, child=i, got=(child.cost, child.earliest, child.optimistic),
                                          expected=(cost, earliest), jobs=jobs, capacity=capacity, delta=delta))
            tally["extensions"] += 1
            tally["marginal_differs_from_optimistic_wait"] += marginal != child.optimistic - due
            tally["earliest_differs_from_optimistic"] += earliest != child.optimistic
            tally["marginal_exceeds_best_child_wait"] += marginal > earliest - due
        cumulative += values[chosen].cost - state.cost
        state.commit(chosen)
        if state.cost != cumulative:
            raise AssertionError(("commit cost differs", prefix, chosen))
        remaining.remove(chosen)
        prefix.append(chosen)
    if cumulative != page.fixed(jobs, capacity, order, delta).cost:
        raise AssertionError(("telescoped sum differs", order))


def check_group(instances, all_totals):
    counts = Counter()
    for case, jobs, capacity, delta, optimum in instances:
        old = tuple(page.order_steps(jobs, capacity, delta))
        new = exact_order(jobs, capacity, delta)
        try:
            check_path(jobs, capacity, delta, old, all_totals, counts)
        except AssertionError as err:
            raise AssertionError(f"case {case}: {err}") from err
        by_return = sorted(range(len(jobs)), key=lambda i: jobs[i][2])
        zero_plan = page.fixed(jobs, capacity, by_return, delta)
        if zero_plan.cost == 0:
            old_plan = new_plan = zero_plan
            counts["zero_wait_shortcuts"] += 1
        else:
            old_plan = page.fixed(jobs, capacity, old, delta)
            new_plan = page.fixed(jobs, capacity, new, delta) if new != old else old_plan
        old_j = page.replay(jobs, capacity, old_plan.order, old_plan.keep, delta)[0]
        new_j = page.replay(jobs, capacity, new_plan.order, new_plan.keep, delta)[0]
        counts["snapshots"] += 1
        counts["orders_differ_without_shortcut"] += old != new
        counts["orders_differ_with_shortcut"] += old_plan.order != new_plan.order
        counts["new_replay_better"] += new_j < old_j
        counts["new_replay_equal"] += new_j == old_j
        counts["new_replay_worse"] += new_j > old_j
        if optimum is not None:
            counts["old_replay_global_optimum"] += old_j == optimum
            counts["new_replay_global_optimum"] += new_j == optimum
    return dict(counts)


def main():
    results = {}
    for label, cases, all_totals in (
        ("archived_small", archived_small(), True),
        ("new_seeded_small", new_small(), True),
        ("lmcache", lmcache(), False),
    ):
        results[label] = check_group(cases, all_totals)
        print(label, results[label], flush=True)
    assert (results["archived_small"]["snapshots"], results["archived_small"]["extensions"]) == (1000, 11000)
    assert results["new_seeded_small"]["snapshots"] == 1000
    assert (results["lmcache"]["snapshots"], results["lmcache"]["extensions"]) == (648, 74520)
    empty = PrefixEvaluator([], 1)
    assert empty.evaluate() == {} and empty.cost == 0
    # The same grouped release code must work when expanding page counts is impractical.
    huge = 2**52
    edges = Counter()
    check_path([(huge, 0, 1, 3), (huge, huge, huge+2, 1), (2, 0, 4, 0)],
               huge, 3, (2, 0, 1), False, edges)
    results["large_page_count"] = {"capacity": huge, "extensions": edges["extensions"]}
    results["new_sample_seed"] = SEED
    OUTPUT.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
