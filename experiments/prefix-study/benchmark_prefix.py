"""Compare candidate evaluation and complete planning as two separate CPU tasks."""

import json
import platform
import random
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from prefix_solver import PrefixEvaluator, page, solve_with_prefixes
from check_workloads import lmcache


SEEDS = (2851, 5843, 8597)
SIZES = (12, 20, 32, 64, 128)
REPEATS = 5
OUTPUT = Path(__file__).with_name("timing_results.json")


def workload(count, seed):
    rng = random.Random(seed + count)
    delta = 7
    jobs = []
    for _ in range(count):
        size = rng.randint(8, 96)
        jobs.append((size, rng.randint(0, size // 2),
                     rng.randint(0, 2 * count * delta), rng.randint(0, size * delta)))
    capacity = max(max(j[0] for j in jobs), sum(j[1] for j in jobs) + 12)
    return jobs, capacity, delta


def from_scratch(jobs, capacity, delta, path):
    """For the fixed path, evaluate F for every pending child by a fresh fixed() call."""
    prefix = []
    pending = dict.fromkeys(range(len(jobs)))
    checksum = 0
    for chosen in path:
        order = tuple(range(len(prefix) + 1))
        for i in pending:
            checksum += page.fixed(prefix + [jobs[i]], capacity, order, delta).cost
        del pending[chosen]
        prefix.append(jobs[chosen])
    return checksum


def incremental(jobs, capacity, delta, path):
    """Follow exactly the same path, consuming all returned F values at each level."""
    state = PrefixEvaluator(jobs, capacity, delta)
    checksum = 0
    for chosen in path:
        checksum += sum(child.cost for child in state.evaluate().values())
        state.commit(chosen)
    return checksum


def measure(count, seed):
    jobs, capacity, delta = workload(count, seed)
    path = tuple(page.order_steps(jobs, capacity, delta))
    ops = {
        "fresh_fixed_all_F": lambda: from_scratch(jobs, capacity, delta, path),
        "incremental_all_F_and_T": lambda: incremental(jobs, capacity, delta, path),
        "archived_full_planner": lambda: page.solve(jobs, capacity, delta),
        "prefix_full_planner": lambda: solve_with_prefixes(jobs, capacity, delta),
    }
    warm = {name: run() for name, run in ops.items()}
    assert warm["fresh_fixed_all_F"] == warm["incremental_all_F_and_T"]
    samples = {name: [] for name in ops}
    names = list(ops)
    for rep in range(REPEATS):
        # Balance first/last position across repetitions and inputs.
        first = (rep + SEEDS.index(seed)) % len(names)
        for name in names[first:] + names[:first]:
            start = perf_counter_ns()
            value = ops[name]()
            elapsed_ms = (perf_counter_ns() - start) / 1e6
            assert value == warm[name]
            samples[name].append(elapsed_ms)
    zero = page.fixed(jobs, capacity, sorted(range(count), key=lambda i: jobs[i][2]), delta).cost == 0
    return {"count": count, "seed": seed, "zero_shortcut": zero, "samples_ms": samples,
            "median_ms": {k: median(v) for k, v in samples.items()}}


def time_trace_planners():
    groups = {"zero_wait": [], "positive_wait": []}
    for _, jobs, capacity, delta, _ in lmcache():
        by_return = sorted(range(len(jobs)), key=lambda i: jobs[i][2])
        zero = page.fixed(jobs, capacity, by_return, delta).cost == 0
        groups["zero_wait" if zero else "positive_wait"].append((jobs, capacity, delta))
    planners = {"archived": page.solve, "prefix": solve_with_prefixes}
    report = {}
    for label, cases in groups.items():
        def sweep(planner):
            return sum(planner(jobs, cap, delta).cost for jobs, cap, delta in cases)

        reference_cost = sweep(page.solve)
        assert sweep(solve_with_prefixes) == reference_cost
        samples = {key: [] for key in planners}
        for rep in range(REPEATS):
            for key in (planners if rep % 2 == 0 else reversed(planners)):
                start = perf_counter_ns()
                cost = sweep(planners[key])
                samples[key].append((perf_counter_ns() - start) / 1e6 / len(cases))
                assert cost == reference_cost
        report[label] = {"snapshots": len(cases), "per_snapshot_mean_ms_by_sweep": samples,
                         "median_of_sweeps_ms": {key: median(v) for key, v in samples.items()}}
    return report


def main():
    results = []
    by_count = {}
    for count in SIZES:
        group = [measure(count, seed) for seed in SEEDS]
        results.extend(group)
        times = {k: median(row["median_ms"][k] for row in group) for k in group[0]["median_ms"]}
        times["fresh_over_incremental"] = times["fresh_fixed_all_F"] / times["incremental_all_F_and_T"]
        times["prefix_over_archived_full"] = times["prefix_full_planner"] / times["archived_full_planner"]
        by_count[count] = times
        print(count, {k: round(v, 3) for k, v in times.items()}, flush=True)
    report = {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "cpu": platform.processor(), "repeats_per_seed": REPEATS,
        "aggregation": "median of three per-input medians; ratios of these medians",
        "path": "archived order_steps, precomputed identically for both all-child methods",
        "aggregates_ms_and_ratios": by_count, "runs": results,
        "frozen_trace_full_planners": time_trace_planners(),
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
