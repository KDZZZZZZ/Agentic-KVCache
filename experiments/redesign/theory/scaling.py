"""T2. Matched solver work, single-round and complete-path evaluation, and planning."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from itertools import product
import json
from math import inf, prod
from pathlib import Path
import platform
import random
from statistics import median
import sys
from time import perf_counter_ns, process_time_ns
import tracemalloc
from unittest.mock import patch

from grid import HERE
import prefix_solver
from prefix_solver import PrefixEvaluator, exact_order, page, solve_with_prefixes

SEEDS = (2851, 5843, 8597)
COUNTS = (8, 16, 32, 64, 128, 256, 512, 1024)
PAGE_COUNTS = (16, 64, 256, 1024, 4096)
VECTOR_BUDGET = 40_000  # enumeration count, set before timing
K_WORK_BUDGET = 1_000_000  # number of K times number of jobs
FRESH_PATH_MAX_N = 128


def workload(n, pages, seed, *, small=False):
    rng = random.Random(seed + 271 * n)
    jobs = []
    dt = 3
    for _ in range(n):
        fraction = rng.randrange(1, 32)
        r = min(3, fraction % 4) if small else pages * fraction // 128
        w = pages * dt * rng.randrange(n * 50 + 1) // 100
        u = pages * dt * rng.randrange(151) // 100
        jobs.append((pages, r, w, u))
    capacity = max(pages, sum(j[1] for j in jobs) + pages // 2)
    return jobs, capacity, dt


def at_vector(jobs, capacity, delta, keep):
    """Earliest fixed-order plan for arbitrary fixed initial keep (input order).

    Reassigning any given read intervals to missing pages in use order preserves
    both the cumulative count and the releases at the original target starts.
    Here the cumulative kept vector remains arbitrary throughout enumeration.
    """
    total = sum(keep)
    slots = page._Slots(capacity, delta)
    work = last = cost = 0
    for k, (n, _, w, u) in zip(keep, jobs):
        work += n - k
        last = max(last, w, work * delta, slots.by_rank(total + work))
        if last == inf:
            return inf
        cost += last - w
        slots.add(last + u, n)
    return cost


def all_vectors(jobs, cap, dt):
    return min(at_vector(jobs, cap, dt, vec) for vec in product(*(range(j[1] + 1) for j in jobs)))


def all_k(jobs, cap, dt):
    ids = tuple(range(len(jobs)))
    best = inf
    for k in range(sum(j[1] for j in jobs) + 1):
        plan = page._at_k(jobs, cap, ids, dt, k, 0, 0)
        if plan is not None:
            best = min(best, plan.cost)
    return best


def fresh_child(jobs, cap, dt):
    ids = tuple(range(len(jobs)))
    plan = page.fixed(jobs, cap, ids, dt)
    earliest = plan.starts[-1]
    if plan.L > plan.U:
        # fixed returns the optimum sum at one endpoint. Check the *other*
        # endpoint as well for the separate minimum last start.
        other = plan.L if plan.K == plan.U else plan.U
        alt = page._at_k(jobs, cap, ids, dt, other, plan.L, plan.U)
        if alt is not None:
            earliest = min(earliest, alt.starts[-1])
    return plan.cost, earliest


def fresh_row(jobs, cap, dt, prefix, remaining):
    base = [jobs[j] for j in prefix]
    return {j: fresh_child([*base, jobs[j]], cap, dt) for j in remaining}


def batch_row(state):
    return {i: (child.cost, child.earliest) for i, child in state.evaluate().items()}


def path_rows(jobs, cap, dt, path, *, batch):
    prefix = []
    remaining = dict.fromkeys(range(len(jobs)))
    state = PrefixEvaluator(jobs, cap, dt) if batch else None
    for selected in path:
        if batch:
            yield batch_row(state)
            state.commit(selected)
        else:
            yield fresh_row(jobs, cap, dt, prefix, remaining)
            prefix.append(selected)
            del remaining[selected]


def checksum_rows(rows):
    total_f = total_t = 0
    for row in rows:
        for f, t in row.values():
            total_f += f
            total_t += t
    return total_f, total_t


def query_counts(op):
    """Instrument an extra, untimed run on seed 2851. Each field has its own unit."""
    counts = Counter()
    with ExitStack() as stack:
        def counted(target, name, key):
            original = getattr(target, name)
            def wrapper(*args, **kwargs):
                counts[key] += 1
                return original(*args, **kwargs)
            stack.enter_context(patch.object(target, name, wrapper))

        for method in ("by_rank", "by_time"):
            counted(page._Slots, method, f"heap_{method}_calls")
        counted(page, "_at_k", "fixed_K_evaluations")
        counted(page, "fixed", "fixed_order_solves")
        counted(prefix_solver._RankScan, "at", "grouped_rank_queries")
        counted(prefix_solver, "_last_rank_by_time", "grouped_time_queries")
        real_evaluate = PrefixEvaluator.evaluate
        def counted_evaluate(state):
            row = real_evaluate(state)
            counts["batch_candidate_extensions"] += len(row)
            counts["max_releases_in_one_prefix_state"] = max(
                counts["max_releases_in_one_prefix_state"],
                len(state._optimistic.releases) + sum(len(t.releases) for t in state._tracks if t is not None))
            return row
        stack.enter_context(patch.object(PrefixEvaluator, "evaluate", counted_evaluate))
        real_candidates = page._candidates
        def counted_optimistic(*args):
            for r in real_candidates(*args):
                counts["optimistic_rank_queries"] += 1
                yield r
        stack.enter_context(patch.object(page, "_candidates", counted_optimistic))
        real_bound = page._batch_bound
        def counted_bound(jobs, pending, *args):
            counts["suffix_rank_queries"] += sum(pending)
            return real_bound(jobs, pending, *args)
        stack.enter_context(patch.object(page, "_batch_bound", counted_bound))
        op()
    return dict(counts)


def peak_python_bytes(op):
    tracemalloc.start()
    try:
        op()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def measure(panel, n, p, seed, repetitions):
    jobs, cap, dt = workload(n, p, seed, small=panel == "small_vector_control")
    ids = tuple(range(n))
    vectors = prod(j[1] + 1 for j in jobs)
    totals = 1 + sum(j[1] for j in jobs)
    fixed = page.fixed(jobs, cap, ids, dt)
    path = exact_order(jobs, cap, dt)
    stage = n // 2
    state = PrefixEvaluator(jobs, cap, dt)
    for i in path[:stage]:
        state.commit(i)
    middle_prefix = set(path[:stage])
    remaining = tuple(i for i in ids if i not in middle_prefix)
    def fresh_middle():
        return fresh_row(jobs, cap, dt, path[:stage], remaining)
    def batch_middle():
        return batch_row(state)

    assert fresh_middle() == batch_middle()
    ops = {}
    skips = {}
    if vectors <= VECTOR_BUDGET:
        ops["all_keep_vectors"] = lambda: all_vectors(jobs, cap, dt)
    else:
        skips["all_keep_vectors"] = "retention product exceeds predeclared enumeration budget"
    if totals * n <= K_WORK_BUDGET:
        ops["all_K"] = lambda: all_k(jobs, cap, dt)
    else:
        skips["all_K"] = "K count times N exceeds predeclared enumeration budget"
    ops["endpoints"] = lambda: page.fixed(jobs, cap, ids, dt).cost
    ops["fresh_round_FT"] = lambda: checksum_rows((fresh_middle(),))
    ops["batch_round_FT"] = lambda: checksum_rows((batch_middle(),))
    check_pairs = 0
    if n <= FRESH_PATH_MAX_N:
        for a, b in zip(path_rows(jobs, cap, dt, path, batch=False),
                        path_rows(jobs, cap, dt, path, batch=True), strict=True):
            assert a == b
            check_pairs += len(a)
        ops["fresh_path_FT"] = lambda: checksum_rows(path_rows(jobs, cap, dt, path, batch=False))
    else:
        skips["fresh_path_FT"] = "full cubic reference above predeclared N limit"
    ops["batch_path_FT"] = lambda: checksum_rows(path_rows(jobs, cap, dt, path, batch=True))
    ops["archived_complete"] = lambda: page.solve(jobs, cap, dt).cost
    ops["final_complete"] = lambda: solve_with_prefixes(jobs, cap, dt).cost
    warm = {key: op() for key, op in ops.items()}
    for key in ("all_keep_vectors", "all_K", "endpoints"):
        if key in warm:
            assert warm[key] == fixed.cost
    assert warm["batch_round_FT"] == warm["fresh_round_FT"]
    if "fresh_path_FT" in warm:
        assert warm["batch_path_FT"] == warm["fresh_path_FT"]
    names = list(ops)
    samples = defaultdict(list)
    for rep in range(repetitions):
        offset = (rep + SEEDS.index(seed)) % len(names)
        for key in names[offset:] + names[:offset]:
            wall = perf_counter_ns()
            cpu = process_time_ns()
            value = ops[key]()
            cpu_ms = (process_time_ns() - cpu) / 1e6
            wall_ms = (perf_counter_ns() - wall) / 1e6
            assert value == warm[key]
            samples[key].append(dict(wall_ms=wall_ms, cpu_ms=cpu_ms))
    operations = {key: query_counts(op) for key, op in ops.items()} if seed == SEEDS[0] else {}
    if "all_keep_vectors" in operations:
        operations["all_keep_vectors"]["retention_vectors_evaluated"] = vectors
    if "endpoints" in operations:
        operations["endpoints"]["candidate_retention_totals"] = 1 + int(fixed.L > fixed.U)
    peak = {}
    if seed == SEEDS[0]:
        def build_middle_and_evaluate():
            probe = PrefixEvaluator(jobs, cap, dt)
            for i in path[:stage]:
                probe.commit(i)
            return probe.evaluate()
        peak = {"fixed_order_solver": peak_python_bytes(ops["endpoints"]),
                "build_middle_prefix_and_one_batch": peak_python_bytes(build_middle_and_evaluate)}
    zero = page.fixed(jobs, cap, sorted(ids, key=lambda i: jobs[i][2]), dt).cost == 0
    return dict(panel=panel, n=n, pages=p, seed=seed, capacity=cap, delta=dt, zero_shortcut=zero,
                possible_keep_vectors=str(vectors), possible_K=totals, L=fixed.L, U=fixed.U,
                all_child_path_values_compared=check_pairs, middle_candidate_values_compared=len(remaining),
                selected_order=path, objectives_or_checksums=warm, repetitions=repetitions,
                skipped=skips, timings=samples, untimed_operation_counts=operations,
                separate_tracemalloc_peak_bytes=peak)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    panels = ([("small_vector_control", n, 16) for n in (3, 5, 8)] +
              [("fixed_N", 32, p) for p in PAGE_COUNTS] +
              [("fixed_pages", n, 64) for n in COUNTS])
    summary = []
    raw_output = args.out / "t2_scaling.jsonl"
    temporary = raw_output.with_suffix(".jsonl.partial")
    with temporary.open("w", encoding="utf-8") as stream:
        for panel, n, p in panels:
            rows = []
            for seed in SEEDS:
                row = measure(panel, n, p, seed, 3 if n <= 128 else 1)
                rows.append(row)
                stream.write(json.dumps(row) + "\n")
                stream.flush()
            measured = set.intersection(*(set(r["timings"]) for r in rows))
            groups = {k: median(median(v["wall_ms"] for v in r["timings"][k]) for r in rows)
                      for k in sorted(measured)}
            summary.append(dict(panel=panel, n=n, pages=p, wall_ms=groups,
                                zero_shortcuts=sum(r["zero_shortcut"] for r in rows)))
            print(panel, n, p, {k: round(v, 3) for k, v in groups.items()}, flush=True)
    temporary.replace(raw_output)
    obj = dict(python=sys.version, platform=platform.platform(), processor=platform.processor(), seeds=SEEDS,
               retention_vector_budget=VECTOR_BUDGET, all_K_budget_in_request_steps=K_WORK_BUDGET,
               fresh_path_max_n=FRESH_PATH_MAX_N, metric="median of three per-input wall-time medians, ms",
               warmup="one untimed complete call per method and input after equality checks",
               repetitions="3 per input for N<=128, 1 per input for larger N; method order rotated",
               rows=summary)
    (args.out / "t2_scaling.json").write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
