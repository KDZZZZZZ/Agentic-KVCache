"""T1. Independent page search and CP-SAT checks, with separate status counts."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from functools import cache
from itertools import permutations
import json
from pathlib import Path
import random
import subprocess
import sys

from grid import HERE, STUDY
from check_oracle import Case, all_cases, nonnested, page_oracle, ten_slot
from prefix_solver import PrefixEvaluator, page, solve_with_prefixes
from validation import test as archived_random_validation
from cp_reference import model_optimum
import ortools


def json_number(x):
    if isinstance(x, Fraction):
        return x.numerator if x.denominator == 1 else str(x)
    raise TypeError(type(x))


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=json_number, allow_nan=False) + "\n", encoding="utf-8")


def small_pool():
    cases = list(all_cases())
    cases.append(("nonnested_example", nonnested()[0]))
    return cases


def suffix_certificates(cases):
    """Enumerate the best full extension of every prefix via physical page search."""
    totals = Counter()
    strata = defaultdict(Counter)
    for group, case in cases:
        jobs, cap, dt = case.jobs, case.capacity, case.delta
        ids = tuple(range(len(jobs)))
        idx = page._indices(jobs, dt)

        @cache
        def cost(prefix):
            return page_oracle(case.ordered(prefix)).cost if prefix else 0

        @cache
        def best_full(prefix):
            if len(prefix) == len(ids):
                return cost(prefix)
            return min(best_full((*prefix, i)) for i in ids if i not in prefix)

        for length in range(len(ids) + 1):
            for prefix in permutations(ids, length):
                future = best_full(prefix) - cost(prefix)
                state = PrefixEvaluator(jobs, cap, dt)
                for i in prefix:
                    state.commit(i)
                pending = [i not in prefix for i in ids]
                ends = sum(jobs[i][2] for i in ids if pending[i])
                optimistic = state._optimistic_state()
                single = sum(row[1] for row in page._candidates(jobs, pending, idx[1], cap, dt, optimistic)) - ends
                ranked = page._batch_bound(jobs, pending, cap, dt, optimistic, idx) - ends
                assert 0 <= single <= future and 0 <= ranked <= future, (case, prefix, single, ranked, future)
                counts = Counter(prefixes=1, individual_valid=1, rank_valid=1,
                                 max_tight=int(max(single, ranked) == future), positive_value=int(future > 0),
                                 max_tight_at_positive_value=int(future > 0 and max(single, ranked) == future),
                                 empty_suffix=int(length == len(ids)))
                if length < len(ids):
                    costs = state.evaluate()
                    rhs = min(child.cost - state.cost + best_full((*prefix, i)) - cost((*prefix, i))
                              for i, child in costs.items())
                    assert rhs == future, (case, prefix, rhs, future)
                    counts["nonterminal_bellman_matches"] = 1
                totals.update(counts)
                strata[group].update(counts)
    return {"counts": totals, "strata": strata}


def cp_sample(cases):
    groups = defaultdict(list)
    for name, case in cases:
        groups[name].append(case)
    # Deterministic selection across the full finite-grid order, plus rational
    # and resource-boundary cases. Report group sizes and all selected inputs.
    for group, step in (("finite_grid", 17), ("seeded_rational", 4),
                        ("crossing_family", 1), ("deadlocked_virtual_track", 1),
                        ("nonnested_example", 1)):
        for i in range(0, len(groups[group]), step):
            yield f"{group}_{i}", groups[group][i], "structural"
    yield "ten_slot", ten_slot()[0], "example"
    rng = random.Random(120914)
    for count in (6, 8, 10):
        jobs = tuple((1 + int(i % 3 == 1), int(i % 3 == 0), rng.randrange(5, 32),
                      rng.randrange(0, 6)) for i in range(count))
        yield f"larger_{count}", Case(jobs, max(4, sum(j[1] for j in jobs)), 3), "larger"


def check_with_cp(cases, out, limit):
    stats, purpose_counts, domain_counts = Counter(), defaultdict(Counter), Counter()
    pareto = Counter()
    cp_marginals = 0
    inputs, gaps, failures, rows = {}, [], [], []

    def ask(case_id, label, case, expected, kwargs):
        actual = model_optimum(case.jobs, case.capacity, case.delta, limit=limit, **kwargs)
        status = actual["status"]
        stats[status] += 1
        purpose_counts[label][status] += 1
        row = dict(case=case_id, purpose=label, kwargs=kwargs, expected=expected, **actual)
        rows.append(row)
        objective = None
        if status == "OPTIMAL":
            objective = Fraction(actual["objective_ticks"], actual["scale"])
            if expected == "infeasible" or isinstance(expected, (int, Fraction)) and objective != expected:
                failures.append(row)
        elif status == "INFEASIBLE" and expected != "infeasible":
            failures.append(row)
        elif status == "MODEL_INVALID":
            failures.append(row)
        return status, objective

    for case_id, case, family in cp_sample(cases):
        domain_counts[family] += 1
        jobs, cap, dt = case.jobs, case.capacity, case.delta
        inputs[case_id] = dict(jobs=jobs, capacity=cap, delta=dt)
        ids = tuple(range(len(jobs)))
        fixed = page.fixed(jobs, cap, ids, dt)
        state = PrefixEvaluator(jobs, cap, dt)
        if family == "structural":
            # All alternatives at every position along one fixed order.
            parent_cp_cost = 0
            for depth, chosen in enumerate(ids):
                next_parent_cp_cost = None
                for i, child in state.evaluate().items():
                    order = (*ids[:depth], i)
                    sub = case.ordered(order)
                    local = tuple(range(len(order)))
                    kw = {"order": local}
                    for metric, expected in (("F", child.cost), ("T", child.earliest)):
                        params = dict(kw, component=len(local)-1) if metric == "T" else kw
                        start_row = len(rows)
                        status, objective = ask(case_id, f"child_{metric}", sub, expected, params)
                        rows[start_row]["original_indices"] = order
                        if metric == "F" and status == "OPTIMAL":
                            if parent_cp_cost is not None:
                                delta_cp = objective - parent_cp_cost
                                rows[start_row]["marginal_from_two_cp_optima"] = delta_cp
                                assert delta_cp == child.cost - state.cost
                                cp_marginals += 1
                            if i == chosen:
                                next_parent_cp_cost = objective
                state.commit(chosen)
                parent_cp_cost = next_parent_cp_cost

            points = {}
            complete = True
            for total in range(sum(j[1] for j in jobs) + 1):
                plan = page._at_k(jobs, cap, ids, dt, total, fixed.L, fixed.U)
                kw = dict(order=ids, kept_total=total)
                status, _ = ask(case_id, "at_K_sum", case, plan.cost if plan else "infeasible", kw)
                if plan is None:
                    complete &= status == "INFEASIBLE"
                    continue
                complete &= status == "OPTIMAL"
                # Unrestricted physical allocations for each coordinate.
                # A CP solution with every start at/before those minima proves
                # the whole vector is attainable with the single-cutoff keep.
                coords = []
                for i in ids:
                    st, value = ask(case_id, "at_K_component", case, plan.starts[i], dict(kw, component=i))
                    complete &= st == "OPTIMAL"
                    coords.append(value)
                st, _ = ask(case_id, "cutoff_joint_witness", case, plan.cost,
                            dict(order=ids, keep=plan.keep, latest=plan.starts))
                complete &= st == "OPTIMAL"
                points[total] = tuple(coords)
            if complete:
                vectors = set(points.values())
                frontier = {v for v in vectors if not any(u != v and all(x <= y for x, y in zip(u, v))
                                                         for u in vectors)}
                endpoint_totals = (fixed.U,) if fixed.L <= fixed.U else (fixed.U, fixed.L)
                assert frontier <= {points[k] for k in endpoint_totals if k in points}
                pareto["fully_certified_cases"] += 1
                pareto[f"frontier_size_{len(frontier)}"] += 1
            else:
                pareto["incomplete_cases"] += 1
        else:
            ask(case_id, "fixed_sum", case, fixed.cost, dict(order=ids))
            t_ref = page_oracle(case).earliest if family == "example" else None
            if t_ref is not None:
                ask(case_id, "example_last", case, t_ref, dict(order=ids, component=ids[-1]))

        if family == "structural":
            scaled_jobs, scaled_delta, scale = case.ticks()
            from oracle import oracle
            free_ref = Fraction(oracle(scaled_jobs, cap, delta=scaled_delta), scale)
        else:
            free_ref = None
        st, opt = ask(case_id, "free_order", case, free_ref, {})
        if st == "OPTIMAL":
            edd = page.fixed(jobs, cap, sorted(ids, key=lambda i: jobs[i][2]), dt)
            ours = solve_with_prefixes(jobs, cap, dt)
            actual = page.replay(jobs, cap, ours.order, ours.keep, dt)[0]
            assert (edd.cost == 0) == (opt == 0) and opt <= actual
            gaps.append(dict(case=case_id, oracle=opt, edd_certificate=edd.cost, ours_replay=actual))
    with (out / "t1_cp_queries.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, default=json_number, allow_nan=False) + "\n")
    expected_optima = [r for r in rows if r["status"] == "OPTIMAL" and r["expected"] is not None]
    report = dict(ortools=ortools.__version__, workers_per_solve=1, max_seconds_per_query=limit,
                  sample_family_counts=domain_counts, inputs=inputs, statuses=stats, by_query=purpose_counts,
                  pareto=pareto, marginals_from_two_optimal_prefix_values=cp_marginals,
                  free_order_optimal_comparisons=gaps,
                  optimal_with_expected_objective=len(expected_optima),
                  matched_expected_objective=sum(r["expected"] != "infeasible" and
                      Fraction(r["objective_ticks"], r["scale"]) == r["expected"] for r in expected_optima),
                  standalone_optima=sum(r["status"] == "OPTIMAL" and r["expected"] is None for r in rows),
                  objective_or_status_mismatches=len(failures))
    if failures:
        report["first_failure"] = failures[0]
    write_json(out / "t1_cp.json", report)
    if failures:
        raise AssertionError(f"{len(failures)} CP discrepancies, see {out/'t1_cp.json'}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--cp-limit", type=float, default=4.0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-B", str(STUDY / "check_oracle.py"), "--output",
                    str((args.out / "t1_prefix_tree.json").resolve())], check=True, stdout=subprocess.DEVNULL)
    cases = small_pool()
    write_json(args.out / "t1_suffix.json", suffix_certificates(cases))
    report = check_with_cp(cases, args.out, args.cp_limit)
    print("CP-SAT:", dict(report["statuses"]), "Pareto:", dict(report["pareto"]), flush=True)
    archive = archived_random_validation(N=5000, seed=461338)
    write_json(args.out / "t1_random5000.json", archive)
    print("Random fixed/free checks:", archive["random_fixed_orders_matching_oracle"], flush=True)


if __name__ == "__main__":
    main()
