"""Reproduce the exact small-instance comparisons. No GPU or new packages."""

from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from itertools import permutations

from time_solver import (
    EVENT_METHODS,
    HERE,
    METHODS,
    RETURN_METHODS,
    ReturnEvaluator,
    TimeEvaluator,
    page,
    solve_method,
    solve_time,
)
from timetable import feasible_retention, waiting_area
from benchmark import replay
from check_policy import random_case, slow_child
from oracle import oracle

CPU = HERE.parent / "redesign" / "cpu"
sys.path.insert(0, str(CPU))
from scheduling_variants import solve_marginal  # noqa: E402

RESULTS = HERE / "results"
ARCHIVE = HERE.parent / "kv-replay" / "kv_experiments"
STRESS = CPU / "results" / "synthetic" / "runs.csv"
SMALL = ARCHIVE / "results" / "e1.csv"
SEED = 20261211
KINDS = ("old", "fusion", "linear", "full")
SNAPSHOT_METHODS = (*METHODS, "Marginal", "EDD-Exact")


def snapshot(method, jobs, m, d):
    if method == "EDD-Exact":
        return page.fixed(jobs, m, sorted(range(len(jobs)), key=lambda i: jobs[i][2]), d)
    if method == "Marginal":
        return solve_marginal(jobs, m, d)
    return solve_method(method, jobs, m, d)


def write_rows(name, rows):
    path = RESULTS / name
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def fixtures():
    # The attachment did not supply its 180 inputs. Match the request counts
    # using the existing generator, without filtering on feasibility or cost.
    rng = random.Random(SEED)
    remaining = {5: 90, 6: 90}
    while any(remaining.values()):
        jobs, m, d = random_case(rng)
        n = len(jobs)
        if remaining.get(n):
            remaining[n] -= 1
            yield "random180", jobs, m, d, None
    with STRESS.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["policy"] == "Ours":
                yield "stress288", json.loads(r["jobs"]), int(r["capacity"]), int(r["delta"]), r
    with SMALL.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            yield "archive1000", json.loads(r["jobs"]), int(r["capacity"]), int(r["page_ms"]), r


def all_orders(dataset, jobs, m, d):
    """Exact completion cost conditional on every ordered prefix."""
    best: dict[tuple, int] = {}
    for order in permutations(range(len(jobs))):
        # Independent page search on tiny cases. On the larger ones enumerate
        # each possible K, reserving physical slots one page at a time.
        if dataset == "stress288":
            exact = oracle(jobs, m, order, d)
        else:
            exact = slow_child(jobs, m, d, order)[0]
        if page.fixed(jobs, m, order, d).cost != exact:
            raise AssertionError((jobs, order, exact))
        for length in range(len(order) + 1):
            key = order[:length]
            best[key] = min(exact, best.get(key, exact))
    return best


def audit_bounds(dataset, index, root, best, totals, actions):
    """Compare F(prefix)+V to the best full cost with this prefix, not global OPT."""

    def visit(state, prefix):
        if len(prefix) == len(state.jobs):
            if state.cost != best[prefix]:
                raise AssertionError("Incremental cost differs from complete reference")
            return
        limit = best[prefix] - state.cost
        bounds = {kind: state.lower_bound(kind) for kind in KINDS}
        if not 0 <= bounds["old"] <= bounds["fusion"] <= bounds["linear"] <= bounds["full"] <= limit:
            raise AssertionError((dataset, index, prefix, bounds, limit))
        depth = len(prefix)
        counter = totals[dataset, depth]
        counter["prefixes"] += 1
        counter["exact_residual_sum"] += limit
        for name, v in bounds.items():
            counter[name + "_tight"] += v == limit
            counter[name + "_sum_slack"] += limit - v
            counter[name + "_stronger_than_old"] += v > bounds["old"]
        counter["full_stronger_than_linear"] += bounds["full"] > bounds["linear"]
        if depth == 1:
            # The restricted second action may remove the true optimum.
            restricted = state.value("full", 1) - state.cost
            counter["restricted_overestimates"] += restricted > limit
            actions.append(
                dict(
                    dataset=dataset,
                    case=index,
                    first=prefix[0],
                    F=state.cost,
                    exact_remaining=limit,
                    **bounds,
                    restricted_one_more=restricted,
                )
            )
        for i, pending in enumerate(state._pending):
            if pending:
                visit(state.child(i), prefix + (i,))

    visit(root, ())


def best_event_order(state):
    """Search all nominations to completion, with no leaf approximation."""
    if not any(state._pending):
        return state.cost, (), 1
    leaves, choices = 0, []
    for i in state.nominations():
        cost, tail, count = best_event_order(state.child(i))
        leaves += count
        choices.append((cost, (i, *tail)))
    value, order = min(choices)
    return value, order, leaves


def event_ceiling(dataset, index, jobs, m, d, optimum, group):
    costs = {r["method"]: r["ordered_J"] for r in group}
    if costs["EDD-Exact"] == 0:
        # Preserve the same zero-cost exit as all evaluated event planners.
        value, order, leaves = 0, sorted(range(len(jobs)), key=lambda i: jobs[i][2]), 0
        expanded, extra_order, extra_leaves = value, order, leaves
    else:
        value, order, leaves = best_event_order(TimeEvaluator(jobs, m, d))
        expanded, extra_order, extra_leaves = best_event_order(ReturnEvaluator(jobs, m, d))
    assert page.fixed(jobs, m, order, d).cost == value
    assert page.fixed(jobs, m, extra_order, d).cost == expanded
    assert optimum <= expanded <= value <= min(costs[name] for name in EVENT_METHODS)
    assert expanded <= min(costs[name] for name in RETURN_METHODS)
    assert costs["Return-Guide"] <= min(costs["Return-2"], costs["EDD-Exact"])
    assert costs["Return-Roll"] <= costs["EDD-Exact"]
    return dict(
        dataset=dataset,
        case=index,
        OPT=optimum,
        best_event_J=value,
        event_leaves=leaves,
        order=json.dumps(order),
        best_return_J=expanded,
        return_leaves=extra_leaves,
        return_order=json.dumps(extra_order),
        ours_J=costs["Ours"],
        full2_J=costs["Full-2"],
        guide_J=costs["Return-Guide"],
        edd_J=costs["EDD-Exact"],
    )


def summarize(plans):
    groups: dict[tuple, list] = defaultdict(list)
    for r in plans:
        groups[r["dataset"], r["method"]].append(r)
    rows = []
    for metric in ("ordered_J", "immediate_J"):
        for (dataset, method), group in groups.items():
            baseline = groups[dataset, "Ours"]
            paired = [a[metric] - b[metric] for a, b in zip(group, baseline, strict=True)]
            edd = [
                a[metric] - b[metric] for a, b in zip(group, groups[dataset, "EDD-Exact"], strict=True)
            ]
            value = sum(r[metric] for r in group)
            optimum = sum(r["OPT"] for r in group)
            rows.append(
                dict(
                    dataset=dataset,
                    metric=metric,
                    method=method,
                    cases=len(group),
                    hits=sum(r[metric] == r["OPT"] for r in group),
                    sum_J=value,
                    sum_OPT=optimum,
                    gap=value - optimum,
                    wins=sum(x < 0 for x in paired),
                    ties=paired.count(0),
                    losses=sum(x > 0 for x in paired),
                    wins_vs_edd=sum(x < 0 for x in edd),
                    ties_vs_edd=edd.count(0),
                    losses_vs_edd=sum(x > 0 for x in edd),
                    changed_orders=sum(a["order"] != b["order"] for a, b in zip(group, baseline)),
                    worst_gap=max(r[metric] - r["OPT"] for r in group),
                )
            )
    return rows


def chain_checks():
    rows = []
    for a_count in (1, 3):
        for count in (4, 10, 20, 40, 100):
            jobs = (
                [(1, 0, 1, 6)] * a_count
                + [(1, 0, 2, 1)]
                + [(1, 0, 3 + a_count * 7 + 2 * j, 1) for j in range(count)]
            )
            optimum = 6 if a_count == 1 else 31
            if count == 4:
                assert oracle(jobs, 1) == optimum
            for method in SNAPSHOT_METHODS:
                p = snapshot(method, jobs, 1, 1)
                rows.append(
                    dict(
                        long_requests=a_count,
                        tail=count,
                        method=method,
                        first=p.order[0],
                        J=p.cost,
                        OPT=optimum,
                        gap=p.cost - optimum,
                    )
                )
                if a_count == 1 and method == "Ours":
                    assert p.cost == count + 3
                if method in ("Time-Linear", "Time-Full", "Linear-2", "Full-2"):
                    assert p.cost == (6 if a_count == 1 else 30 + count)
                if method in ("Return-Guide", "Return-Roll"):
                    assert p.cost == optimum
    write_rows("chains.csv", rows)

    depths = []
    for h in range(2, 9):
        k, hold = h + 1, h + 4
        w = 3 + k * (hold + 1)
        g = hold + (hold + 1) * k * (k - 1) // 2 + 2 * (k - 1)
        for count in (4, 20, 100):
            jobs = [(1, 0, 1, hold)] * k + [(1, 0, 2, 1)] + [(1, 0, w + 2 * j, 1) for j in range(count)]
            feasible = (0, k, *range(1, k), *range(k + 1, len(jobs)))
            assert page.fixed(jobs, 1, feasible).cost == g
            root = TimeEvaluator(jobs, 1)
            for kind in ("linear", "full"):
                scores = [root.child(i).value(kind, h - 1) for i in root.nominations()]
                p = solve_time(jobs, 1, kind=kind, depth=h)
                assert scores == [g, g - 1] and p.cost == g - 1 + count
                depths.append(
                    dict(
                        depth=h,
                        kind=kind,
                        long_requests=k,
                        hold=hold,
                        tail=count,
                        score_A=scores[0],
                        score_B=scores[1],
                        J=p.cost,
                        feasible_J=g,
                    )
                )
    write_rows("depth_witnesses.csv", depths)


def main():
    if not __debug__:
        raise RuntimeError("Validation requires assertions enabled")
    RESULTS.mkdir(exist_ok=True)
    totals: dict[tuple, Counter] = defaultdict(Counter)
    actions: list[dict] = []
    inputs, plans, ceilings = [], [], []
    counts: Counter[str] = Counter()
    for dataset, jobs, m, d, source in fixtures():
        index = counts[dataset]
        counts[dataset] += 1
        if dataset == "archive1000":
            optimum = int(source["optimal_ms"])
            assert oracle(jobs, m, delta=d) == optimum
        else:
            best = all_orders(dataset, jobs, m, d)
            optimum = best[()]
            if dataset == "stress288":
                assert optimum == int(source["OPT"]) == oracle(jobs, m, delta=d)
            audit_bounds(dataset, index, TimeEvaluator(jobs, m, d), best, totals, actions)
        inputs.append(
            dict(dataset=dataset, case=index, jobs=json.dumps(jobs), capacity=m, delta=d, OPT=optimum)
        )
        for method in SNAPSHOT_METHODS:
            p = snapshot(method, jobs, m, d)
            if method == "Ours":
                assert solve_time(jobs, m, d, kind="old") == p
            instant = replay(jobs, m, p.order, p.keep, d)
            assert optimum <= instant <= p.cost
            assert p.K in feasible_retention(jobs, m, p.starts, d)
            assert waiting_area(jobs, p.starts) == p.cost
            if method == "Ours" and dataset == "stress288":
                assert instant == int(source["J"]) and list(p.order) == json.loads(source["order"])
            plans.append(
                dict(
                    dataset=dataset,
                    case=index,
                    method=method,
                    order=json.dumps(p.order),
                    keep=json.dumps(p.keep),
                    ordered_J=p.cost,
                    immediate_J=instant,
                    OPT=optimum,
                )
            )
        group = plans[-len(SNAPSHOT_METHODS) :]
        ceilings.append(event_ceiling(dataset, index, jobs, m, d, optimum, group))
        if counts[dataset] % 100 == 0:
            print(dataset, counts[dataset], flush=True)
    assert counts == {"random180": 180, "stress288": 288, "archive1000": 1000}
    assert totals["random180", 1]["prefixes"] == 990
    write_rows("instances.csv", inputs)
    write_rows("plans.csv", plans)
    write_rows("event_ceiling.csv", ceilings)
    write_rows("snapshot_summary.csv", summarize(plans))
    write_rows("first_actions.csv", actions)
    write_rows(
        "bounds.csv",
        [
            dict(dataset=name, depth=depth, **t)
            | {"restricted_overestimates": t.get("restricted_overestimates", "")}
            for (name, depth), t in sorted(totals.items())
        ],
    )
    chain_checks()
    paths = [HERE / file for file in ("evaluate.py", "time_solver.py", "timetable.py")]
    paths += [HERE.parent / "prefix-study" / file for file in ("prefix_solver.py", "check_policy.py")]
    paths += [ARCHIVE / file for file in ("page.py", "benchmark.py", "oracle.py")]
    paths += [STRESS, SMALL, CPU / "scheduling_variants.py"]
    manifest = dict(
        cases=counts,
        seed=SEED,
        python=sys.version.split()[0],
        leaf_bounds_checked=sum(t["prefixes"] for t in totals.values()),
        plans=len(plans),
        generator="check_policy.random_case, first 90 each for n=5 and n=6",
        sha256={
            p.relative_to(HERE.parent).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths
        },
    )
    (RESULTS / "snapshot_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print("Checked", counts, "and", manifest["leaf_bounds_checked"], "prefixes.")


if __name__ == "__main__":
    main()
