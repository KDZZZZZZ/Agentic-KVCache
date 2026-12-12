"""Exact snapshot comparisons, including a separate five-seed evaluation sample."""

import csv
import hashlib
import json
import random
from itertools import permutations

from search import METHODS, ROOT, ReturnEvaluator, page, solve
from benchmark import replay
from check_policy import random_case, slow_child
from timetable import feasible_retention, waiting_area

SEEDS = tuple(range(20261212, 20261217))
CONTROLS = ("Ours", "Full-2", "Return-2", "Return-Guide")
OUT = ROOT / "results"
ORIGINAL = ROOT.parent / "results"


def read(path):
    with path.open(newline="", encoding="utf8") as file:
        return list(csv.DictReader(file))


def write(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def inputs():
    seen = set()
    for row in read(ORIGINAL / "instances.csv"):
        jobs = tuple(map(tuple, json.loads(row["jobs"])))
        m, d = int(row["capacity"]), int(row["delta"])
        seen.add((tuple(sorted(jobs)), m, d))
        yield row["dataset"], int(row["case"]), "", jobs, m, d, int(row["OPT"])
    for batch, seed in enumerate(SEEDS):
        rng = random.Random(seed)
        left = {5: 90, 6: 90}
        while any(left.values()):
            raw, m, d = random_case(rng)
            jobs = tuple(raw)
            key = (tuple(sorted(jobs)), m, d)
            if left.get(len(jobs), 0) == 0 or key in seen:
                continue
            seen.add(key)
            index = (batch + 1) * 180 - sum(left.values())
            left[len(jobs)] -= 1
            opt = min(slow_child(jobs, m, d, p)[0] for p in permutations(range(len(jobs))))
            yield "fresh900", index, seed, jobs, m, d, opt


def first_miss(jobs, m, d, order, opt):
    """At the first prefix that loses global optimality, did any proposal preserve it?"""
    valid = [p for p in permutations(order) if page.fixed(jobs, m, p, d).cost == opt]
    assert valid
    state = ReturnEvaluator(jobs, m, d)
    for k, i in enumerate(order):
        possible = {p[k] for p in valid}
        if i not in possible:
            proposed = state.nominations()
            return dict(
                position=k,
                chosen=i,
                optimal_next=json.dumps(sorted(possible)),
                nominations=json.dumps(proposed),
                excluded=int(possible.isdisjoint(proposed)),
                hot_available=int(any(jobs[j][1] for j in possible)),
            )
        valid = [p for p in valid if p[k] == i]
        state.commit(i)
    raise AssertionError("Unexpected optimal order")


def summarize(plans):
    rows = []
    for dataset in dict.fromkeys(p["dataset"] for p in plans):
        group = [p for p in plans if p["dataset"] == dataset]
        for metric in ("ordered_J", "immediate_J"):
            base = {p["case"]: p[metric] for p in group if p["method"] == "Return-2"}
            for method in CONTROLS + METHODS:
                selected = [p for p in group if p["method"] == method]
                diff = [p[metric] - base[p["case"]] for p in selected]
                rows.append(
                    dict(
                        dataset=dataset,
                        method=method,
                        metric=metric,
                        cases=len(selected),
                        hits=sum(p[metric] == p["OPT"] for p in selected),
                        sum_J=sum(p[metric] for p in selected),
                        sum_OPT=sum(p["OPT"] for p in selected),
                        gap=sum(p[metric] - p["OPT"] for p in selected),
                        wins=sum(x < 0 for x in diff),
                        ties=diff.count(0),
                        losses=sum(x > 0 for x in diff),
                    )
                )
    return rows


def main():
    if not __debug__:
        raise RuntimeError("Keep assertions enabled for validation")
    OUT.mkdir(exist_ok=True)
    prior = {
        (r["dataset"], int(r["case"]), r["method"]): r
        for r in read(ORIGINAL / "plans.csv")
        if r["method"] in CONTROLS
    }
    plans, misses, fresh = [], [], []
    for dataset, index, seed, jobs, m, d, opt in inputs():
        if seed:
            fresh.append(
                dict(case=index, seed=seed, jobs=json.dumps(jobs), capacity=m, delta=d, OPT=opt)
            )
        costs = {}
        for method in CONTROLS + METHODS:
            p = solve(method, jobs, m, d)
            instant = replay(jobs, m, p.order, p.keep, d)
            assert opt <= instant <= p.cost
            assert p.K in feasible_retention(jobs, m, p.starts, d)
            assert waiting_area(jobs, p.starts) == p.cost
            costs[method] = p.cost
            if not seed and method in CONTROLS:
                ref = prior.pop((dataset, index, method))
                assert int(ref["ordered_J"]) == p.cost and int(ref["immediate_J"]) == instant
                assert list(p.order) == json.loads(ref["order"]) and list(p.keep) == json.loads(
                    ref["keep"]
                )
            if not seed and method == "Return-2" and p.cost > opt:
                misses.append(
                    dict(
                        dataset=dataset,
                        case=index,
                        gap=p.cost - opt,
                        **first_miss(jobs, m, d, p.order, opt),
                    )
                )
            plans.append(
                dict(
                    dataset=dataset,
                    case=index,
                    seed=seed,
                    method=method,
                    order=json.dumps(p.order),
                    keep=json.dumps(p.keep),
                    ordered_J=p.cost,
                    immediate_J=instant,
                    OPT=opt,
                )
            )
        for child, parent in (
            ("Return-W3", "Head-W3"),
            ("Head-W3", "Return-2"),
            ("Full-W3", "Full-2"),
            ("HotBeam-W3", "HotBeam-2"),
        ):
            assert costs[child] <= costs[parent]
        if seed and index % 180 == 179:
            print(seed, "verified", flush=True)
    assert not prior and len(misses) == 75 and len(fresh) == 900
    write("first_misses.csv", misses)
    write("fresh.csv", fresh)
    write("plans.csv", plans)
    write("snapshot_summary.csv", summarize(plans))
    paths = [
        ROOT / "search.py",
        ROOT / "snapshots.py",
        ROOT.parent / "time_solver.py",
        ROOT.parent / "timetable.py",
        ORIGINAL / "plans.csv",
        ORIGINAL / "instances.csv",
        ROOT.parents[1] / "prefix-study" / "check_policy.py",
        ROOT.parents[1] / "prefix-study" / "prefix_solver.py",
        ROOT.parents[1] / "kv-replay" / "kv_experiments" / "benchmark.py",
        ROOT.parents[1] / "kv-replay" / "kv_experiments" / "page.py",
    ]
    manifest = dict(
        seeds=SEEDS,
        plans=len(plans),
        comparator="Return-2",
        sha256={
            p.relative_to(ROOT.parents[1]).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths
        },
    )
    (OUT / "snapshot_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")
    print("Verified", len(plans), "plans.")


if __name__ == "__main__":
    main()
