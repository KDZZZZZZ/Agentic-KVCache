"""Replay decisions from the archived two-event experiment on a common model.

Example: python benchmark.py old.json -o comparison.json
The event and portfolio methods keep their original decisions. All three
plans use the same single-page reservation and immediate-use replay below.
Costs are exact rational strings in each problem's original time units.
"""
import argparse
import hashlib
import json
from fractions import Fraction
from heapq import heapify, heappop, heappush
from itertools import permutations
from math import lcm
from pathlib import Path


def normalize(problem):
    """Convert every time in one instance to common integer ticks."""
    raw = problem["jobs"]
    times = [Fraction(problem["page_read_time"])]
    for j in raw:
        times.extend((Fraction(j["need_time"]), Fraction(j["use_time"])))
    scale = lcm(*(x.denominator for x in times))
    ticks = [int(scale * x) for x in times]
    jobs = [(j["pages"], j["resident_pages"], ticks[2*i+1], ticks[2*i+2])
            for i, j in enumerate(raw)]
    return jobs, problem["capacity_pages"], ticks[0], scale


def replay(jobs, M, order, keep, delta=1):
    """ASAP total waiting ticks via independent, page-by-page simulation.

    The order may name all requests or just the ones with missing pages.
    A job already complete in cache consumes at its tool return time.
    A released slot is reusable immediately, including at coincident events.
    """
    if len(keep) != len(jobs) or len(order) != len(set(order)):
        raise ValueError("invalid plan dimensions or duplicate reads")
    if any(not (0 <= k <= j[1]) for k, j in zip(keep, jobs)):
        raise ValueError("invalid retention")
    missing = {i for i, (n, *_) in enumerate(jobs) if n > keep[i]}
    if not missing <= set(order) <= set(range(len(jobs))):
        raise ValueError("invalid reads or missing job")
    free = M - sum(keep)
    if free < 0:
        raise ValueError("cache over capacity")
    releases = [(w + u, n) for i, (n, _, w, u) in enumerate(jobs)
                if i not in missing]
    heapify(releases)
    now = cost = 0
    for i in order:
        if i not in missing:
            continue
        n, _, w, u = jobs[i]
        for _ in range(n - keep[i]):
            if not free:
                if not releases:
                    raise ValueError("cache deadlock")
                now = max(now, releases[0][0])
            while releases and releases[0][0] <= now:
                free += heappop(releases)[1]
            free -= 1
            now += delta
        start = max(now, w)
        cost += start - w
        heappush(releases, (start + u, n))
    return cost


def one(record, exact, solver):
    p = record["problem"]
    jobs, M, delta, scale = normalize(p)
    ids = [x["id"] for x in p["jobs"]]
    index = {name: i for i, name in enumerate(ids)}
    result = {"id": record["id"], "n": len(jobs)}
    for source, key in (("event", "event"), ("old", "portfolio")):
        old = record[source]
        order = tuple(index[name] for name in old["order"])
        keep = tuple(old["keep"][name] for name in ids)
        result[key] = Fraction(replay(jobs, M, order, keep, delta), scale)

    plan = solver.solve(jobs, M, delta=delta)
    ticks = replay(jobs, M, plan.order, plan.keep, delta)
    if ticks > plan.cost:
        raise AssertionError((record["id"], "replay exceeds ordered cost"))
    if solver.replay(jobs, M, plan.order, plan.keep, delta=delta)[0] != ticks:
        raise AssertionError((record["id"], "inconsistent replay"))
    result.update(new=Fraction(ticks, scale), ordered=Fraction(plan.cost, scale),
                  lower=Fraction(solver.lower_bound(jobs,M,delta),scale),
                  keep=plan.keep, order=plan.order)
    if exact:
        opt = min(solver.fixed(jobs, M, pi, delta=delta).cost
                  for pi in permutations(range(len(jobs))))
        result["optimum"] = Fraction(opt, scale)
        if result["optimum"] > min(result[k] for k in ("event", "portfolio", "new")):
            raise AssertionError((record["id"], "plan beats computed optimum"))
    assert result["lower"] <= min(result[k] for k in ("event","portfolio","new"))
    assert result["lower"] <= result.get("optimum",result["new"])
    return result


def summarize(rows):
    totals = {k: sum(r[k] for r in rows)
              for k in ("event", "portfolio", "new", "ordered","lower")}
    out = {"count": len(rows), "totals": totals,
           "replay_improved": sum(r["new"] < r["ordered"] for r in rows)}
    for baseline in ("event", "portfolio"):
        diffs = [r["new"] - r[baseline] for r in rows]
        out["vs_" + baseline] = {
            "better_tie_worse": [sum(x < 0 for x in diffs), diffs.count(0),
                                 sum(x > 0 for x in diffs)],
            "cost_change_percent": (100 * float(sum(diffs) / totals[baseline])
                                    if totals[baseline] else None)}
    if rows and all("optimum" in r for r in rows):
        totals["optimum"] = sum(r["optimum"] for r in rows)
        out["zero_optimum_count"] = sum(r["optimum"] == 0 for r in rows)
        for metric, predicate in (
                ("optimum_hits", lambda x, opt: x == opt),
                ("zero_optimum_misses", lambda x, opt: opt == 0 and x > 0)):
            out[metric] = {k: sum(predicate(r[k], r["optimum"]) for r in rows)
                           for k in ("event", "portfolio", "new", "ordered")}
    return out


def run(path):
    import page
    raw = Path(path).read_bytes()
    report = {
        "model": "Private pages, slot reserved at read start, immediate use when ready.",
        "comparison": "event and portfolio are frozen decisions replayed on the new model.",
        "costs": "Exact rational strings in input units. new is ASAP, ordered is virtual.",
        "indices": "New order is zero-based. New keep is in input order.",
        "optimum": "All use-start orders with page.fixed on tiny and stress only.",
        "sha256": {"input": hashlib.sha256(raw).hexdigest(),
                   "page.py": hashlib.sha256(Path(page.__file__).read_bytes()).hexdigest(),
                   "benchmark.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        "groups": {}}
    for name, group in json.loads(raw)["groups"].items():
        rows = [one(r, name in ("tiny", "stress"), page) for r in group["records"]]
        report["groups"][name] = {"summary": summarize(rows), "records": rows}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?", default=Path("old.json"))
    parser.add_argument("-o", "--output", type=Path, default=Path("comparison.json"))
    args = parser.parse_args()
    report = run(args.input)
    args.output.write_text(json.dumps(report, default=str, indent=2) + "\n",
                           encoding="utf-8")
    for name, group in report["groups"].items():
        print(name, json.dumps(group["summary"], default=str))


if __name__ == "__main__":
    main()
