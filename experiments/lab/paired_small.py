"""Check P2b single-component controls against the 900 previously verified optima."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import bench
import engine as e
import formal
import matrix

INPUT = e.methods.TD / "refinement" / "results" / "fresh.csv"
OUT = e.LAB / "validation"


def read(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def main():
    formal.check_selection()
    if e.sha(INPUT) != matrix.read(matrix.LOCK)[e.relative(INPUT)]:
        raise ValueError("Different static test set")
    old = read(OUT / "cases.csv")
    reference = {(r["case"], r["method"]): int(r["ordered_J"]) for r in old}
    grouped: dict[str, dict[str, int]] = defaultdict(dict)
    for case in read(INPUT):
        jobs = tuple(map(tuple, json.loads(case["jobs"])))
        cap, d, opt = (int(case[k]) for k in ("capacity", "delta", "OPT"))
        costs = grouped[case["case"]]
        costs["OPT"] = opt
        for method, path in formal.plans(formal.CONTROLS).items():
            decision = (
                e.plugin(path, e.sha(path)).decide(jobs, cap, d)
                if path
                else e.methods.decide(method, jobs, cap, d)
            )
            plan = e.page.fixed(jobs, cap, decision.order, d)
            if (
                plan.keep != decision.keep
                or plan.cost < opt
                or reference.get((case["case"], method), plan.cost) != plan.cost
            ):
                raise ValueError(f"Fixed-order or archive mismatch {case['case']}, {method}")
            costs[method] = plan.cost
        if costs["Ours"] != min(costs["EDD-Exact"], costs["NoReturnGuard"]):
            raise ValueError("Fallback contract failed")
    if len(grouped) != 900:
        raise ValueError("Incomplete case set")
    out = e.LAB / "validation" / "paired"
    out.mkdir(exist_ok=True)
    bench.write_csv(out / "cases.csv", [dict(case=i, **r) for i, r in grouped.items()])
    summary = []
    for m in formal.CONTROLS:
        pairs = [(r["Ours"], r[m]) for r in grouped.values()]
        summary.append(
            dict(
                method=m,
                hits=sum(r[m] == r["OPT"] for r in grouped.values()),
                sum_F=sum(b for a, b in pairs),
                ours_wins=sum(a < b for a, b in pairs),
                ties=sum(a == b for a, b in pairs),
                ours_losses=sum(a > b for a, b in pairs),
            )
        )
    bench.write_csv(out / "summary.csv", summary)
    matrix.dump(
        out / "manifest.json",
        dict(
            input=e.sha(INPUT),
            driver=e.sha(Path(__file__)),
            sources={m: e.sources(m, p) for m, p in formal.plans(formal.CONTROLS).items()},
            files={f: e.sha(out / f) for f in ("cases.csv", "summary.csv")},
        ),
    )
    print(summary)


if __name__ == "__main__":
    main()
