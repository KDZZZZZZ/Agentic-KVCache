"""Score all static schedulers on the same 900 independently solved cases."""

import csv
import json
from unittest.mock import patch

from catalog import CONTROL, DATA, OURS, PROBES
from collect import TD, linear_bound, rt, search, ts

STATIC = CONTROL + OURS + tuple(m for m in PROBES if not m.endswith(" + JIT0"))


def plan(name, jobs, m, d):
    if name in ("MDD-Exact", "Marginal", "EDD-Exact", "E"):
        q = rt.cpu.decide("D" if name == "EDD-Exact" else name, jobs, m, d)
        p = ts.page.fixed(jobs, m, q.order, d)
        if tuple(q.keep) != p.keep:
            raise ValueError(name)
        return p
    if name.endswith(" / Linear"):
        with patch.object(ts.TimeEvaluator, "lower_bound", linear_bound):
            return search.solve(name.split(" / ")[0], jobs, m, d)
    if name == "Ours + Head":
        return search.repair(jobs, m, d, search.solve("Ours", jobs, m, d), head_only=True)
    return search.solve(name, jobs, m, d)


def main():
    folder = TD / "refinement" / "results"
    with (folder / "plans.csv").open(encoding="utf8", newline="") as f:
        reference = {
            (r["case"], r["method"]): r for r in csv.DictReader(f) if r["dataset"] == "fresh900"
        }
    output = []
    with (folder / "fresh.csv").open(encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            j, m, d, opt = json.loads(r["jobs"]), int(r["capacity"]), int(r["delta"]), int(r["OPT"])
            for method in STATIC:
                p = plan(method, j, m, d)
                old = reference.pop((r["case"], method), None)
                if p.cost < opt or (
                    old
                    and (
                        p.cost != int(old["ordered_J"])
                        or opt != int(old["OPT"])
                        or list(p.order) != json.loads(old["order"])
                        or list(p.keep) != json.loads(old["keep"])
                    )
                ):
                    raise ValueError((r["case"], method))
                output.append(
                    dict(
                        case=r["case"],
                        seed=r["seed"],
                        n=len(j),
                        method=method,
                        ordered_J=p.cost,
                        OPT=opt,
                    )
                )
    if reference or len(output) != 900 * len(STATIC):
        raise ValueError("Snapshot coverage mismatch")
    DATA.mkdir(exist_ok=True)
    rt.cpu.write_csv(DATA / "snapshots.csv", output)
    print(len(output), "snapshot scores saved.")


if __name__ == "__main__":
    main()
