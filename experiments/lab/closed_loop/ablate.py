"""Pair the split read/eviction switches and the feedback ablations on P1c+d."""
import argparse
from collections import defaultdict

import verify
from replay import HERE, bench, holdout

ROOT = HERE / "results"
COMPARISONS = (
    ("DemandProtected", "PlanProtected"),
    ("DemandUnprotected", "PlanUnprotected"),
    ("PlanUnprotected", "PlanProtected"),
    ("DemandUnprotected", "DemandProtected"),
    ("DemandUnprotected", "PlanProtected"),
    ("Feedback", "NoPriority"),
    ("Feedback", "NoHold"),
    ("Feedback", "NoGrowth"),
    ("Feedback", "NoProtectionOnly"),
    ("Forecast", "NoHold"),
    ("Feedback", "PlanProtected"),
    ("Forecast", "PlanProtected"),
)


def key(case):
    return (case["panel"], case["dataset"], case["pack"], int(case["n"]), int(case["capacity"]), int(case["delta"]))


def pairs():
    needed = set().union(*COMPARISONS)
    cases = {}
    for case, _, ref in holdout("matched"):
        identifier = key(case)
        # The historical NoProtection control changed demand priority too.
        old = verify.historical()["执行", *identifier[1:]]
        cases[identifier] = dict(PlanProtected=ref["ours_us"], DemandUnprotected=int(old["J_us"]))
    if len(cases) != 260:
        raise ValueError("Incomplete execution grid")
    for folder in sorted([*ROOT.glob("matched-*"), *ROOT.glob("all-*")]):
        verify.verify(folder)
        for row in verify.read(folder / "runs.csv"):
            k, name = key(row), row["method"]
            if name not in needed or k not in cases:
                continue
            value = int(row["J_us"])
            if cases[k].setdefault(name, value) != value:
                raise ValueError(f"Inconsistent costs for {k} {name}")
    for k, values in cases.items():
        if values.keys() != needed:
            raise ValueError(f"Missing {needed - values.keys()} at {k}")
        yield dict(zip(("panel", "dataset", "pack", "n", "capacity", "delta"), k),
                   **{name: values[name] for name in sorted(needed)})


def summarize(data):
    groups = defaultdict(list)
    for r in data:
        for group in ("ALL", r["panel"], r["dataset"]):
            groups[group].append(r)
    for group, batch in groups.items():
        for method, control in COMPARISONS:
            differences = [row[method] - row[control] for row in batch]
            total = sum(row[control] for row in batch)
            yield dict(group=group, method=method, control=control, cases=len(batch),
                       wins=sum(x < 0 for x in differences), ties=differences.count(0),
                       losses=sum(x > 0 for x in differences), J_us=total + sum(differences),
                       reference_us=total, saved_us=-sum(differences), worst_extra_us=max(0, max(differences)),
                       reduction_pct=round(-100 * sum(differences) / total, 6) if total else "")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    cases = list(pairs())
    for name, rows in (("execution_cases", cases), ("execution_pairs", list(summarize(cases)))):
        path = ROOT / f"{name}.csv"
        if not args.check:
            bench.write_csv(path, rows)
        if verify.read(path) != [{k: str(v) for k, v in r.items()} for r in rows]:
            raise ValueError(f"Table mismatch: {name}")
        print(name, len(rows))
