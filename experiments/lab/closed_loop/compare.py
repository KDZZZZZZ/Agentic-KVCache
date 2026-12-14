"""Pair both complete replays and all archived external controls by P1 case."""

import argparse
from collections import defaultdict

import verify
from replay import HERE, PANELS, bench, e, overview

RESULTS = HERE / "results"
CANDIDATES = ("Feedback", "Forecast")


def rows():
    tables = {p: overview.read(p) for p in PANELS}
    by_key = {(panel, *key): dict(row, BestExternal=min(row[m] for m in e.EXTERNAL))
              for panel, table in tables.items() for key, row in table.items()}
    for folder in sorted(RESULTS.glob("all-*")):
        verify.verify(folder)
        for r in verify.read(folder / "runs.csv"):
            key = (r["panel"], r["dataset"], r["pack"], int(r["n"]), float(r["cap_x"]), float(r["speed_x"]))
            if r["method"] not in CANDIDATES:
                continue
            if r["method"] in by_key[key] and by_key[key][r["method"]] != int(r["J_us"]):
                raise ValueError(f"Ambiguous revision for {key}")
            by_key[key][r["method"]] = int(r["J_us"])
    groups = defaultdict(list)
    for (panel, dataset, *_), row in by_key.items():
        for name in ("ALL", panel, dataset):
            groups[name].append(row)
    for group, part in groups.items():
        for method in ("Ours", *CANDIDATES):
            for control in (*e.EXTERNAL, "BestExternal", "Ours", *CANDIDATES):
                if method == control:
                    continue
                diffs = [r[method] - r[control] for r in part]
                base = sum(r[control] for r in part)
                yield dict(group=group, method=method, control=control, cases=len(part),
                           wins=sum(d < 0 for d in diffs), ties=diffs.count(0), losses=sum(d > 0 for d in diffs),
                           J_us=base+sum(diffs), control_us=base,
                           reduction_pct=round(-100*sum(diffs)/base, 6) if base else "",
                           old_losses_resolved=sum(r["Ours"] > r[control] >= r[method] for r in part),
                           new_losses=sum(r["Ours"] <= r[control] < r[method] for r in part),
                           gross_extra_us=sum(max(0, d) for d in diffs), worst_extra_us=max(0, max(diffs)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    target = RESULTS / "compare.csv"
    data = list(rows())
    if args.check:
        if verify.read(target) != [{k: str(v) for k, v in r.items()} for r in data]:
            raise ValueError("Comparison changed")
    else:
        bench.write_csv(target, data)
    print(target, len(data))
