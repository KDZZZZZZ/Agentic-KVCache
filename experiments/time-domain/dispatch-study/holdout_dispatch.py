"""Evaluate the archive's mdd rule on the 665 P1a-d holdout conditions.

Use the original frozen Ours for the plan baseline. Only the dispatch treatment
is new. This CPU comparison does not modify formal P1 or the selection lock.
"""

from collections import Counter
import csv
from pathlib import Path
import sys

import compare_dispatch as study

e = study.lab.e
sys.path.insert(0, str(e.LAB / "closed_loop"))
import replay  # noqa: E402

OUT = study.OUT


def sources():
    module = study.panel.high_order
    files = [
        Path(__file__),
        Path(study.__file__),
        Path(study.panel.__file__),
        study.HERE / "dispatch_rules.py",
        Path(study.closed_loop.__file__),
        Path(module.__file__),
        Path(module.__file__).with_suffix(".cpp"),
    ]
    return e.sources("Lazy-Prefix", e.LAB / "planners/Lazy-Prefix.py") | {
        e.relative(f): e.sha(f) for f in files
    }


def paired():
    origin = sources()
    candidates = replay.holdout("all")
    prior = {}
    result = OUT / "dispatch_holdout.csv"
    meta = OUT / "dispatch_holdout.json"
    if meta.exists():
        stamp = replay.matrix.read(meta)
        if stamp["sources"] != origin or stamp["sha256"] != e.sha(result):
            raise ValueError("changed dispatch report, preserve existing evidence")
        with result.open(encoding="utf8", newline="") as f:
            records = list(csv.DictReader(f))
            prior = {r["condition"]: r for r in records}
        if len(prior) != len(records):
            raise ValueError("duplicate case")
    elif result.exists():
        raise ValueError("uncertified previous results")
    rows = []
    for case, path, ref in candidates:
        key = e.digest(case)
        controls = {k: ref[k] for k in ("ours_us", "mdd_us", "best_us", "external")}
        if key in prior:
            old = prior.pop(key)
            if any(str(v) != old[k] for k, v in (case | controls).items()):
                raise ValueError("different inputs or controls")
            rows.append(old)
            continue
        _, packs = e.dataset(path, case["data_sha256"])
        traces = packs[case["pack"]][: case["n"]]
        values = study.p1("mdd", traces, case["capacity"], case["delta"])
        if values["changed_vs_plan"] == 0 and values["J_us"] != controls["ours_us"]:
            raise ValueError("changed outcome without a different offer")
        rows.append(dict(condition=key, **case, **controls, **values))
    if prior or len(rows) != 665 or sources() != origin:
        raise ValueError("inconsistent experiment inputs")
    if not meta.exists():
        study.lab.bench.write_csv(result, rows)
        replay.matrix.dump(meta, dict(sources=origin, sha256=e.sha(result)))
    return rows


def summarize(rows):
    for panel in (*replay.PANELS, "ALL"):
        sample = [r for r in rows if panel == "ALL" or r["panel"] == panel]
        sums = Counter(
            {
                k: sum(int(r[k]) for r in sample)
                for k in ("J_us", "attempts", "changed_vs_plan", "recoveries")
            }
        )
        for control in ("ours_us", "mdd_us", "best_us"):
            ref = sum(int(r[control]) for r in sample)
            diff = [int(r["J_us"]) - int(r[control]) for r in sample]
            yield dict(
                panel=panel,
                control=control,
                cases=len(sample),
                **sums,
                control_us=ref,
                gain_pct=100 * (1 - sums["J_us"] / ref),
                wins=sum(x < 0 for x in diff),
                ties=diff.count(0),
                losses=sum(x > 0 for x in diff),
            )


if __name__ == "__main__":
    table = list(summarize(paired()))
    study.lab.bench.write_csv(OUT / "dispatch_pairs.csv", table)
    for r in table:
        if r["control"] == "ours_us":
            print(r)
