"""Matched EDD fallback on both historical prefix-study streams, including all ties."""

import random
from pathlib import Path

import bench
import engine as e
import formal
import matrix
import check_policy


def run():
    formal.check_selection()
    path = formal.plans(["E+guard"])["E+guard"]
    previous = Path(check_policy.__file__).with_name("policy_results.json")
    specs = matrix.read(previous)
    inputs = dict(
        generator=e.sha(Path(check_policy.__file__)),
        driver=e.sha(Path(__file__)),
        archive=e.sha(previous),
        ours=e.sources("Ours"),
        old=e.sources("E+guard", path),
    )
    folder = e.LAB / "validation" / "boundary" / e.digest(inputs)[:12]
    manifest = folder / "manifest.json"
    if manifest.exists():
        records = matrix.read(manifest)
        if e.sha(folder / "changed.csv") != records["table"]:
            raise ValueError("Invalid boundary data")
        print(folder, records["summaries"])
        return
    old = e.plugin(path, e.sha(path))
    changes = []
    summary = {}
    for label, generate in [
        ("random", check_policy.random_case),
        ("boundary", check_policy.boundary_case),
    ]:
        spec = specs[label]
        rng = random.Random(spec["seed"])
        totals = dict(
            cases=spec["cases"], orders_changed=0, wins=0, losses=0, ties=0, ours_ticks=0, E_ticks=0
        )
        for index in range(spec["cases"]):
            jobs, m, d = generate(rng)
            a = e.methods.decide("Ours", jobs, m, d)
            b = old.decide(jobs, m, d)
            left = e.page.fixed(jobs, m, a.order, d).cost
            right = e.page.fixed(jobs, m, b.order, d).cost
            totals["ours_ticks"] += left
            totals["E_ticks"] += right
            totals["wins" if left < right else "losses" if left > right else "ties"] += 1
            if a.order != b.order:
                totals["orders_changed"] += 1
                changes.append(
                    dict(
                        group=label,
                        index=index,
                        jobs=jobs,
                        capacity=m,
                        delta=d,
                        ours=a.order,
                        E_guard=b.order,
                        F_ours=left,
                        F_E_guard=right,
                    )
                )
        summary[label] = totals
    folder.mkdir(exist_ok=True, parents=True)
    bench.write_csv(folder / "changed.csv", changes)
    matrix.dump(manifest, dict(inputs=inputs, summaries=summary, table=e.sha(folder / "changed.csv")))
    print(folder, summary)


if __name__ == "__main__":
    run()
