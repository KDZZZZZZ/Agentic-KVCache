"""Targeted small snapshots around the one-page obstruction, separate from cal."""

import csv
import json
from pathlib import Path
from random import Random

from endpoint_suffix import baseline, merged_bound, page, path
from check_policy import boundary_case


def draws(seed, count=5000):
    rng = Random(seed)
    for t in range(count):
        jobs, cap, d = boundary_case(rng)
        spare = cap - sum(x[1] for x in jobs)
        for _ in range(t % 3):
            n = rng.randint(1, cap)
            r = rng.randint(0, min(spare, n))
            spare -= r
            jobs.append(
                (n, r, rng.randint(0, 3 * cap * d), rng.randint(0, 2 * cap * d))
            )
        yield t, jobs, cap, d


def compare(seed):
    for t, jobs, cap, d in draws(seed):
        args = jobs, cap, d
        original = baseline(*args)
        merged = path(*args, bound=merged_bound)
        conditioned = path(*args)
        assert max(merged.cost, conditioned.cost) <= original.cost
        exact = None
        if merged.cost != conditioned.cost:
            exact = page.exact(*args).cost
            assert exact <= min(merged.cost, conditioned.cost)
        yield dict(
            seed=seed,
            trial=t,
            jobs=json.dumps(jobs),
            capacity=cap,
            delta=d,
            Ours=original.cost,
            Rank=merged.cost,
            Endpoint=conditioned.cost,
            OPT_if_different=exact,
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    folder = Path(__file__).parent / "results"
    folder.mkdir(exist_ok=True)
    rows = []
    for seed in (6449, 107819, 702317):
        batch = list(compare(seed))
        diff = [r["Rank"] - r["Endpoint"] for r in batch]
        print(
            seed,
            sum(x > 0 for x in diff),
            diff.count(0),
            sum(x < 0 for x in diff),
            sum(diff),
            sum(r["Endpoint"] == r["OPT_if_different"] for r in batch),
            sum(r["Ours"] for r in batch),
            sum(r["Rank"] for r in batch),
            sum(r["Endpoint"] for r in batch),
            flush=True,
        )
        rows.extend(batch)
    with (folder / "endpoint_stress.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
