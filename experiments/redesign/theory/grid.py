"""Reconstruct the original manuscript's complete ordered grid from its definition."""

import argparse
import csv
import gzip
import hashlib
import io
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1] / "prefix-study"
ARCHIVE = HERE.parents[1] / "kv-replay" / "kv_experiments"
sys.path[:0] = [str(STUDY), str(ARCHIVE)]
from check_oracle import Case, page_oracle
from oracle import oracle
from page import _at_k, fixed


PROFILES = [(n, r, w, u) for n in (1, 2) for r in range(n + 1)
            for w in (3, 6, 7, 8) for u in (1, 2)]
ORDER = (0, 1, 2)
FIELDS = "M i j k fixed oracle free whole L U chosen_K upper_cost lower_cost".split()


@lru_cache(maxsize=6000)
def free_cost(sorted_jobs, capacity):
    return oracle(sorted_jobs, capacity, delta=3)


def grid_chunk(key):
    capacity, first = key
    totals = Counter()
    rows = []
    for second, third in product(range(len(PROFILES)), repeat=2):
        jobs = tuple(PROFILES[i] for i in (first, second, third))
        if sum(r for _, r, _, _ in jobs) > capacity:
            continue
        plan = fixed(jobs, capacity, ORDER, 3)
        gold = oracle(jobs, capacity, ORDER, 3)
        optimum = free_cost(tuple(sorted(jobs)), capacity)
        by_return = tuple(sorted(ORDER, key=lambda i: jobs[i][2]))
        predicted_zero = fixed(jobs, capacity, by_return, 3).cost == 0
        assert plan.cost == gold and predicted_zero == (optimum == 0), (key, jobs, plan, gold, optimum)
        assert plan.L <= plan.U + 1
        hot = [job[1] for job in jobs]
        assert sum(0 < k < r for k, r in zip(plan.keep, hot)) <= 1
        whole = gold
        if any(0 < k < r for k, r in zip(plan.keep, hot)):
            # Only calls skipped by this shortcut already exhibit a whole-prefix
            # solution at the unconstrained optimum.
            whole = min(page_oracle(Case(jobs, capacity, 3), keep=kept).cost
                        for kept in product(*(sorted({0, r}) for r in hot)))
        low_cost = high_cost = ""
        if plan.L > plan.U:
            totals["crossed"] += 1
            low = _at_k(jobs, capacity, ORDER, 3, plan.U, plan.L, plan.U)
            high = _at_k(jobs, capacity, ORDER, 3, plan.L, plan.L, plan.U)
            low_cost = low.cost
            high_cost = high.cost if high else float("inf")
            winner = "U_better" if low_cost < high_cost else "L_better" if high_cost < low_cost else "tie"
            totals[winner] += 1
        totals.update(cases=1, fixed_oracle_match=int(plan.cost == gold),
                      zero_oracle_match=int(predicted_zero == (optimum == 0)),
                      zero_inputs=int(optimum == 0), partial_wins=int(gold < whole),
                      sum_fixed=gold, sum_whole=int(whole), sum_free=optimum)
        rows.append((capacity, first, second, third, plan.cost, gold, optimum,
                     int(whole), plan.L, plan.U, plan.K, low_cost, high_cost))
    return capacity, totals, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    group = {2: Counter(), 3: Counter()}
    path = args.out / "t1_grid.csv.gz"
    temporary = path.with_suffix(".gz.partial")
    with ProcessPoolExecutor(max_workers=args.workers) as pool, temporary.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(FIELDS)
                for capacity, counts, rows in pool.map(grid_chunk, product(group, range(len(PROFILES)))):
                    group[capacity].update(counts)
                    writer.writerows(rows)
    temporary.replace(path)
    total = group[2] + group[3]
    published = dict(cases=86016, fixed_oracle_match=86016, zero_oracle_match=86016,
                     zero_inputs=7946, crossed=3872, partial_wins=2560, U_better=2544,
                     L_better=824, tie=504, sum_fixed=1026754, sum_whole=1032630, sum_free=648140)
    report = dict(provenance="Reconstructed from kv-resumption.zh-CN.md §6.1, recomputed locally.",
                  delta=3, profiles=PROFILES, index_base=0, per_capacity=group, total=total,
                  manuscript_counts=published, matches={k: total[k] == v for k, v in published.items()},
                  rows_file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (args.out / "t1_grid.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(total))
    if not all(report["matches"].values()):
        raise RuntimeError("Published totals differ; see t1_grid.json")


if __name__ == "__main__":
    main()
