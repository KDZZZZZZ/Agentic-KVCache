"""Single-process complete planner timings on the existing T2 workloads."""

import sys
from collections import defaultdict
from statistics import median
from time import perf_counter_ns

from time_solver import HERE, METHODS, solve_method
from evaluate import RESULTS, write_rows

sys.path.insert(0, str(HERE.parent / "redesign" / "theory"))
from scaling import SEEDS, workload  # noqa: E402


def main():
    RESULTS.mkdir(exist_ok=True)
    rows = []
    for n in (8, 16, 32, 64, 128, 256):
        for s, seed in enumerate(SEEDS):
            args = workload(n, 64, seed)
            warm = {name: solve_method(name, *args) for name in METHODS}
            timings: dict[str, list] = defaultdict(list)
            for rep in range(3):
                offset = (s * 3 + rep) % len(METHODS)
                for name in METHODS[offset:] + METHODS[:offset]:
                    t = perf_counter_ns()
                    p = solve_method(name, *args)
                    timings[name].append((perf_counter_ns() - t) / 1e6)
                    if p != warm[name]:
                        raise AssertionError((seed, n, name))
            for name, samples in timings.items():
                rows.append(
                    dict(
                        n=n,
                        seed=seed,
                        pages=64,
                        method=name,
                        J=warm[name].cost,
                        median_ms=median(samples),
                        ms_1=samples[0],
                        ms_2=samples[1],
                        ms_3=samples[2],
                    )
                )
        print(
            n,
            {
                m: round(median(r["median_ms"] for r in rows if r["method"] == m and r["n"] == n), 3)
                for m in METHODS
            },
            flush=True,
        )
    write_rows("timings.csv", rows)


if __name__ == "__main__":
    main()
