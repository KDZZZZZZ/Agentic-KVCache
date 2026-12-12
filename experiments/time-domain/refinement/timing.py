"""Single-process timings at the frozen replay's four concurrency levels."""

from statistics import median
import sys
from time import perf_counter_ns

from search import ROOT, solve
from snapshots import OUT, write

sys.path.insert(0, str(ROOT.parents[1] / "redesign" / "theory"))
from scaling import SEEDS, workload  # noqa: E402


def main():
    methods = ("Return-2", "Head-W3", "Return-W3", "Full-W3", "Beam-2", "HotBeam-2", "HotBeam-W3")
    rows = []
    for n in (8, 16, 32, 64):
        for s, seed in enumerate(SEEDS):
            args = workload(n, 64, seed)
            expected = {name: solve(name, *args) for name in methods}
            samples: dict[str, list[float]] = {name: [] for name in methods}
            for rep in range(3):
                offset = (s * 3 + rep) % len(methods)
                for name in methods[offset:] + methods[:offset]:
                    start = perf_counter_ns()
                    plan = solve(name, *args)
                    samples[name].append((perf_counter_ns() - start) / 1e6)
                    assert plan == expected[name]
            for name, values in samples.items():
                rows.append(
                    dict(
                        n=n,
                        seed=seed,
                        method=name,
                        median_ms=median(values),
                        ms_1=values[0],
                        ms_2=values[1],
                        ms_3=values[2],
                    )
                )
        print(
            n,
            {
                m: round(median(x["median_ms"] for x in rows if x["n"] == n and x["method"] == m), 3)
                for m in methods
            },
        )
    OUT.mkdir(exist_ok=True)
    write("timing.csv", rows)


if __name__ == "__main__":
    main()
