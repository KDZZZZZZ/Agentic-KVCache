"""Post-selection test on new combinations of calibration sessions only."""

import argparse
import csv
from random import Random
from unittest.mock import patch

from high_replay import high_order, lazy_prefix
from observed_returns import observed_simulator
from pressure_eval import aggregate
from validate_batch import OUT, e, planners, q, trial, write

NAMES = ("Ours", "Due-Exchange", "Regret-Batch", "Regret-Clock")
SIZES = (16, 32, 48, 64)
SEEDS = range(25121401, 25121409)
SCALES = (0.55, 0.70, 0.85)
PANELS = {
    "new": (SEEDS, NAMES),
    "repeat": (SEEDS, ("Ours", "Clock-Prefix")),
    "later": (
        range(25121501, 25121517),
        ("Ours", "Due-Exchange", "Regret-Clock", "Clock-Prefix"),
    ),
    "slack1": (SEEDS, ("Ours", "Clock-Slack")),
    "slack2": (range(25121501, 25121517), ("Ours", "Clock-Slack")),
    "frozen": (range(25121601, 25121617), ("Ours", "Clock-Slack")),
}


def sizes(label):
    # At the lowest scale, 9,027 pages cannot fit at N=16 and 12,629 at N=24.
    if label == "frozen":
        return (32, 40, 48, 64)
    return (24, 32, 48, 64) if label in ("later", "slack2") else SIZES


def replay(source, label):
    seeds, names = PANELS[label]
    choices = planners(names)
    cal, delta = q.selection.calibration(source)
    sim = observed_simulator()
    high_order.kernel()
    for seed in seeds:
        cohort = Random(seed).sample(list(cal), max(SIZES))
        for n in sizes(label):
            for x in SCALES:
                cap = round(e.cpu.calibrated_capacity(cal, n) * x)
                seq = cohort[:n]
                with (
                    patch.object(e.simulator, "simulate", sim),
                    patch.object(lazy_prefix, "choose_order", high_order.order),
                ):
                    runs = {
                        name: trial(choices[name], seq, cap, delta) for name in names
                    }
                b = runs["Ours"]
                for name, r in runs.items():
                    yield dict(
                        data=source,
                        seed=seed,
                        n=n,
                        cap_x=x,
                        delta=delta,
                        capacity=cap,
                        method=name,
                        **r,
                        reference_us=b["J_us"],
                        saved_us=b["J_us"] - r["J_us"],
                        extra_reads=r["read_pages"] - b["read_pages"],
                        p99_change_us=r["p99_us"] - b["p99_us"],
                    )


def verify_changes():
    """Re-run both policies in pure Python for every non-tie in the final panel."""
    choices = planners(PANELS["frozen"][1])
    sim = observed_simulator()
    results = []
    for source in q.selection.SOURCES:
        cal, d = q.selection.calibration(source)
        with (OUT / f"clock_frozen_{source}.csv").open(encoding="utf8") as f:
            panel = list(csv.DictReader(f))
        for row in panel:
            if row["method"] == "Ours" or not int(row["saved_us"]):
                continue
            seed, n, x = int(row["seed"]), int(row["n"]), float(row["cap_x"])
            cap = round(e.cpu.calibrated_capacity(cal, n) * x)
            cohort = Random(seed).sample(list(cal), 64)[:n]
            for name, policy in choices.items():
                (expected,) = [
                    r
                    for r in panel
                    if r["method"] == name
                    and all(r[k] == row[k] for k in ("seed", "n", "cap_x"))
                ]
                with patch.object(e.simulator, "simulate", sim):
                    actual = trial(policy, cohort, cap, d)
                for k, v in actual.items():
                    if k not in ("plan_cpu_ms", "plan_p95_us"):
                        assert v == int(expected[k]), (source, seed, n, x, name, k)
                results.append(
                    dict(data=source, seed=seed, n=n, cap_x=x, method=name, **actual)
                )
    assert len(results) == 26
    write("clock_python_checks.csv", results)
    print("Verified", len(results), "pure Python replays")


def report(label):
    seeds, names = PANELS[label]
    count = len(seeds) * len(SIZES) * len(SCALES)
    rows = []
    for source in q.selection.SOURCES:
        with (OUT / f"clock_{label}_{source}.csv").open(encoding="utf8") as f:
            panel = list(csv.DictReader(f))
        expected = {
            (seed, n, x, m)
            for seed in seeds
            for n in sizes(label)
            for x in SCALES
            for m in names
        }
        base: dict[tuple[int, int, float], int] = {}
        for r in panel:
            key = int(r["seed"]), int(r["n"]), float(r["cap_x"])
            expected.remove((*key, r["method"]))
            assert r["data"] == source and int(r["recoveries"]) == 6 * key[1]
            ref = base.setdefault(key, int(r["reference_us"]))
            assert int(r["reference_us"]) == ref == int(r["J_us"]) + int(r["saved_us"])
            if r["method"] == "Ours":
                assert not int(r["saved_us"])
        assert not expected
        rows.extend(panel)
    summary = []
    for name in names[1:]:
        summary.append(aggregate("all", name, rows, 3 * count))
        for source in q.selection.SOURCES:
            summary.append(
                aggregate(source, name, [r for r in rows if r["data"] == source], count)
            )
        for n in sizes(label):
            summary.append(
                aggregate(
                    str(n),
                    name,
                    [r for r in rows if int(r["n"]) == n],
                    3 * count // len(SIZES),
                )
            )
    write(f"clock_{label}_summary.csv", summary)
    for r in summary:
        print(r["group"], r["method"], r["saved_us"], r["wins"], r["ties"], r["losses"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", choices=q.selection.SOURCES)
    parser.add_argument("--panel", choices=PANELS, default="new")
    parser.add_argument("--verify-changes", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Use standard Python without -O")
    q.selection.verify_lock()
    if args.verify_changes:
        verify_changes()
    elif args.replay:
        write(
            f"clock_{args.panel}_{args.replay}.csv",
            list(replay(args.replay, args.panel)),
        )
    else:
        report(args.panel)
