"""Rebuild matched small and high-pressure comparisons from the raw CPU replays."""

import argparse
import csv

from high_report import CONFIRM, SEED, SIZES, STABILITY, TIMING, read
from high_replay import single
from risk_eval import run
from validate_batch import OUT, e, q, write

PANELS = {
    "pressure": ("Pair-Reserve", "Regret-Read", "Release-Vector"),
    "prefix": ("Regret-Batch", "Regret-Commit"),
    "reverse": ("Regret-Prefetch",),
    "recheck": ("Regret-Batch",),
    "clock": ("Regret-Clock",),
    "protected": ("Clock-Prefix",),
    "slack": ("Clock-Slack",),
}
METHODS = tuple(
    name for panel, names in PANELS.items() if panel != "recheck" for name in names
)
MAIN = ("observed", "partitions", "crossfit", "conditional")
EXTRA = ("extra24", "conditional24", "confirm32", "conditional32")
EXTENDED = ("Regret-Batch", "Regret-Clock", "Clock-Prefix", "Clock-Slack")


def small_grid():
    for panel, names in PANELS.items():
        protocols = {
            "clock": MAIN + EXTRA,
            "protected": MAIN + EXTRA,
            "slack": MAIN + EXTRA,
            "recheck": EXTRA,
        }.get(panel, MAIN)
        for protocol in protocols:
            yield panel + "_" + protocol, names, protocol


def high_grid():
    for name in METHODS:
        for n in SIZES:
            seeds = (None,) if n == 1024 else (None, SEED)
            if name == "Pair-Reserve" or (n == 1024 and name in EXTENDED):
                seeds = (None, SEED, *CONFIRM)
                if n == 1024:
                    seeds += STABILITY
            for seed in seeds:
                for x in (0.5, 0.75):
                    yield n, x, seed, name


def small_rows():
    refs: dict[tuple[str, ...], int] = {}
    for label, names, protocol in small_grid():
        with (OUT / (label + "_replays.csv")).open(encoding="utf8") as stream:
            raw = list(csv.DictReader(stream))
        seen = set()
        for r in raw:
            key = tuple(
                r[k]
                for k in (
                    "group",
                    "cohort",
                    "data",
                    "start",
                    "n",
                    "cap_x",
                    "capacity",
                    "delta",
                )
            )
            name = r["method"]
            assert r["group"] == protocol and (key, name) not in seen
            seen.add((key, name))
            ref = int(r["reference_us"])
            assert refs.setdefault(key, ref) == ref
            assert int(r["recoveries"]) == 6 * int(r["n"])
            assert ref - int(r["J_us"]) == int(r["saved_us"])
            if name == "Ours":
                assert protocol in EXTRA and int(r["saved_us"]) == 0
            else:
                assert name in names
                yield r
        count = 324 if protocol == "observed" else 108
        assert len(set(k for k, _ in seen)) == count
        assert len(seen) == count * (len(names) + int(protocol in EXTRA))


def high_rows():
    cal, d = q.selection.calibration("copilot")
    for n, x, seed, name in high_grid():
        b = read(n, x, "Ours", seed)
        a = read(n, x, name, seed)
        cap = round(e.cpu.calibrated_capacity(cal, n) * x)
        assert all(int(r["delta"]) == d and int(r["capacity"]) == cap for r in (a, b))
        if n == 128 and seed is None and x == 0.5:
            pure = read(n, x, name, impl="python")
            assert all(a[k] == pure[k] for k in a if k not in TIMING | {"impl"})
        same = a["plan_digest"] == b["plan_digest"]
        if same:
            assert all(a[k] == b[k] for k in b if k not in TIMING | {"method"})
        yield dict(
            seed="original" if seed is None else seed,
            **{k: v for k, v in a.items() if k != "seed"},
            same_decisions=int(same),
            reference_us=b["J_us"],
            saved_us=int(b["J_us"]) - int(a["J_us"]),
            p99_change_us=int(a["p99_us"]) - int(b["p99_us"]),
            extra_reads=int(a["read_pages"]) - int(b["read_pages"]),
        )


def aggregate(label, name, rows, count):
    rs = [r for r in rows if r["method"] == name]
    assert len(rs) == count
    saved = [int(r["saved_us"]) for r in rs]
    ref = sum(int(r["reference_us"]) for r in rs)
    return dict(
        group=label,
        method=name,
        conditions=count,
        reference_us=ref,
        J_us=ref - sum(saved),
        saved_us=sum(saved),
        reduction_pct=100 * sum(saved) / ref,
        wins=sum(t > 0 for t in saved),
        ties=saved.count(0),
        losses=sum(t < 0 for t in saved),
        omit_best_us=sum(saved) - max(saved),
        worst_extra_us=max(0, -min(saved)),
        extra_reads=sum(int(r["extra_reads"]) for r in rs),
        worst_p99_extra_us=max(0, max(int(r["p99_change_us"]) for r in rs)),
        max_cell_p95_us=max(float(r["plan_p95_us"]) for r in rs),
    )


def summarize(small, high):
    for name in METHODS:
        for label, panel, n in (
            ("history", MAIN[:2], 432),
            ("crossfit", MAIN[2:3], 108),
            ("conditional", MAIN[3:], 108),
        ):
            yield aggregate(label, name, [r for r in small if r["group"] in panel], n)
        shared = [
            r
            for r in high
            if r["seed"] == "original" or (r["seed"] == SEED and int(r["n"]) < 1024)
        ]
        yield aggregate("common_high", name, shared, 14)
    for name in EXTENDED:
        yield aggregate("recheck", name, [r for r in small if r["group"] in EXTRA], 432)
        yield aggregate("development", name, small, 1080)
    for name in ("Pair-Reserve", *EXTENDED):
        for x in (0.5, 0.75):
            rows = [r for r in high if int(r["n"]) == 1024 and float(r["cap_x"]) == x]
            yield aggregate(f"1024_{x}", name, rows, 13)
            yield aggregate(
                f"last8_{x}", name, [r for r in rows if r["seed"] in STABILITY], 8
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", choices=["small", "high"])
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Verification requires Python without -O")
    q.selection.verify_lock()
    if args.replay == "small":
        for label, names, protocol in small_grid():
            run(label, names, (protocol,))
    elif args.replay == "high":
        for n, x, seed, name in high_grid():
            single(n, x, name, seed=seed)
            if n == 128 and seed is None and x == 0.5:
                single(n, x, name, native=False)
    small, high = list(small_rows()), list(high_rows())
    assert len(small) == 7560 and len(high) == 264
    summary = list(summarize(small, high))
    write("pressure_high.csv", high)
    write("pressure_summary.csv", summary)
    for r in summary:
        print(r["group"], r["method"], r["saved_us"], r["wins"], r["ties"], r["losses"])


if __name__ == "__main__":
    main()
