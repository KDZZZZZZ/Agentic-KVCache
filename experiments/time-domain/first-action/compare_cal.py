"""Recompute the paired host-queue panel on four blocks of Copilot cal."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from pathlib import Path
import sys
from unittest.mock import patch

import host_cal
import quick_eval as lab
from unified.protocols.baseline import source_hashes

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
sys.path.insert(0, str(HERE.parent / "online-feedback"))
sys.path.insert(0, str(HERE.parent / "order-search"))

import high_order  # noqa: E402
import kv_order_search  # noqa: E402
import rank_first  # noqa: E402

METHODS = (
    "Ours",
    "Dynasearch-1T",
    "Dynasearch-1T-H-First",
    "MDD-Exact",
    "Rank-Now",
    "Rank-Reserve",
)
OFFSETS = (0, 256, 512, 768)
SIZES = (64, 128, 256)


@lru_cache
def planner(name):
    # Same positive-cost order as Ours. Keep compilation outside the event loop.
    if name == "Ours":
        high_order.kernel()
        name = "Lazy-Prefix"
    if name == "MDD-Exact":
        return partial(lab.e.methods.decide, name)
    if name.startswith("Dynasearch-"):
        kv_order_search._kernel()
    path = lab.candidates()[name]
    return lab.e.plugin(path, lab.e.sha(path)).decide


def trial(case):
    name, n, offset, history = case
    choose = planner(name)
    with patch.object(rank_first.lazy_prefix, "choose_order", high_order.order):
        if name.startswith("Rank-"):
            high_order.kernel()
        metrics = host_cal.replay(choose, n, offset, history=history)
    return dict(
        signal="history" if history else "registered",
        offset=offset,
        n=n,
        method=name,
        **metrics,
    )


def fingerprint():
    lab.selection.verify_lock()
    engine = lab.e
    paths = lab.candidates()
    sources = {
        name: engine.sources(name, paths.get(name))
        for name in (*METHODS, "Lazy-Prefix")
    }
    helpers = [
        HERE / "host_cal.py",
        Path(__file__),
        Path(high_order.__file__),
        Path(high_order.__file__).with_suffix(".cpp"),
        host_cal.LAB / "unified/results/local_profile.json",
    ]
    return engine.digest(
        [
            lab.selection.RULE["input_hashes"]["copilot"],
            sources,
            {engine.relative(p.resolve()): engine.sha(p) for p in helpers},
            source_hashes(True),
        ]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    key = fingerprint()
    cases = [
        (name, n, offset, history)
        for n in reversed(SIZES)
        for offset in OFFSETS
        for history in (False, True)
        for name in METHODS
    ]
    cache = HERE / "cache" / key
    cache.mkdir(parents=True, exist_ok=True)
    paths = {c: cache / ("-".join(map(str, c)) + ".csv") for c in cases}
    missing = [c for c in cases if not paths[c].exists()]
    with ProcessPoolExecutor(args.workers) as pool:
        for case, row in zip(missing, pool.map(trial, missing), strict=True):
            lab.bench.write_csv(paths[case], [row])
            print(*case, row["J_us"], flush=True)
    rows = []
    for (name, n, offset, history), path in paths.items():
        with path.open(encoding="utf8", newline="") as stream:
            (row,) = csv.DictReader(stream)
        if (
            row["method"],
            int(row["n"]),
            int(row["offset"]),
            row["signal"],
            int(row["recoveries"]),
        ) != (name, n, offset, "history" if history else "registered", 6 * n):
            raise ValueError(f"invalid replay {path}")
        rows.append(dict(source=key, **row))
    if key != fingerprint():
        raise ValueError("replay inputs changed")
    OUT.mkdir(exist_ok=True)
    lab.bench.write_csv(OUT / "host_cal.csv", rows)
    print(key, len(rows), "paired rows")


if __name__ == "__main__":
    main()
