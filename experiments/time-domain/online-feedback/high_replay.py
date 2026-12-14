"""Six-turn single-lane CPU replay for the original, unique Copilot cal sessions."""

import argparse
import csv
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from random import Random
from time import perf_counter, perf_counter_ns
from unittest.mock import patch

from observed_returns import observed_simulator
from validate_batch import OUT, e, planners, q
import high_order
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "read-order"))
import lazy_prefix  # noqa: E402
from policies import Decision  # noqa: E402

NAMES = (
    "Ours",
    "Due-Exchange",
    "Due-Short",
    "Cut-Reserve",
    "Robust-Cut",
    "Tie-Release",
    "Tie-Adjacent",
)


def original(jobs, capacity, delta):
    plan = lazy_prefix.solve(jobs, capacity, delta)
    return Decision(plan.order, plan.keep, (0,) * len(jobs))


def measure(name, choose, sim, traces, cap, d, native, show=False):
    calls = 0
    digest = sha256()
    start = perf_counter()
    largest = 0
    times = []
    active = shorter = returned = 0

    def decide(policy, jobs, m, delta):
        nonlocal calls, largest, active, shorter, returned
        before = perf_counter_ns()
        p = choose(tuple(jobs), m, delta)
        times.append(perf_counter_ns() - before)
        calls += 1
        largest = max(largest, len(jobs))
        if show and calls % 500 == 0:
            print(
                name,
                len(traces),
                calls,
                len(jobs),
                round(perf_counter() - start, 1),
                flush=True,
            )
        # These audit operations are excluded from planning time.
        digest.update(repr((jobs, m, delta, p.order, p.keep, p.delay)).encode())
        first = next((jobs[i] for i in p.order if jobs[i][0] > jobs[i][1]), None)
        if first:
            active += 1
            returned += int(first[2] == 0)
            shorter += int(
                any(w == 0 and 0 < n - r < first[0] - first[1] for n, r, w, _ in jobs)
            )
        return p

    with ExitStack() as stack:
        stack.enter_context(patch.object(e.simulator, "decide", decide))
        if native:
            stack.enter_context(
                patch.object(lazy_prefix, "choose_order", high_order.order)
            )
        out = sim(
            traces,
            cap,
            d,
            policy="Ours",
            batch=16,
            profile="paired",
            mode="soft",
            refresh_on_return=True,
            respect_order=True,
            fit_prefetch=False,
        )
    assert out["recoveries"] == len(traces) * 6 and out["peak_pages"] <= cap
    assert calls == out["replans"]
    fields = (
        "J_us",
        "p99_us",
        "max_us",
        "read_pages",
        "replans",
        "evicted_pages",
        "recoveries",
        "peak_pages",
        "replay_wall_ms",
    )
    return dict(
        method=name,
        max_pending=largest,
        plan_digest=digest.hexdigest(),
        with_read=active,
        returned_first=returned,
        shorter_due=shorter,
        plan_cpu_ms=sum(times) / 1e6,
        plan_p95_us=sorted(times)[(95 * calls + 99) // 100 - 1] / 1000,
        **{k: out[k] for k in fields},
    )


def single(n, x, name, native=True, show=False, seed=None):
    if not __debug__:
        raise RuntimeError("Use standard Python without -O")
    q.selection.verify_lock()
    cal, d = q.selection.calibration("copilot")
    if not 1 <= n <= len(cal) or len(cal) != 1024:
        raise ValueError("requires original Copilot cal")
    pool = list(cal)
    if seed is not None:
        Random(seed).shuffle(pool)
    traces = pool[:n]
    cap = round(e.cpu.calibrated_capacity(cal, n) * x)
    if native:
        high_order.kernel()
    choose = original if name == "Ours" else planners([name])[name]
    row = measure(name, choose, observed_simulator(), traces, cap, d, native, show)
    impl = "native" if native else "python"
    row = dict(data="copilot", n=n, cap_x=x, capacity=cap, delta=d, impl=impl, **row)
    outdir = OUT / "high"
    outdir.mkdir(parents=True, exist_ok=True)
    prefix = "" if seed is None else f"shuffle{seed}_"
    if seed is not None:
        row["seed"] = seed
    dest = outdir / f"{prefix}{impl}_{n}_{x:g}_{name}.csv"
    with dest.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
        writer.writeheader()
        writer.writerow(row)
    print(
        dest.name,
        row["J_us"],
        row["p99_us"],
        row["replans"],
        row["plan_p95_us"],
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("n", type=int)
    ap.add_argument("method", choices=NAMES)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--python", action="store_true")
    ap.add_argument("--seed", type=int, help="shuffle cal before warmup and slicing")
    args = ap.parse_args()
    single(args.n, args.scale, args.method, not args.python, True, args.seed)
