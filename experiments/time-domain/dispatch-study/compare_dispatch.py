"""Current-repository CPU dispatch ablation. No change to a frozen executor."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import sys
from unittest.mock import patch

from dispatch_rules import Dispatch, MODES

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
sys.path.insert(0, str(HERE.parent / "first-action"))
import compare_cal as panel  # noqa: E402
import closed_loop  # noqa: E402
from unified.backends.sglang.host_replay import HostScheduler  # noqa: E402
from unified.executor.scheduler import Scheduler  # noqa: E402

lab, host = panel.lab, panel.host_cal


def p1(mode, traces, cap, delta):
    dispatch = Dispatch(mode)
    choose = panel.planner("Ours")

    def head(eligible, due, now, n, hot, *_):
        return next(
            dispatch.offers(
                eligible,
                lambda i: due[i] <= now,
                lambda i: due[i] - now,
                lambda i: n[i] - hot[i],
                delta,
            )
        )

    def plan(_, jobs, capacity, d):
        return choose(tuple(jobs), capacity, d)

    with (
        patch.object(closed_loop, "read_head", head),
        patch.object(closed_loop, "decide", plan),
        patch.object(
            panel.rank_first.lazy_prefix, "choose_order", panel.high_order.order
        ),
    ):
        r = closed_loop.simulate(
            traces,
            cap,
            delta,
            "Ours",
            batch=16,
            mode="soft",
            profile="paired",
            refresh_on_return=True,
            respect_order=True,
        )
    if r["peak_pages"] > cap or r["recoveries"] != 6 * len(traces):
        raise ValueError("invalid trajectory")
    return dict(
        mode=mode,
        **{
            k: r[k]
            for k in (
                "J_us",
                "p95_us",
                "p99_us",
                "max_us",
                "recoveries",
                "read_pages",
                "evicted_pages",
                "replans",
                "overridden_pages",
                "capacity_refusals",
                "demand_promotions",
                "plan_cpu_ms",
                "feedback_cpu_ms",
            )
        },
        **dispatch.counts,
    )


def p1_panel():
    controls = lab.references()
    for source in lab.selection.SOURCES:
        cal, delta = lab.selection.calibration(source)
        sizes = [(n, x) for n in (12, 32) for x in (0.5, 0.75, 1.0)]
        if source == "copilot":
            sizes.extend((n, x) for n in (128, 256) for x in (0.5, 0.75))
        for n, scale in sizes:
            cap = round(lab.e.cpu.calibrated_capacity(cal, n) * scale)
            for mode in MODES:
                row = p1(mode, cal[:n], cap, delta)
                if (
                    n <= 32
                    and mode == "plan"
                    and row["J_us"] != controls[source, n, scale, "Ours"]
                ):
                    raise ValueError("locked Ours mismatch")
                yield dict(
                    source=source, n=n, cap_x=scale, capacity=cap, delta=delta, **row
                )


def host_trial(mode, n, offset, history=False):
    dispatch = Dispatch(mode)

    def eligible(s):
        # Read the exact original eligibility stream, before demand-first sorting.
        # Keep all physical checks and the unmodified read_order for reclamation.
        def wait(k):
            if not history:
                return s.rows[k].due - s.now
            prior = s.policy.previous.get(k, s.rows[k].pages * s.page_us)
            return max(s.page_us, s.policy.opened[k] + prior - s.now)

        return dispatch.offers(
            Scheduler.eligible(s),
            lambda k: s.rows[k].due <= s.now,
            wait,
            lambda k: s.rows[k].pages - s.rows[k].host,
            s.page_us,
        )

    choose = panel.planner("Ours")
    with (
        patch.object(HostScheduler, "eligible", eligible),
        patch.object(
            panel.rank_first.lazy_prefix, "choose_order", panel.high_order.order
        ),
    ):
        r = host.replay(choose, n, offset, history=history)
    return dict(
        signal="history" if history else "registered",
        n=n,
        offset=offset,
        mode=mode,
        **r,
        **dispatch.counts,
    )


def _trial(args):
    return host_trial(*args)


def host_panel(workers):
    # Match the six-turn integer-page controls exactly. No wall times are reused.
    with (panel.OUT / "host_cal.csv").open(encoding="utf8", newline="") as stream:
        controls = {
            (r["signal"], int(r["n"]), int(r["offset"])): r
            for r in csv.DictReader(stream)
            if r["method"] == "Ours"
        }
    cases = [
        (mode, n, start, history)
        for n in (256, 128)
        for history in (False, True)
        for start in (0, 256, 512, 768)
        for mode in MODES
    ]
    with ProcessPoolExecutor(workers) as pool:
        for r in pool.map(_trial, cases):
            if r["mode"] == "base":
                ref = controls[r["signal"], r["n"], r["offset"]]
                for key in (
                    "J_us",
                    "read_pages",
                    "admission_us",
                    "issues",
                    "p99_us",
                    "reread_pages",
                ):
                    if int(ref[key]) != r[key]:
                        raise ValueError(f"host control mismatch for {key}")
            yield r


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("protocol", choices=("p1", "host"))
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    lab.selection.verify_lock()
    OUT.mkdir(exist_ok=True)
    rows = []
    for r in p1_panel() if args.protocol == "p1" else host_panel(args.workers):
        rows.append(r)
        print(
            r.get("source", r.get("signal")), r["n"], r["mode"], r["J_us"], flush=True
        )
    lab.bench.write_csv(OUT / f"current_{args.protocol}.csv", rows)


if __name__ == "__main__":
    main()
