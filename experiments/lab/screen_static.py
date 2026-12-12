"""Quick order-quality and planning-time checks on frozen calibration inputs."""

from functools import partial
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns
from unittest.mock import patch

import engine as e
import select_main

# Legacy validation prepends an archive with a different run.py. Do not
# propagate that lookup order to spawned CPU workers.
with patch.object(sys, "path", [str(e.LAB.parent), *sys.path]):
    from lab import validation


def checked_plan(jobs, cap, delta, choice):
    """Score only the proposed order. Preserve any disagreement about retention."""
    size = len(jobs)
    if (
        len(choice.order) != size
        or any(type(i) is not int for i in choice.order)
        or sorted(choice.order) != list(range(size))
        or len(choice.keep) != size
        or len(choice.delay) != size
        or any(type(k) is not int or not 0 <= k <= j[1] for k, j in zip(choice.keep, jobs))
        or any(type(d) is not int or d < 0 for d in choice.delay)
    ):
        raise ValueError("Invalid decision order, keep or delay")
    plan = e.page.fixed(jobs, cap, choice.order, delta)
    if validation.waiting_area(jobs, plan.starts) != plan.cost:
        raise ValueError("Ordered wait disagrees with the reconstructed timeline")
    return plan


def fresh(name, decide):
    if validation.digest(validation.INPUT) != validation.FRESH_SHA256:
        raise ValueError("Unexpected fresh900 input")
    cases = validation.read(validation.INPUT)
    if [int(r["case"]) for r in cases] != list(range(900)):
        raise ValueError("Incomplete fresh900 input")
    for case in cases:
        jobs = tuple(map(tuple, json.loads(case["jobs"])))
        cap, d, opt = (int(case[k]) for k in ("capacity", "delta", "OPT"))
        choice = decide(jobs, cap, d)
        p = checked_plan(jobs, cap, d, choice)
        if p.cost < opt:
            raise ValueError(f"Below verified optimum for {name} in case {case['case']}")
        yield dict(
            case=int(case["case"]), seed=int(case["seed"]), n=len(jobs), method=name,
            F=p.cost, OPT=opt, gap=p.cost - opt, order=json.dumps(p.order),
            keep=json.dumps(choice.keep), fixed_keep=json.dumps(p.keep),
            keep_mismatch=int(tuple(choice.keep) != p.keep), delay_nonzero=int(any(choice.delay)),
        )


def timed(name, decide):
    cal, d = select_main.calibration("copilot")
    if len(cal) < 128:
        raise ValueError("Incomplete Copilot calibration pack")
    cap = round(e.cpu.calibrated_capacity(cal, 128) * 0.5)
    state = [s[5] for s in cal[:128]]
    hot = e.simulator.warm([t.pages for t in state], cap)
    jobs = tuple((t.pages, h, t.gap, t.estimate) for t, h in zip(state, hot))
    for repeat in range(4):
        start = perf_counter_ns()
        choice = decide(jobs, cap, d)
        ms = (perf_counter_ns() - start) / 1e6
        p = checked_plan(jobs, cap, d, choice)
        if repeat:
            yield dict(
                data="copilot", n=128, cap_x=0.5, turn=6, method=name, repeat=repeat,
                ms=ms, F_us=p.cost, keep_mismatch=int(tuple(choice.keep) != p.keep),
                delay_nonzero=int(any(choice.delay)),
            )


def measure(name: str, path: Path | None, folder: Path) -> dict[str, int | float]:
    """Write per-case and per-repeat evidence for one built-in or trusted plugin."""
    folder.mkdir(parents=True, exist_ok=True)
    decide = e.plugin(path, e.sha(path)).decide if path else partial(e.methods.decide, name)
    rows = list(fresh(name, decide))
    validation.write(folder / "fresh.csv", rows)
    records = list(timed(name, decide))
    validation.write(folder / "timing.csv", records)
    if len({r["F_us"] for r in records}) != 1:
        raise ValueError("Inconsistent repeated ordered cost on the same calibration snapshot")
    return dict(
        cases=len(rows), hits=sum(r["gap"] == 0 for r in rows), total_F=sum(r["F"] for r in rows),
        keep_mismatch=sum(r["keep_mismatch"] for r in rows),
        delay_nonzero=sum(r["delay_nonzero"] for r in rows),
        median_ms=median(r["ms"] for r in records), F128_us=records[0]["F_us"],
        keep_mismatch128=sum(r["keep_mismatch"] for r in records),
    )
