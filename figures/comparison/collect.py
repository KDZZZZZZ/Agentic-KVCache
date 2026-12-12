"""Re-run all policies using one CPU replay protocol. Original experiments are read only."""

import argparse
import csv
import json
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from unittest.mock import patch

from catalog import ALL, BASES, DATA, HERE, PROBES

EXP = HERE.parents[1] / "experiments"
TD = EXP / "time-domain"
sys.path[:0] = [str(TD), str(TD / "refinement")]
import replay_trials as rt  # noqa: E402
import search  # noqa: E402
import time_solver as ts  # noqa: E402

ORIGINAL_BOUND = ts.TimeEvaluator.lower_bound
FIELDS = (
    "J_us",
    "max_us",
    "p95_us",
    "p99_us",
    "zeros",
    "recoveries",
    "read_pages",
    "evicted_pages",
    "peak_pages",
    "overridden_pages",
    "capacity_refusals",
    "replans",
    "makespan_us",
    "sum_jct_us",
    "hint_denials",
    "p50_us",
)


def linear_bound(state, kind):
    if kind != "full":
        raise ValueError(kind)
    return ORIGINAL_BOUND(state, "linear")


def run_one(method, sessions, meta):
    policy = method if method in BASES or method in ("MDD-Exact", "E", "Marginal") else "Ours"
    name = method.replace(" / Linear", "").replace(" + JIT0", "").replace(" + Head", "")

    def decide(policy, jobs, capacity, delta):
        if method == "EDD-Exact":
            return rt.cpu.decide("D", jobs, capacity, delta)
        if policy != "Ours":
            return rt.cpu.decide(policy, jobs, capacity, delta)
        plan = search.solve(name, jobs, capacity, delta)
        if method == "Ours + Head":
            plan = search.repair(jobs, capacity, delta, plan, head_only=True)
        delays = (0,) * len(jobs)
        if method.endswith(" + JIT0") and plan.cost == 0:
            delays = tuple(max(0, w - (n - r) * delta) for n, r, w, u in jobs)
        return rt.Decision(plan.order, plan.keep, delays)

    linear = (
        patch.object(ts.TimeEvaluator, "lower_bound", linear_bound)
        if method.endswith(" / Linear")
        else nullcontext()
    )
    with linear, patch.object(rt.simulator, "decide", decide):
        decide(policy, [(1, 0, 0, 1)], 1, 1)
        result = rt.simulator.simulate(
            sessions, meta["capacity_pages"], meta["page_us"], **{**rt.OPTIONS, "policy": policy}
        )
    result.pop("events")
    if result["peak_pages"] > meta["capacity_pages"] or result["recoveries"] != sum(map(len, sessions)):
        raise AssertionError((method, meta))
    return dict(**meta, method=method, **result)


def cell(task):
    i, methods, meta, sessions, _ = task
    start = (i * 13) % len(methods)
    by_name = {m: run_one(m, sessions, meta) for m in methods[start:] + methods[:start]}
    return [by_name[m] for m in methods]


def sources(provenance):
    files = [
        HERE / "collect.py",
        HERE / "catalog.py",
        TD / "refinement" / "results" / "replay_cells.csv",
    ]
    for folder in (TD, TD / "refinement"):
        path = folder / "results" / "replay_manifest.json"
        files.append(path)
        old = json.loads(path.read_text(encoding="utf8"))
        for key, reference in provenance.items():
            if old[key] != reference:
                raise ValueError(f"Frozen inputs changed: {key}")
        for file, expected in old["source_sha256"].items():
            if rt.digest(TD / file) != expected:
                raise ValueError(file)
            files.append(TD / file)
    for name, source in provenance["frozen"].items():
        path = rt.CPU / "results" / name / "runs.csv"
        if rt.digest(path) != source["runs_sha256"]:
            raise ValueError(path)
        files.append(path)
    return {p.relative_to(HERE.parents[1]).as_posix(): rt.digest(p) for p in files}


def validate(rows):
    index = {(r["dataset"], r["cell"], r["method"]): r for r in rows}
    if len(index) != len(ALL) * 122 or len(rows) != len(index):
        raise AssertionError("Duplicate or absent paired condition")
    paths = [rt.CPU / "results" / name / "runs.csv" for name in rt.DATASETS]
    paths.extend(p / "results" / "replay_cells.csv" for p in (TD, TD / "refinement"))
    checked = set()
    for path in paths:
        with path.open(encoding="utf8", newline="") as f:
            for ref in csv.DictReader(f):
                name = ref.get("method", ref.get("policy"))
                code = rt.cpu.cell_key(
                    ref["pack"],
                    int(ref["concurrency"]),
                    float(ref["capacity_multiple"]),
                    float(ref["speed_multiple"]),
                )
                key = (ref["dataset"], code, name)
                row = index[key]
                for col in (*FIELDS, "capacity_pages", "page_us"):
                    if int(ref[col]) != row[col]:
                        raise ValueError((key, col, row[col], ref[col]))
                checked.add(key)
    if {key for key in index if key[-1] not in PROBES} != checked:
        raise AssertionError("Reference coverage mismatch")
    return len(checked)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    cases, meta = rt.tasks(ALL)
    hashes = sources(meta)
    # Start the slow large-session packs early to avoid a long tail.
    cases.sort(key=lambda task: -task[2]["concurrency"])
    result = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, block in enumerate(pool.map(cell, cases), 1):
            result.extend(block)
            if i % 20 == 0:
                print("Completed", i, "conditions", flush=True)
    verified = validate(result)
    if sources(meta) != hashes:
        raise RuntimeError("Source changed during collection")
    meta.update(
        python=platform.python_version(),
        workers=args.workers,
        options=rt.OPTIONS,
        method_order=ALL,
        exploratory=PROBES,
        compared_reference_rows=verified,
        rows=len(result),
        sources=hashes,
    )
    DATA.mkdir(exist_ok=True)
    rt.cpu.write_csv(DATA / "cells.csv", result)
    (DATA / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")
    print(len(result), "rows.", verified, "paired method observations verified against references.")


if __name__ == "__main__":
    main()
