"""Calibrate once on original cal packs only. No test turn enters selection."""

import csv
import io
import platform
import statistics as stats
import sys
from time import perf_counter_ns
from unittest.mock import patch

import engine as e
import matrix

ROOT = e.LAB / "selection"
SOURCES = ("copilot", "freeinference_xl", "tracelab_xl")
CANDIDATES = ("Ours", "MDD-Guard", "Return-Guide", "Return-W3", "HotBeam-W3")
BUDGET_MS = 100
RULE = dict(
    data=SOURCES,
    candidates=CANDIDATES,
    budget_ms=BUDGET_MS,
    repetitions=3,
    n=[12, 32],
    capacities=[0.5, 0.75, 1.0],
    speed=1,
    batch=16,
    timing="One process. Median of three full plans, N=128 Copilot cal, sixth turn 0.5 capacity. Warm up once, rotate.",
    selection="Within nominal timing budget, minimize unweighted mean across sources of sum J / sum MDD-Base J. Ties by timing then name. If none within budget stop.",
    scope="Offline experiment budget, not a production SLA. Other load can affect timing. Original cal only.",
    cpu=platform.processor(),
    python=sys.version,
    script=e.sha(e.LAB / "select_main.py"),
    input_hashes={s: e.sha(matrix.resolve(s)) for s in SOURCES},
    code={m: e.sources(m) for m in CANDIDATES + ("MDD-Base",)},
)


def write(name, rows):
    output = io.StringIO()
    w = csv.DictWriter(output, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
    (ROOT / name).write_text(output.getvalue(), encoding="utf8", newline="")


def calibration(s):
    doc, packs = e.dataset(matrix.resolve(s), RULE["input_hashes"][s])
    return packs["cal"], doc["baseline_page_us"]


def timed():
    rows = []
    for s in SOURCES:
        cal, d = calibration(s)
        for n in [128, 64] if len(cal) >= 128 else [64]:
            for x in [0.5, 2.0]:
                cap = round(e.cpu.calibrated_capacity(cal, n) * x)
                state = [q[5] for q in cal[:n]]
                hot = e.simulator.warm([t.pages for t in state], cap)
                jobs = [(t.pages, h, t.gap, t.estimate) for t, h in zip(state, hot)]
                for i in range(-1, RULE["repetitions"]):
                    for method in CANDIDATES[i:] + CANDIDATES[:i]:
                        start = perf_counter_ns()
                        plan = e.methods.decide(method, jobs, cap, d)
                        ms = (perf_counter_ns() - start) / 1e6
                        if i >= 0:
                            cost = e.page.fixed(jobs, cap, plan.order, d).cost
                            rows.append(
                                dict(
                                    data=s,
                                    n=n,
                                    cap_x=x,
                                    turn=6,
                                    method=method,
                                    repeat=i + 1,
                                    ms=ms,
                                    F_us=cost,
                                )
                            )
                write("timing.csv", rows)
                print(s, n, x, flush=True)
    return rows


def choose(rows):
    timing = {
        m: stats.median(
            float(r["ms"])
            for r in rows
            if int(r["n"]) == 128 and float(r["cap_x"]) == 0.5 and r["method"] == m
        )
        for m in CANDIDATES
    }
    allowed = [m for m in CANDIDATES if timing[m] <= BUDGET_MS]
    if not allowed:
        raise RuntimeError("No method within offline budget")
    print("median ms", timing, "eligible", allowed, flush=True)
    records = []
    ratios: dict[str, list[float]] = {m: [] for m in allowed}
    for s in SOURCES:
        cal, d = calibration(s)
        totals = dict.fromkeys(["MDD-Base", *allowed], 0)
        for n in RULE["n"]:
            for x in RULE["capacities"]:
                cap = round(e.cpu.calibrated_capacity(cal, n) * x)
                for m in totals:

                    def call(_policy, jobs, capacity, step, method=m):
                        return e.methods.decide(method, jobs, capacity, step)

                    with patch.object(e.simulator, "decide", call):
                        r = e.simulator.simulate(
                            cal[:n], cap, d, e.methods.policy(m), batch=16, profile="paired", mode="soft"
                        )
                    totals[m] += r["J_us"]
                    records.append(
                        dict(data=s, n=n, cap_x=x, method=m, J_us=r["J_us"], replans=r["replans"])
                    )
        for m in allowed:
            ratios[m].append(totals[m] / totals["MDD-Base"])
        write("calibration.csv", records)
    scores = {m: stats.mean(ratios[m]) for m in allowed}
    main = min(allowed, key=lambda m: (scores[m], timing[m], m))
    return dict(
        main=main,
        median_ms=timing,
        source_ratios=ratios,
        macro_ratio=scores,
        checksums={f: e.sha(ROOT / f) for f in ("protocol.json", "timing.csv", "calibration.csv")},
    )


def verify_lock():
    """Verify the archived timing environment and the live planner dependencies separately."""
    protocol = matrix.read(ROOT / "protocol.json")
    result = matrix.read(ROOT / "lock.json")
    if not all(e.sha(ROOT / f) == h for f, h in result["checksums"].items()):
        raise ValueError("Selection record changed")
    if e.sha(ROOT / "driver.py.txt") != protocol["script"]:
        raise ValueError("Missing original calibration driver")
    for k, v in RULE.items():
        if k not in ("script", "cpu", "python") and e.digest(protocol[k]) != e.digest(v):
            raise ValueError(f"Selection no longer matches {k}. Use a new selection directory.")
    with (ROOT / "timing.csv").open(encoding="utf8") as src:
        samples = list(csv.DictReader(src))
    with (ROOT / "calibration.csv").open(encoding="utf8") as src:
        cal = list(csv.DictReader(src))
    times = {
        m: stats.median(
            float(r["ms"])
            for r in samples
            if r["n"] == "128" and float(r["cap_x"]) == 0.5 and r["method"] == m
        )
        for m in CANDIDATES
    }

    def total(s, m):
        return sum(int(r["J_us"]) for r in cal if r["method"] == m and r["data"] == s)

    ratios = {
        m: [total(s, m) / total(s, "MDD-Base") for s in SOURCES]
        for m in CANDIDATES
        if times[m] <= BUDGET_MS
    }
    scores = {m: stats.mean(v) for m, v in ratios.items()}
    winner = min(scores, key=lambda m: (scores[m], times[m], m))
    if (times, ratios, scores, winner) != (
        result["median_ms"],
        result["source_ratios"],
        result["macro_ratio"],
        result["main"],
    ):
        raise ValueError("Selection does not reconcile with the saved measurements")
    return result


def main():
    lock = ROOT / "lock.json"
    protocol = ROOT / "protocol.json"
    if lock.exists():
        print(verify_lock())
        return
    if protocol.exists() and e.digest(matrix.read(protocol)) != e.digest(RULE):
        raise ValueError("Protocol changed. Preserve the previous selection and use a new directory.")
    if not protocol.exists():
        matrix.dump(protocol, RULE)
        (ROOT / "driver.py.txt").write_bytes((e.LAB / "select_main.py").read_bytes())
    matrix.dump(lock, choose(timed()))
    print(verify_lock())


if __name__ == "__main__":
    main()
