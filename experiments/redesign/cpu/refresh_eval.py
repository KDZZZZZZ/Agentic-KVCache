"""Frozen Ours versus three independent interventions on the 122 P1/P2 conditions."""
import hashlib
import importlib.util
from itertools import permutations, product
import json
from pathlib import Path
import statistics
import sys
from unittest.mock import patch

import run as cpu
import scheduling_variants
import prefix_solver
import simulator

HERE = Path(__file__).resolve().parent
FROZEN = HERE.parents[1] / "frozen-v1"
OUT = HERE / "results/refresh"
METRICS = ("J_us", "p95_us", "max_us", "sum_jct_us", "makespan_us", "read_pages",
           "evicted_pages", "overridden_pages", "capacity_refusals", "recoveries", "replans")
CHANGES = ("guard", "refresh", "order")
SOURCES = ("lmcache", "freeinference", "tracelab")


def load_original():
    spec = importlib.util.spec_from_file_location("prefix_v1", FROZEN / "prefix_solver.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


original = load_original()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def label(arm):
    return "+".join(k for k, enabled in zip(CHANGES, arm) if enabled) or "v1"


def run_arm(seq, meta, arm, *, callback=None, trace=False, check_incumbent=False):
    guard, refresh, respect = arm
    solver = prefix_solver.solve_with_prefixes if guard else original.solve_with_prefixes
    stats = dict(calls=0, zero=0, return_better=0, free_better=0, positive_ties=0, saved_us=0)

    def audited(jobs, cap, delta):
        proposal = solver(jobs, cap, delta)
        by_return = sorted(range(len(jobs)), key=lambda i: jobs[i][2])
        baseline = prefix_solver.page.fixed(jobs, cap, by_return, delta)
        stats["calls"] += 1
        if baseline.cost == 0:
            stats["zero"] += 1
        elif proposal.cost > baseline.cost:
            stats["return_better"] += 1
            stats["saved_us"] += proposal.cost - baseline.cost
        elif proposal.cost < baseline.cost:
            stats["free_better"] += 1
        else:
            stats["positive_ties"] += 1
        return proposal

    with patch.object(scheduling_variants, "solve_with_prefixes", audited if check_incumbent else solver):
        result = simulator.simulate(
            seq, meta["capacity_pages"], meta["page_us"], "Ours", batch=16,
            mode="soft", profile="paired", actions=trace, respect_order=respect,
            refresh_on_return=callback if callback is not None else bool(refresh),
            trace_plans=trace)
    if check_incumbent:
        assert stats["calls"] == result["replans"]
    assert result["peak_pages"] <= meta["capacity_pages"]
    assert result.get("return_replans", 0) <= result["recoveries"]
    return result, stats


def case_study(seq, meta):
    times = (63_765_500, 64_413_500)
    old, _ = run_arm(seq, meta, (0, 0, 0), trace=True)
    once, _ = run_arm(seq, meta, (0, 0, 0), trace=True,
                      callback=lambda now, arrivals: now == times[1])
    assert once["return_replans"] == 1
    out = []
    for e in once["events"]:
        if e["event"] != "plan" or e["at"] not in times:
            continue
        ids, jobs = e["pending"], e["jobs"]
        assert ids == [5, 14, 15]
        for perm in permutations(range(len(ids))):
            plan = prefix_solver.page.fixed(jobs, e["cap"], perm, meta["page_us"])
            order = [ids[j] for j in perm]
            out.append(dict(time_us=e["at"], capacity=e["cap"], jobs=json.dumps(jobs),
                            order=json.dumps(order), J_us=plan.cost, chosen=order == e["order"],
                            keep=json.dumps(plan.keep)))
    assert len(out) == 12
    for t in times:
        plans = [r for r in out if r["time_us"] == t]
        assert [r["J_us"] for r in plans if r["chosen"]] == [min(r["J_us"] for r in plans)]
    cpu.write_csv(OUT / "snapshot_orders.csv", out)
    waits = []
    for name, result in (("v1", old), ("one_time", once)):
        for e in result["events"]:
            if e["event"] == "resume":
                waits.append(dict(arm=name, session=e["i"], turn=e["turn"], due_us=e["due"],
                                  at_us=e["at"], wait_us=e["at"] - e["due"]))
    cpu.write_csv(OUT / "case_waits.csv", waits)
    cpu.write_json(OUT / "case.json", {
        "case": meta, "forced_refresh_us": times[1],
        "v1": {k: old[k] for k in METRICS}, "one_time": {k: once[k] for k in METRICS},
        "batches_to_15": sum(e["event"] == "read_start" and e["i"] == 15
                             and times[0] <= e["at"] < times[1] for e in old["events"]),
        "discarded_from_15": sum(e["pages"] for e in old["events"]
                                 if e["event"] == "evict" and e["i"] == 15 and e["at"] >= times[1])})


def summarize(rows):
    out = []
    for dataset in ["all"] + sorted({r["dataset"] for r in rows}):
        for arm in dict.fromkeys(r["arm"] for r in rows):
            group = [r for r in rows if r["arm"] == arm and dataset in ("all", r["dataset"])]
            diffs = [r["delta_J_us"] for r in group]
            summary = dict(dataset=dataset, arm=arm, cells=len(group), wins=sum(x < 0 for x in diffs),
                           ties=diffs.count(0), losses=sum(x > 0 for x in diffs),
                           median_delta_us=statistics.median(diffs), best_delta_us=min(diffs),
                           worst_delta_us=max(diffs))
            for k in ("J_us", "read_pages", "replans", "return_replans", "overridden_pages", "sum_jct_us"):
                summary[k] = sum(r[k] for r in group)
            for k in ("p95_us", "max_us"):
                summary[k + "_worse"] = sum(r["delta_" + k] > 0 for r in group)
            ref = summary["J_us"] - sum(diffs)
            summary["J_reduction_pct"] = round(-100 * sum(diffs) / ref, 5) if ref else 0
            out.append(summary)
    cpu.write_csv(OUT / "summary.csv", out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sources, data, rows, audits = {}, {}, [], []
    for module in (prefix_solver, simulator, scheduling_variants, original, cpu):
        sources[module.__name__] = digest(module.__file__)
    for name in SOURCES:
        folder = HERE / "results" / name
        workload = HERE.parent / "data" / (name + ".json.gz")
        manifest = json.loads((folder / "manifest.json").read_text())
        data[name] = digest(workload)
        assert data[name] == manifest["dataset_sha256"]
        for f in (FROZEN / "prefix_solver.py", FROZEN / "simulator.py",
                  HERE / "scheduling_variants.py", cpu.ARCHIVE / "policies.py",
                  cpu.ARCHIVE / "page.py", cpu.ARCHIVE / "paper_policies.py"):
            assert digest(f) == manifest["source_sha256"][f.name], f
        _, sets = cpu.load_dataset(workload)
        for file in sorted((folder / "cells").glob("*.json")):
            cell = json.loads(file.read_text())
            meta = cell["case"]
            base = cell["runs"]["Ours"]
            seq = sets[meta["pack"]][:meta["concurrency"]]
            if name == "freeinference" and file.stem == "test2__n16__c1__b1":
                case_study(seq, meta)
            for arm in product((False, True), repeat=3):
                result, stats = run_arm(seq, meta, arm, check_incumbent=not any(arm))
                if not any(arm):
                    assert all(result[k] == base[k] for k in METRICS), (file, result["J_us"], base["J_us"])
                    audits.append(dict(**meta, **stats))
                row = dict(**meta, arm=label(arm), **{k: result[k] for k in METRICS},
                           return_replans=result.get("return_replans", 0))
                for k in ("J_us", "max_us", "p95_us", "read_pages", "replans", "sum_jct_us"):
                    row["delta_" + k] = result[k] - base[k]
                rows.append(row)
        cpu.write_csv(OUT / "cells.csv", rows)
        cpu.write_csv(OUT / "incumbent.csv", audits)
        summarize(rows)
        print(name, len(audits), "conditions checked", flush=True)
    if len(audits) != 122 or len(rows) != 976:
        raise RuntimeError("Unexpected experiment size")
    cpu.write_json(OUT / "manifest.json", dict(cases=len(audits), runs=len(rows), data_sha256=data,
                   source_sha256=sources, driver_sha256=digest(__file__), metrics_checked=METRICS,
                   flags=CHANGES, settings=dict(batch=16, profile="paired", mode="soft"),
                   single_intervention="Only in case.json. Never used for the main arms."))


if __name__ == "__main__":
    main()
