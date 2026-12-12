"""Compare planners under identical return and dispatch rules on frozen CPU cells."""
from dataclasses import replace
import csv
import json
import statistics
from unittest.mock import patch

from refresh_eval import (HERE, OUT, SOURCES, METRICS, cpu, digest, prefix_solver,
                          scheduling_variants, simulator)


POLICIES = ("Marginal+guard", "MDD-Exact", "MDD-Exact+guard", "E", "E+guard", "Ours")


def with_guard(policy, jobs, cap, delta):
    selected = cpu.decide(policy, jobs, cap, delta)
    candidate = prefix_solver.page.fixed(jobs, cap, selected.order, delta)
    assert selected.keep == candidate.keep and not any(selected.delay)
    order = sorted(range(len(jobs)), key=lambda i: jobs[i][2])
    by_return = prefix_solver.page.fixed(jobs, cap, order, delta)
    if by_return.cost == 0 or by_return.cost < candidate.cost:
        return replace(selected, order=by_return.order, keep=by_return.keep)
    return selected


def replay(seq, meta, policy):
    guard = policy.endswith("+guard")
    with patch.object(simulator, "decide", with_guard if guard else cpu.decide):
        result = simulator.simulate(
            seq, meta["capacity_pages"], meta["page_us"],
            policy.removesuffix("+guard"), batch=16, profile="paired", mode="soft",
            refresh_on_return=True, respect_order=True)
    assert result["peak_pages"] <= meta["capacity_pages"]
    return result


def main():
    reference = json.loads((OUT / "manifest.json").read_text())
    for module in (prefix_solver, simulator, scheduling_variants, cpu):
        assert digest(module.__file__) == reference["source_sha256"][module.__name__]
    with (OUT / "cells.csv").open(newline="") as f:
        ours = {(r["dataset"], r["pack"], int(r["concurrency"]), int(r["capacity_pages"]),
                 int(r["page_us"])): r for r in csv.DictReader(f) if r["arm"] == "guard+refresh+order"}
    rows = []
    for name in SOURCES:
        source = HERE.parent / "data" / (name + ".json.gz")
        assert digest(source) == reference["data_sha256"][name]
        _, packs = cpu.load_dataset(source)
        for file in sorted((HERE / "results" / name / "cells").glob("*.json")):
            cell = json.loads(file.read_text())
            m = cell["case"]
            seq = packs[m["pack"]][:m["concurrency"]]
            ref = ours.pop((m["dataset"], m["pack"], len(seq), m["capacity_pages"], m["page_us"]))
            for policy in POLICIES:
                result = replay(seq, m, policy)
                if policy == "Ours":
                    assert all(result[k] == int(ref[k]) for k in METRICS)
                rows.append(dict(**m, policy=policy, **{k: result[k] for k in METRICS},
                                 return_replans=result["return_replans"],
                                 v1_policy_J_us=cell["runs"][policy.removesuffix("+guard")]["J_us"],
                                 Ours_minus_policy_us=int(ref["J_us"]) - result["J_us"],
                                 Ours_minus_policy_p95_us=int(ref["p95_us"]) - result["p95_us"]))
        cpu.write_csv(OUT / "matched.csv", rows)
        print(name, len(rows), "checks", flush=True)
    assert not ours and len(rows) == 122 * len(POLICIES)
    summaries = []
    for name in ["all"] + sorted({r["dataset"] for r in rows}):
        for policy in POLICIES:
            group = [r for r in rows if name in ("all", r["dataset"]) and policy == r["policy"]]
            ds = [r["Ours_minus_policy_us"] for r in group]
            total = sum(r["J_us"] for r in group)
            base = sum(r["v1_policy_J_us"] for r in group)
            summaries.append(dict(dataset=name, policy=policy, n=len(group),
                                  v1_J_us=base, J_us=total, read_pages=sum(r["read_pages"] for r in group),
                                  reduction_vs_own_v1_pct=round(100*(1-total/base), 5),
                                  Ours_wins=sum(x < 0 for x in ds), ties=ds.count(0),
                                  Ours_losses=sum(x > 0 for x in ds),
                                  Ours_reduction_pct=round(-100*sum(ds)/total, 5),
                                  median_delta_us=statistics.median(ds),
                                  Ours_p95_worse=sum(r["Ours_minus_policy_p95_us"] > 0 for r in group)))
    cpu.write_csv(OUT / "matched_summary.csv", summaries)
    cpu.write_json(OUT / "matched_manifest.json", dict(
        runs=len(rows), driver_sha256=digest(__file__), reference_manifest_sha256=digest(OUT / "manifest.json"),
        execution="paired soft, batch 16, replan on uncovered returns, respect planned read order",
        by_return_guard=["Ours", "Marginal+guard", "E+guard", "MDD-Exact+guard"], unmodified_order_rules=["E", "MDD-Exact"]))


if __name__ == "__main__":
    main()
