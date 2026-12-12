"""Cross-check saved workload summaries, paired CPU results and prior P3 outcomes."""

import csv
import gzip
import runpy
from collections import defaultdict
from math import isclose

import engine as e
import matrix

REDESIGN = e.methods.CPU.parent
CPU = e.methods.CPU / "results"
REFRESH = CPU / "refresh"
M1 = REDESIGN / "m1"
FILES = {}


def read(path):
    FILES[e.relative(path)] = e.sha(path)
    stream = (
        gzip.open(path, "rt", encoding="utf8") if path.suffix == ".gz" else path.open(encoding="utf8")
    )
    with stream as f:
        return list(csv.DictReader(f))


def workload():
    describe = runpy.run_path(str(M1 / "local_sources.py"))["describe"]
    sources, profiles = [], []
    for name in e.BASE_DATA:
        source, groups = describe(name)
        sources.append(source)
        profiles.extend(groups)
    for name, table in (("local_sources", sources), ("local_profiles", profiles)):
        actual = read(M1 / "results" / f"{name}.csv")
        assert actual == [{k: str(v) for k, v in row.items()} for row in table], name
    hist = read(M1 / "results/copilot_cdf.csv")
    bins = read(M1 / "results/copilot_5min.csv")
    assert len(bins) == 7 * 24 * 12
    stats = {}
    for row in read(M1 / "results/copilot_summary.csv"):
        key = row["series"]
        slots = [(int(r["n"]), int(r["duration_us"])) for r in hist if r["series"] == key]
        duration = sum(d for n, d in slots)
        assert duration == 7 * 86400 * 10**6
        assert (
            max(n for n, d in slots if d) == int(row["peak"]) == max(int(b[key + "_max"]) for b in bins)
        )
        assert isclose(sum(n * d for n, d in slots) / duration, float(row["mean"]), abs_tol=1e-6)
        for n in [128, 1024]:
            pct = sum(d for k, d in slots if k >= n) * 100 / duration
            assert isclose(pct, float(row[f"at_least_{n}_pct"]), abs_tol=1e-6)
        stats[key] = dict(peak=int(row["peak"]), ge128_pct=float(row["at_least_128_pct"]))
    return dict(local_profiles=len(profiles), week=stats)


def cell(r):
    return (r["dataset"], r["pack"], int(r["concurrency"]), int(r["capacity_pages"]), int(r["page_us"]))


def paired():
    result = {}
    for data in e.BASE_DATA:
        rows = read(REFRESH / data / "runs.csv")
        block = {(cell(r), r["policy"]): int(r["J_us"]) for r in rows}
        assert len(block) == len(rows)
        cases = set(k for k, p in block)
        assert len(cases) * len(e.cpu.POLICIES) == len(block)
        assert all(int(r["recoveries"]) == 6 * int(r["concurrency"]) for r in rows)
        for r in read(REFRESH / data / "paired.csv"):
            assert block[cell(r), r["subject"]] - block[cell(r), r["control"]] == int(r["delta_J_us"])
        fixed = read(REFRESH / data / "fixed_order.csv")
        assert len({(cell(r), r["turn"]) for r in fixed}) == len(fixed) == 6 * len(cases)
        assert all(int(r["control_J_us"]) >= int(r["exact_J_us"]) for r in fixed)
        costs = {p: sum(block[k, p] for k in cases) for p in e.cpu.POLICIES}
        best = min(e.EXTERNAL, key=costs.__getitem__)
        result[data] = dict(
            conditions=len(cases),
            rows=len(rows),
            sum_J_us=costs,
            best_external=best,
            fixed_snapshots=len(fixed),
            both_zero_all=sum(max(block[k, p] for p in e.cpu.POLICIES) == 0 for k in cases),
        )
    return result


def controls():
    cells = read(REFRESH / "cells.csv")
    paired_rows = read(REFRESH / "matched.csv")
    guard = {cell(r): int(r["J_us"]) for r in cells if r["arm"] == "guard+refresh+order"}
    assert len({(cell(r), r["arm"]) for r in cells}) == len(cells) == 8 * len(guard) == 976
    assert len({(cell(r), r["policy"]) for r in paired_rows}) == len(paired_rows) == 6 * len(guard)
    assert all(guard[cell(r)] - int(r["J_us"]) == int(r["Ours_minus_policy_us"]) for r in paired_rows)
    assert {
        cell(r): int(r["J_us"])
        for d in e.BASE_DATA
        for r in read(REFRESH / d / "runs.csv")
        if r["policy"] == "Ours"
    } == guard
    decisions = CPU / "decision"
    oracle = read(decisions / "oracle_checks.csv")
    assert all(r["independent_free_opt"] == r["all_order_min"] for r in oracle)
    assert len(oracle) * 24 == len(read(decisions / "all_order_oracle.csv.gz"))
    prefixes = read(decisions / "prefixes.csv.gz")
    assert len(prefixes) == len(oracle) * 17
    alignment = read(decisions / "trace_path_alignment.csv")
    assert len(alignment) == 122 and all(int(r["mismatched_or_unpaired_calls"]) == 0 for r in alignment)
    calls = sum(int(r["E_calls"]) + int(r["ours_calls"]) for r in alignment)
    assert calls == len(read(decisions / "trace_decisions.csv.gz"))
    comparison = read(e.ROOT / "figures/comparison/data/cells.csv")
    by_case: dict[tuple, dict[str, int]] = defaultdict(dict)
    for r in comparison:
        by_case[cell(r)][r["method"]] = int(r["J_us"])
    assert len(comparison) == 122 * 34 and all(len(v) == 34 for v in by_case.values())
    return dict(
        arms=len(cells),
        matched=len(paired_rows),
        oracle=len(oracle),
        prefixes=len(prefixes),
        first_version_calls=calls,
        first_version_all_zero=sum(not any(v.values()) for v in by_case.values()),
    )


def hardware():
    pairs = [
        r for r in read(REDESIGN / "resource/results/refresh/pairs.csv") if r["control"] == "CacheWise"
    ]
    gpu = REDESIGN / "gpu/results"
    summary = {r["policy"]: r for r in read(gpu / "formal_summary.csv")}
    assert sum(int(r["cells"]) for r in summary.values()) == 24
    ours = [r for r in read(gpu / "audit.csv") if r["policy"] == "Ours" and r["phase"] == "formal"]
    counts = {
        k: sum(int(r[k]) for r in ours) for k in ["plans", "multi_missing_plans", "partial_keep_plans"]
    }
    changes = {
        k: round(100 * (float(summary["Ours"][k]) / float(summary["A"][k]) - 1), 3)
        for k in ["timed_gets", "mean_session_jct_s", "mean_return_to_first_ms"]
    }
    return dict(
        file_vs_cachewise={k: sum(int(r[k]) for r in pairs) for k in ("wins", "ties", "losses")},
        gpu_ours=counts,
        gpu_delta_pct=changes,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to keep checks enabled")
    out = dict(
        locked=matrix.verify(),
        workload=workload(),
        paired=paired(),
        controls=controls(),
        hardware=hardware(),
        sha256=FILES,
    )
    matrix.dump(e.LAB / "audit/paired.json", out)
    print(out["controls"], out["hardware"])
