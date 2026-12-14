"""Paired P1 prediction perturbations. Cases count conditions before seed replication."""

from collections import defaultdict
from itertools import product
from math import isfinite
from statistics import fmean


def summarize(rows: list[dict]) -> list[dict]:
    """Sum pack waits within each seed, then weight seeds equally."""
    runs: dict[tuple[str, int], dict[tuple[str, str], float]] = defaultdict(dict)
    configs: dict[str, tuple] = {}
    seeds: dict[str, set[int]] = defaultdict(set)
    methods = set()
    for row in rows:
        scenario, seed = row["scenario"], row["seed"]
        condition, method = row["condition"], row["method"]
        config = tuple(row[k] for k in ("dataset", "pack", "n", "cap_x", "speed_x"))
        if configs.setdefault(condition, config) != config or row["recoveries"] != row["n"] * 6:
            raise ValueError(f"Condition mismatch: {condition}")
        if not isinstance(seed, int) or (scenario == "clean" and seed != 0):
            raise ValueError(f"Invalid seed: {scenario}, {seed}")
        run = runs[scenario, seed]
        if (condition, method) in run:
            raise ValueError(f"Duplicate: {scenario}, {seed}, {condition}, {method}")
        wait = row["J_us"]
        if not isfinite(wait) or wait < 0:
            raise ValueError(f"Invalid J_us: {wait}")
        run[condition, method] = wait
        seeds[scenario].add(seed)
        methods.add(method)

    if ("clean", 0) not in runs or not {"Ours", "MDD-Base", "MDD-Exact"} <= methods:
        raise ValueError("Missing clean run or required method")
    expected = set(product(configs, methods))
    for key, run in runs.items():
        if run.keys() != expected:
            raise ValueError(f"Incomplete condition/method matrix: {key}")

    groups: dict[tuple[str, float | str], list[str]] = defaultdict(list)
    for condition in sorted(configs):
        dataset, _, _, cap, _ = configs[condition]
        for group in product((dataset, "ALL"), (cap, "ALL")):
            groups[group].append(condition)

    result = []
    for (dataset, cap), cases in groups.items():
        for scenario in sorted(seeds):
            samples = [runs[scenario, seed] for seed in sorted(seeds[scenario])]
            totals = {
                method: [sum(run[c, method] for c in cases) for run in samples]
                for method in sorted(methods)
            }
            mdd, ours = fmean(totals["MDD-Base"]), fmean(totals["Ours"])
            for method, values in totals.items():
                mean = fmean(values)
                clean = sum(runs["clean", 0][c, method] for c in cases)
                diffs = [run[c, method] - run[c, "MDD-Base"] for run in samples for c in cases]
                result.append(dict(
                    scenario=scenario, dataset=dataset, cap_x=cap, method=method,
                    cases=len(cases), seeds=len(samples), mean_J_us=mean,
                    min_J_us=min(values), max_J_us=max(values),
                    delta_vs_clean_pct=100 * (mean / clean - 1) if clean else None,
                    gain_vs_mdd_pct=100 * (1 - mean / mdd) if mdd else None,
                    gain_vs_ours_pct=100 * (1 - mean / ours) if ours else None,
                    wins=sum(d < 0 for d in diffs), ties=diffs.count(0),
                    losses=sum(d > 0 for d in diffs),
                ))
    return result
