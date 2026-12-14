"""Reconcile archived P1 whole-read panels with RF-Cut. Never invoke a planner."""
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FIRST = ROOT / "experiments/time-domain/first-action"
BASE = FIRST / "p1_whole/reports/d1ecdcf483515487/results"
CUT = FIRST / "rf_cut/d4d178ea1db2/results"
SCALE = FIRST / "rf_cut/bc2107a06bde/results"
COUNTS = {"P1a": 81, "P1b": 324, "P1c": 197, "P1d": 63, "P1b-immediate": 1944, "P1e": 378}
CONTROL = {"mdd": "MDD-Base", "ours": "Ours", "single": "Dynasearch-1T", "rf_auto": "RF@auto"}
CASE = ("panel", "dataset", "pack", "n", "cap_x", "speed_x", "capacity", "delta",
        "data_sha256", "offset", "turn")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def manifest(folder):
    data = json.loads((folder / "manifest.json").read_bytes())
    if data["batch"] != 0 or any(digest(ROOT / name) != expected
                                 for name, expected in (data.get("code") or data["sources"]).items()):
        raise ValueError(f"protocol or source mismatch: {folder}")
    return data


def read(folder, meta, panel):
    file = folder / f"{panel}.csv"
    if digest(file) != meta["files"][file.name]:
        raise ValueError(f"changed table: {file}")
    with file.open(encoding="utf8", newline="") as stream:
        for r in csv.DictReader(stream):
            turns = 1 if panel == "P1b-immediate" else 6
            if (r.get("section", panel) != panel or int(r["recoveries"]) != int(r["n"]) * turns
                    or int(r["peak_pages"]) > int(r["capacity"])
                    or (r["method"] != "TokenCake" and int(r["partial_reads"]))):
                raise ValueError(f"protocol violation: {file}")
            yield r


def match(rows, expected, count):
    groups: dict[tuple, dict] = defaultdict(dict)
    for r in rows:
        case = tuple(r.get(k, "0") for k in CASE)
        group = groups[r.get("scenario", "original"), r.get("seed", "0"), case]
        name = r["method"]
        if name in group:
            raise ValueError("duplicate method in condition")
        group[name] = r
    if len(groups) != count or any(set(group) != expected for group in groups.values()):
        raise ValueError("unequal matched sets")
    for group in groups.values():
        candidate = group["RF-Cut"]
        if "ours_us" in candidate:
            for column, name in CONTROL.items():
                key = "old_auto_us" if column == "rf_auto" else column + "_us"
                if candidate[key] != group[name]["J_us"]:
                    raise ValueError("RF-Cut paired to a different control")
    return groups


def gain(cost, control):
    return round(100 * (1 - cost / control), 6) if control else ""


def summarize(panel, scenario, dataset, samples):
    seeds = {seed for seed, _, _ in samples}
    cases = {case for _, case, _ in samples}
    if len(samples) != len(seeds) * len(cases):
        raise ValueError("incomplete scenario by seed")
    groups = [g for _, _, g in samples]
    costs = {name: [int(g[name]["J_us"]) for g in groups] for name in groups[0]}
    totals = {name: sum(values) for name, values in costs.items()}
    for name in sorted(costs, key=totals.__getitem__):
        records = [g[name] for g in groups]
        row = dict(panel=panel, scenario=scenario, dataset=dataset, method=name,
                   strict=int(name != "TokenCake"), conditions=len(cases), seeds=len(seeds),
                   wait_s=round(totals[name] / len(seeds) / 1e6, 6))
        for tag, ref in CONTROL.items():
            row[f"gain_{tag}_pct"] = gain(totals[name], totals[ref])
        for tag in ("mdd", "ours"):
            gaps = [a - b for a, b in zip(costs[CONTROL[tag]], costs[name], strict=True)]
            row[tag + "_wins"] = sum(x > 0 for x in gaps)
            row[tag + "_ties"] = gaps.count(0)
            row[tag + "_losses"] = sum(x < 0 for x in gaps)
        replans = sum(int(r["replans"]) for r in records)
        row["read_pages"] = sum(int(r["read_pages"]) for r in records)
        row["mean_plan_ms"] = round(sum(float(r["plan_cpu_ms"]) for r in records) / replans, 6) if replans else ""
        for field in ("replans", "recoveries", "partial_reads", "starts", "capacity_refusals"):
            row[field] = sum(int(r[field]) for r in records)
        # Remove all seeds of a single condition, never a favorable seed alone.
        grouped: dict[tuple, list[int]] = defaultdict(lambda: [0, 0])
        for _, case, group in samples:
            grouped[case][0] += int(group["Ours"]["J_us"])
            grouped[case][1] += int(group[name]["J_us"])
        best = max(grouped, key=lambda k: grouped[k][0] - grouped[k][1])
        baseline, measured = grouped[best]
        peak = max(0, baseline - measured)
        row["max_saving_ours_s"] = round(peak / len(seeds) / 1e6, 6)
        row["max_extra_ours_s"] = round(max(0, max(b - a for a, b in grouped.values())) / len(seeds) / 1e6, 6)
        row["gain_ours_drop_best_pct"] = gain(totals[name] - measured, totals["Ours"] - baseline) if peak else ""
        row["best_case"] = "|".join(best[i] for i in (0, 1, 2, 3, 4, 5, 9, 10)) if peak else ""
        yield row


def report():
    base, cut, scale = map(manifest, (BASE, CUT, SCALE))
    if (base["protocol"] != "P1-whole-v1" or base["conditions"] != COUNTS
            or cut["control"] != digest(BASE / "manifest.json")):
        raise ValueError("wrong reference panel")
    buckets: dict[tuple, list] = defaultdict(list)
    for panel, count in COUNTS.items():
        rows = [*read(BASE, base, panel), *read(CUT, cut, panel)]
        groups = match(rows, set(base["methods"]) | {"RF-Cut"}, count)
        for (scenario, seed, case), group in groups.items():
            sections = [panel] if panel in ("P1e", "P1b-immediate") else [panel, "P1a-d"]
            for section in sections:
                for dataset in ("ALL", case[1]):
                    buckets[section, scenario, dataset].append((seed, case, group))
    groups = match(read(SCALE, scale, "scale"), set(scale["methods"]), 84)
    for (scenario, seed, case), group in groups.items():
        for panel in ["256"] + (["256-disjoint"] if case[9] != "0" else []):
            buckets[panel, scenario, "ALL"].append((seed, case, group))
    for (panel, scenario, dataset), samples in buckets.items():
        yield from summarize(panel, scenario, dataset, samples)


if __name__ == "__main__":
    rows = list(report())
    with (HERE / "whole.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "whole-read summary rows")
