"""Validate the same-batch comparisons. Read raw tables only, never run a planner."""

import argparse
from collections import defaultdict
import csv
import shutil
from pathlib import Path

from whole import COUNTS, HERE, METRICS, ONE, SCENARIOS, e, grid, sources

STRICT = tuple(m for m in e.EXTERNAL if m != "TokenCake")
P3 = ("A", "CacheWise", "MDD-Base", "TripleKV-Oracle")


def key(row):
    return tuple(
        row[k]
        for k in (
            "panel",
            "dataset",
            "pack",
            "n",
            "cap_x",
            "speed_x",
            "capacity",
            "delta",
            "data_sha256",
            "turn",
        )
    )


def verified(folder):
    meta = grid.matrix.read(folder / "manifest.json")
    if (
        meta["batch"] != 0
        or meta["sources"] != sources()
        or meta["protocol"] != "P1-whole-v1"
    ):
        raise ValueError("unmatched program or protocol")
    groups: dict[tuple, dict] = defaultdict(dict)
    for panel, size in meta["conditions"].items():
        file = folder / (panel + ".csv")
        if e.sha(file) != meta["files"][file.name]:
            raise ValueError("changed file")
        with file.open(encoding="utf8", newline="") as f:
            rows = list(csv.DictReader(f))
        if len(rows) != size * len(meta["methods"]):
            raise ValueError("wrong measurement count")
        for row in rows:
            name = row["method"]
            group = groups[panel, row["scenario"], int(row["seed"]), key(row)]
            if (
                row["section"] != panel
                or name in group
                or int(row["recoveries"])
                != int(row["n"]) * (1 if panel == "P1b-immediate" else 6)
            ):
                raise ValueError("unpaired result")
            if int(row["peak_pages"]) > int(row["capacity"]) or (
                name != "TokenCake" and int(row["partial_reads"])
            ):
                raise ValueError("capacity or single-read violation")
            if name == "RF@auto" and int(row["over_B"]):
                raise ValueError("incorrect snapshot bound")
            group[name] = row
    if any(set(g) != set(meta["methods"]) for g in groups.values()):
        raise ValueError("unmatched planners")
    clean = set()
    for (panel, scenario, seed, k), group in groups.items():
        if panel == "P1e" and scenario == "clean":
            clean.add(k)
            d = groups["P1d", "original", 0, k]
            for name, row in group.items():
                if any(
                    d[name][f] != row[f]
                    for f in (*METRICS, *COUNTS, "starts", "partial_reads")
                ):
                    raise ValueError("P1e clean differs from P1d")
    p1e = {(sc, seed, k) for (p, sc, seed, k) in groups if p == "P1e"}
    if len(clean) != 18 or p1e != {
        (sc, seed, k)
        for sc, (_, _, seeds) in SCENARIOS.items()
        for seed in seeds
        for k in clean
    }:
        raise ValueError("incomplete P1e")
    return groups


def gain(value, baseline):
    return round((1 - value / baseline) * 100, 6) if baseline else ""


def summarize(groups):
    buckets: dict[tuple, list] = defaultdict(list)
    for (panel, scenario, seed, key_), group in groups.items():
        for section in [panel, "P1a-d"] if panel in grid.PANELS else [panel]:
            for source in ("ALL", key_[1]):
                buckets[section, scenario, source].append((seed, group))
    for (panel, scenario, source), items in sorted(buckets.items()):
        seeds = len({seed for seed, _ in items})
        sample = [group for _, group in items]
        costs = {m: [int(g[m]["J_us"]) for g in sample] for m in sample[0]}
        totals = {m: sum(v) for m, v in costs.items()}
        best = min(STRICT, key=totals.__getitem__)
        p3 = min(P3, key=totals.__getitem__)
        oracle = sum(min(int(g[m]["J_us"]) for m in STRICT) for g in sample)
        for name, values in costs.items():
            total = totals[name]
            records = [g[name] for g in sample]
            row = dict(
                section=panel,
                scenario=scenario,
                dataset=source,
                method=name,
                strict=name != "TokenCake",
                conditions=len(items) // seeds,
                seeds=seeds,
                wait_s=round(total / (seeds * 1e6), 6),
                best_external=best,
                best_p3=p3,
                gain_best_p3_pct=gain(total, totals[p3]),
                gain_oracle_pct=gain(total, oracle),
            )
            for tag, control in (("ours", "Ours"), ("single", ONE), ("external", best)):
                diffs = [v - c for v, c in zip(values, costs[control], strict=True)]
                row["gain_" + tag + "_pct"] = gain(total, totals[control])
                row[tag + "_wtl"] = "/".join(
                    map(
                        str,
                        (
                            sum(x < 0 for x in diffs),
                            diffs.count(0),
                            sum(x > 0 for x in diffs),
                        ),
                    )
                )
            for field in (
                "recoveries",
                "starts",
                "partial_reads",
                "read_pages",
                "replans",
                *COUNTS,
            ):
                row[field] = sum(int(r[field]) for r in records)
            row["mean_plan_ms"] = round(
                sum(float(r["plan_cpu_ms"]) for r in records) / row["replans"], 6
            )
            yield row


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("version", type=Path)
    folder = HERE / "results" / cli.parse_args().version
    scores = list(summarize(verified(folder)))
    # Keep verified reports in the project's version/results layout.
    report = HERE / "reports" / folder.name / "results"
    report.mkdir(parents=True, exist_ok=True)
    for filename in (
        *grid.matrix.read(folder / "manifest.json")["files"],
        "manifest.json",
    ):
        shutil.copyfile(folder / filename, report / filename)
    grid.bench.write_csv(report / "summary.csv", scores)
    for r in scores:
        if (
            r["dataset"] == "ALL"
            and r["method"].startswith("RF@")
            and (r["section"] != "P1e" or r["method"] == "RF@auto")
        ):
            print(
                *(
                    r[k]
                    for k in (
                        "section",
                        "scenario",
                        "method",
                        "wait_s",
                        "gain_ours_pct",
                        "ours_wtl",
                        "gain_single_pct",
                        "best_external",
                        "gain_external_pct",
                    )
                )
            )
