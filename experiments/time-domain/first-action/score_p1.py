"""Audit RF's P1 panels against fixed and per-case external comparators.

Reads hash-checked lab reports. No simulation or new selection. Clean predictions
must be exact aliases of the P1d records, including their timing fields.
"""

import argparse
from collections import defaultdict
import csv

from audit_branches import CHECK, HERE, LAB, NAME, REPORTS, bench, e, matrix
import overview
from prediction.__main__ import SCENARIOS

OUT = HERE / "results"
PREDICTION = "prediction/results/50371a8cba59"
ORIGINAL = "prediction/results/3a675d9bb86a"


def read(directory):
    folder = LAB / directory
    lock = matrix.read(folder / "manifest.json")
    if any(e.sha(folder / f) != h for f, h in lock["files"].items()):
        raise ValueError("source report modified: " + directory)
    sources = lock.get("sources", lock.get("methods"))
    for method in (NAME, "Rank-Reserve", "Rank-Now", "Dynasearch-1T"):
        if any(e.sha(e.ROOT / f) != h for f, h in sources.get(method, {}).items()):
            raise ValueError("Rank code mismatch")
    with (folder / "runs.csv").open(encoding="utf8", newline="") as stream:
        yield from csv.DictReader(stream)


SINGLE_TRACK = {
    REPORTS["P1a"]: "transfer/results/35bc103aab36",
    REPORTS["P1c"]: "results/formal-p1c/150436f2b450",
    REPORTS["P1d"]: "results/formal-p1d/1d2a0806f44b",
    PREDICTION: "prediction/results/5fce9b95299a",
}


def checked(directory, ref, single=False):
    rows = list(read(directory))
    baseline = [r for r in rows if r["method"] != NAME]
    if baseline != list(read(ref)):
        raise ValueError("changed frozen control or input: " + directory)
    if single:
        extended = list(read(SINGLE_TRACK[directory]))
        if [r for r in extended if r["method"] != "Dynasearch-1T"] != rows:
            raise ValueError("unmatched single-track report")
        rows = extended
    return rows


def summarize(panel, scenario, source, groups):
    ns = len({k[0] for k in groups})
    values = [
        {m: int(r["J_us"]) for m, r in group.items()} for group in groups.values()
    ]
    fixed = min(e.EXTERNAL, key=lambda m: sum(v[m] for v in values))
    metrics = {
        k: sum(group[NAME][k] != group["Ours"][k] for group in groups.values())
        for k in CHECK
    }
    total = sum(v[NAME] for v in values)
    ms = sum(float(g[NAME].get("plan_cpu_ms") or 0) for g in groups.values())
    decisions = sum(int(g[NAME]["replans"]) for g in groups.values())
    comparisons = ["Ours", fixed, "best-per-case"]
    if any("Dynasearch-1T" in v for v in values):
        comparisons.append("Dynasearch-1T")
    for comparator in comparisons:
        costs = [
            v[comparator]
            if comparator != "best-per-case"
            else min(v[m] for m in e.EXTERNAL)
            for v in values
        ]
        ref = sum(costs)
        diff = [v[NAME] - c for v, c in zip(values, costs)]
        yield dict(
            panel=panel,
            scenario=scenario,
            dataset=source,
            seeds=ns,
            conditions=len(values) // ns,
            pairs=len(values),
            method=NAME,
            control=comparator,
            mean_total_us=total / ns,
            mean_control_us=ref / ns,
            reduction_pct=round(100 * (1 - total / ref), 6) if ref else "",
            wins=sum(x < 0 for x in diff),
            ties=diff.count(0),
            losses=sum(x > 0 for x in diff),
            differing_ours_metrics=sum(metrics.values()),
            replans=decisions,
            mean_plan_ms=round(ms / decisions, 6) if ms and decisions else "",
        )


def group_rows(panel, data, expected, scenarios):
    rows: dict[tuple, dict] = defaultdict(dict)
    for r in data:
        case = (r.get("scenario", "original"), int(r.get("seed", 0)), r["condition"])
        g = rows[case]
        if r["method"] in g or int(r["recoveries"]) != int(r["n"]) * (
            1 if r["turn"] != "0" else 6
        ):
            raise ValueError("duplicated row or lost recoveries")
        g[r["method"]] = r
    if len(rows) != expected * sum(len(seeds) for seeds in scenarios.values()):
        raise ValueError("unexpected panel size")
    if any(not {NAME, "Ours", *e.EXTERNAL}.issubset(g) for g in rows.values()):
        raise ValueError("missing comparator")
    for scenario, seeds in scenarios.items():
        sample = {(seed, c): g for (s, seed, c), g in rows.items() if s == scenario}
        conditions = {c for _, c in sample}
        if len(conditions) != expected or sample.keys() != {
            (i, c) for i in seeds for c in conditions
        }:
            raise ValueError("wrong seeds or cases")
        for source in ("ALL", *overview.SOURCES):
            by_source = {
                k: g
                for k, g in sample.items()
                if source == "ALL" or g[NAME]["dataset"] == source
            }
            yield from summarize(panel, scenario, source, by_source)


def build(single=False):
    summary = []
    seen = {}
    refs = {}
    for panel, directory in REPORTS.items():
        original, expected, _ = overview.PANELS[panel]
        if directory not in seen:
            seen[directory] = checked(directory, original, single)
        rows = [
            r
            for r in seen[directory]
            if r.get("protocol", panel) == panel and r["batch"] == "16"
        ]
        primary = [r for r in rows if r["turn"] == "0"]
        summary.extend(group_rows(panel, primary, expected, {"original": (0,)}))
        if panel == "P1b":
            immediate = [r for r in rows if r["turn"] != "0"]
            summary.extend(
                group_rows("P1b-immediate", immediate, 1944, {"original": (0,)})
            )
        if panel == "P1d":
            refs = {r["record"]: r for r in primary}
    pred = checked(PREDICTION, ORIGINAL, single)
    for row in pred:
        if row["scenario"] == "clean":
            ref = refs[row["record"]]
            if row["record"] != row["clean"] or any(
                ref[k] != row[k] for k in ("condition", "method", *e.METRICS)
            ):
                raise ValueError("P1e clean is not the matching P1d row")
    summary.extend(group_rows("P1e", pred, 18, {s: t[2] for s, t in SCENARIOS.items()}))
    return summary


def verify_ablations():
    """The RF reports must be exact subsets of the three-method reports."""
    ordered = "results/formal-ordered/460dbbb1908d"
    checked(ordered, "results/formal-ordered/7ab40dece34a")
    tables = {
        REPORTS["P1a"]: "transfer/results/23bc4e6e764a",
        REPORTS["P1c"]: "results/formal-p1c/147371ab9ce6",
        REPORTS["P1d"]: "results/formal-p1d/4a2a5735309e",
        PREDICTION: "prediction/results/1f480a64b0e9",
        ordered: "results/formal-ordered/f46a35ca73c1",
    }
    others = ("Rank-Reserve", "Rank-Now")
    for original, extended in tables.items():
        rows = list(read(extended))
        if [r for r in rows if r["method"] not in others] != list(read(original)):
            raise ValueError("different RF records in " + extended)
        metrics = ("ordered_J_us",) if original == ordered else CHECK

        def observations(method):
            return sorted(
                (
                    r.get("scenario"),
                    r.get("seed"),
                    r["condition"],
                    *(r[k] for k in metrics),
                )
                for r in rows
                if r["method"] == method
            )

        rf = observations(NAME)
        if not rf or any(observations(m) != rf for m in others):
            raise ValueError("ablation results differ in " + extended)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--ablations",
        action="store_true",
        help="also verify the larger three-plugin reports",
    )
    cli.add_argument(
        "--single-track",
        action="store_true",
        help="check the RF and Dynasearch-1T panels",
    )
    args = cli.parse_args()
    if args.ablations:
        verify_ablations()
    scores = build(args.single_track)
    if args.single_track:
        paired = [r for r in scores if r["control"] == "Dynasearch-1T"]
        if len(paired) != 56:
            raise ValueError("incomplete single-track inputs")
        bench.write_csv(OUT / "p1_single_track.csv", paired)
    bench.write_csv(
        OUT / "p1_scores.csv", [r for r in scores if r["control"] != "Dynasearch-1T"]
    )
    for row in scores:
        if row["dataset"] == "ALL" and row["control"] != "Ours":
            print(
                *(
                    row[k]
                    for k in (
                        "panel",
                        "scenario",
                        "control",
                        "mean_total_us",
                        "reduction_pct",
                        "wins",
                        "ties",
                        "losses",
                        "differing_ours_metrics",
                    )
                )
            )
