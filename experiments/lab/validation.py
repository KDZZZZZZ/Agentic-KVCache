"""Validate static ordered wait on the saved five-seed, 900-case sample."""

import csv
import hashlib
import json
import platform
from collections import Counter
from itertools import permutations
from pathlib import Path
from statistics import fmean

import methods
import page
from check_policy import slow_child
from timetable import feasible_retention, waiting_area

ROOT = methods.EXP.parent
OUT = Path(__file__).resolve().parent / "validation"
FROZEN = methods.TD / "refinement" / "results"
INPUT = FROZEN / "fresh.csv"
REFERENCE = methods.COMPARISON / "data" / "snapshots.csv"
ORIGIN = FROZEN / "snapshot_manifest.json"
NAMES = (
    "MDD-Guard",
    "Ours",
    "MDD-Exact",
    "E",
    "Return-Guide",
    "Return-W3",
    "HotBeam-W3",
)
FRESH_SHA256 = "4649f14d754e4dd81aaaba270c18e59447bd8a2bd83b862035ff4b92697e4126"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def validate(case, reference):
    jobs = tuple(map(tuple, json.loads(case["jobs"])))
    index, seed, cap, d, opt = (
        int(case[k]) for k in ("case", "seed", "capacity", "delta", "OPT")
    )
    # An independent page-at-a-time implementation enumerates retention totals
    # for each permutation. This also covers the 35 zero-wait optima.
    oracle = min(
        slow_child(jobs, cap, d, order)[0] for order in permutations(range(len(jobs)))
    )
    if oracle != opt:
        raise ValueError(f"Oracle disagreement in case {index}")
    plans = {}
    for name in NAMES:
        decision = methods.decide(name, jobs, cap, d)
        p = page.fixed(jobs, cap, decision.order, d)
        if (
            p.keep != decision.keep
            or any(decision.delay)
            or p.cost < opt
            or p.K not in feasible_retention(jobs, cap, p.starts, d)
            or waiting_area(jobs, p.starts) != p.cost
        ):
            raise ValueError(f"Inconsistent ordered plan in case {index}, {name}")
        plans[name] = p
        old = reference.pop((index, name)) if name != "MDD-Guard" else None
        if old and (int(old["seed"]), int(old["n"]), int(old["OPT"])) != (
            seed,
            len(jobs),
            opt,
        ):
            raise ValueError(f"Incompatible reference in case {index}, {name}")
        yield dict(
            case=index,
            seed=seed,
            n=len(jobs),
            method=name,
            ordered_J=p.cost,
            OPT=opt,
            gap=p.cost - opt,
            normalized_gap=(p.cost - opt) / max(1, opt),
            frozen_J=int(old["ordered_J"]) if old else "",
            order=json.dumps(p.order),
            keep=json.dumps(p.keep),
        )
    if plans["MDD-Guard"] != min(
        (plans["Ours"], plans["MDD-Exact"]), key=lambda p: p.cost
    ):
        raise ValueError(f"Guard or tie rule failed in case {index}")


def summarize(name, rows):
    group = [r for r in rows if r["method"] == name]
    worst = max(group, key=lambda r: r["normalized_gap"])
    zeros = [r for r in group if not r["OPT"]]
    return dict(
        method=name,
        cases=len(group),
        hits=sum(r["gap"] == 0 for r in group),
        sum_J=sum(r["ordered_J"] for r in group),
        sum_OPT=sum(r["OPT"] for r in group),
        gap=sum(r["gap"] for r in group),
        worst_gap=max(r["gap"] for r in group),
        mean_normalized_gap=fmean(r["normalized_gap"] for r in group),
        worst_normalized_gap=worst["normalized_gap"],
        worst_normalized_case=worst["case"],
        mean_relative_gap_positive_OPT=fmean(
            r["normalized_gap"] for r in group if r["OPT"]
        ),
        zero_OPT=len(zeros),
        zero_OPT_misses=sum(r["gap"] > 0 for r in zeros),
        changed_from_frozen=sum(r["ordered_J"] != r["frozen_J"] for r in group)
        if name != "MDD-Guard"
        else "",
    )


def main():
    if digest(INPUT) != FRESH_SHA256:
        raise ValueError("Expected the original fresh900 sample")
    source = json.loads(ORIGIN.read_text(encoding="utf8"))
    files = {INPUT, ORIGIN, REFERENCE, Path(__file__).resolve()}
    drift = {}
    for rel, expected in source["sha256"].items():
        path = methods.EXP / rel
        files.add(path)
        if digest(path) != expected:
            drift[rel] = {"expected": expected, "actual": digest(path)}
    if "prefix-study/check_policy.py" in drift:
        raise ValueError("Independent oracle source changed")
    for name in NAMES:
        files.update(methods.sources(name))
    hashes = {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(files)}
    sample = read(INPUT)
    counts = Counter((int(r["seed"]), len(json.loads(r["jobs"]))) for r in sample)
    if counts != {(seed, n): 90 for seed in source["seeds"] for n in (5, 6)} or [
        int(r["case"]) for r in sample
    ] != list(range(900)):
        raise ValueError("Incomplete case coverage")
    prior = [r for r in read(REFERENCE) if r["method"] in NAMES]
    reference = {(int(r["case"]), r["method"]): r for r in prior}
    if len(prior) != len(reference):
        raise ValueError("Duplicate frozen reference")
    rows = [row for case in sample for row in validate(case, reference)]
    if reference or any(digest(ROOT / rel) != value for rel, value in hashes.items()):
        raise ValueError("Unmatched references or inputs changed during validation")
    summary = [summarize(name, rows) for name in NAMES]
    ours = [r["ordered_J"] for r in rows if r["method"] == "Ours"]
    guard = [r["ordered_J"] for r in rows if r["method"] == "MDD-Guard"]
    OUT.mkdir(exist_ok=True)
    write(OUT / "cases.csv", rows)
    write(OUT / "summary.csv", summary)
    manifest = dict(
        python=platform.python_version(),
        seeds=source["seeds"],
        cases=len(sample),
        methods=NAMES,
        objective="Static sum of ordered start times minus tool returns, integer ticks. No closed-loop replay.",
        oracle="Recomputed every OPT with check_policy.slow_child over all orders and retention totals.",
        normalized_gap="(ordered_J - OPT) / max(1, OPT). Positive-OPT relative mean excludes OPT=0.",
        guard="Minimum of current Ours and MDD-Exact, ties favor Ours. Full plans verified on every case.",
        guard_improvements_over_ours=sum(
            a < b for a, b in zip(guard, ours, strict=True)
        ),
        frozen_reference="figures/comparison/data/snapshots.csv, matched by case, seed, n, method and OPT.",
        frozen_source_drift=drift,
        input_sha256=hashes,
        output_sha256={f: digest(OUT / f) for f in ("cases.csv", "summary.csv")},
    )
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf8"
    )
    print((OUT / "summary.csv").read_text(encoding="utf8"))
    print("Guard improvements over Ours:", manifest["guard_improvements_over_ours"])


if __name__ == "__main__":
    main()
