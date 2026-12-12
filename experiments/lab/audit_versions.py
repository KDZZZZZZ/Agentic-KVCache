"""Recheck version-sensitive claims on original inputs without modifying historical files."""

import csv
import json
from collections import defaultdict
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

import engine as e
import matrix
import benchmark
import e2
import oracle
import page
import policies
import scheduling_variants
import simulator

ARCHIVE = e.methods.ARCHIVE
RESULTS = ARCHIVE / "results"
CURRENT = scheduling_variants.solve_with_prefixes


def rows(filename):
    with (RESULTS / filename).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def tiny():
    hits, changed, decision = [], [], []
    cases = rows("e1.csv")
    for r in cases:
        jobs = [tuple(j) for j in json.loads(r["jobs"])]
        order = json.loads(r["order"])
        m, d = int(r["capacity"]), int(r["page_ms"])
        opt = oracle.oracle(jobs, m, delta=d)
        assert opt == int(r["optimal_ms"])
        assert (
            page.fixed(jobs, m, order, d).cost == oracle.oracle(jobs, m, order, d) == int(r["fixed_ms"])
        )
        old, new = page.solve(jobs, m, d), CURRENT(jobs, m, d)
        value = benchmark.replay(jobs, m, new.order, new.keep, d)
        assert opt <= value
        if value == opt:
            hits.append(r["case"])
        if (new.order, new.keep) != (old.order, old.keep):
            decision.append(r["case"])
        if value != int(r["free_ms"]):
            changed.append(r["case"])
    return dict(
        oracle_checked=len(cases), hits=len(hits), decision_changes=decision, cost_changes=changed
    )


def original_inputs():
    # e2.load has a relative path. Restore the caller's working directory immediately.
    with chdir(ARCHIVE):
        packs = e2.load()
    _, estimate = e2.calibrate(packs["cal"])
    for pack in ("test1", "test2", "test3"):
        for r in rows(f"paper_{pack}.csv"):
            if r["stage"] == "closed" and r["policy"] == "E":
                yield (
                    "LMCache",
                    pack,
                    e2.shape(packs[pack][: int(r["concurrency"])], estimate),
                    int(r["capacity"]),
                    int(r["page_us"]),
                    int(r["J_us"]),
                )
    use = matrix.read(RESULTS / "freeinference_source.json")["estimate_us"]
    groups: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for r in rows("freeinference_sessions.csv"):
        chain = groups[r["pack"]][r["sid"]]
        assert len(chain) == int(r["turn"])
        chain.append(
            simulator.Turn(int(r["prior_blocks"]), int(r["gap_us"]), use, int(r["use_proxy_us"]))
        )
    for r in rows("freeinference_paper.csv"):
        if r["policy"] == "E":
            yield (
                "FreeInference",
                r["pack"],
                list(groups[r["pack"]].values()),
                int(r["capacity_blocks"]),
                int(r["block_us"]),
                int(r["J_us"]),
            )


def compare(traces, cap, delta):
    counts = dict(calls=0, differences=0)

    def checked(jobs, capacity, step):
        a, b = page.solve(jobs, capacity, step), CURRENT(jobs, capacity, step)
        counts["calls"] += 1
        counts["differences"] += int((a.order, a.keep) != (b.order, b.keep))
        return b

    with patch.object(policies, "solve", checked):
        value = simulator.simulate(traces, cap, delta, "E", batch=16, mode="soft", profile="archive")[
            "J_us"
        ]
    return value, counts


def check():
    datasets: dict[str, dict] = {}
    for data, pack, seq, cap, delta, original in original_inputs():
        row = datasets.setdefault(
            data, dict(cells=0, calls=0, differences=0, changes=[], old_sum=0, current_sum=0)
        )
        value, counts = compare(seq, cap, delta)
        row["cells"] += 1
        for k, v in counts.items():
            row[k] += v
        row["old_sum"] += original
        row["current_sum"] += value
        if original != value:
            row["changes"].append(
                dict(pack=pack, n=len(seq), cap=cap, delta=delta, old_us=original, current_us=value)
            )
    return datasets


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use Python without -O.")
    sources = [
        Path(__file__).resolve(),
        *(Path(m.__file__) for m in [benchmark, oracle, e2]),
        ARCHIVE / "frozen/turns.csv",
        *(
            RESULTS / f
            for f in [
                "freeinference_source.json",
                "freeinference_sessions.csv",
                "freeinference_paper.csv",
                "paper_test1.csv",
                "paper_test2.csv",
                "paper_test3.csv",
                "e1.csv",
            ]
        ),
    ]
    report = dict(
        protocol="Only E solver replaced, archive soft16, no paired controls. Tiny uses eager replay.",
        sha256=e.sources("Ours") | {e.relative(f): e.sha(f) for f in sources},
        tiny=tiny(),
        closed=check(),
    )
    matrix.dump(e.LAB / "audit/versions.json", report)
    print(report["tiny"], report["closed"])
