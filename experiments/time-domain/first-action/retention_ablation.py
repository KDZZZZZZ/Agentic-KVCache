"""Paired RF retention ablation on three non-development Copilot calibration blocks."""

import csv
from dataclasses import replace
from functools import partial
from unittest.mock import patch

import compare_cal as panel

host = panel.host_cal
OFFSETS = (256, 512, 768)
N = 128
METHODS = ("MDD", "RF w/o Retention", "RF")


def run_block(method, offset, rf):
    """Keep the original fallback and execution protocol for both RF arms."""
    if method not in METHODS:
        raise ValueError(method)
    mdd = partial(panel.lab.e.methods.decide, "MDD-Base")
    rule = host.protocol("MDD" if method == "MDD" else "Ours", "lru")
    missing = covered = 0

    def choose(jobs, capacity, delta):
        nonlocal missing, covered
        if method == "MDD":
            return mdd(jobs, capacity, delta)
        active = any(n > r for n, r, _, _ in jobs)
        missing += active
        action = rf.rank_first.atomic(rf.frontier(jobs, delta), capacity, delta)
        if action is None:
            return rf.rank_first.decide(jobs, capacity, delta)
        covered += active
        if method == "RF w/o Retention":
            return replace(action, keep=(0,) * len(jobs))
        return action

    with patch.object(host, "protocol", return_value=rule):
        values = host.replay(choose, N, offset, history=False)
    values.pop("plan_cpu_ms")
    return dict(
        signal="registered",
        n=N,
        offset=offset,
        method=method,
        missing_plans=missing if method != "MDD" else "",
        frontier_plans=covered if method != "MDD" else "",
        **values,
    )


def main():
    path = panel.lab.candidates()["Rank-Frontier"]
    rf = panel.lab.e.plugin(path, panel.lab.e.sha(path))
    with (panel.OUT / "frontier_cal.csv").open(encoding="utf8") as stream:
        ref = {
            int(r["offset"]): r
            for r in csv.DictReader(stream)
            if r["signal"] == "registered" and int(r["n"]) == N and r["method"] == "Rank-Frontier"
        }
    rows = []
    for method in METHODS:
        cases = [run_block(method, offset, rf) for offset in OFFSETS]
        if method == "RF":
            for row in cases:
                previous = ref[row["offset"]]
                for key in row.keys() & previous.keys() - {"method"}:
                    if str(row[key]) != previous[key]:
                        raise ValueError((row["offset"], key, row[key], previous[key]))
        rows.extend(cases)
        total = sum(row["J_us"] for row in cases) / 1_000_000
        print(f"{method}: {total:.6f} s", flush=True)
    panel.lab.bench.write_csv(panel.OUT / "retention_ablation.csv", rows)


if __name__ == "__main__":
    main()
