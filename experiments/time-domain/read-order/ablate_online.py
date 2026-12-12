"""Isolate the endpoint contribution on old sizes and on other cal sessions."""

import csv

from online_check import OUT, STRESS, e, planners, q, write
from unittest.mock import patch


def run(planner, traces, cap, d):
    def decide(policy, jobs, capacity, delta):
        assert policy == "Ours"
        return planner(jobs, capacity, delta)

    with patch.object(e.simulator, "decide", decide):
        out = e.simulator.simulate(
            traces,
            cap,
            d,
            policy="Ours",
            batch=16,
            profile="paired",
            mode="soft",
            respect_order=True,
            refresh_on_return=True,
        )
    assert out["recoveries"] == 6 * len(traces) and out["peak_pages"] <= cap
    return {k: out[k] for k in ("J_us", "p99_us", "read_pages", "replans")}


def records():
    refs = {}
    for group in ("cal", "stress"):
        with (OUT / f"online_{group}.csv").open(encoding="utf8") as src:
            for r in csv.DictReader(src):
                refs[r["data"], int(r["n"]), float(r["cap_x"]), r["method"]] = r
    methods = planners()
    plugin = q.candidates()["Rank-Path"]
    methods["Rank-Path"] = e.plugin(plugin, e.sha(plugin)).decide
    for source in q.selection.SOURCES:
        cal, d = q.selection.calibration(source)
        groups = [(0, n) for n in (*q.selection.RULE["n"], *STRESS)]
        # The old six-turn replays used indices 0..47. Other blocks of
        # sessions share the calibration pack's capacity scale.
        groups += [(i, 16) for i in range(48, min(len(cal), 192), 16)]
        for offset, n in groups:
            traces = cal[offset : offset + n]
            assert len(traces) == n
            for x in q.selection.RULE["capacities"]:
                cap = round(e.cpu.calibrated_capacity(cal, n) * x)
                for name in ("Ours", "Rank-Path", "Endpoint-Path", "Endpoint-Front"):
                    if offset or name == "Rank-Path":
                        result = run(methods[name], traces, cap, d)
                    else:
                        ref = refs[source, n, x, name]
                        assert int(ref["capacity"]) == cap and int(ref["delta"]) == d
                        result = {
                            k: int(ref[k])
                            for k in ("J_us", "p99_us", "read_pages", "replans")
                        }
                    yield dict(
                        data=source,
                        offset=offset,
                        n=n,
                        cap_x=x,
                        capacity=cap,
                        delta=d,
                        method=name,
                        **result,
                    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    q.selection.verify_lock()
    rows = list(records())
    write("online_ablation.csv", rows)
    for scope, group in (
        ("cal", [r for r in rows if not r["offset"] and r["n"] not in STRESS]),
        ("stress", [r for r in rows if not r["offset"] and r["n"] in STRESS]),
        ("separate", [r for r in rows if r["offset"]]),
    ):
        base = [r["J_us"] for r in group if r["method"] == "Ours"]
        for name in ("Ours", "Rank-Path", "Endpoint-Path", "Endpoint-Front"):
            totals = [r["J_us"] for r in group if r["method"] == name]
            saved = [a - b for a, b in zip(base, totals, strict=True)]
            print(
                scope,
                name,
                sum(totals),
                sum(saved),
                sum(t > 0 for t in saved),
                saved.count(0),
                sum(t < 0 for t in saved),
                min(saved),
            )
