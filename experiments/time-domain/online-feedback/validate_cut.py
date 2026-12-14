"""Calibration-only victim-order comparisons, one rule at a time.

tail uses reverse plan order on every eligible soft eviction. early activates
that order only before the read target returns, retaining LRU on demand.
Both keep the original Ours plan, earlier-prefix protection and fallback.
replay_wall_ms includes dynamic victim selection and event logging. It is a
single diagnostic observation, not an estimate of a performance difference.
"""

import csv

from live_cut_probe import HERE, e, losses, q, replay

BASE = HERE.parent / "read-order/results/online_ablation.csv"
GROUPS = ((0, 16), (0, 24), (0, 40), (0, 48), (48, 16))
METRICS = ("J_us", "p99_us", "read_pages", "replans")


def references():
    controls = {}
    with BASE.open(encoding="utf8") as source:
        for r in csv.DictReader(source):
            group = int(r["offset"]), int(r["n"])
            if r["method"] == "Ours" and group in GROUPS:
                key = r["data"], *group, float(r["cap_x"])
                assert key not in controls
                controls[key] = {k: int(r[k]) for k in ("capacity", "delta", *METRICS)}
    assert len(controls) == 45
    return controls


def records():
    controls = references()
    variants = {rule: replay(rule) for rule in ("tail", "early")}
    for data in q.selection.SOURCES:
        cal, delta = q.selection.calibration(data)
        for offset, n in GROUPS:
            traces = cal[offset : offset + n]
            assert len(traces) == n
            for x in q.selection.RULE["capacities"]:
                cap = round(e.cpu.calibrated_capacity(cal, n) * x)
                ref = controls.pop((data, offset, n, x))
                assert (cap, delta) == (ref["capacity"], ref["delta"])
                for rule, simulate in variants.items():
                    out = simulate(
                        traces,
                        cap,
                        delta,
                        policy="Ours",
                        batch=16,
                        profile="paired",
                        mode="soft",
                        respect_order=True,
                        refresh_on_return=True,
                        actions=True,
                    )
                    assert out["recoveries"] == 6 * n and out["peak_pages"] <= cap
                    wasted, inherited, initial = losses(out["events"], n)
                    assert wasted + inherited + initial == out["evicted_pages"]
                    yield dict(
                        data=data,
                        offset=offset,
                        n=n,
                        cap_x=x,
                        capacity=cap,
                        delta=delta,
                        rule=rule,
                        **{f"Ours_{k}": ref[k] for k in METRICS},
                        **{k: out[k] for k in METRICS},
                        saved_us=ref["J_us"] - out["J_us"],
                        wasted=wasted,
                        inherited=inherited,
                        initial=initial,
                        plan_cpu_ms=out["plan_cpu_ms"],
                        replay_wall_ms=out["replay_wall_ms"],
                    )
    assert not controls


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    q.selection.verify_lock()
    rows = list(records())
    assert len(rows) == 90
    destination = HERE / "results/cut_extra.csv"
    destination.parent.mkdir(exist_ok=True)
    with destination.open("w", encoding="utf8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for offset in (0, 48):
        for rule in ("tail", "early"):
            group = [r for r in rows if (r["offset"], r["rule"]) == (offset, rule)]
            s = [r["saved_us"] for r in group]
            print(
                offset,
                rule,
                sum(r["J_us"] for r in group),
                sum(s),
                sum(v > 0 for v in s),
                s.count(0),
                sum(v < 0 for v in s),
                min(s),
                sum(r["read_pages"] - r["Ours_read_pages"] for r in group),
            )
