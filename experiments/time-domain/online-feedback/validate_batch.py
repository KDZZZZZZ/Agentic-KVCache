"""Paired six-turn CPU replays, only cal. No history crosses a trial boundary."""

import csv
from functools import partial
from random import Random
from unittest.mock import patch

from live_cut_probe import HERE, e, losses, q

OUT = HERE / "results"
NAMES = ("Ours", "Batch-Cut", "Batch-Unlocked")
METRICS = (
    "J_us",
    "p99_us",
    "max_us",
    "read_pages",
    "replans",
    "overridden_pages",
    "capacity_refusals",
    "evicted_pages",
    "recoveries",
    "plan_cpu_ms",
    "plan_p95_us",
)


def groups(data, cal):
    for n in (12, 32):
        yield "screen", 0, cal[:n]
    for n in (16, 24, 40, 48):
        yield "scale", 0, cal[:n]
    for offset in range(48, min(len(cal), 192), 16):
        yield "extra", offset, cal[offset : offset + 16]
    # This block is disjoint from all sessions used in the earlier online
    # replay grid, but still shares its calibration scale. No test packs.
    if data == "copilot":
        for offset in range(192, len(cal), 32):
            yield "blocks", offset, cal[offset : offset + 32]
    # Sensitivity to input/warm-up order, reusing the first 64 sessions.
    for seed in (407, 1153, 9137):
        shuffled = list(cal[:64])
        Random(seed).shuffle(shuffled)
        yield "shuffle", seed, shuffled[:32]


def planners(names):
    registry = q.candidates()
    choices = {"Ours": partial(e.methods.decide, "Ours")}
    for name in names:
        if name != "Ours":
            path = registry[name]
            choices[name] = e.plugin(path, e.sha(path)).decide
    return choices


def trial(choose, traces, cap, d, batch=16):
    def decide(policy, jobs, capacity, delta):
        assert policy == "Ours"
        return choose(tuple(jobs), capacity, delta)

    with patch.object(e.simulator, "decide", decide):
        out = e.simulator.simulate(
            traces,
            cap,
            d,
            policy="Ours",
            batch=batch,
            profile="paired",
            mode="soft",
            refresh_on_return=True,
            respect_order=True,
            actions=True,
        )
    assert out["recoveries"] == len(traces) * 6 and out["peak_pages"] <= cap
    wasted, inherited, initial = losses(out["events"], len(traces))
    assert wasted + inherited + initial == out["evicted_pages"]
    return dict(
        **{k: out[k] for k in METRICS},
        wasted=wasted,
        inherited=inherited,
        initial=initial,
    )


def compare(names=NAMES):
    selected = planners(names)
    controls = q.references()
    with (HERE.parent / "read-order/results/online_ablation.csv").open(
        encoding="utf8"
    ) as stream:
        refs = {
            (r["data"], int(r["offset"]), int(r["n"]), float(r["cap_x"])): int(
                r["J_us"]
            )
            for r in csv.DictReader(stream)
            if r["method"] == "Ours"
        }
    idx = 0
    for source in q.selection.SOURCES:
        cal, d = q.selection.calibration(source)
        for group, start, traces in groups(source, cal):
            n = len(traces)
            for x in q.selection.RULE["capacities"]:
                cap = round(e.cpu.calibrated_capacity(cal, n) * x)
                shift = idx % len(names)
                idx += 1
                rows = {
                    method: trial(selected[method], traces, cap, d)
                    for method in names[shift:] + names[:shift]
                }
                baseline = rows["Ours"]["J_us"]
                if group in ("screen", "scale", "extra"):
                    assert baseline == refs[source, start, n, x]
                if group == "screen":
                    assert baseline == controls[source, n, x, "Ours"]
                for method, row in rows.items():
                    yield dict(
                        group=group,
                        data=source,
                        start=start,
                        n=n,
                        cap_x=x,
                        capacity=cap,
                        delta=d,
                        method=method,
                        **row,
                        saved_us=baseline - row["J_us"],
                    )


def write(name, rows):
    OUT.mkdir(exist_ok=True)
    with (OUT / name).open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def report(rows):
    for label in dict.fromkeys(r["group"] for r in rows):
        for name in dict.fromkeys(r["method"] for r in rows):
            rs = [r for r in rows if r["group"] == label and r["method"] == name]
            if not rs:
                continue
            saved = [r["saved_us"] for r in rs]
            total = sum(r["J_us"] for r in rs)
            yield dict(
                group=label,
                method=name,
                conditions=len(rs),
                J_us=total,
                saved_us=sum(saved),
                reduction_pct=100 * sum(saved) / (total + sum(saved)),
                wins=sum(t > 0 for t in saved),
                ties=saved.count(0),
                losses=sum(t < 0 for t in saved),
                worst_extra_us=max(0, -min(saved)),
                read_pages=sum(r["read_pages"] for r in rs),
                wasted=sum(r["wasted"] for r in rs),
                replans=sum(r["replans"] for r in rs),
                sum_plan_ms=sum(r["plan_cpu_ms"] for r in rs),
                max_cell_p95_us=max(r["plan_p95_us"] for r in rs),
            )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use standard Python without -O")
    q.selection.verify_lock()
    rows = list(compare())
    summary = list(report(rows))
    assert len(rows) == (18 + 36 + 33 + 78 + 27) * len(NAMES)
    write("batch_replays.csv", rows)
    write("batch_summary.csv", summary)
    for r in summary:
        print(
            r["group"],
            r["method"],
            r["J_us"],
            r["saved_us"],
            r["wins"],
            r["ties"],
            r["losses"],
            r["worst_extra_us"],
            flush=True,
        )
