"""Replay registered planners against locked, matched Ours rows without refitting."""

from dataclasses import replace
from random import Random
from unittest.mock import patch

from audit_pairs import results
from crossfit import bucket, conditional_gap, parameters
from observed_returns import observed_simulator, remaining
from validate_batch import e, planners, q, report, trial, write
from validate_reserve import cases


def fold_cases(source, cal, d, conditional=False, extra=False, confirm=False):
    half = len(cal) // 2
    for fold in (0, 1):
        start = fold * half
        train = cal[half:] if not fold else cal[:half]
        m, estimates = parameters(train)
        # Keep the 32-session pool size even in the new 24-session cohorts.
        # The smaller training scale cannot admit some individual requests.
        sim = observed_simulator(conditional_gap(train) if conditional else remaining)
        cohort = list(cal[start : start + half])
        if extra:
            Random(781321 + fold).shuffle(cohort)
        if confirm:
            Random(830017 + fold).shuffle(cohort)
        n = 24 if extra else 32
        for offset in range(0, half, 32):
            traces = [
                [replace(t, estimate=estimates[bucket(t.pages)]) for t in seq]
                for seq in cohort[offset : offset + n]
            ]
            sizes = (0.5, 0.625, 0.875) if extra else (0.5, 0.75, 1.0)
            if confirm:
                sizes = (0.5625, 0.6875, 0.8125)
            for x in sizes:
                yield source, start + offset, traces, x, round(m * x), sim


def inputs(protocol, source, cal, d):
    if protocol in (
        "crossfit",
        "conditional",
        "extra24",
        "conditional24",
        "confirm32",
        "conditional32",
    ):
        yield from fold_cases(
            source,
            cal,
            d,
            protocol.startswith("conditional"),
            protocol.endswith("24"),
            protocol.endswith("32"),
        )
        return
    sim = observed_simulator()
    if protocol == "partitions":
        for seed in range(31001, 31007):
            subset = Random(seed).sample(list(cal), 64)
            for seq in (subset[:24], subset[24:]):
                n = len(seq)
                for x in (0.5, 0.75, 1.0):
                    yield (
                        f"partition{n}",
                        seed,
                        seq,
                        x,
                        round(e.cpu.calibrated_capacity(cal, n) * x),
                        sim,
                    )
        return
    if protocol not in ("reserve", "observed"):
        raise ValueError(protocol)
    if protocol == "reserve":
        sim = e.simulator.simulate
    for group, offset, traces, sizes in cases(source, cal):
        for x in sizes:
            yield (
                group,
                offset,
                traces,
                x,
                round(e.cpu.calibrated_capacity(cal, len(traces)) * x),
                sim,
            )


def compare(names, protocols):
    choices = planners(names)
    locked = results()
    for protocol in protocols:
        for source in q.selection.SOURCES:
            cal, d = q.selection.calibration(source)
            for group, start, traces, x, cap, sim in inputs(protocol, source, cal, d):
                n = len(traces)
                with patch.object(e.simulator, "simulate", sim):
                    if protocol.endswith(("24", "32")):
                        rows = {"Ours": trial(choices["Ours"], traces, cap, d)}
                        base = rows["Ours"]
                    else:
                        rows = {}
                        base = locked[protocol, group, source, start, n, x, cap, d][
                            "Ours"
                        ]
                    for name in names:
                        rows[name] = trial(choices[name], traces, cap, d)
                for name, r in rows.items():
                    yield dict(
                        group=protocol,
                        cohort=group,
                        data=source,
                        start=start,
                        n=n,
                        cap_x=x,
                        capacity=cap,
                        delta=d,
                        method=name,
                        **r,
                        reference_us=int(base["J_us"]),
                        saved_us=int(base["J_us"]) - r["J_us"],
                        extra_reads=r["read_pages"] - int(base["read_pages"]),
                        p99_change_us=r["p99_us"] - int(base["p99_us"]),
                    )
        print(protocol, flush=True)


def run(label, names, protocols):
    if not __debug__:
        raise RuntimeError("Use standard Python without -O")
    q.selection.verify_lock()
    rows = list(compare(names, protocols))
    summary = list(report(rows))
    for r in summary:
        expected = 324 if r["group"] in ("reserve", "observed") else 108
        assert r["conditions"] == expected
        subset = [
            row
            for row in rows
            if row["method"] == r["method"] and row["group"] == r["group"]
        ]
        r["omit_best_us"] = r["saved_us"] - max(row["saved_us"] for row in subset)
        r["extra_reads"] = sum(row["extra_reads"] for row in subset)
        r["worst_p99_extra_us"] = max(0, max(row["p99_change_us"] for row in subset))
        print(r["group"], r["method"], r["saved_us"], r["wins"], r["ties"], r["losses"])
    write(label + "_replays.csv", rows)
    write(label + "_summary.csv", summary)


if __name__ == "__main__":
    run(
        "risk",
        ("Robust-Cut", "Robust-Open", "Robust-Immediate"),
        ("crossfit", "conditional", "partitions"),
    )
