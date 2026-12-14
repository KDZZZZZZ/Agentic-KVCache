"""Frozen full-protection rule on the development grid and two further cal grids."""

from random import Random

from validate_batch import e, groups, planners, q, report, trial, write

NAMES = ("Ours", "Batch-Reserve", "Batch-Full")
SEEDS = range(20261213, 20261225)


def cases(data, cal):
    for group, start, traces in groups(data, cal):
        yield group, start, traces, q.selection.RULE["capacities"]
    # Resample both membership and initial eviction order. Sessions overlap cal.
    for seed in SEEDS:
        entries = list(cal[:64])
        Random(seed).shuffle(entries)
        yield "resample", seed, entries[:32], (0.5, 0.75, 1.0)
    for n in (20, 28, 36, 44):
        yield "offgrid", len(cal) - n, cal[-n:], (0.625, 0.875)


def compare():
    choices = planners(NAMES)
    baseline = q.references()
    idx = 0
    for source in q.selection.SOURCES:
        cal, d = q.selection.calibration(source)
        for group, start, traces, sizes in cases(source, cal):
            n = len(traces)
            for x in sizes:
                cap = round(e.cpu.calibrated_capacity(cal, n) * x)
                shift = idx % len(NAMES)
                idx += 1
                rows = {
                    name: trial(choices[name], traces, cap, d)
                    for name in NAMES[shift:] + NAMES[:shift]
                }
                ref = rows["Ours"]["J_us"]
                if group == "screen":
                    assert ref == baseline[source, n, x, "Ours"]
                for name, row in rows.items():
                    yield dict(
                        group=group,
                        data=source,
                        start=start,
                        n=n,
                        cap_x=x,
                        capacity=cap,
                        delta=d,
                        method=name,
                        **row,
                        saved_us=ref - row["J_us"],
                    )
        print(source, idx, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use standard Python without -O")
    q.selection.verify_lock()
    rows = list(compare())
    assert len(rows) == (192 + 108 + 24) * len(NAMES)
    write("reserve_replays.csv", rows)
    summary = list(report(rows))
    write("reserve_summary.csv", summary)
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
        )
