"""Strictly separate the owners of calibration and replay sessions within cal."""

import argparse
from bisect import bisect_right
from dataclasses import replace
from statistics import median
from unittest.mock import patch

from observed_returns import observed_simulator, remaining
from partitions import NAMES
from validate_batch import e, planners, q, report, trial, write


def bucket(pages):
    return 0 if pages <= 96 else 1 if pages <= 192 else 2


def parameters(train):
    values = [t for seq in train for t in seq]
    pooled = round(median(t.use for t in values))
    estimates = tuple(
        round(median([t.use for t in values if bucket(t.pages) == b] or [pooled]))
        for b in range(3)
    )
    return e.cpu.calibrated_capacity(train, 32), estimates


def conditional_gap(train):
    """Median residual time among past gaps that survived the current age."""
    gaps: list[list[int]] = [[], [], []]
    for seq in train:
        for turn in seq:
            gaps[bucket(turn.pages)].append(turn.gap)
    for group in gaps:
        group.sort()

    def forecast(returned, elapsed, previous_gap, pages, delta):
        if returned:
            return 0
        values = gaps[bucket(pages)]
        left = bisect_right(values, elapsed)
        if left == len(values):
            return remaining(False, elapsed, previous_gap, pages, delta)
        mid = (left + len(values)) // 2
        if (len(values) - left) % 2:
            return values[mid] - elapsed
        return (values[mid - 1] + values[mid] + 1) // 2 - elapsed

    return forecast


def compare(conditional=False):
    choices = planners(NAMES)
    for source in q.selection.SOURCES:
        cal, d = q.selection.calibration(source)
        half = len(cal) // 2
        assert half % 32 == 0 and len(cal) == 2 * half
        for fold in (0, 1):
            train = cal[half:] if fold == 0 else cal[:half]
            start = fold * half
            m, estimates = parameters(train)
            sim = observed_simulator(
                conditional_gap(train) if conditional else remaining
            )
            for offset in range(start, start + half, 32):
                # Only the estimate is changed. The executor still owns the real
                # trace and publishes each new request at the actual release.
                traces = [
                    [replace(t, estimate=estimates[bucket(t.pages)]) for t in seq]
                    for seq in cal[offset : offset + 32]
                ]
                for x in (0.5, 0.75, 1.0):
                    cap = round(m * x)
                    with patch.object(e.simulator, "simulate", sim):
                        rows = {
                            name: trial(choices[name], traces, cap, d) for name in NAMES
                        }
                    for name, row in rows.items():
                        yield dict(
                            group=source,
                            data=source,
                            start=offset,
                            fold=fold,
                            n=32,
                            cap_x=x,
                            capacity=cap,
                            delta=d,
                            estimates=estimates,
                            method=name,
                            **row,
                            saved_us=rows["Ours"]["J_us"] - row["J_us"],
                        )
        print(source, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use standard Python without -O")
    q.selection.verify_lock()
    parser = argparse.ArgumentParser()
    parser.add_argument("--conditional", action="store_true")
    args = parser.parse_args()
    rows = list(compare(args.conditional))
    assert len(rows) == 108 * len(NAMES)
    key = "conditional" if args.conditional else "crossfit"
    write(f"{key}_replays.csv", rows)
    write(f"{key}_summary.csv", list(report(rows)))
