"""Additional calibration combinations after fixing both parent/child pairs."""

from random import Random
from unittest.mock import patch

from observed_returns import observed_simulator
from validate_batch import e, planners, q, report, trial, write

NAMES = ("Ours", "Batch-Reserve", "Cut-Online", "Cut-Reserve")


def compare():
    choices = planners(NAMES)
    observed = observed_simulator()
    for source in q.selection.SOURCES:
        cal, d = q.selection.calibration(source)
        assert len(cal) >= 64
        for seed in range(31001, 31007):
            subset = Random(seed).sample(list(cal), 64)
            for traces in (subset[:24], subset[24:]):
                n = len(traces)
                for x in (0.5, 0.75, 1.0):
                    cap = round(e.cpu.calibrated_capacity(cal, n) * x)
                    shift = seed % len(NAMES)
                    with patch.object(e.simulator, "simulate", observed):
                        rows = {
                            name: trial(choices[name], traces, cap, d)
                            for name in NAMES[shift:] + NAMES[:shift]
                        }
                    for name in NAMES:
                        yield dict(
                            group=f"partition{n}",
                            data=source,
                            start=seed,
                            n=n,
                            cap_x=x,
                            capacity=cap,
                            delta=d,
                            method=name,
                            **rows[name],
                            saved_us=rows["Ours"]["J_us"] - rows[name]["J_us"],
                        )
        print(source, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use standard Python without -O")
    q.selection.verify_lock()
    rows = list(compare())
    assert len(rows) == 108 * len(NAMES)
    write("partitions_replays.csv", rows)
    write("partitions_summary.csv", list(report(rows)))
