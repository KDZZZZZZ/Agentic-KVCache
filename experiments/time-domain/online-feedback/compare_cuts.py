"""Replay Cut-Online or its recut variant against the same Ours baselines."""

import argparse
import csv
from unittest.mock import patch

from observed_returns import observed_simulator
from validate_batch import OUT, e, planners, q, report, trial, write
from validate_reserve import cases


def compare(name):
    choose = planners([name])[name]
    for protocol, simulator in (
        ("reserve", e.simulator.simulate),
        ("observed", observed_simulator()),
    ):
        with (OUT / f"{protocol}_replays.csv").open(encoding="utf8") as f:
            baseline = {
                (
                    r["group"],
                    r["data"],
                    int(r["start"]),
                    int(r["n"]),
                    float(r["cap_x"]),
                ): r
                for r in csv.DictReader(f)
                if r["method"] == "Ours"
            }
        assert len(baseline) == 324
        with patch.object(e.simulator, "simulate", simulator):
            for source in q.selection.SOURCES:
                cal, d = q.selection.calibration(source)
                for group, start, traces, sizes in cases(source, cal):
                    n = len(traces)
                    for x in sizes:
                        ref = baseline[group, source, start, n, x]
                        cap = round(e.cpu.calibrated_capacity(cal, n) * x)
                        assert (cap, d) == (int(ref["capacity"]), int(ref["delta"]))
                        row = trial(choose, traces, cap, d)
                        yield dict(
                            group=protocol + "-" + group,
                            data=source,
                            start=start,
                            n=n,
                            cap_x=x,
                            capacity=cap,
                            delta=d,
                            method=name,
                            **row,
                            saved_us=int(ref["J_us"]) - row["J_us"],
                        )
                print(protocol, source, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use standard Python without -O")
    q.selection.verify_lock()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "method", nargs="?", choices=("Cut-Online", "Cut-Reserve"), default="Cut-Online"
    )
    args = parser.parse_args()
    rows = list(compare(args.method))
    assert len(rows) == 648
    key = args.method.lower().replace("-", "_")
    write(f"{key}_replays.csv", rows)
    write(f"{key}_summary.csv", list(report(rows)))
