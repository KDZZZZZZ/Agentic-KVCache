"""Optional offline paired CPU timing. Never replace measured server planning times."""
import csv
import gc
import gzip
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from diagnose_p3 import Baseline, CUT, INPUTS, OUT, RF, activate, candidate, require, source


def profile(log, metrics):
    from unified.core.state import Snapshot
    from unified.policies.registry import policy

    methods = [policy(candidate(k)[0]) for k in (RF, CUT)]
    samples = []
    count = 0
    with gzip.open(log, "rb") as stream:
        for line in stream:
            if not line.startswith(b'{"kind":"decision"'):
                continue
            if count % 16 == 0:
                event = json.loads(line)
                state = Snapshot.decode(event["snapshot"])
                require(all(p.decide(state).encode() == event["plan"] for p in methods), "different plan")
                samples.append(state)
            count += 1
    require(count == metrics["decisions"], "incorrect sampling frame")
    elapsed = [0, 0]
    enabled = gc.isenabled()
    gc.disable()
    try:
        for i, state in enumerate(samples):
            for which in ((0, 1, 1, 0) if i % 2 == 0 else (1, 0, 0, 1)):
                start = perf_counter_ns()
                plan = methods[which].decide(state)
                elapsed[which] += perf_counter_ns() - start
                del plan
    finally:
        if enabled:
            gc.enable()
    return dict(samples=len(samples), calls_each=2 * len(samples),
                pending_sum=sum(len(s.pending) for s in samples),
                rf_ns=elapsed[0], cut_ns=elapsed[1], python=platform.python_version(), os=platform.system())


def main():
    base = Baseline()
    rows = []
    with TemporaryDirectory() as tmp:
        activate(base, "b", Path(tmp))
        for n in INPUTS:
            for label in (RF, CUT):
                log, _, metrics = source(base, n, label)
                rows.append(dict(size=n, source=label, **profile(log, metrics)))
    with (OUT / "p3b_cpu_pair.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
