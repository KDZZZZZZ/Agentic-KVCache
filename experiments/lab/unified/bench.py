"""Alternate Python and Rust decisions on identical opening snapshots."""
import argparse
from pathlib import Path
from statistics import median
import tempfile
from time import perf_counter_ns
from unified.backends.simulator import Simulator
from unified.core.events import Recorder
from unified.executor.scheduler import Scheduler
from unified.policies.registry import policy
from unified.policies.fast import compile_kernel
from unified.protocols.baseline import check_inputs, engine, environment
from unified.protocols.copilot import PACKS, SIZES, requests, wave
from unified.protocols.trial import write


def bench(kernel, group, name, repeats):
    rows = requests(group)
    page = group["page_us"]
    backend = Simulator(rows, group["host"], group["gpu"], page, page)
    state = Scheduler(rows, backend, policy(name), Recorder(), page, group["batch"]).snapshot()
    choices = [policy(name), policy(name, kernel)]
    expected = choices[0].decide(state)
    if choices[1].decide(state) != expected:
        raise ValueError("warm decision mismatch")
    times = [[], []]
    for i in range(repeats):
        for k in (i % 2, 1 - i % 2):
            start = perf_counter_ns()
            answer = choices[k].decide(state)
            times[k].append(perf_counter_ns() - start)
            if answer != expected:
                raise ValueError("timed decision mismatch")
    return dict(name=name, pack=group["pack"], size=group["size"], snapshot=engine.digest(state.encode()),
                python_ns=times[0], rust_ns=times[1], speedup=median(times[0]) / median(times[1]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--repeats", type=int, default=10)
    args = p.parse_args()
    check_inputs()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "order.so"
        stamp = compile_kernel(path)
        results = [bench(path, wave(pack, size), method, args.repeats)
                   for method in ("Ours", "MDD") for size in SIZES for pack in PACKS]
        write(args.output, dict(rust=stamp, environment=environment(), results=results,
                                bench_sha256=engine.sha(Path(__file__))))
