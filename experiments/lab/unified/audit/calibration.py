"""P3a single-lane HiCacheFile to host publication, without CUDA or cache flushing."""
import argparse
import json
from pathlib import Path
import tempfile
from time import monotonic_ns

from unified.audit.metrics import require
from unified.core.events import events
from unified.protocols.baseline import check_inputs, engine, environment, source_hashes
from unified.protocols.copilot import PAGE, SIZES
from unified.protocols.trial import write
from unified.backends.sglang.host_check import compare, drain, fixture, seed, transfer
from unified.backends.sglang.prepare import verify
import disk

DEPTHS = (1, 4, 16, 64)


def service(rows, count):
    active = {}
    total = observed = 0
    for e in rows:
        if e["kind"] == "admit":
            require(e["key"] not in active, "overlapping admission")
            active[e["key"]] = e["at"]
        elif e["kind"] == "released":
            start = active.pop(e["key"], None)
            require(start is not None and start <= e["at"], "unpaired physical release")
            total += e["at"] - start
            observed += 1
    require(not active and observed == count, "incomplete occupancy sample")
    return total


def fit(root):
    """Pool all calibration recoveries, without inspecting any policy scores."""
    path = root / "p3a-cal/calibration.json"
    probe = json.loads(path.read_text())
    samples = probe["samples"]
    page = round(sum(r["issue_to_ready_us"] for r in samples) / sum(r["pages"] for r in samples))
    groups = []
    for size in (32, *SIZES):
        base = root / f"cal{size}"
        runs = json.loads((base / "pilot/manifest.json").read_text())["runs"]
        (key, row), = [(k, r) for k, r in runs.items() if r["policy"] == "Native"]
        attempt = base / key / row["attempt"]
        fp = json.loads((attempt / "finished.json").read_text())["fingerprint"]
        s = fp["spec"]
        require(engine.digest(fp) == key and s["engine"]["runtime"] == probe["runtime"] and
                (s["backend"], s["pack"], s["size"], s["policy"], s["tier"], s["repeat"]) ==
                ("sglang", "cal", size, "Native", "tight", 0), "incorrect calibration run")
        log = attempt / "events.jsonl.gz"
        require(engine.sha(log) == row["raw"][log.name], "damaged calibration log")
        groups.append(dict(size=size, run=key, count=6 * size, occupied_us=service(events(log), 6 * size)))
    hold = round(sum(r["occupied_us"] for r in groups) / sum(r["count"] for r in groups))
    return dict(page_us=page, hold_us=hold, calibration_sha256=engine.sha(path), native=groups)


def measure(backend, pool, ids, repeats):
    samples = []
    for rep in range(repeats):
        shift = rep % len(DEPTHS)
        for n in DEPTHS[shift:] + DEPTHS[:shift]:
            key = str(n)
            before = disk.proc_reads()
            issued = monotonic_ns() // 1000
            transfer(backend, key, 0, n)
            ready = monotonic_ns() // 1000
            after = disk.proc_reads()
            start, end = backend.last_io
            require(issued <= start <= end <= ready, "invalid read timestamps")
            require(compare(backend, pool, ids, key) == n, "short host publication")
            drain(backend)
            samples.append(dict(repeat=rep, pages=n, logical_read_bytes=n * disk.PAGE_BYTES,
                                process_read_bytes=None if None in (before, after) else after - before,
                                dispatch_us=start - issued, worker_us=end - start, publish_us=ready - end,
                                issue_to_ready_us=ready - issued))
    return samples


def run(storage, output, repeats):
    require(repeats > 0, "expected positive repeat count")
    output.mkdir(parents=True, exist_ok=False)
    import sglang
    import torch

    check_inputs()
    runtime = verify(Path(sglang.__file__).resolve().parents[2])
    sources = source_hashes(True)
    for path in (Path(__file__), Path(disk.__file__)):
        sources[engine.relative(path)] = engine.sha(path)
    # One disjoint, aligned synthetic prefix per depth. No holdout sessions.
    sessions = [dict(key=str(n), sid=f"cal-{n}", prefix=[n] * (PAGE * n)) for n in DEPTHS]
    storage.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=storage, prefix="unified-cal-") as tmp:
        backend, pool, store = fixture(max(DEPTHS), tmp, sessions)
        try:
            ids = seed(backend, pool, store)
            backend.worker.submit(lambda: None).result()
            samples = measure(backend, pool, ids, repeats)
        finally:
            backend.close()
            store.close()
    write(output / "calibration.json", dict(
        runtime=runtime, sources=sources, environment=environment(), torch=str(torch.__version__),
        storage=str(storage.resolve()), backend="HiCacheFile", input_sha256=engine.digest(sessions),
        page_bytes=disk.PAGE_BYTES, max_inflight_reads=1, repeats=repeats, samples=samples,
        physical_read_bytes=None, cache_hit_rate=None,
        accounting="As written, then reused. /proc/self/io read_bytes is process-wide. "
                   "WSL guest counters cannot identify host device reads or cache hits."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--storage", type=Path)
    mode.add_argument("--fit", type=Path, help="calibration runs directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    if args.fit:
        if args.output.exists():
            raise FileExistsError(args.output)
        write(args.output, fit(args.fit))
    else:
        run(args.storage, args.output, args.repeats)
