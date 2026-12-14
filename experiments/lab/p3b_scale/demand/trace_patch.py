"""Trace the pinned single-rank HiCache run in a disposable runtime copy."""

from hashlib import sha256
from pathlib import Path

MANAGERS = Path("python/sglang/srt/managers")
SCHEDULER = MANAGERS / "scheduler.py"
CONTROLLER = MANAGERS / "cache_controller.py"
PINNED = {
    SCHEDULER: "cbd42dcf7bb63288fabb70147891663a78aae9b557bb548a56c2f451c044a316",
    CONTROLLER: "0027e536277c57c175d70784e95eb45c751efe8d5fedc7107b5bf155b9980380",
}
IMPORT = "from sglang.srt.mem_cache.experiment_io import event as _p3b_trace"

# Use the native queue and forward timestamps. CPython on the Linux runtime
# uses CLOCK_MONOTONIC for both perf_counter and monotonic_ns.
ENQUEUE = """            req._p3b_gate_ready = None
            _p3b_trace(
                "p3b_enqueue", rid=req.rid, sid=req.cache_salt, retracted=is_retracted,
                entry_ns=round(req.time_stats.wait_queue_entry_time * 1e9),
            )"""
GATE = """                if getattr(req, "_p3b_gate_ready", None) is not bool(prefetch_done):
                    req._p3b_gate_ready = bool(prefetch_done)
                    _p3b_trace(
                        "p3b_gate", rid=req.rid, sid=req.cache_salt,
                        ready=req._p3b_gate_ready, observed_ns=time.monotonic_ns(),
                    )"""
ADMIT = """        for _p3b_req in admitted:
            _p3b_trace(
                "p3b_admit", rid=_p3b_req.rid, sid=_p3b_req.cache_salt,
                admit_ns=round(_p3b_req.time_stats.last_forward_entry_time * 1e9),
            )"""
READ = """                _p3b_end_ns = time.monotonic_ns()
                _p3b_trace(
                    "p3b_read", rid=operation.request_id,
                    sid=getattr(operation.token_ids, "cache_salt", None),
                    op_id=operation.id, start_ns=_p3b_start_ns, end_ns=_p3b_end_ns,
                    pages=len(batch_hashes), completed=hit_pages, offset_pages=i,
                )"""


def _insert(source: str, anchor: str, code: str, *, before: bool = False) -> str:
    if source.count(anchor) != 1:
        raise ValueError(f"Expected one trace anchor: {anchor}")
    return source.replace(anchor, code + "\n" + anchor if before else anchor + "\n" + code)


def _patch(file: Path, raw: bytes) -> bytes:
    text = _insert(raw.decode("utf8"), "\nimport time\n", IMPORT + "\n")
    if file == SCHEDULER:
        text = _insert(text, "            req.arrival_processed_tokens = self.processed_tokens_counter", ENQUEUE)
        text = _insert(text, "                req.time_stats.observe_storage_prefetch_ready(prefetch_done)", GATE)
        text = _insert(text, '        set_time_batch(can_run_list, "set_forward_entry_time")', ADMIT)
    else:
        text = _insert(text, "                try:\n                    hit_pages = self._page_transfer_kv_batch(",
                       "                _p3b_start_ns = time.monotonic_ns()", before=True)
        text = _insert(text, "                # Check termination", READ, before=True)
    compile(text, str(file), "exec")
    return text.encode("utf8")


def patch_runtime(root: Path) -> dict[str, str]:
    """Apply before any scheduler edits. Validate both inputs before writing either."""
    changes = {}
    for file, digest in PINNED.items():
        path = root / file
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"Unexpected batch-v4 trace source: {file}")
        changes[file] = _patch(file, raw)
    for file, raw in changes.items():
        (root / file).write_bytes(raw)
    return {
        "trace_patch_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "trace_scheduler_sha256": sha256(changes[SCHEDULER]).hexdigest(),
        "trace_controller_sha256": sha256(changes[CONTROLLER]).hexdigest(),
    }
