"""Install and verify an isolated copy of batch-v4 with owner-thread dispatch."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from p3b_scale.demand import trace_patch

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[2]
BASE = Path("/var/tmp/agentic-kv-p3b-runtime-762106e-batch-v4")
SRT = Path("python/sglang/srt")
READS = SRT / "mem_cache/unified_cache/control_storage_reads.py"
RADIX = SRT / "mem_cache/unified_radix_cache.py"
QUERY = SRT / "managers/kv_control/p3b_batch.py"
HOOK = SRT / "mem_cache/p3b_demand.py"
SCHED = trace_patch.SCHEDULER
CPU = HOOK.parent / "p3b_cpu"
META = "p3b-source.json"
PINNED = {
    READS: "25e9f80f67dae6ddb7317e0d139a40c6a63bbdffed65855991f2f8af45952032",
    RADIX: "7d8e5bdefbc99d2188eed0a159c743773e4357dfe66bbf64e6f49d5c2562dfeb",
    QUERY: "c15f336481425888a160b76b98f387650b42c802a4d81da32d5281370ee026e2",
    **trace_patch.PINNED,
}
PLANNERS = [
    EXP / "kv-replay/kv_experiments" / name for name in ("page.py", "policies.py", "paper_policies.py")
] + [EXP / "prefix-study/prefix_solver.py", EXP / "redesign/cpu/scheduling_variants.py"]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def replace(path, old, new):
    source = path.read_text(encoding="utf8")
    if source.count(old) != 1:
        raise ValueError(f"Invalid hook position {path.name} {old}")
    patched = source.replace(old, new)
    compile(patched, str(path), "exec")
    path.write_bytes(patched.encode())


def build():
    for rel, fingerprint in PINNED.items():
        if digest(BASE / rel) != fingerprint:
            raise ValueError(f"Unexpected base file {rel}")
    inputs = {str(p.relative_to(EXP)): digest(p) for p in [
        Path(__file__), Path(trace_patch.__file__), HERE / "engine_hook.py", *PLANNERS]}
    inputs["base"] = digest(BASE / META)
    stamp = sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:12]
    dest = BASE.with_name("agentic-kv-p3b-demand-" + stamp)
    if not dest.exists():
        with TemporaryDirectory(dir=BASE.parent, prefix="p3b-read-stage-") as work:
            root = Path(work) / "runtime"
            shutil.copytree(BASE, root, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            trace = trace_patch.patch_runtime(root)
            (root / CPU).mkdir()
            for src in PLANNERS:
                shutil.copyfile(src, root / CPU / src.name)
            shutil.copyfile(HERE / "engine_hook.py", root / HOOK)
            anchor = "        executor._p3b_prefixes = (owner, merged)"
            replace(root / QUERY, anchor, anchor + """
        from sglang.srt.mem_cache.p3b_demand import activate
        activate(service.cache, executor)""")
            replace(root / READS, "    operations.sort(key=speculative)", """    state = getattr(cache, "_p3b_demand", None)
    if state is None:
        operations.sort(key=speculative)
    else:
        state.order(cache, operations, speculative)""")
            anchor = "            cc.prefetch_buffer.put(operation)"
            replace(root / RADIX, anchor, """            if (state := getattr(self, "_p3b_demand", None)) is not None:
                state.issue(self, operation)
""" + anchor)
            anchor = "        if TEST_RETRACT and running_bs > TEST_RETRACT_NO_PREFILL_BS:"
            replace(root / SCHED, anchor, """        if (state := getattr(self.tree_cache, "_p3b_demand", None)) is not None:
            state.admit(self.waiting_queue)

""" + anchor)
            files = [*PINNED, HOOK, *(CPU / p.name for p in PLANNERS)]
            artifacts = {str(p): digest(root / p) for p in files}
            manifest = json.loads((BASE / META).read_text())
            manifest["demand"] = dict(inputs=inputs, trace=trace, files=artifacts)
            (root / META).write_text(json.dumps(manifest, indent=2) + "\n")
            root.rename(dest)
    saved = json.loads((dest / META).read_text())["demand"]
    if saved["inputs"] != inputs or any(digest(dest / rel) != sig for rel, sig in saved["files"].items()):
        raise ValueError("Demand runtime drift")
    return dest
