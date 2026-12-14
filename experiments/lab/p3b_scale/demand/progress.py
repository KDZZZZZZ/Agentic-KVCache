"""Run the five frozen P3b policies with the same single-owner storage progress."""
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from p3b_scale.demand import flight, guarded, install, pipelined, refill, retired_first  # noqa: E402

POLL = install.HOOK.with_name("p3b_progress.py")
TOKENIZER = install.SRT / "managers/tokenizer_control_mixin.py"
SingleController = flight.Controller


def controller(engine, policy, delta, batch, emit, *, native=None):
    # ReadLane.action uses the original engine class for single-action FIFO
    # policies. Only the two sliding windows need a separate ACK tracker.
    cls = pipelined.Controller if policy in ("Ours", "MDD-Base") else SingleController
    return cls(engine, policy, delta, batch, emit, native=native)


def apply(root):
    retired_first.apply(root)
    shutil.copyfile(HERE / "poll_owner.py", root / POLL)
    anchor = '            setattr(self, f"{name}_communicator", comm)'
    install.replace(root / TOKENIZER, anchor, '''            if resp_type is KVControlReqOutput:
                from sglang.srt.mem_cache.p3b_progress import ControlReplies
                comm = ControlReplies(self._dispatch_to_scheduler, get_parallel().num_dp_ranks)
''' + anchor)
    anchor = "        self.kv_control_service = create_scheduler_service(self.tree_cache)"
    install.replace(root / install.SCHED, anchor, anchor + '''
        if self.kv_control_service is not None:
            from sglang.srt.mem_cache.p3b_progress import attach
            attach(self)''')
    anchor = "                storage_reads.mark_read_query_done(operation)"
    install.replace(root / install.RADIX, anchor, anchor + '''
                if getattr(self, "_p3b_demand", None) is not None:
                    self._p3b_demand.emit("p3b_query_seen", op_id=operation.id,
                                          hit_tokens=operation.storage_hit_count)''')
    anchor = '            on_publish = getattr(operation, "native_on_publish", None)'
    install.replace(root / install.RADIX, anchor, '''            if getattr(self, "_p3b_demand", None) is not None:
                self._p3b_demand.emit("p3b_publish", op_id=operation.id, tokens=completed_tokens)
''' + anchor)


def build():
    parent, planner = guarded.build()
    inputs = {name: install.digest(HERE / name) for name in ("progress.py", "poll_owner.py", "retired_first.py")}
    inputs["parent"] = install.digest(parent / install.META)
    dest = parent.with_name("agentic-kv-p3b-progress-" + flight.resident.lab.digest(inputs)[:12])
    files = (POLL, TOKENIZER, install.SCHED, install.RADIX, retired_first.PHYSICAL)
    manifest = json.loads((parent / install.META).read_text())
    if not dest.exists():
        with TemporaryDirectory(dir=parent.parent, prefix="progress-stage-") as work:
            root = Path(work) / "runtime"
            shutil.copytree(parent, root, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            apply(root)
            hashes = {str(p): install.digest(root / p) for p in files}
            data = dict(manifest, owner_progress=dict(inputs=inputs, files=hashes))
            (root / install.META).write_text(json.dumps(data, indent=2) + "\n")
            root.rename(dest)
    saved = json.loads((dest / install.META).read_text())
    proof = saved.pop("owner_progress")
    if (saved != manifest or proof["inputs"] != inputs or install.digest(dest / POLL) != inputs["poll_owner.py"]
            or proof["files"] != {str(p): install.digest(dest / p) for p in files}
            or install.digest(dest / flight.rust_runtime.LIB) != manifest["rust"]["library"]):
        raise ValueError("Owner progress runtime drift")
    for src in (parent / "python").rglob("*.py"):
        path = src.relative_to(parent)
        if path not in files and install.digest(src) != install.digest(dest / path):
            raise ValueError(f"Progress source drift at {path}")
    return dest, planner


def design(key):
    data = pipelined.design(key)
    data["owner_progress"] = install.digest(Path(__file__))
    return data


def main():
    with (patch.object(flight, "Controller", controller), patch.object(flight, "build", build),
          patch.object(flight, "design", design), patch.object(flight, "submit", refill.submit)):
        flight.main()


if __name__ == "__main__":
    main()
