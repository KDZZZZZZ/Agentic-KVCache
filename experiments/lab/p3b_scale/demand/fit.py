"""Isolated P3b backfill replay on the frozen, single-rank owner-progress runtime."""
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from p3b_scale.demand import flight, install, progress  # noqa: E402

OUTPUT = HERE.parent / "runs/fit"
OWNER = install.HOOK.with_name("p3b_fit.py")
parent_build, parent_design = progress.build, progress.design


def apply(root):
    shutil.copyfile(HERE / "fit_owner.py", root / OWNER)
    hook, sched = root / install.HOOK, root / install.SCHED
    install.replace(hook, "global_mode=True,", "global_mode=True, fit_admission=True,")
    install.replace(hook, "    state.in_service = set()", """    from sglang.srt.mem_cache.p3b_fit import Probe
    state.fit = Probe(state.emit)
    state.in_service = set()""")
    anchor = "        # Check if the grammar is ready in the grammar queue"
    install.replace(sched, anchor, """        _fit = getattr(getattr(self.tree_cache, "_p3b_demand", None), "fit", None)
        if _fit is not None:
            if self.schedule_policy != "fcfs" or self.tree_cache.prefetch_stop_policy != "wait_complete":
                raise RuntimeError("Backfill requires the frozen FCFS and wait_complete protocol")
            _fit.observe(self.tree_cache, self.waiting_queue, running_batch.batch_is_full)
""" + anchor)
    install.replace(sched, "        for req in candidates:", """        if (_fit is not None and not bounded_active and self.chunked_req is None
                and buffer_pipeline is None and not self.enable_lora and not self.enable_priority_preemption):
            candidates = list(candidates)
        else:
            _fit = None
        for _fit_index, req in enumerate(candidates):""")
    anchor = "                        self.prefill_admission_no_token = True"
    install.replace(sched, anchor, anchor + """
                        if _fit is not None and running_batch.batch_is_full:
                            _available = (adder.new_chunked_req is None
                                          and adder.budget_state() == AddReqResult.CONTINUE)
                            _p3b_trace("p3b_fit_reject", rid=req.rid, can_try=_available,
                                       selected=len(adder.can_run_list), running=running_bs)
                            if _available and _fit.offer(self.tree_cache, candidates, _fit_index):
                                running_batch.batch_is_full = False
                                continue""")
    anchor = "        for req in unschedulable:"
    install.replace(sched, anchor, """        if _fit is not None and _fit.offered is not None:
            # Keep the block on the original request after exactly one attempt.
            running_batch.batch_is_full = True
            _fit.finish(adder.can_run_list)

""" + anchor)


def build():
    parent, planner = parent_build()
    inputs = dict(parent=install.digest(parent / install.META), driver=install.digest(Path(__file__)),
                  owner=install.digest(HERE / "fit_owner.py"))
    dest = parent.with_name("agentic-kv-p3b-fit-" + flight.resident.lab.digest(inputs)[:12])
    files = (install.SCHED, install.HOOK, OWNER)
    manifest = json.loads((parent / install.META).read_text())
    if not dest.exists():
        with TemporaryDirectory(dir=parent.parent, prefix="fit-stage-") as work:
            root = Path(work) / "runtime"
            shutil.copytree(parent, root, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            apply(root)
            hashes = {str(p): install.digest(root / p) for p in files}
            data = dict(manifest, fit_admission=dict(inputs=inputs, files=hashes))
            (root / install.META).write_text(json.dumps(data, indent=2) + "\n")
            root.rename(dest)
    saved = json.loads((dest / install.META).read_text())
    proof = saved.pop("fit_admission")
    if (saved != manifest or proof["inputs"] != inputs or install.digest(dest / OWNER) != inputs["owner"]
            or proof["files"] != {str(p): install.digest(dest / p) for p in files}
            or install.digest(dest / flight.rust_runtime.LIB) != manifest["rust"]["library"]):
        raise ValueError("Backfill runtime drift")
    for src in (parent / "python").rglob("*.py"):
        path = src.relative_to(parent)
        if path not in files and install.digest(src) != install.digest(dest / path):
            raise ValueError(f"Backfill source drift at {path}")
    return dest, planner


def design(key):
    return dict(parent_design(key), fit_admission=install.digest(Path(__file__)))


if __name__ == "__main__":
    with (patch.object(progress, "design", design), patch.object(progress, "build", build),
          patch.object(flight, "OUTPUT", OUTPUT)):
        progress.main()
