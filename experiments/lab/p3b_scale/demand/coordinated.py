"""Pack currently ready candidates and conditionally yield an already-late speculative head."""
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from p3b_scale.demand import aligned, fit, flight, install, progress  # noqa: E402

OUTPUT = HERE.parent / "runs/coordinated"
RULES = install.HOOK.with_name("p3b_yield_read.py")


def apply(root):
    shutil.copyfile(HERE / "yield_read.py", root / RULES)
    install.replace(root / install.HOOK, "fit_admission=True,", "fit_admission=True, coordinated=True,")
    install.replace(root / install.SCHED, "            candidates = list(candidates)", """            from sglang.srt.mem_cache.p3b_fit import footprint
            from sglang.srt.mem_cache.p3b_yield_read import pack
            candidates = pack(_fit, candidates, self.tree_cache.page_size, footprint)""")
    anchor = "    selected, keep, full = choose(state.decide, state.policy, sids, jobs, cap, state.delta, ready, demand, initial)"
    install.replace(root / aligned.OWNER, anchor, anchor + """
    from sglang.srt.mem_cache.p3b_yield_read import project
    spare = free + credit + sum(job[1] - k for job, k in zip(jobs, keep))
    original = selected
    if state.policy == "Ours":
        selected = project(original, [jobs[indices[s]] for s in ready], demand, state.delta, spare)""")
    install.replace(root / aligned.OWNER, "initial=initial, snapshot_us=now)",
                    "initial=initial, snapshot_us=now, yielded=selected != original)")


def build():
    parent, planner = fit.build()
    inputs = dict(parent=install.digest(parent / install.META), driver=install.digest(Path(__file__)),
                  rule=install.digest(HERE / "yield_read.py"))
    dest = parent.with_name("agentic-kv-p3b-coordinated-" + flight.resident.lab.digest(inputs)[:12])
    files = (install.SCHED, install.HOOK, aligned.OWNER, RULES)
    manifest = json.loads((parent / install.META).read_text())
    if not dest.exists():
        with TemporaryDirectory(dir=parent.parent, prefix="coordinated-stage-") as work:
            root = Path(work) / "runtime"
            shutil.copytree(parent, root, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            apply(root)
            hashes = {str(p): install.digest(root / p) for p in files}
            data = dict(manifest, coordinated=dict(inputs=inputs, files=hashes))
            (root / install.META).write_text(json.dumps(data, indent=2) + "\n")
            root.rename(dest)
    saved = json.loads((dest / install.META).read_text())
    proof = saved.pop("coordinated")
    if (saved != manifest or proof["inputs"] != inputs or install.digest(dest / RULES) != inputs["rule"]
            or proof["files"] != {str(p): install.digest(dest / p) for p in files}
            or install.digest(dest / flight.rust_runtime.LIB) != manifest["rust"]["library"]):
        raise ValueError("Coordinated runtime drift")
    for src in (parent / "python").rglob("*.py"):
        path = src.relative_to(parent)
        if path not in files and install.digest(src) != install.digest(dest / path):
            raise ValueError(f"Coordinated source drift at {path}")
    return dest, planner


def design(key):
    return dict(fit.design(key), coordinated=install.digest(Path(__file__)))


if __name__ == "__main__":
    with (patch.object(progress, "design", design), patch.object(progress, "build", build),
          patch.object(flight, "OUTPUT", OUTPUT)):
        progress.main()
