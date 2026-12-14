"""Run either bounded protocol with a single-owner check before host allocation."""
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from p3b_scale.demand import flight, install, refill, rust_runtime  # noqa: E402

GUARD = install.HOOK.with_name("p3b_retire_guard.py")
base = flight.build


def apply(root):
    shutil.copyfile(HERE / "retire_guard.py", root / GUARD)
    install.replace(root / install.HOOK, "global_mode=True,", "global_mode=True, retired_guard=True,")
    anchor = "            if defer_read_staging and storage_reads.read_staging_backpressured("
    install.replace(root / install.RADIX, anchor, """            if getattr(self, "_p3b_demand", None) is not None:
                from sglang.srt.mem_cache.p3b_retire_guard import discard
                if discard(self, operation, info):
                    return True
""" + anchor)
    anchor = "    def _observe_cold_result(self, job):"
    install.replace(root / install.READS, anchor, anchor + """
        if getattr(job.operation, "p3b_obsolete", False):
            if job.demands:
                raise RuntimeError("A retired hint acquired a live demand")
            job.failure_status = Status.DEFERRED
            job.failure = ("retired_prefix", "Session already admitted")
            return""")


def build():
    parent, planner = base()
    inputs = dict(parent=install.digest(parent / install.META), driver=install.digest(Path(__file__)),
                  guard=install.digest(HERE / "retire_guard.py"))
    dest = parent.with_name("agentic-kv-p3b-guard-" + flight.resident.lab.digest(inputs)[:12])
    files = (install.HOOK, install.READS, install.RADIX, GUARD)
    manifest = json.loads((parent / install.META).read_text())
    if not dest.exists():
        with TemporaryDirectory(dir=parent.parent, prefix="guard-stage-") as work:
            root = Path(work) / "runtime"
            shutil.copytree(parent, root, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            apply(root)
            hashes = {str(p): install.digest(root / p) for p in files}
            data = dict(manifest, retired_guard=dict(inputs=inputs, files=hashes))
            (root / install.META).write_text(json.dumps(data, indent=2) + "\n")
            root.rename(dest)
    saved = json.loads((dest / install.META).read_text())
    guard = saved.pop("retired_guard")
    if (saved != manifest or guard["inputs"] != inputs or install.digest(dest / GUARD) != inputs["guard"]
            or guard["files"] != {str(p): install.digest(dest / p) for p in files}
            or install.digest(dest / rust_runtime.LIB) != manifest["rust"]["library"]):
        raise ValueError("Retirement guard runtime drift")
    for src in (parent / "python").rglob("*.py"):
        path = src.relative_to(parent)
        if path not in files and install.digest(src) != install.digest(dest / path):
            raise ValueError(f"Retirement guard source drift at {path}")
    return dest, planner


def main():
    with patch.object(flight, "build", build):
        if "--refill" in sys.argv:
            sys.argv.remove("--refill")
            refill.main()
        else:
            flight.main()


if __name__ == "__main__":
    main()
