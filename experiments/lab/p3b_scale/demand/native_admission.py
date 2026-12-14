"""Paired P3b ablation. Remove only the extra ordering pass on the engine wait queue."""
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from p3b_scale.demand import flight, install, progress  # noqa: E402

OUTPUT = HERE.parent / "runs/native_admission"
parent_build, parent_design = progress.build, progress.design


def apply(root):
    install.replace(root / install.SCHED, '''        if (state := getattr(self.tree_cache, "_p3b_demand", None)) is not None:
            state.admit(self.waiting_queue)
''', "")
    install.replace(root / install.HOOK, "global_mode=True,", "global_mode=True, native_admission=True,")


def build():
    parent, planner = parent_build()
    inputs = dict(parent=install.digest(parent / install.META), driver=install.digest(Path(__file__)))
    dest = parent.with_name("agentic-kv-p3b-native-admission-" + flight.resident.lab.digest(inputs)[:12])
    files = (install.SCHED, install.HOOK)
    manifest = json.loads((parent / install.META).read_text())
    if not dest.exists():
        with TemporaryDirectory(dir=parent.parent, prefix="admission-stage-") as work:
            root = Path(work) / "runtime"
            shutil.copytree(parent, root, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            apply(root)
            hashes = {str(p): install.digest(root / p) for p in files}
            data = dict(manifest, native_admission=dict(inputs=inputs, files=hashes))
            (root / install.META).write_text(json.dumps(data, indent=2) + "\n")
            root.rename(dest)
    saved = json.loads((dest / install.META).read_text())
    proof = saved.pop("native_admission")
    if (saved != manifest or proof["inputs"] != inputs
            or proof["files"] != {str(p): install.digest(dest / p) for p in files}
            or install.digest(dest / flight.rust_runtime.LIB) != manifest["rust"]["library"]):
        raise ValueError("Native admission runtime drift")
    for src in (parent / "python").rglob("*.py"):
        path = src.relative_to(parent)
        if path not in files and install.digest(src) != install.digest(dest / path):
            raise ValueError(f"Native admission source drift at {path}")
    return dest, planner


def design(key):
    return dict(parent_design(key), native_admission=install.digest(Path(__file__)))


if __name__ == "__main__":
    with (patch.object(progress, "design", design), patch.object(progress, "build", build),
          patch.object(flight, "OUTPUT", OUTPUT)):
        progress.main()
