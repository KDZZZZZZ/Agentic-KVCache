"""Prefer unqueued host victims within a retention level. Reject hints that need a waiter."""
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from p3b_scale.demand import coordinated, flight, install, progress, retired_first  # noqa: E402

OUTPUT = HERE.parent / "runs/queue_guard"


def patch_host(path):
    install.replace(path, "def _plan(tree, ct, count, priorities, strict, targets, rank, retired):",
                    "def _plan(tree, ct, count, priorities, strict, targets, rank, retired, queued):")
    install.replace(path, "        if strict and level[0]:",
                    "        if strict and (level[0] or node.key.cache_salt in queued):")
    install.replace(path, "key = (*level, live, component.session_ref_eviction_strategy(node), node.id)",
                    """key = (*level, live, node.key.cache_salt in queued,
               component.session_ref_eviction_strategy(node), node.id)""")
    install.replace(path, '    strict = state.policy == "Ours" and kind == "prefetch" and bool(priorities or targets)',
                    """    queued = getattr(getattr(state, "_lifetime", None), "queued", ())
    strict = kind == "prefetch" and bool(queued or (state.policy == "Ours" and (priorities or targets)))""")
    install.replace(path, "_plan(tree, ct, needed, priorities, strict, targets, rank, retired)",
                    "_plan(tree, ct, needed, priorities, strict, targets, rank, retired, queued)")
    install.replace(path, "victims.append(dict(sid=sid, retired=sid in retired,",
                    "victims.append(dict(sid=sid, queued=sid in queued, retired=sid in retired,")
    install.replace(path, "               retired_available_pages=available // page,",
                    "               waiting=len(queued), retired_available_pages=available // page,")


def build():
    parent, planner = coordinated.build()
    inputs = dict(parent=install.digest(parent / install.META), driver=install.digest(Path(__file__)))
    dest = parent.with_name("agentic-kv-p3b-queue-" + flight.resident.lab.digest(inputs)[:12])
    files = (retired_first.PHYSICAL, install.HOOK)
    manifest = json.loads((parent / install.META).read_text())
    if not dest.exists():
        with TemporaryDirectory(dir=parent.parent, prefix="queue-stage-") as work:
            root = Path(work) / "runtime"
            shutil.copytree(parent, root, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            patch_host(root / retired_first.PHYSICAL)
            install.replace(root / install.HOOK, "coordinated=True,", "coordinated=True, queue_guard=True,")
            hashes = {str(p): install.digest(root / p) for p in files}
            data = dict(manifest, queue_guard=dict(inputs=inputs, files=hashes))
            (root / install.META).write_text(json.dumps(data, indent=2) + "\n")
            root.rename(dest)
    saved = json.loads((dest / install.META).read_text())
    proof = saved.pop("queue_guard")
    if (saved != manifest or proof["inputs"] != inputs
            or proof["files"] != {str(p): install.digest(dest / p) for p in files}
            or install.digest(dest / flight.rust_runtime.LIB) != manifest["rust"]["library"]):
        raise ValueError("Queue guard runtime drift")
    for src in (parent / "python").rglob("*.py"):
        path = src.relative_to(parent)
        if path not in files and install.digest(src) != install.digest(dest / path):
            raise ValueError(f"Queue guard source drift at {path}")
    return dest, planner


def design(key):
    return dict(coordinated.design(key), queue_guard=install.digest(Path(__file__)))


if __name__ == "__main__":
    with (patch.object(progress, "design", design), patch.object(progress, "build", build),
          patch.object(flight, "OUTPUT", OUTPUT)):
        progress.main()
