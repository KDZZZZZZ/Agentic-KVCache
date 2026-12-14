"""Isolate retired-first device eviction on top of the coordinated single-rank replay."""
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from p3b_scale.demand import coordinated, flight, install, progress  # noqa: E402

OUTPUT = HERE.parent / "runs/device_retire"
FULL = install.HOOK.parent / "unified_cache/components/full.py"
RULE = install.HOOK.with_name("p3b_device_order.py")
PARENT_FULL = "5d3a4c978a39f245ff52f35251c0214d42d09e209d7a87edb489dca4d7df115b"


def apply(root):
    shutil.copyfile(HERE / "device_order.py", root / RULE)
    install.replace(root / install.HOOK, "coordinated=True,", "coordinated=True, device_retire=True,")
    path = root / FULL
    install.replace(path, "import heapq", """import heapq
from sglang.srt.mem_cache import p3b_device_order""")
    install.replace(path, """        self._evict_device_heap = [
            (self.session_ref_eviction_strategy(n), n)""", """        self._evict_device_heap = [
            (p3b_device_order.priority(self, n), n)""")
    install.replace(path, """                self._evict_device_heap,
                (self.session_ref_eviction_strategy(lv.parent), lv.parent),""",
                    """                self._evict_device_heap,
                (p3b_device_order.priority(self, lv.parent), lv.parent),""")
    install.replace(path, "            self._evict_device_last_node = x",
                    """            p3b_device_order.picked(self, x)
            self._evict_device_last_node = x""")
    anchor = """        result = self.tree_core.evict_device_leaf(node_id, self.is_write_back)
        self._apply_eviction_result(result)"""
    install.replace(root / install.RADIX, anchor, anchor + """
        if (state := getattr(self, "_p3b_demand", None)) is not None:
            if self.is_write_back or result.backup_kv is not None:
                raise RuntimeError("Device audit requires synchronous write-through eviction")
            state.emit("p3b_device_release", node=node_id,
                       tokens=result.tracker.get(ComponentType.FULL, 0))""")


def build():
    parent, planner = coordinated.build()
    if install.digest(parent / FULL) != PARENT_FULL:
        raise ValueError("Unexpected FULL eviction implementation")
    inputs = dict(parent=install.digest(parent / install.META), driver=install.digest(Path(__file__)),
                  full=PARENT_FULL, rule=install.digest(HERE / "device_order.py"))
    dest = parent.with_name("agentic-kv-p3b-device-" + flight.resident.lab.digest(inputs)[:12])
    files = (FULL, RULE, install.HOOK, install.RADIX)
    manifest = json.loads((parent / install.META).read_text())
    if not dest.exists():
        with TemporaryDirectory(dir=parent.parent, prefix="device-stage-") as work:
            root = Path(work) / "runtime"
            shutil.copytree(parent, root, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            apply(root)
            hashes = {str(p): install.digest(root / p) for p in files}
            data = dict(manifest, device_retire=dict(inputs=inputs, files=hashes))
            (root / install.META).write_text(json.dumps(data, indent=2) + "\n")
            root.rename(dest)
    saved = json.loads((dest / install.META).read_text())
    proof = saved.pop("device_retire")
    if (saved != manifest or proof["inputs"] != inputs or install.digest(dest / RULE) != inputs["rule"]
            or proof["files"] != {str(p): install.digest(dest / p) for p in files}
            or install.digest(dest / flight.rust_runtime.LIB) != manifest["rust"]["library"]):
        raise ValueError("Device runtime drift")
    for src in (parent / "python").rglob("*.py"):
        path = src.relative_to(parent)
        if path not in files and install.digest(src) != install.digest(dest / path):
            raise ValueError(f"Device source drift at {path}")
    return dest, planner


def design(key):
    return dict(coordinated.design(key), device_retire=install.digest(Path(__file__)))


if __name__ == "__main__":
    with (patch.object(progress, "design", design), patch.object(progress, "build", build),
          patch.object(flight, "OUTPUT", OUTPUT)):
        progress.main()
