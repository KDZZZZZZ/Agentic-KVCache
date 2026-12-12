"""Inputs from the archived P1 and P3b protocols."""
import json
import platform
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parents[1]
LAB, ROOT = HERE.parent, HERE.parents[2]
DATA = LAB / "datasets/holdout/copilot.json.gz"
GPU_CONFIG = LAB.parent / "redesign/gpu/target_gpu.json"
if str(LAB) not in sys.path:
    sys.path.insert(0, str(LAB))
import engine  # noqa: E402

LOCK = json.loads((HERE / "protocols/lock.json").read_text())


def check_inputs():
    for f, sha in LOCK["sources"].items():
        if engine.sha(ROOT / f) != sha:
            raise ValueError("frozen source changed: " + f)


def runtime_hash(root):
    return engine.digest({p.relative_to(root).as_posix(): engine.sha(p)
                          for p in (root / "python").rglob("*")
                          if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"})


def environment():
    cpu = Path("/proc/cpuinfo")
    return dict(platform=platform.platform(), python=sys.version,
                cpu=next((s.split(":")[-1].strip() for s in cpu.read_text().splitlines()
                          if s.startswith("model name")), "") if cpu.exists() else platform.processor(),
                quota={x: Path("/sys/fs/cgroup", x).read_text().strip()
                       for x in ("cpu.max", "memory.max") if Path("/sys/fs/cgroup", x).exists()})


def source_hashes(physical=False):
    paths = [f for f in HERE.rglob("*") if f.suffix in (".py", ".patch", ".rs")
             and not {"runs", "tests", "results"}.intersection(f.relative_to(HERE).parts)
             and (physical or "sglang" not in f.relative_to(HERE).parts)
             and (f.parent.name != "audit" or f.name == "invariants.py")
             and f.name not in ("bench.py", "run.py")]
    return {engine.relative(p): engine.sha(p) for p in sorted(paths + [HERE / "protocols/lock.json"])}
