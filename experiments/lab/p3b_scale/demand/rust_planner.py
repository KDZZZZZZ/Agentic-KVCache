"""Compile once outside the wave, then bind the two integer P1 planners."""
from array import array
import ctypes as ct
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def build(directory: Path) -> Path:
    """Build a standalone library in a caller-owned staging directory."""
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / ("p3b_core.dll" if sys.platform == "win32" else "libp3b_core.so")
    src = Path(__file__).resolve().with_name("rust_core.rs")
    with TemporaryDirectory(dir=directory) as work:
        staged = Path(work) / target.name
        subprocess.run(["rustc", "--edition=2021", "--crate-type=cdylib", "-O", "-Dwarnings",
                        "-C", "overflow-checks=yes", str(src), "-o", str(staged)], cwd=work, check=True)
        staged.replace(target)
    return target


def load(path: Path):
    """Bind the pinned library. The caller supplies the P1 policies import path."""
    return _Planner(path)


class _Planner:
    def __init__(self, path):
        import policies

        self.decision = policies.Decision
        self.lib = ct.CDLL(str(Path(path).resolve()))
        native = self.lib.p3b_decide_v1
        ptr = ct.POINTER(ct.c_int64)
        native.argtypes = (ct.c_uint32, ct.c_size_t, ct.c_int64, ct.c_int64, ptr, ptr)
        native.restype = ct.c_int
        self.closed = False

    def close(self):
        """Release the Windows DLL lock only after all calls have joined."""
        if not self.closed and sys.platform == "win32":
            import _ctypes
            _ctypes.FreeLibrary(self.lib._handle)
        self.closed = True

    def __call__(self, name, jobs, capacity, delta):
        if self.closed:
            raise RuntimeError("Planner closed")
        if name not in ("Ours", "MDD-Base"):
            raise ValueError(f"Unsupported Rust policy {name!r}")
        count = len(jobs)
        if count > 65536 or any(type(x) is not int or not 0 < x <= 2**40 for x in (capacity, delta)):
            raise ValueError("Invalid wave size, capacity or page time")
        data = array("q")
        for job in jobs:
            if len(job) != 4 or any(type(x) is not int or not 0 <= x <= 2**40 for x in job):
                raise ValueError("Expected four bounded, nonnegative integers")
            data.extend(job)
        if len(data) != 4 * count:
            raise ValueError("Job count changed")
        inputs = (ct.c_int64 * len(data)).from_buffer(data)
        outputs = (ct.c_int64 * (2 * count))()
        status = self.lib.p3b_decide_v1(int(name == "MDD-Base"), count, capacity, delta, inputs, outputs)
        if status == 1:
            raise ValueError("Invalid page counts or hot prefix occupancy")
        if status:
            raise RuntimeError(f"Rust planner failed with status {status}")
        return self.decision(tuple(outputs[:count]), tuple(outputs[count:]), (0,) * count)
