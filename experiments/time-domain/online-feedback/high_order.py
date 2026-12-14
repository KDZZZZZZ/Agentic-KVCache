"""Optional native exact_order accelerator for integer CPU replays, built in temp."""

import atexit
import ctypes
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "prefix-study"))


@lru_cache(maxsize=1)
def kernel():
    src = HERE / "high_order.cpp"
    directory = tempfile.TemporaryDirectory(prefix="kv-order-build-")
    build = directory.name
    try:
        suffix = ".dll" if os.name == "nt" else ".so"
        name = "order" + suffix
        if os.name == "nt":
            cmd = [
                "clang-cl",
                "/nologo",
                "/LD",
                "/O2",
                "/EHsc",
                "/std:c++17",
                str(src),
                "/Fe:" + name,
            ]
        else:
            cmd = ["c++", "-O3", "-shared", "-fPIC", "-std=c++17", str(src), "-o", name]
        result = subprocess.run(cmd, cwd=build, text=True, capture_output=True)
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)
        lib = ctypes.CDLL(str(Path(build) / name))
        # Release the mapped DLL before removing this process's private build.
        atexit.register(directory.cleanup)
        if os.name == "nt":
            import _ctypes

            atexit.register(getattr(_ctypes, "FreeLibrary"), lib._handle)
        func = lib.exact_order
        ll = ctypes.c_longlong
        func.argtypes = (
            ctypes.c_int,
            ctypes.POINTER(ll),
            ll,
            ll,
            ctypes.POINTER(ctypes.c_int),
        )
        func.restype = ctypes.c_int
        return func
    except Exception:
        directory.cleanup()
        raise


def order(jobs, capacity, delta):
    """Same positive-cost greedy order as prefix_solver, before the EDD guard."""
    size = len(jobs)
    if not size:
        return ()
    if type(capacity) is not int or type(delta) is not int or min(capacity, delta) <= 0:
        raise ValueError("positive integer capacity and page time required")
    if size > 4096 or capacity > 10**8 or delta > 10**6:
        raise ValueError("outside high-concurrency measurement bounds")
    hot = 0
    for n, r, w, u in jobs:
        if (
            type(n) is not int
            or type(r) is not int
            or type(w) is not int
            or type(u) is not int
            or not 0 <= r <= n <= capacity
            or n == 0
            or not 0 <= w <= 10**12
            or not 0 <= u <= 10**12
        ):
            raise ValueError("invalid integer snapshot")
        hot += r
    # Leave a wide margin in all cumulative times and suffix sums.
    bound = sum(n * delta + u for n, _, _, u in jobs) + max(j[2] for j in jobs)
    if hot > capacity or bound * size >= 2**59:
        raise ValueError("overfull or outside exact int64 range")
    flat = (ctypes.c_longlong * (4 * size))(*(v for row in jobs for v in row))
    out = (ctypes.c_int * size)()
    status = kernel()(size, flat, capacity, delta, out)
    if status:
        raise RuntimeError(f"native order status {status}")
    return tuple(out)
