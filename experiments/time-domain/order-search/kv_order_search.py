"""Online order planners. Only current, integer-tick snapshots enter the search."""

import atexit
import ctypes as ct
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1] / "kv-replay" / "kv_experiments"
if str(ARCHIVE) not in sys.path:
    sys.path.append(str(ARCHIVE))
import page  # noqa: E402

SOURCES = ("kv_order_search.py", "slot_curve.hpp", "dynasearch.cpp", "fbsc.cpp")
NAMES = ("Dynasearch-1T", "Dynasearch-3T", "FBSC")
Int = ct.c_int
Tick = ct.c_longlong


@lru_cache(maxsize=1)
def _kernel():
    """Build once per process in a private directory, outside the source tree."""
    directory = tempfile.TemporaryDirectory(prefix="kv-order-search-")
    build = Path(directory.name)
    sources = [str(HERE / src) for src in SOURCES if src.endswith(".cpp")]
    windows = os.name == "nt"
    target = "search.dll" if windows else "search.so"
    if windows:
        compiler = shutil.which("clang-cl") or shutil.which("cl")
        flags = ["/nologo", "/LD", "/O2", "/EHsc", "/std:c++17", "/Fe:" + target]
    else:
        compiler = shutil.which("c++")
        flags = ["-O3", "-fPIC", "-shared", "-std=c++17", "-o", target]
    try:
        if not compiler:
            raise RuntimeError(
                "Order search needs a C++17 compiler (clang-cl/cl on Windows, c++ elsewhere)"
            )
        result = subprocess.run(
            [compiler, *flags, *sources],
            cwd=build,
            capture_output=True,
            text=True,
            errors="replace",
        )
        if result.returncode:
            raise RuntimeError(
                f"Order search build failed\n{result.stdout}{result.stderr}"
            )
        lib = ct.CDLL(str(build / target))
        times, ids = ct.POINTER(Tick), ct.POINTER(Int)
        lib.kv_neighborhood.argtypes = [
            times,
            Int,
            Tick,
            Tick,
            ids,
            Int,
            Int,
            ids,
            times,
        ]
        lib.kv_fbsc.argtypes = [times, Int, Tick, Tick, ids, ids]
        lib.kv_neighborhood.restype = lib.kv_fbsc.restype = Int
    except Exception:
        directory.cleanup()
        raise
    atexit.register(directory.cleanup)
    if windows:
        import _ctypes

        atexit.register(getattr(_ctypes, "FreeLibrary"), lib._handle)
    return lib


def _validate(jobs, capacity, delta):
    page._check(jobs, capacity, delta)
    if type(delta) is not int or any(
        type(t) is not int for _, _, w, u in jobs for t in (w, u)
    ):
        raise ValueError("Scale all times to common integer ticks before planning")
    # Bound table indices and signed 64-bit clocks, including suffix sums.
    n = len(jobs)
    horizon = max(w for _, _, w, _ in jobs) + sum(u for _, _, _, u in jobs)
    horizon += (capacity + 2 * sum(size for size, *_ in jobs)) * delta
    if (n + 1) * (2 * n + 1) >= 2**31 or (n + 2) * horizon >= 2**60:
        raise ValueError("Snapshot exceeds native index or clock range")


def _pack(jobs):
    return (Tick * (4 * len(jobs)))(*(x for row in jobs for x in row))


def _clock_order(jobs, capacity, delta, *, memory):
    """Stable tie order: least missing work, then original id. Scale by 2M."""
    work = [(n - r) * delta for n, r, _, _ in jobs]
    area = [2 * n * u + (n * n - r * r) * delta for n, r, _, u in jobs]
    scale = 2 * capacity
    pending = sorted(range(len(jobs)), key=work.__getitem__)
    lane = pressure = 0
    order = []
    while pending:
        i = min(
            pending,
            key=lambda j: max(
                scale * jobs[j][2],
                scale * (lane + work[j]),
                pressure + area[j] if memory else 0,
            ),
        )
        pending.remove(i)
        order.append(i)
        lane += work[i]
        pressure += area[i]
    return tuple(order)


@dataclass(frozen=True)
class Neighborhood:
    """One proposal, before the strict F acceptance test. Bounds concern this center only."""

    plan: page.Plan
    score: int  # optimistic cost for 1T, exact ordered cost for 3T
    lower: int
    expanded: int
    width_drops: int
    dominated: int

    @property
    def ordered_gap_bound(self):
        return self.plan.cost - self.lower


def _search(jobs, capacity, delta, data, order, width, exact):
    n = len(jobs)
    out, stats = (Int * n)(), (Tick * 5)()
    rc = _kernel().kv_neighborhood(
        data, n, capacity, delta, (Int * n)(*order), width, exact, out, stats
    )
    if rc:
        raise RuntimeError("Native neighborhood search failed")
    plan = page.fixed(jobs, capacity, tuple(out), delta)
    score, lower, expanded, drops, dominated = stats
    tolerance = 0 if exact else n * (delta - 1)
    if not lower <= score <= plan.cost <= score + tolerance:
        raise ArithmeticError(
            "Neighborhood certificate disagrees with fixed-order evaluation"
        )
    return Neighborhood(plan, score, lower, expanded, drops, dominated)


def neighborhood(jobs, capacity, delta, order, *, width=3, exact=False):
    """Search all disjoint insertion blocks. width=0 removes the label cap for small oracles."""
    jobs, order = tuple(jobs), tuple(order)
    _validate(jobs, capacity, delta)
    if any(type(i) is not int for i in order) or sorted(order) != list(
        range(len(jobs))
    ):
        raise ValueError("Expected a permutation of all requests")
    if type(width) is not int or not 0 <= width < 2**31 or type(exact) is not bool:
        raise ValueError("Expected nonnegative int32 width and boolean exact")
    return _search(jobs, capacity, delta, _pack(jobs), order, width, exact)


def _dynasearch(jobs, capacity, delta, exact):
    order = _clock_order(jobs, capacity, delta, memory=True)
    best = page.fixed(jobs, capacity, order, delta)
    data = _pack(jobs)
    for _ in range(3):
        if not best.cost:
            break
        candidate = _search(jobs, capacity, delta, data, best.order, 3, exact).plan
        # The single track can rank two permutations in the wrong order.
        if candidate.cost >= best.cost:
            break
        best = candidate
    return best


def _fbsc(jobs, capacity, delta):
    def evaluate(order):
        plan = page.fixed(jobs, capacity, order, delta)
        wait = page.replay(jobs, capacity, plan.order, plan.keep, delta)[0]
        return wait, plan

    n = len(jobs)
    orders = (
        _clock_order(jobs, capacity, delta, memory=False),
        sorted(range(n), key=lambda i: jobs[i][2]),
        _clock_order(jobs, capacity, delta, memory=True),
    )
    best, plan = min(map(evaluate, orders), key=lambda x: x[0])
    for _ in range(4):
        if not best:
            break
        order = plan.order
        frozen = [(jobs[i][0], jobs[i][0] - plan.keep[i], *jobs[i][2:]) for i in order]
        single, batch = (Int * n)(), (Int * n)()
        rc = _kernel().kv_fbsc(
            _pack(frozen), n, capacity - plan.K, delta, single, batch
        )
        if rc < 0:
            raise RuntimeError("Native FBSC proposal failed")
        if not rc:
            break
        previous = best
        for perm in dict.fromkeys((tuple(single), tuple(batch))):
            wait, candidate = evaluate(tuple(order[i] for i in perm))
            if wait < best:
                best, plan = wait, candidate
        if best == previous:
            break
    return plan


def solve(name, jobs, capacity, delta=1):
    """Return a page.Plan. FBSC uses ASAP replay for acceptance, both Dynasearch methods use F."""
    if name not in NAMES:
        raise ValueError(f"Unknown order planner: {name}")
    jobs = tuple(jobs)
    _validate(jobs, capacity, delta)
    if name == "FBSC":
        return _fbsc(jobs, capacity, delta)
    return _dynasearch(jobs, capacity, delta, exact=name == "Dynasearch-3T")
