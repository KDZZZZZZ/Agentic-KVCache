"""Optional Rust kernel for bounded integer jobs. Fall back to exact P1 rules."""
import ctypes as c
from functools import lru_cache
from pathlib import Path
import subprocess
from unified.protocols.baseline import engine

SOURCE = Path(__file__).with_name("order.rs")


def compile_kernel(dest):
    dest = Path(dest).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rustc", "--edition=2021", "-O", "--crate-type=cdylib", "-C", "overflow-checks=yes",
                    str(SOURCE), "-o", str(dest)], check=True)
    return dict(compiler=subprocess.check_output(["rustc", "--version"], text=True).strip(),
                source=engine.sha(SOURCE), binary=engine.sha(dest))


@lru_cache(maxsize=4)
def load(path):
    f = c.CDLL(str(path)).kv_order
    f.argtypes = [c.POINTER(c.c_int64), c.c_size_t, c.c_int64, c.c_int64, c.c_uint32,
                  c.POINTER(c.c_uint32)]
    f.restype = c.c_int
    return f


def decide(path, name, jobs, cap, delta):
    n = len(jobs)
    if (name not in ("Ours", "MDD-Base") or not 0 < n <= 4096
            or type(delta) is not int or not 1 <= delta <= 10**7 or not 1 <= cap <= 10**7
            or any(type(v) is not int or not 0 <= v <= 10**12 for j in jobs for v in j)
            or (name == "Ours" and len({j[3] for j in jobs}) != 1)):
        return engine.methods.decide(name, jobs, cap, delta)
    page, Decision = engine.page, engine.methods.policies.Decision
    page._check(jobs, cap, delta)
    zeros = (0,) * n
    if name == "Ours":
        baseline = page.fixed(jobs, cap, sorted(range(n), key=lambda i: jobs[i][2]), delta)
        if baseline.cost == 0:
            return Decision(baseline.order, baseline.keep, zeros)
    data = (c.c_int64 * (4 * n))(*(v for j in jobs for v in j))
    order = (c.c_uint32 * n)()
    if load(path)(data, n, cap, delta, int(name == "MDD-Base"), order) != 0:
        raise RuntimeError("Rust order kernel failed")
    if name == "MDD-Base":
        return Decision(tuple(order), zeros, zeros)
    candidate = page.fixed(jobs, cap, order, delta)
    winner = baseline if baseline.cost < candidate.cost else candidate
    return Decision(winner.order, winner.keep, zeros)
