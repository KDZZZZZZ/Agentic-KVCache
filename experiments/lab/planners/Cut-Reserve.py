"""Cut-Online's order, then Batch-Reserve on that order's own optimal interval."""

import sys
from pathlib import Path

DEPENDENCIES = (
    "../../time-domain/online-feedback/reserve.py",
    "../../time-domain/online-feedback/batch_cut.py",
    "../../time-domain/read-order/online_cut.py",
    "../../time-domain/read-order/lazy_prefix.py",
    "../../time-domain/read-order/keep_candidate.py",
    "../../time-domain/read-order/fast_candidate.py",
    "../../prefix-study/prefix_solver.py",
)
sys.path.insert(0, str((Path(__file__).parent / DEPENDENCIES[0]).resolve().parent))
from reserve import reserve  # noqa: E402
from online_cut import solve  # noqa: E402
from policies import Decision  # noqa: E402


def decide(jobs, capacity, delta):
    jobs = tuple(jobs)
    seed = solve(jobs, capacity, delta)
    return Decision(seed.order, reserve(jobs, seed), (0,) * len(jobs))
