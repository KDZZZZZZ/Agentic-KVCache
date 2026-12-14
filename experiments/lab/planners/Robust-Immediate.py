"""How a 16-page paired soft executor takes the Robust-Immediate decision."""

import sys
from pathlib import Path

DEPENDENCIES = (
    "../../time-domain/online-feedback/robust_cut.py",
    "../../time-domain/online-feedback/batch_cut.py",
    "../../time-domain/online-feedback/risk_bounds.py",
    "../../time-domain/read-order/lazy_prefix.py",
    "../../prefix-study/prefix_solver.py",
)
sys.path.insert(0, str((Path(__file__).parent / DEPENDENCIES[0]).resolve().parent))
from robust_cut import decide as plan  # noqa: E402


def decide(jobs, capacity, delta):
    return plan(jobs, capacity, delta, full=False, immediate=True)
