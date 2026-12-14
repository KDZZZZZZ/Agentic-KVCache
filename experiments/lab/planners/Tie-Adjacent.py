"""Exchange only two adjacent jobs with ordered release dominance."""

import sys
from pathlib import Path

DEPENDENCIES = (
    "../../time-domain/online-feedback/tie_adjacent.py",
    "../../time-domain/online-feedback/batch_cut.py",
    "../../time-domain/read-order/lazy_prefix.py",
    "../../prefix-study/prefix_solver.py",
)
sys.path.insert(0, str((Path(__file__).parent / DEPENDENCIES[0]).resolve().parent))
from tie_adjacent import decide as plan  # noqa: E402


def decide(jobs, capacity, delta):
    return plan(jobs, capacity, delta)
