"""How a 16-page paired soft executor takes the Due-Exchange decision."""

import sys
from pathlib import Path

DEPENDENCIES = (
    "../../time-domain/online-feedback/robust_cut.py",
    "../../time-domain/online-feedback/batch_cut.py",
    "../../time-domain/online-feedback/risk_bounds.py",
    "../../time-domain/read-order/lazy_prefix.py",
    "../../prefix-study/prefix_solver.py",
    "../../time-domain/online-feedback/due_exchange.py",
    "../../time-domain/online-feedback/due_short.py",
    "../../time-domain/read-order/online_cut.py",
    "../../time-domain/read-order/fast_candidate.py",
    "../../time-domain/read-order/keep_candidate.py",
)
sys.path.insert(0, str((Path(__file__).parent / DEPENDENCIES[0]).resolve().parent))
from due_exchange import decide as plan  # noqa: E402


def decide(jobs, capacity, delta):
    return plan(jobs, capacity, delta)
