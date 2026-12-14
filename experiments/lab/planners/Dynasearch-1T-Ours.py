"""Dynasearch-1T-Ours v1. Preserve the Ours seed on equal or worse ordered cost."""

import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[2] / "time-domain" / "order-search"
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))
import ours_seed_order  # noqa: E402
from policies import Decision  # noqa: E402

DEPENDENCIES = tuple(
    "../../time-domain/order-search/" + name for name in ours_seed_order.SOURCES
)


def decide(jobs, capacity, delta):
    plan = ours_seed_order.solve(jobs, capacity, delta, exact=False)
    return Decision(plan.order, plan.keep, (0,) * len(jobs))
