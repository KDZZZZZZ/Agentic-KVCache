"""Dynasearch-1T v1, current-snapshot candidate for the CPU lab."""

import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[2] / "time-domain" / "order-search"
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))
from kv_order_search import SOURCES, solve  # noqa: E402
from policies import Decision  # noqa: E402

DEPENDENCIES = tuple(
    "../../time-domain/order-search/" + filename for filename in SOURCES
)


def decide(jobs, capacity, delta):
    plan = solve("Dynasearch-1T", jobs, capacity, delta)
    return Decision(plan.order, plan.keep, (0,) * len(jobs))
