"""Dynasearch-1T-H-First v1, using only the current snapshot."""

import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[2] / "time-domain" / "order-search"
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))
import horizon_order  # noqa: E402

DEPENDENCIES = tuple(
    "../../time-domain/order-search/" + name for name in horizon_order.SOURCES
)


def decide(jobs, capacity, delta):
    return horizon_order.decide(jobs, capacity, delta, adjust_first=True)
