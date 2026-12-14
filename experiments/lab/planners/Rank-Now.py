"""Rank-Now v1. Same eligibility as Rank-Reserve, no extra batch allowance."""

import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[2] / "time-domain" / "first-action"
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))
import rank_first  # noqa: E402

DEPENDENCIES = rank_first.SOURCES


def decide(jobs, capacity, delta):
    return rank_first.decide(jobs, capacity, delta, reserve=False)
