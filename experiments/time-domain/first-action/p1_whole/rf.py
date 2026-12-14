"""RF v1 for a configurable batch. Leave the fingerprinted P3 plugin unchanged."""

from pathlib import Path
import sys

LAB = Path(__file__).resolve().parents[3] / "lab"
sys.path.insert(0, str(LAB))
import engine as e  # noqa: E402

SOURCE = LAB / "planners/Rank-Frontier.py"
original = e.plugin(SOURCE, e.sha(SOURCE))
rank = original.rank_first


def decide(jobs, capacity, delta, *, batch=rank.BATCH, counts=None):
    """Use B in *both* RF checks and the retention budget. None means current max miss."""
    jobs = tuple(jobs)
    rank.lazy_prefix.page._check(jobs, capacity, delta)
    if batch is None:
        batch = max(1, max((n - r for n, r, _, _ in jobs), default=0))
    if type(batch) is not int or batch <= 0:
        raise ValueError("RF batch must be a positive integer or None")
    plan = rank.atomic(original.frontier(jobs, delta), capacity, delta, batch=batch)
    if counts is not None:
        misses = [n - r for n, r, _, _ in jobs if n > r]
        if misses:
            counts["missing"] += 1
            counts["competing"] += len(misses) > 1
            counts["sum_B"] += batch
            if plan is not None:
                counts["frontier"] += 1
                counts["frontier_competing"] += len(misses) > 1
            elif max(misses) > batch:
                counts["over_B"] += 1
            elif rank.atomic(jobs, capacity, delta, batch=batch) is not None:
                counts["reserve_only"] += 1
            else:
                counts["capacity_fallback"] += 1
    if plan is not None:
        return plan
    return rank.decide(jobs, capacity, delta, batch=batch)
