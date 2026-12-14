"""Dynasearch with the registered Ours plan as incumbent, for integer snapshots."""

import sys
from pathlib import Path

import kv_order_search as search

FEEDBACK = Path(__file__).resolve().parents[1] / "online-feedback"
if str(FEEDBACK) not in sys.path:
    sys.path.insert(0, str(FEEDBACK))
import high_order  # noqa: E402
from prefix_solver import solve_with_prefixes  # noqa: E402

SOURCES = (
    "ours_seed_order.py",
    *search.SOURCES,
    "../online-feedback/high_order.py",
    "../online-feedback/high_order.cpp",
    "../../prefix-study/prefix_solver.py",
)


def prepare():
    """Compile both native kernels before the timed P3 execution."""
    high_order.kernel()
    search._kernel()


def ours_seed(jobs, capacity, delta):
    """Mirror solve_with_prefixes, including early exit and the positive tie rule."""
    due = sorted(range(len(jobs)), key=lambda i: jobs[i][2])
    baseline = search.page.fixed(jobs, capacity, due, delta)
    if not baseline.cost:
        return baseline
    try:
        order = high_order.order(jobs, capacity, delta)
    except ValueError:
        # The optional accelerator has stricter integer limits than the planner.
        return solve_with_prefixes(jobs, capacity, delta)
    greedy = search.page.fixed(jobs, capacity, order, delta)
    return baseline if baseline.cost < greedy.cost else greedy


def solve(jobs, capacity, delta=1, *, exact=False):
    """Use the same width, number of rounds and strict F acceptance as the clock seed."""
    jobs = tuple(jobs)
    search._validate(jobs, capacity, delta)
    best = ours_seed(jobs, capacity, delta)
    if best.cost == 0:
        return best
    data = search._pack(jobs)
    for _ in range(3):
        candidate = search._search(
            jobs, capacity, delta, data, best.order, 3, exact
        ).plan
        # 1T can reverse the ranking. Only the final reoptimized ordered cost counts.
        if candidate.cost >= best.cost:
            break
        best = candidate
        if best.cost == 0:
            break
    return best
