"""Independent complete-order repair and two-path prefix search."""

from heapq import nsmallest
from itertools import permutations
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from time_solver import ReturnEvaluator, page, solve_method as baseline  # noqa: E402

METHODS = ("Full-W3", "Return-W3", "Beam-2", "HotBeam-2", "HotBeam-W3", "Head-W3")


def repair(jobs, capacity, delta, plan, *, head_only=False):
    """Re-optimize retention for every complete order in the first or all windows."""
    width = min(3, len(jobs))
    for k in range(1 if head_only else len(jobs) - width + 1):
        if plan.cost == 0:
            break
        order = plan.order
        window = order[k : k + width]
        for piece in permutations(window):
            if piece == window:
                continue
            proposal = order[:k] + piece + order[k + width :]
            candidate = page.fixed(jobs, capacity, proposal, delta)
            if candidate.cost < plan.cost:
                plan = candidate
    return plan


def beam(jobs, capacity, delta, *, hot):
    """Retain two complete prefix states per level. Evaluate each distinct child once."""
    due = sorted(range(len(jobs)), key=lambda i: jobs[i][2])
    initial = page.fixed(jobs, capacity, due, delta)
    if initial.cost == 0:
        return initial
    frontier: list[tuple[ReturnEvaluator, tuple[int, ...]]] = [
        (ReturnEvaluator(jobs, capacity, delta), ())
    ]
    for _ in jobs:
        children: list[tuple[ReturnEvaluator, tuple[int, ...]]] = []
        for state, order in frontier:
            choices = state.nominations()
            if hot:
                # Stable tie by return time and input index.
                h = max((i for i in due if state._pending[i]), key=lambda i: jobs[i][1])
                if jobs[h][1] and h not in choices:
                    choices = (*choices, h)
            children.extend((state.child(i), (*order, i)) for i in choices)
        if len(children) > 2:
            children = nsmallest(2, children, key=lambda x: x[0].cost + x[0].lower_bound("full"))
        frontier = children
    state, order = min(frontier, key=lambda x: x[0].cost)
    return initial if initial.cost < state.cost else page.fixed(jobs, capacity, order, delta)


def solve(name, jobs, capacity, delta=1):
    jobs = tuple(jobs)
    if name in ("Full-W3", "Return-W3", "Head-W3"):
        seed = baseline("Full-2" if name == "Full-W3" else "Return-2", jobs, capacity, delta)
    elif name in ("Beam-2", "HotBeam-2", "HotBeam-W3"):
        seed = beam(jobs, capacity, delta, hot=name != "Beam-2")
    else:
        return baseline(name, jobs, capacity, delta)
    if name.endswith("-W3"):
        return repair(jobs, capacity, delta, seed, head_only=name == "Head-W3")
    return seed
