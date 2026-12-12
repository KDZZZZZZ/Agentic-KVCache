"""Ours retaining zero-wait exit, without positive-cost EDD fallback."""

import page
from policies import Decision
from prefix_solver import exact_order

DEPENDENCIES = ("../../prefix-study/prefix_solver.py",)


def decide(jobs, capacity, delta):
    due = sorted(range(len(jobs)), key=lambda i: jobs[i][2])
    first = page.fixed(jobs, capacity, due, delta)
    if first.cost:
        first = page.fixed(jobs, capacity, exact_order(jobs, capacity, delta), delta)
    return Decision(first.order, first.keep, (0,) * len(jobs))
