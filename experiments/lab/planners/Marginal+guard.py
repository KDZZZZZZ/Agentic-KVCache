"""Ours with only the suffix term removed. Keep the same EDD fallback and ties."""

import page
from policies import Decision
from scheduling_variants import solve_marginal

DEPENDENCIES = ("../../prefix-study/prefix_solver.py", "../../redesign/cpu/scheduling_variants.py")


def decide(jobs, capacity, delta):
    due = sorted(range(len(jobs)), key=lambda i: jobs[i][2])
    first = page.fixed(jobs, capacity, due, delta)
    if first.cost:
        other = solve_marginal(jobs, capacity, delta)
        if other.cost <= first.cost:
            first = other
    return Decision(first.order, first.keep, (0,) * len(jobs))
