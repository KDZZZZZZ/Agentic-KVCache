"""Historical optimistic score plus the current return-order fallback."""

import page
from policies import Decision


def decide(jobs, capacity, delta):
    due = sorted(range(len(jobs)), key=lambda i: jobs[i][2])
    first = page.fixed(jobs, capacity, due, delta)
    if first.cost:
        other = page.solve(jobs, capacity, delta)
        if other.cost <= first.cost:
            first = other
    return Decision(first.order, first.keep, (0,) * len(jobs))
