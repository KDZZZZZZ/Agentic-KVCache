"""Bound exposure until the next batch boundary and check both reads fit."""

from batch_cut import Decision, solve
from regret_read import refine


def choose(jobs, capacity, delta, *, commit=False):
    return screen(jobs, capacity, delta, solve(jobs, capacity, delta), commit=commit)


def screen(jobs, capacity, delta, base, *, commit=False):
    trial = refine(jobs, capacity, delta, base)
    if trial.order == base.order:
        return base
    missing = [n - r for n, r, _, _ in jobs]
    g = next(i for i in trial.order if missing[i])
    h = next(i for i in base.order if missing[i])
    x, y = missing[h], missing[g]
    if y >= x + min(16, x) or (y > x and jobs[h][2] < y * delta):
        return base
    if x + y > capacity - trial.K or any(trial.keep[i] != jobs[i][1] for i in (h, g)):
        return base
    if commit and y > min(16, capacity - sum(j[1] for j in jobs)):
        return base
    return trial


def decide(jobs, capacity, delta, *, commit=False):
    jobs = tuple(jobs)
    plan = choose(jobs, capacity, delta, commit=commit)
    return Decision(plan.order, plan.keep, (0,) * len(jobs))
