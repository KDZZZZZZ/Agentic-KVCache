"""Require strict improvement on both clocks, preserving h for longer reads."""

from batch_cut import Decision, solve
from lazy_prefix import page
from regret_batch import screen


def choose(jobs, capacity, delta):
    base = solve(jobs, capacity, delta)
    trial = screen(jobs, capacity, delta, base)
    if trial.cost >= base.cost:
        return base
    h, g = (next(i for i in p.order if jobs[i][0] > jobs[i][1]) for p in (base, trial))
    if jobs[g][0] - jobs[g][1] > jobs[h][0] - jobs[h][1]:
        if trial.starts[h] > base.starts[h]:
            return base
    old, new = (
        page.replay(jobs, capacity, p.order, p.keep, delta)[0] for p in (base, trial)
    )
    return trial if new < old else base


def decide(jobs, capacity, delta):
    jobs = tuple(jobs)
    plan = choose(jobs, capacity, delta)
    return Decision(plan.order, plan.keep, (0,) * len(jobs))
