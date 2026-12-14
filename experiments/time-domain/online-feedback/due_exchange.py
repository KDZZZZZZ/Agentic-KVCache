"""One direct promotion, with both the current and simultaneous-return clocks."""

from due_short import Decision, page, solve, zero_cost


def choose(jobs, capacity, delta):
    base = solve(jobs, capacity, delta)
    if not base.cost or capacity <= max(job[0] for job in jobs):
        return base
    missing = [n - r for n, r, _, _ in jobs]
    pos = next((t for t, i in enumerate(base.order) if missing[i]), None)
    if pos is None:
        return base
    head = base.order[pos]
    due = [i for i in base.order if jobs[i][2] == 0]
    candidates = [i for i in due if 0 < missing[i] < missing[head]]
    if not candidates:
        return base
    best = base
    for i in dict.fromkeys((candidates[0], min(candidates, key=missing.__getitem__))):
        order = list(base.order)
        order.remove(i)
        order.insert(pos, i)
        trial = page.fixed(jobs, capacity, order, delta)
        if trial.cost >= best.cost or trial.K < base.K:
            continue
        if sum(trial.starts[j] - base.starts[j] for j in due) > 0:
            continue
        if zero_cost(jobs, capacity, delta, trial) <= zero_cost(
            jobs, capacity, delta, base
        ):
            best = trial
    return best


def decide(jobs, capacity, delta):
    jobs = tuple(jobs)
    plan = choose(jobs, capacity, delta)
    return Decision(plan.order, plan.keep, (0,) * len(jobs))
