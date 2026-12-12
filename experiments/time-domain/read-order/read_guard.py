"""Require lower immediate wait and no extra page reads on the same snapshot."""

from chain_read import page, project, relocate, solve_with_prefixes


def select(jobs, capacity, delta, seed, candidates):
    """Choose by exact immediate wait, requiring ordered improvement and K >= seed.K."""
    best = seed
    best_wait = None
    for plan in candidates:
        if plan.cost >= seed.cost or plan.K < seed.K:
            continue
        if best_wait is None:
            best_wait = page.replay(jobs, capacity, seed.order, seed.keep, delta)[0]
        wait = page.replay(jobs, capacity, plan.order, plan.keep, delta)[0]
        if wait < best_wait:
            best, best_wait = plan, wait
    return best


def solve(jobs, capacity, delta=1):
    jobs = tuple(jobs)
    seed = solve_with_prefixes(jobs, capacity, delta)
    if seed.cost == 0:
        return seed
    candidate = relocate(jobs, capacity, delta, seed)
    options = [candidate]
    for _ in range(2):
        plan = project(jobs, capacity, delta, options[-1])
        if plan.cost == options[-1].cost:
            break
        options.append(plan)
    return select(jobs, capacity, delta, seed, options)
