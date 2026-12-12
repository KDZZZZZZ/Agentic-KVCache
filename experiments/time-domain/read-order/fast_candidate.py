"""Use two first-read challengers, preserving ordered wait, replay wait and reads."""

from lazy_prefix import page


def repair(jobs, capacity, delta, seed):
    """Spend at most two extra fixed-order solves and three immediate replays."""
    if not seed.cost:
        return seed

    # Soft execution keeps original hot pages up to the first actual eviction.
    missing = [n - r for n, r, _, _ in jobs]
    active = [i for i in seed.order if missing[i]]
    if len(active) < 2:
        return seed
    first, following = active[0], active[1:]
    shortest = min(following, key=missing.__getitem__)
    best = seed
    base_wait = None
    for i in dict.fromkeys((following[0], shortest)):
        order = list(seed.order)
        order.remove(i)
        order.insert(order.index(first), i)
        plan = page.fixed(jobs, capacity, order, delta)
        if plan.cost >= best.cost or plan.K < seed.K:
            continue
        if base_wait is None:
            base_wait = page.replay(jobs, capacity, seed.order, seed.keep, delta)[0]
        wait = page.replay(jobs, capacity, plan.order, plan.keep, delta)[0]
        if wait < base_wait:
            best = plan
    return best
