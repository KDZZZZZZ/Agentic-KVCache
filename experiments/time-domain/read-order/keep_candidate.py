"""Online completion priorities conditioned on the seed's retained pages."""

from lazy_prefix import page


def repair(jobs, capacity, delta, seed):
    """Try full sorting and a single promotion, guarding ordered cost and K."""
    if not seed.cost:
        return seed

    def priority(i):
        # Isolated completion if reads begin only when the tool returns.
        n, _, w, _ = jobs[i]
        return w + (n - seed.keep[i]) * delta

    ranked = tuple(sorted(seed.order, key=priority))
    first = ranked[0]
    promoted = (first,) + tuple(i for i in seed.order if i != first)
    best = seed
    for order in dict.fromkeys((ranked, promoted)):
        if order == seed.order:
            continue
        plan = page.fixed(jobs, capacity, order, delta)
        if plan.cost < best.cost and plan.K >= best.K:
            best = plan
    return best
