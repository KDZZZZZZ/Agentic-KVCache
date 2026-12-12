"""Compare the first two live reads, preserving ordered wait and read volume."""

from lazy_prefix import page


def repair(jobs, capacity, delta, seed):
    if not seed.cost:
        return seed
    # Soft execution preserves the live hot pages until an actual eviction.
    live = (i for i in seed.order if jobs[i][1] < jobs[i][0])
    first, second = next(live, None), next(live, None)
    if second is None:
        return seed
    order = list(seed.order)
    order.remove(second)
    order.insert(order.index(first), second)
    alt = page.fixed(jobs, capacity, order, delta)
    if alt.cost > seed.cost or alt.K < seed.K:
        return seed
    if alt.cost < seed.cost or alt.K > seed.K:
        return alt

    # On a double tie prefer the first reader releasing sooner, then more slots.
    def release(plan, i):
        return plan.starts[i] + jobs[i][3], -jobs[i][0]

    return alt if release(alt, second) < release(seed, first) else seed
