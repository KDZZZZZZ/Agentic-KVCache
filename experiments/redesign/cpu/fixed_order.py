"""Same-order, same-snapshot assessment of initial retention, in integer microseconds."""
from heapq import heappop, heappush

import page


def lru_retention(jobs, capacity, order, delta):
    """Initial pages surviving eager reads with LRU eviction of unstarted hot tails.

    All evictions target untouched future requests. Moving these trims to t=0
    gives a static vector admissible under the same model as the exact solver.
    Only the given read/use order is permitted in this diagnostic.
    """
    keep = [job[1] for job in jobs]
    free = capacity - sum(keep)
    releases = []
    read_clock = last_start = 0
    for position, i in enumerate(order):
        size, _, due, use = jobs[i]
        need = size - keep[i]
        future = sorted(order[position + 1:])  # common priming LRU: low index is oldest
        while need:
            while releases and releases[0][0] <= read_clock:
                free += heappop(releases)[1]
            if not free:
                victim = next((v for v in future if keep[v]), None)
                if victim is None:
                    if not releases:
                        raise RuntimeError('feasible fixed-order control deadlocked')
                    read_clock = releases[0][0]
                    continue
                trim = min(keep[victim], need)
                if releases:
                    trim = min(trim, (releases[0][0] - read_clock + delta - 1) // delta)
                keep[victim] -= trim
                free += trim
            count = min(free, need)
            free -= count
            need -= count
            read_clock += count * delta
        last_start = max(last_start, due, read_clock)
        heappush(releases, (last_start + use, size))
    return tuple(keep)


def fixed_cost(jobs, capacity, order, keep, delta):
    """Earliest ordered uses for an arbitrary supplied retention vector."""
    slots = page._Slots(capacity, delta)
    held = sum(keep)
    reads = last = cost = 0
    for i in order:
        size, _, due, use = jobs[i]
        reads += size - keep[i]
        last = max(last, due, reads * delta, slots.by_rank(held + reads))
        cost += last - due
        slots.add(last + use, size)
    return cost


def paired_retention(jobs, capacity, order, delta):
    baseline = lru_retention(jobs, capacity, order, delta)
    optimal = page.fixed(jobs, capacity, order, delta)
    base_cost = fixed_cost(jobs, capacity, order, baseline, delta)
    if base_cost < optimal.cost or fixed_cost(jobs, capacity, order, optimal.keep, delta) != optimal.cost:
        raise AssertionError('exact fixed-order cost failed independent retention comparison')
    return {
        'control_J_us': base_cost, 'exact_J_us': optimal.cost,
        'control_keep_pages': sum(baseline), 'exact_keep_pages': sum(optimal.keep),
    }
