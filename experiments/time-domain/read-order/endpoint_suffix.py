"""Carry the two prefix tracks of Appendix B.1 into both suffix bounds of B.2."""

from copy import copy
from heapq import merge

from lazy_prefix import PrefixEvaluator, page, solve as baseline


def child(state, i):
    # commit replaces each track and only mutates the pending mask in place.
    branch = copy(state)
    branch._pending = state._pending.copy()
    branch.commit(i)
    return branch


def track_bound(state, kept, track, indices, by_due):
    """Total waiting lower bound for this prefix record and retention ceiling."""
    jobs, d = state.jobs, state.delta
    p, r = state.pages, state.resident
    pending = state._pending
    solo, sizes, missing, _, uses, ends = indices
    origin = p, r, track.last, track.releases
    ready = {}
    due_sum = 0
    # Group by the component attaining the maximum. The capacity, prefix
    # clock and total-retention terms are all monotone in size.
    size_stream, due_set, miss_set = [], set(), set()
    earliest_release = None
    for i, v, lane, _ in page._candidates(
        jobs, pending, sizes, state.capacity, d, origin
    ):
        n, _, w, u = jobs[i]
        value = max(v, (p + n - kept) * d)
        ready[i] = value
        due_sum += w
        if earliest_release is None or value + u < earliest_release:
            earliest_release = value + u
        if value == w:
            due_set.add(i)
        elif value == lane:
            miss_set.add(i)
        else:
            size_stream.append(value)
    if not ready:
        return track.cost
    individual = merge(
        size_stream,
        (ready[i] for i in by_due if i in due_set),
        (ready[i] for i in missing if i in miss_set),
    )
    s, q, us, fs = (
        [i for i in order if pending[i]] for order in (sizes, missing, uses, ends)
    )
    demand, reads = p, p - r
    virtual: list[tuple] = []
    events = track.releases
    past = future = h = total = 0
    z = state.capacity
    for k, lower in enumerate(individual):
        demand += jobs[s[k]][0]
        reads += jobs[q[k]][0] - jobs[q[k]][1]
        # Consume grouped releases in chronological order, correcting the
        # last group's overshoot as in page._batch_bound.
        while z < demand:
            if past < len(events) and (
                future == len(virtual) or events[past][0] <= virtual[future][0]
            ):
                release, count = events[past]
                past += 1
            else:
                release, count = virtual[future]
                future += 1
            z += count
            h = max(h, release) + count * d
        start = max(lower, max(reads, demand - kept) * d, h - (z - demand) * d)
        total += start
        if k == 0:
            first = start
        end = max(
            start + jobs[us[0]][3],
            first + jobs[us[k]][3],
            solo[fs[k]] + jobs[fs[k]][3],
            earliest_release,
        )
        virtual.append((end, jobs[s[-1 - k]][0]))
    return track.cost + total - due_sum


def lower(state, indices, by_due, hot):
    """Bound the minimum complete F among all orders extending state."""
    return min(
        track_bound(state, min(hot, state.C + offset), record, indices, by_due)
        for offset, record in enumerate(state._tracks)
        if record is not None and (offset == 0 or state.C + offset <= hot)
    )


def nominations(state):
    candidates = state.evaluate()

    def key(i):
        n, _, w, u = state.jobs[i]
        c = candidates[i]
        return c.earliest, c.earliest + u, c.resource_ready, w, n, i

    first = min(candidates, key=key)
    release = min(candidates, key=lambda i: (key(i)[1], key(i)))
    return (first,) if first == release else (first, release)


def _indices(jobs, delta):
    return (
        page._indices(jobs, delta),
        sorted(range(len(jobs)), key=lambda i: jobs[i][2]),
        sum(j[1] for j in jobs),
    )


def merged_bound(state, indices, by_due, hot):
    """Ablation: preserve rank fusion but remove the two conditioned records."""
    optimistic = state._optimistic
    return (
        state.cost
        - optimistic.cost
        + track_bound(state, hot, optimistic, indices, by_due)
    )


def path(jobs, capacity, delta=1, *, bound=lower):
    """Ablation: use the stronger bound for every choice, then guard with Ours."""
    jobs = tuple(jobs)
    seed = baseline(jobs, capacity, delta)
    if not seed.cost:
        return seed
    state = PrefixEvaluator(jobs, capacity, delta)
    index = _indices(jobs, delta)
    order: list[int] = []
    for _ in jobs:
        options = nominations(state)
        choice = options[0]
        if len(options) > 1:
            choice = min(options, key=lambda i: bound(child(state, i), *index))
        state.commit(choice)
        order.append(choice)
    trial = page.fixed(jobs, capacity, order, delta)
    return trial if trial.cost < seed.cost else seed


def front(jobs, capacity, delta=1):
    """One conditional choice at the first missing request, with a rank guard."""
    jobs = tuple(jobs)
    seed = baseline(jobs, capacity, delta)
    if not seed.cost:
        return seed
    state = PrefixEvaluator(jobs, capacity, delta)
    for k, current in enumerate(seed.order):
        if jobs[current][0] > jobs[current][1]:
            break
        state.commit(current)
    else:
        return seed
    options = [i for i in nominations(state) if i != current]
    if not options:
        return seed
    index = _indices(jobs, delta)
    value, i = min((lower(child(state, j), *index), j) for j in options)
    if value >= seed.cost:
        return seed
    order = list(seed.order)
    order.remove(i)
    order.insert(k, i)
    trial = page.fixed(jobs, capacity, order, delta)
    if trial.cost >= seed.cost or trial.K < seed.K:
        return seed
    if any(trial.starts[x] > seed.starts[y] for x, y in zip(order, seed.order)):
        return seed

    def immediate(plan):
        return page.replay(jobs, capacity, plan.order, plan.keep, delta)[0]

    return trial if immediate(trial) < immediate(seed) else seed
