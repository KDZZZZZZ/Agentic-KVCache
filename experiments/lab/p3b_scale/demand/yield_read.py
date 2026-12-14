"""Conditionally yield the physical lane without changing the full plan or retention."""


def project(order, jobs, demand, delta, spare):
    """Input jobs and flags use operation indices. No future arrival or completion is used."""
    hint = order[0]
    n, hot, due, _ = jobs[hint]
    pages = n - hot
    if demand[hint] or pages * delta <= due:
        return order
    waiting = [j for j in order if demand[j]]
    if not waiting:
        return order
    first = waiting[0]
    needed = jobs[first][0] - jobs[first][1]
    # An optimistic page estimate only. Native allocation, pins and read
    # backpressure still decide whether an operation can actually run.
    if needed > spare or needed >= pages * len(waiting):
        return order
    return [first] + [j for j in order if j != first]


def pack(probe, queue, page, footprint):
    """Rank only confirmed candidates in a transient view. Age by one page per eligible pass."""
    items = list(queue)
    slots = [i for i, r in enumerate(items) if probe.previous.get(r.rid) is True and not r.output_ids]
    previous = getattr(probe, "ages", {})
    probe.ages = {items[i].rid: previous.get(items[i].rid, -1) + 1 for i in slots}
    if not slots:
        return items
    before = [items[i] for i in slots]
    costs = [footprint(r) for r in before]
    ages = [probe.ages[r.rid] for r in before]
    order = sorted(range(len(before)), key=lambda i: costs[i] - page * ages[i])
    for i, j in zip(slots, order, strict=True):
        items[i] = before[j]
    probe.emit("p3b_fit_pack", rids=[r.rid for r in before], tokens=costs, ages=ages, order=order)
    return items
