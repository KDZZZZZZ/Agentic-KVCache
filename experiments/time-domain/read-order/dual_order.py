"""Offline search: a last-read edit, a recovery-order edit, and exact re-trimming."""

from dataclasses import dataclass

from chain_read import page
from read_order import fixed_read
from refinement.search import solve as heuristic
from relocate import descend, insertion_bounds


@dataclass
class Work:
    passes: int = 0
    read_plans: int = 0
    middles: int = 0
    residuals: int = 0
    trials: int = 0


def edits(jobs, seed, read):
    """Edit one position, allowing a fully hot job to enter/leave the read lane."""
    order = seed.order
    if read:
        order = tuple(i for i in order if seed.keep[i] < jobs[i][0])
    yield order
    for j in seed.order:
        rest = tuple(i for i in order if i != j)
        if read and j in order and jobs[j][0] == jobs[j][1]:
            yield rest
        for k in range(len(rest) + 1):
            trial = rest[:k] + (j,) + rest[k:]
            if trial != order:
                yield trial


def search_pass(jobs, capacity, delta, seed, work, *, mode="dual"):
    """Best reachable endpoint. Intermediate plans need not improve on the seed."""
    work.passes += 1
    best = seed
    middles = {seed.order}
    if mode != "recovery":
        for seq in dict.fromkeys(edits(jobs, seed, True)):
            q = fixed_read(jobs, capacity, seq, delta)
            work.read_plans += 1
            middles.add(tuple(sorted(seed.order, key=q.starts.__getitem__)))
    if mode != "dual":
        middles.update(edits(jobs, seed, False))

    # Removing the same j from different lifted plans can give the same
    # residual order. Its entire insertion family only has to be searched once.
    seen = set()
    for mid in sorted(middles):
        work.middles += 1
        for j in mid:
            rest = tuple(i for i in mid if i != j)
            if rest in seen:
                continue
            seen.add(rest)
            work.residuals += 1
            for k, lower in enumerate(insertion_bounds(jobs, capacity, delta, mid, j)):
                if lower >= best.cost:
                    continue
                order = rest[:k] + (j,) + rest[k:]
                candidate = page.fixed(jobs, capacity, order, delta)
                work.trials += 1
                if candidate.cost < best.cost:
                    best = candidate
                    if not best.cost:
                        return best
    return best


def initial(jobs, capacity, delta):
    plan = heuristic("HotBeam-W3", jobs, capacity, delta)
    return descend(jobs, capacity, delta, plan)[0]


def solve(jobs, capacity, delta=1, *, seed=None, mode="dual"):
    """Return a local solution and counters. Intended for small offline cases."""
    if mode not in ("dual", "recovery", "union"):
        raise ValueError("Expected dual, recovery or union")
    jobs = tuple(jobs)
    plan = (
        initial(jobs, capacity, delta)
        if seed is None
        else page.fixed(jobs, capacity, seed.order, delta)
    )
    work = Work()
    while plan.cost:
        new = search_pass(jobs, capacity, delta, plan, work, mode=mode)
        if new.cost == plan.cost:
            break
        plan = new
    return plan, work
