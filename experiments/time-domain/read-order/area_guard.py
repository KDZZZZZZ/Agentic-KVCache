"""Only change Ours when immediate wait cannot increase at any stopping time."""

from itertools import accumulate

from chain_read import page, project, relocate, solve_with_prefixes


def dominates(starts, reference):
    """Check all continuous horizons using ascending prefix sums."""
    return all(
        x <= y
        for x, y in zip(
            accumulate(sorted(starts)), accumulate(sorted(reference)), strict=True
        )
    )


def solve(jobs, capacity, delta=1):
    jobs = tuple(jobs)
    seed = solve_with_prefixes(jobs, capacity, delta)
    if not seed.cost:
        return seed
    proposal = relocate(jobs, capacity, delta, seed)
    best = seed
    base = None
    for step in range(3):
        if step:
            projected = project(jobs, capacity, delta, proposal)
            if projected.cost == proposal.cost:
                break
            proposal = projected
        if proposal.cost >= seed.cost:
            continue
        if base is None:
            best_wait, base, _ = page.replay(
                jobs, capacity, seed.order, seed.keep, delta
            )
        wait, starts, _ = page.replay(
            jobs, capacity, proposal.order, proposal.keep, delta
        )
        if wait < best_wait and dominates(starts, base):
            best, best_wait = proposal, wait
    return best
