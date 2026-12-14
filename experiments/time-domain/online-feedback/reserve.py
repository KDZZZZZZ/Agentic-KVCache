"""Relax a fully protected snapshot only when the original queue has work."""

from batch_cut import Decision, recut, solve


def reserve(jobs, seed, batch=16, *, require_wait=True):
    """Leave the original victim set untouched if it is already nonempty."""
    if (require_wait and not seed.cost) or seed.K != sum(job[1] for job in jobs):
        return seed.keep
    return recut(jobs, seed, batch)


def decide(jobs, capacity, delta, *, require_wait=True):
    jobs = tuple(jobs)
    seed = solve(jobs, capacity, delta)
    return Decision(
        seed.order,
        reserve(jobs, seed, require_wait=require_wait),
        (0,) * len(jobs),
    )
