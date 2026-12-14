"""Guard a short returned read with the original ordered recovery clocks."""

from robust_cut import Decision, protected, solve
from lazy_prefix import page
from online_cut import by_read, by_retention


def zero_cost(jobs, capacity, delta, plan):
    """Stress the exported protection vector without optimizing K again."""
    early = tuple((n, r, 0, u) for n, r, _, u in jobs)
    actual = page._at_k(early, capacity, plan.order, delta, plan.K, plan.L, plan.U)
    if actual is None or actual.keep != plan.keep:
        raise ValueError("expected feasible canonical retention")
    return actual.cost


def accept(jobs, capacity, delta, base, proposal, *, stress=True):
    if proposal.cost >= base.cost or proposal.K < base.K:
        return False
    if capacity <= max((job[0] for job in jobs), default=0):
        return False
    missing = [n - r for n, r, _, _ in jobs]
    if not any(missing):
        return False
    head = next(i for i in base.order if missing[i])
    chosen = next(i for i in proposal.order if missing[i])
    if jobs[chosen][2] or missing[chosen] >= missing[head]:
        return False
    if any(
        proposal.starts[i] > base.starts[i] for i, job in enumerate(jobs) if job[2] == 0
    ):
        return False
    return not stress or zero_cost(jobs, capacity, delta, proposal) <= zero_cost(
        jobs, capacity, delta, base
    )


def choose(jobs, capacity, delta, *, stress=True):
    """Reuse the single base solve. Break ties exactly as Cut-Online does."""
    base = solve(jobs, capacity, delta)
    if not base.cost or capacity <= max(job[0] for job in jobs):
        return base
    if not any(w == 0 and n > r for n, r, w, _ in jobs):
        return base
    retained = by_retention(jobs, capacity, delta, base)
    head = by_read(jobs, capacity, delta, base)
    proposal = head if head.cost < retained.cost else retained
    if accept(jobs, capacity, delta, base, proposal, stress=stress):
        return proposal
    return base


def decide(jobs, capacity, delta, *, stress=True, cut=False):
    jobs = tuple(jobs)
    plan = choose(jobs, capacity, delta, stress=stress)
    keep = plan.keep
    if cut and jobs and capacity > max(job[0] for job in jobs):
        keep = protected(jobs, capacity, delta, plan)
    return Decision(plan.order, keep, (0,) * len(jobs))
