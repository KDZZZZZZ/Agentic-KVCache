"""Change only the right end of the single-cut retention vector.

The paired soft executor may evict unprotected pages on demand. This function
never issues an actual trim. The caller supplies the live state, not a trace.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "read-order"))
from lazy_prefix import solve  # noqa: E402
from policies import Decision  # noqa: E402


def recut(jobs, plan, batch=16, *, preserve_due=True):
    """Use the leftmost static optimum within one batch remainder of U.

    The first already-returned request with any retained pages encountered
    from the tail is a hard stop. Earlier protected amounts then stay intact.
    """
    if type(batch) is not int or batch < 1:
        raise ValueError("batch must be a positive integer")
    room = min(plan.U - plan.L, batch - 1)
    if room <= 0 or all(n == r for n, r, _, _ in jobs):
        return plan.keep
    keep = list(plan.keep)
    for i in reversed(plan.order):
        if not keep[i]:
            continue
        if preserve_due and jobs[i][2] == 0:
            break
        drop = min(keep[i], room)
        keep[i] -= drop
        room -= drop
        if not room:
            break
    return tuple(keep)


def decide(jobs, capacity, delta, batch=16, *, preserve_due=True):
    """Original order and read gates. Only the soft protection cutoff changes."""
    jobs = tuple(jobs)
    plan = solve(jobs, capacity, delta)
    keep = recut(jobs, plan, batch, preserve_due=preserve_due)
    return Decision(plan.order, keep, (0,) * len(jobs))
