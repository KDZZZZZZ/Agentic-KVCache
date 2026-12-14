"""Fixed-order start-time risk when all return and holding times may increase.

The inputs describe the lower corner of the uncertainty set. Vectors use job
indices, not order positions. Time arithmetic is integral or rational.
"""

from fractions import Fraction
from math import inf
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "read-order"))
from lazy_prefix import page  # noqa: E402


def _check_keep(jobs, keep):
    if len(keep) != len(jobs) or any(
        type(k) is not int or not 0 <= k <= job[1] for k, job in zip(keep, jobs)
    ):
        raise ValueError("invalid protected prefix")


def _starts(jobs, capacity, delta, order, old, immediate):
    if immediate:
        return page.replay(jobs, capacity, order, old, delta)[1]
    page._check(jobs, capacity, delta)
    if sorted(order) != list(range(len(jobs))):
        raise ValueError("expected permutation")
    _check_keep(jobs, old)
    slots = page._Slots(capacity, delta)
    starts = [0] * len(jobs)
    total = sum(old)
    reads = last = 0
    for i in order:
        n, _, w, u = jobs[i]
        reads += n - old[i]
        last = max(last, w, reads * delta, slots.by_rank(total + reads))
        if last == inf:
            raise ValueError("infeasible baseline protection")
        starts[i] = last
        slots.add(last + u, n)
    return starts


def risk(jobs, capacity, delta, order, old, new, *, immediate=False):
    """Supremum over scenarios of the largest positive start delay vs old.

    Requires a feasible baseline and no higher count of recycled slots at
    any prefix. Unbounded delay returns infinity. Violating the rank condition
    is outside the comparison theorem and raises ValueError, even if an
    earlier prefix already established unbounded delay.
    """
    order = tuple(order)
    starts = _starts(jobs, capacity, delta, order, old, immediate)
    _check_keep(jobs, new)
    total, original = sum(new), sum(old)
    reads = baseline_reads = 0
    answer: int | Fraction | float = 0
    for i in order:
        n = jobs[i][0]
        reads += n - new[i]
        baseline_reads += n - old[i]
        rank = total + reads
        if rank > max(capacity, original + baseline_reads):
            raise ValueError("recycled slot demand increases at a prefix")
        if immediate:
            if n == new[i]:
                continue
            if n == old[i] and rank > capacity:
                answer = inf
                continue
        answer = max(answer, reads * delta - starts[i])
    return answer


def floor(jobs, capacity, delta, order, old, *, immediate=False, tolerance=0):
    """Minimum canonical K in [0, sum(old)] with risk at most tolerance.

    A canonical old vector fills hot prefixes greedily in order. At prefix
    (P, R), the read count is P - min(R, K). An immediately usable job stays
    exempt from the read bound while K >= R. If dropping such a job could
    require a recycled slot, any finite tolerance requires keeping it hot.
    """
    if not isinstance(tolerance, (int, Fraction)) or tolerance < 0:
        raise ValueError("expected a finite nonnegative exact tolerance")
    order = tuple(order)
    starts = _starts(jobs, capacity, delta, order, old, immediate)
    remaining = sum(old)
    pages = hot = minimum = 0
    for i in order:
        n, r, _, _ = jobs[i]
        if old[i] != min(remaining, r):
            raise ValueError("expected canonical baseline protection")
        remaining -= old[i]
        pages += n
        hot += r
        required = pages - (starts[i] + tolerance) // delta
        if immediate:
            required = min(hot, required)
            if old[i] == n and pages > capacity:
                required = hot
        minimum = max(minimum, required)
    return minimum
