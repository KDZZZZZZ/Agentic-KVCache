"""One complete first read with room for an unknown arriving batch.

On the atomic-read domain the action optimizes the returned jobs' sorted
residual work under the protected page budget.
See README.md for the model, extension to common insertions and limits.
"""

import sys
from pathlib import Path

READ_ORDER = Path(__file__).resolve().parents[1] / "read-order"
if str(READ_ORDER) not in sys.path:
    sys.path.insert(0, str(READ_ORDER))
import lazy_prefix  # noqa: E402
from policies import Decision  # noqa: E402

BATCH = 16
SOURCES = (
    "../../time-domain/first-action/rank_first.py",
    "../../time-domain/read-order/lazy_prefix.py",
    "../../prefix-study/prefix_solver.py",
)


def _rank_tail(jobs, ranked, budget):
    """Lexicographically minimize sorted remaining misses with integer retention.

    ranked is sorted by (physical misses, size, id). An unaffordable request
    stays unaffordable. Only the smallest such size can beat the next affordable
    request. If it wins, it takes all remaining pages.
    """
    skipped = []
    cheapest = None
    for pos, i in enumerate(ranked):
        n, r, _, _ = jobs[i]
        if r > budget:
            skipped.append(i)
            if cheapest is None or (n, i) < cheapest:
                cheapest = (n, i)
            continue
        if cheapest is not None and cheapest[0] - budget < n - r:
            winner = cheapest[1]
            skipped.remove(winner)
            yield winner
            skipped.extend(ranked[pos:])
            break
        yield i
        budget -= r
    # If only skipped jobs remain, the smallest n takes any remaining budget.
    # All subsequent jobs have a cold prefix and are ranked by n as well.
    yield from sorted(skipped, key=lambda i: (jobs[i][0], i))


def atomic(jobs, capacity, delta, *, batch=BATCH, reserve=True):
    """Return None outside the common domain of the policy and its ablation."""
    ready, due, future = [], [], []
    for i, (n, r, w, _) in enumerate(jobs):
        m = n - r
        if m > batch:
            return None
        if w:
            future.append((max(w, m * delta), m, w, n, i))
        elif m:
            due.append((m, n, i))
        else:
            ready.append(i)
    future.sort()
    due.sort()
    pending = [row[-1] for row in future]
    # A speculative reader never jumps over an earlier ready prefix. If those
    # predecessors exhaust the slots, the executor can defer the prefetch.
    x = due[0][0] if due else next((m for _, m, _, _, _ in future if m), 0)
    fixed = sum(jobs[i][1] for i in ready)
    size = due[0][1] if due else x
    if fixed + size + batch > capacity:
        return None
    budget = capacity - x - (batch if reserve else 0)
    order = list(ready)
    if due:
        head = due[0][2]
        order.append(head)
        rest = [i for _, _, i in due[1:]]
        order.extend(_rank_tail(jobs, rest, budget - fixed - jobs[head][1]))
    order.extend(pending)
    keep = [0] * len(jobs)
    for i in order:
        keep[i] = min(jobs[i][1], budget)
        budget -= keep[i]
    return Decision(tuple(order), tuple(keep), (0,) * len(jobs))


def decide(jobs, capacity, delta, *, batch=BATCH, reserve=True):
    jobs = tuple(jobs)
    lazy_prefix.page._check(jobs, capacity, delta)
    if type(batch) is not int or batch < 1:
        raise ValueError("batch must be a positive integer")
    action = atomic(jobs, capacity, delta, batch=batch, reserve=reserve)
    if action is not None:
        return action
    plan = lazy_prefix.solve(jobs, capacity, delta)
    return Decision(plan.order, plan.keep, (0,) * len(jobs))
