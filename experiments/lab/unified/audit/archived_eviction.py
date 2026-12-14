"""Historical diagnostics, deliberately absent from the live policy registry."""
from dataclasses import replace

from unified.protocols.baseline import engine
from unified.policies.lab import LabPolicy, project
from unified.policies.registry import policy as live_policy


def policy(name, kernel=None):
    if name in ("Ours-MDD-Evict", "Ours-Loss-Evict", "Ours-MDD-Age", "Ours-MDD-Guard", "Ours-Loss-Guard"):
        return EvictionPolicy(name, kernel)
    return live_policy(name, kernel)


def loss_order(s, order):
    """Estimated lateness added by losing one useful page in the current read lane."""
    rows = {r.key: r for r in s.pending}
    ahead, score = 0, {}
    for k in order:
        r = rows[k]
        missing = r.pages - r.covered
        slack = max(0, r.due - s.now)
        ahead += missing * s.page_us
        # A complete prefix can bypass the read queue entirely. After an
        # eviction it must rejoin the queue even for one missing page.
        before = max(0, ahead - slack) if missing else 0
        loss = max(0, ahead + s.page_us - slack) - before
        score[k] = loss, r.ready, -r.due, r.touched
    return tuple(sorted(order, key=score.__getitem__))


def age_guard(s, plan):
    """One oldest overdue, feasible demand after a host refill plus its hold estimate."""
    if s.inflight_reads:
        return plan
    rows, jobs, cap = project(s)
    oldest = min((r for r in rows if not r.ready and
                  s.now - r.due >= s.host.capacity * s.page_us + r.estimate),
                 key=lambda r: r.due, default=None)
    if oldest is None or plan.read_order[0] == oldest.key:
        return plan
    order = (oldest.key, *(k for k in plan.read_order if k != oldest.key))
    index = {r.key: i for i, r in enumerate(rows)}
    exact = engine.page.fixed(jobs, cap, [index[k] for k in order if k in index], s.page_us)
    keep = plan.retention.copy()
    for r, j, count in zip(rows, jobs, exact.keep, strict=True):
        keep[r.key] = r.pages - j[0] + count if count else 0
    return replace(plan, read_order=order, retention=keep)


def guard_prefetch(s, plan):
    """Use a speculative opportunity for an overdue demand without cutting any pin."""
    if s.inflight_reads or s.host_floors is None:
        return plan
    pending = {r.key: r for r in s.pending}
    served = set(s.prefetched)
    budget = s.host.capacity * s.page_us
    aged = [r for r in pending.values() if not r.ready and s.now - r.due >= budget + r.estimate]
    if not aged:
        return plan

    # Conservative availability: no anonymous branches or hypothetical releases.
    floors = dict(s.host_floors)
    movable = {k: max(0, r.host - max(r.gpu, floors.get(k, 0), plan.retention[k]))
               for k, r in pending.items() if not (r.ready and s.returned(r))}
    idle = sum(max(0, r.host - max(r.gpu, floors.get(r.key, 0))) for r in s.requests if r.phase == "idle")
    available = s.host.free + sum(movable.values()) + idle

    def fits(r):
        return min(s.batch, r.pages - r.host) <= available - movable.get(r.key, 0)

    for key in plan.read_order:
        r = pending[key]
        if r.ready:
            continue
        if s.returned(r):
            return plan  # Never replace another demand or bypass its capacity checks.
        if key in served or key not in plan.prefetch or plan.delays[key] or not fits(r):
            continue
        oldest = min((x for x in aged if fits(x)), key=lambda x: x.due, default=None)
        if oldest is None:
            return plan
        order = (oldest.key, *(k for k in plan.read_order if k != oldest.key))
        return replace(plan, read_order=order)
    return plan


class EvictionPolicy:
    def __init__(self, name, kernel):
        self.ours = LabPolicy("Ours", kernel=kernel)
        self.mdd = LabPolicy("MDD-Base", kernel=kernel) if name.startswith("Ours-MDD-") else None
        self.guard = {"Age": age_guard, "Guard": guard_prefetch}.get(name.rsplit("-", 1)[-1])

    def decide(self, s):
        plan = self.ours.decide(s)
        victims = (self.mdd.decide(s).eviction_priority if self.mdd is not None
                   else loss_order(s, plan.read_order))
        plan = replace(plan, eviction_priority=victims)
        return self.guard(s, plan) if self.guard else plan
