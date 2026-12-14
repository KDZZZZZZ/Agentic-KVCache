"""Project the physically movable portion of a snapshot onto P1 jobs."""
from unified.protocols.baseline import engine
from unified.core.plan import Plan

methods = engine.methods


def project(s):
    floors = dict(s.host_floors or ())
    cap = s.host.free + s.spare_pages
    candidates = []
    for r in s.requests:
        if r.phase not in ("waiting", "idle"):
            continue
        # A policy pin can be replaced at the next epoch. Only the native
        # floor is fixed. Historical snapshots counted idle locks separately.
        floor = r.host_locked if s.host_floors is None and r.phase == "idle" else floors.get(r.key, 0)
        base = max(r.gpu, floor)
        hot = max(0, r.host - base)
        cap += hot
        if r.phase == "waiting" and r.pages > base:
            candidates.append((r, (r.pages - base, hot, max(0, r.due - s.now), r.estimate)))
    if s.host_floors is None:
        # Retain the old capacity convention solely to replay archived logs.
        cap = max([cap] + [job[0] for _, job in candidates])
    # P1 requires every individual job to fit. The movable suffix of a
    # deferred job remains available as a victim for a smaller request.
    fit = [(r, j) for r, j in candidates if j[0] <= cap]
    return [r for r, _ in fit], [j for _, j in fit], cap


class LabPolicy:
    def __init__(self, name, extension=None, kernel=None):
        self.name, self.kernel = name, kernel
        self.plugin = engine.plugin(extension, engine.sha(extension)) if extension else None

    def decide(self, s):
        rows, jobs, cap = project(s)
        keep = {r.key: 0 for r in s.pending}
        order, delays = [], keep.copy()
        if jobs:
            if self.plugin:
                p = self.plugin.decide(tuple(jobs), cap, s.page_us)
            elif self.kernel:
                from .fast import decide
                p = decide(self.kernel, self.name, jobs, cap, s.page_us)
            else:
                p = methods.decide(self.name, jobs, cap, s.page_us)
            if (sorted(p.order) != list(range(len(rows))) or len(p.keep) != len(rows)
                    or len(p.delay) != len(rows) or any(type(i) is not int for i in p.order)):
                raise ValueError("invalid decision vectors")
            for i in p.order:
                k, count = rows[i].key, p.keep[i]
                if type(count) is not int or not 0 <= count <= jobs[i][1]:
                    raise ValueError("invalid projected cut")
                order.append(k)
                base = rows[i].pages - jobs[i][0]
                keep[k] = base + count if count else 0
                delays[k] = p.delay[i]
        planned = set(order)
        existing = {h.key: h.count for h in s.reservations if h.kind == "retention"}
        deferred = []
        for r in s.pending:
            if r.key in planned:
                continue
            if not r.ready:
                deferred.append(r)
                continue
            order.append(r.key)
            if s.host_floors is not None and s.returned(r):
                keep[r.key] = existing.get(r.key, 0)
        prefetch = tuple(order)
        # Oversized requests can still demand a read. Reconsider them for
        # speculative reads once a capacity change triggers a new projection.
        order.extend(r.key for r in sorted(deferred, key=lambda r: r.due))
        return Plan(s.version, tuple(order), keep, tuple(reversed(order)), prefetch, delays)
