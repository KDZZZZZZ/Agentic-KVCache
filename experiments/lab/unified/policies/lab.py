"""P1 considers only the residual problem after subtracting GPU coverage."""
from unified.protocols.baseline import engine
from unified.core.plan import Plan

methods = engine.methods


def project(s):
    rows = [r for r in s.pending if r.gpu < r.pages]
    jobs = [(r.pages - r.gpu, max(0, r.host - r.gpu), max(0, r.due - s.now), r.estimate)
            for r in rows]
    idle = sum(max(0, r.host - max(r.gpu, r.host_locked)) for r in s.requests if r.phase == "idle")
    cap = max([s.host.free + sum(j[1] for j in jobs) + idle] + [j[0] for j in jobs])
    return rows, jobs, cap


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
                keep[k] = rows[i].gpu + count if count else 0
                delays[k] = p.delay[i]
        order.extend(r.key for r in s.pending if r.gpu == r.pages)
        return Plan(s.version, tuple(order), keep, tuple(reversed(order)), tuple(order), delays)
