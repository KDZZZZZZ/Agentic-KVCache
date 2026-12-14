from unified.core.state import Reservation


class Residency:
    def __init__(self, backend, emit):
        self.backend, self.emit, self.holds = backend, emit, {}

    def drop(self, key, reason):
        if key in self.holds:
            res, handle = self.holds.pop(key)
            self.backend.unpin(handle)
            self.emit("unpin", key=key, count=res.count, origin_version=res.version, reason=reason)

    def apply(self, plan):
        for k, (res, _) in tuple(self.holds.items()):
            if plan.retention.get(k) != res.count:
                self.drop(k, "superseded")
        for k in plan.read_order:
            cut = plan.retention[k]
            if not cut:
                continue
            res = Reservation(k, cut, plan.snapshot_version, "retention")
            if k in self.holds:
                prior, handle = self.holds[k]
                self.holds[k] = res, handle
                self.emit("retention", key=k, wanted=cut, accepted=cut, reason="renewed",
                          origin_version=prior.version)
                continue
            handle = self.backend.pin(k, cut)
            if handle is not None:
                self.holds[k] = res, handle
                self.emit("retention", key=k, wanted=cut, accepted=cut, reason="pinned")
            else:
                self.emit("retention", key=k, wanted=cut, accepted=0, reason="unsafe_split")

    def trim(self, key, keep, target, purpose):
        res, handle = self.holds[key]
        if not 0 <= keep < res.count or purpose not in ("demand", "write"):
            raise ValueError("invalid trim")
        self.backend.unpin(handle)
        if keep:
            handle = self.backend.pin(key, keep)
            if handle is None:
                raise RuntimeError("cannot pin the retained prefix during reclaim")
            self.holds[key] = Reservation(key, keep, res.version, "retention"), handle
        else:
            del self.holds[key]
        self.emit("trim", key=key, before=res.count, keep=keep, target=target,
                  purpose=purpose, origin_version=res.version)

    def reservations(self):
        return tuple(r for r, _ in self.holds.values())

    def check(self, rows):
        for k, (r, _) in self.holds.items():
            if rows[k].host < r.count:
                raise RuntimeError("lost accepted retention")
