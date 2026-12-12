from unified.core.state import Reservation


class Residency:
    def __init__(self, backend, emit):
        self.backend, self.emit, self.holds = backend, emit, {}

    def drop(self, key, reason):
        if key in self.holds:
            res, handle = self.holds.pop(key)
            self.backend.unpin(handle)
            self.emit("unpin", key=key, count=res.count, origin_version=res.version, reason=reason)

    def apply(self, plan, deny=()):
        for k in tuple(self.holds):
            self.drop(k, "superseded")
        for k in plan.read_order:
            cut = plan.retention[k]
            if cut:
                handle = None if k in deny else self.backend.pin(k, cut)
                if handle is not None:
                    self.holds[k] = Reservation(k, cut, plan.snapshot_version, "retention"), handle
                    self.emit("retention", key=k, wanted=cut, accepted=cut, reason="pinned")
                else:
                    self.emit("retention", key=k, wanted=cut, accepted=0,
                              reason="progress" if k in deny else "unsafe_split")

    def reservations(self):
        return tuple(r for r, _ in self.holds.values())

    def check(self, rows):
        for k, (r, _) in self.holds.items():
            if rows[k].host < r.count:
                raise RuntimeError("lost accepted retention")
