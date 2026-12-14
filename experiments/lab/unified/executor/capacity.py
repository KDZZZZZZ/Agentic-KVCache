"""Common, suffix-only L2 reclamation for page reads and write-through growth."""
from dataclasses import replace
from typing import NamedTuple
from .reclamation import ordered_keys


class Candidate(NamedTuple):
    key: str
    end: int
    floor: int       # physical constraints, never crossed
    protected: int   # current absolute policy cut


class Cut(NamedTuple):
    key: str
    end: int
    keep: int


def select_victims(candidates, gap, allow_protected, *, protected_order=None):
    """Minimize protected pages displaced, breaking ties by the policy's order."""
    if gap < 0:
        raise ValueError("negative capacity gap")
    if not gap:
        return []
    kept: dict[str, int] = {}
    for relax in (False, True) if allow_protected else (False,):
        sequence = protected_order if relax and protected_order is not None else candidates
        for r in sequence:
            if not (0 <= r.floor <= r.end and 0 <= r.protected <= r.end):
                raise ValueError("invalid reclaim bounds")
            end = kept.get(r.key, r.end)
            minimum = r.floor if relax else max(r.floor, r.protected)
            count = min(gap, end - minimum)
            if count:
                kept[r.key] = end - count
                gap -= count
                if not gap:
                    return [Cut(c.key, c.end, kept[c.key]) for c in candidates if c.key in kept]
    return None


class Capacity:
    """One owner, one physical view for planning and preflight, no speculative unlocking."""
    def __init__(self, state):
        self.state = state
        self.invalidate()

    def invalidate(self):
        self._view = None

    def layout(self):
        if self._view is not None:
            return self._view
        s = self.state
        floors, spares = s.backend.host_layout(s.rows, s.pins.holds)
        busy = {r.key for r in s.rows.values() if r.phase in ("active", "releasing")
                or (r.phase == "waiting" and r.ready and r.due <= s.now)}
        if s.queue.ticket:
            busy.add(s.queue.ticket.key)
        for k, r in s.rows.items():
            floor = r.host if k in busy else max(floors.get(k, 0), min(r.host, r.gpu))
            if floor:
                floors[k] = floor
        spares = {k: v for k, v in spares.items() if v[0] not in busy}
        self._view = floors, spares
        return self._view

    def snapshot(self):
        floors, spares = self.layout()
        return tuple(sorted(floors.items())), sum(end - floor for _, _, end, floor in spares.values())

    def signature(self):
        floors, spares = self.layout()
        return floors, tuple((k, owner, end, floor) for k, (owner, _, end, floor) in spares.items())

    def candidates(self, target, purpose):
        s = self.state
        floors, spares = self.layout()
        result = [Candidate(k, end, floor, 0) for k, (owner, _, end, floor) in spares.items()
                  if owner != target]
        idle = sorted((r for r in s.rows.values() if r.phase == "idle" and r.host),
                      key=lambda r: (r.touched, r.key))
        keys = ordered_keys(s.rows, s.plan, s.reclaim.mode, target=target,
                            respect_order=s.reclaim.respect_order and purpose != "write")
        waiting = (s.rows[k] for k in keys)
        for r in (*idle, *waiting):
            floor = floors.get(r.key, 0)
            if r.key != target and r.host > floor:
                held = s.pins.holds.get(r.key)
                result.append(Candidate(r.key, r.host, floor, held[0].count if held else 0))
        return result

    def request(self, target, turn, pages, purpose, *, commit=True, allowed=True):
        s = self.state
        free = s.backend.host_free()
        gap = max(0, pages - free)
        if free < 0 or pages < 1:
            raise RuntimeError(f"invalid {purpose} for {target}/{turn}: requested={pages}, free={free}, "
                               f"sampled={s.host.free}, write_reserved={s.host.write_reserved}")
        if commit and purpose == "write":
            self.invalidate()  # SGLang may have acquired locks since the preview.
        cuts: list[Cut] | None = [] if allowed else None
        unprotected = 0
        if allowed and gap:
            candidates = self.candidates(target, purpose)
            # Missing-first applies only above the cut. Protected fallback
            # retains P1's LRU, with exactly the same predecessor exclusion.
            protected = None
            if s.reclaim.mode == "miss-lru" and purpose != "prefetch":
                by_key = {r.key: r for r in candidates if r.protected}
                protected = [by_key[k] for k in ordered_keys(s.rows, s.plan, "lru") if k in by_key]
            cuts = select_victims(candidates, gap, purpose != "prefetch", protected_order=protected)
            if commit and cuts:
                unprotected = sum(r.end - max(r.floor, r.protected) for r in candidates)
        action = cuts if commit and cuts else []
        trim = {k: s.pins.holds[k][0].count - keep for k, _, keep in action
                if k in s.pins.holds and s.pins.holds[k][0].count > keep}
        request = dict(target=target, purpose=purpose, requested=pages, free=free, gap=gap)
        if commit and cuts and sum(trim.values()) != max(0, gap - unprotected):
            raise RuntimeError("nonminimal protection trim")
        s.emit("capacity", **request, turn=turn, commit=commit, feasible=cuts is not None,
               reclaim=s.reclaim.mode, respect_order=s.reclaim.respect_order and purpose != "write",
               cuts=[list(c) for c in action], protected_gap=sum(trim.values()),
               unprotected=unprotected if action else None, window_ok=allowed)
        if cuts is None or not commit:
            return cuts is not None
        for key, end, keep in cuts:
            if key in trim:
                s.pins.trim(key, keep, target, purpose)
            count = end - keep
            if key.startswith("@"):
                node = self.layout()[1][key][1]
                s.backend.evict_spare(node, count)
                s.emit("spare_evict", target=target, leaf=key, count=count)
            else:
                r = s.rows[key]
                if s.backend.evict("host", key, count) != count:
                    raise RuntimeError(f"short physical reclaim for {key}")
                s.rows[key] = replace(r, host=keep, host_locked=min(keep, r.host_locked))
                s.emit("evict", tier="host", key=key, target=target, before=end, count=count,
                       reason="idle" if r.phase == "idle" else "plan")
        after = s.backend.host_free()
        if after - free != gap:
            raise RuntimeError("host reclaim receipt does not match allocator")
        s.emit("capacity_done", **request, reclaimed=gap, free_after=after)
        if cuts:
            self.invalidate()
            s.dirty.add(purpose + "_pressure" if trim else "reclaimed")
        return True
