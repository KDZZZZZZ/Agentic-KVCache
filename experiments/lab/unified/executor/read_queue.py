from dataclasses import replace
from unified.core.state import Read, Reservation


class ReadQueue:
    def __init__(self, backend, emit):
        self.backend, self.emit = backend, emit
        self.ticket, self.serial = None, 0

    def reservations(self):
        t = self.ticket
        return (Reservation(t.key, t.count, t.version, "transfer"),) if t else ()

    def start(self, r, count, now, version):
        if self.ticket or r.phase != "waiting" or r.ready or not 0 < count <= r.pages - r.host:
            raise ValueError("invalid submission")
        t = Read(self.serial + 1, r.key, r.host, count, r.due <= now, version, r.turn)
        slots = self.backend.reserve(t)
        if slots is None:
            return False
        self.serial, self.ticket = t.ticket, t
        self.emit("reserve", key=r.key, ticket=t.ticket, count=count, start=t.start, turn=t.turn)
        try:
            self.backend.start(t, slots, now)
        except BaseException:
            self.ticket = None
            self.backend.cancel(slots)
            self.emit("discard", key=r.key, ticket=t.ticket, reason="submit_failed")
            raise
        self.emit("issue", key=r.key, ticket=t.ticket, demand=t.demand, count=count,
                  start=t.start, due=r.due, turn=t.turn)
        return True

    def poll(self, rows, now):
        t = self.ticket
        if not t:
            return False
        r = rows.get(t.key)
        live = r and r.turn == t.turn and r.phase == "waiting" and r.host == t.start
        if live and not t.demand and r.due <= now:
            self.ticket = t = replace(t, demand=True)
            self.emit("promote", key=t.key, ticket=t.ticket)
        if not self.backend.done(now):
            return False
        self.ticket = None
        self.emit("transfer_done", key=t.key, ticket=t.ticket)
        # An issued reservation can span epochs. Publication still requires
        # the same suspension, anchor, ticket and physical allocation.
        try:
            ok = self.backend.finish(t, bool(live))
        except BaseException:
            self.emit("discard", key=t.key, ticket=t.ticket, reason="io_failure")
            raise
        if ok:
            self.emit("publish", key=t.key, ticket=t.ticket, start=t.start,
                      count=t.count, origin_version=t.version)
        else:
            self.emit("discard", key=t.key, ticket=t.ticket, reason="anchor_changed" if live else "stale_owner")
        return True
