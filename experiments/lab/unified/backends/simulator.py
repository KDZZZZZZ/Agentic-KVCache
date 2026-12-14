"""Constrained CPU model. GPU and L2 duplicates charge both pools."""
from dataclasses import replace
from unified.core.state import TierState
from unified.protocols.baseline import engine


class Simulator:
    def __init__(self, rows, host, gpu, page_us, release_us=0):
        sizes, keys = [r.pages for r in rows], [r.key for r in rows]
        if not max(sizes) <= gpu < host or release_us < 0 or page_us <= 0:
            raise ValueError("unsupported geometry")
        self.capacity = {"host": host, "gpu": gpu}
        self.copies = {tier: dict(zip(keys, engine.simulator.warm(sizes, cap)))
                       for tier, cap in self.capacity.items()}
        self.page_us, self.release_us = page_us, release_us
        self.pins, self.storage = {}, sum(sizes)
        self.allocation = self.deadline = None

    def sample(self, rows, ticket):
        if (ticket.ticket if ticket else None) != self.allocation:
            raise ValueError("allocation mismatch")
        current = []
        for r in rows:
            k = r.key
            h, g = self.copies["host"][k], self.copies["gpu"][k]
            busy = r.phase in ("active", "releasing")
            hl = h if busy or (ticket and k == ticket.key) else self.pins.get(k, 0)
            gl = g if busy else 0
            if (r.host, r.gpu, r.host_locked, r.gpu_locked) != (h, g, hl, gl):
                r = replace(r, host=h, gpu=g, host_locked=hl, gpu_locked=gl)
            current.append(r)

        def tier(name, reserved=0):
            locked = sum(getattr(r, name + "_locked") for r in current)
            used = sum(self.copies[name].values())
            delayed = sum(getattr(r, name) for r in current if r.phase == "releasing")
            legal = (used - locked if name == "gpu"
                     else sum(max(0, r.host - max(r.gpu, r.host_locked)) for r in current))
            return TierState(self.capacity[name], used, locked, legal, reserved, delayed)

        return (tuple(current), tier("gpu"), tier("host", ticket.count if ticket else 0),
                TierState(self.storage, self.storage, 0, 0))

    def pin(self, k, n):
        if k in self.pins or n > self.copies["host"][k]:
            raise ValueError("invalid hold")
        self.pins[k] = n
        return k

    def unpin(self, k):
        del self.pins[k]

    def host_free(self):
        # The simulator requests space only on an idle read lane.
        if self.allocation is not None:
            raise RuntimeError("overlapping host allocation")
        return self.capacity["host"] - sum(self.copies["host"].values())

    def host_layout(self, rows, holds):
        # Busy rows and in-flight reads are excluded by the common manager.
        return {}, {}

    def evict(self, tier, k, count):
        floor = max(self.pins.get(k, 0), self.copies["gpu"][k]) if tier == "host" else 0
        if self.copies[tier][k] - count < floor:
            raise ValueError("illegal eviction")
        self.copies[tier][k] -= count
        return count

    def reserve(self, t):
        host = self.copies["host"]
        if self.allocation is not None or t.start != host[t.key]:
            raise ValueError("stale or duplicate reservation")
        if sum(host.values()) + t.count > self.capacity["host"]:
            return None
        self.allocation = t.ticket
        return t.ticket

    def cancel(self, serial):
        if serial != self.allocation:
            raise ValueError("duplicate free")
        self.allocation = self.deadline = None

    def start(self, t, slots, now):
        self.deadline = now + t.count * self.page_us

    def done(self, now):
        return self.deadline <= now

    def finish(self, t, live):
        self.cancel(t.ticket)
        if live:
            self.copies["host"][t.key] += t.count
        return live

    def load(self, row):
        gpu = self.copies["gpu"]
        if not row.ready or sum(gpu.values()) + row.pages - gpu[row.key] > self.capacity["gpu"]:
            raise ValueError("overcommitted GPU")
        gpu[row.key] = row.pages
