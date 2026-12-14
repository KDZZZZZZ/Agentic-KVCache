"""Shared owner loop. All policy differences are expressed through plans."""
from dataclasses import replace
from time import perf_counter_ns
from unified.audit.invariants import validate
from unified.core.policy import feedback
from unified.core.state import Snapshot
from .capacity import Capacity
from .read_queue import ReadQueue
from .reclamation import Protocol, ordered_keys
from .residency import Residency


class Scheduler:
    def __init__(self, requests, backend, policy, recorder, page_us, batch, reclaim=Protocol()):
        self.rows = {r.key: r for r in requests}
        if not requests or len(requests) != len(self.rows):
            raise ValueError("empty or duplicate request")
        self.backend, self.policy, self.recorder = backend, policy, recorder
        self.reclaim = reclaim
        self.page_us, self.batch = page_us, batch
        self.now = self.version = self.origin = 0
        self.plan = self.gate = None
        self.dirty = {"opening"}
        self.queue, self.pins = ReadQueue(backend, self.emit), Residency(backend, self.emit)
        self.capacity = Capacity(self)
        self.arrived, self.ready, self.speculated = set(), set(), set()
        self.deferred_layout = None
        self.sample()

    def emit(self, kind, **fields):
        feedback(self.policy, self.recorder.emit(kind, self.now, self.version, **fields))

    def sample(self):
        rows, self.gpu, self.host, self.storage = self.backend.sample(tuple(self.rows.values()), self.queue.ticket)
        self.rows = {r.key: r for r in rows}
        self.pins.check(self.rows)
        self.capacity.invalidate()

    def snapshot(self):
        t = self.queue.ticket
        floors, spare = self.capacity.snapshot()
        return Snapshot(self.now, self.version, tuple(self.rows.values()), self.gpu, self.host,
                        self.storage, self.page_us, self.batch, (t,) if t else (),
                        self.pins.reservations() + self.queue.reservations(), floors, spare)

    def observe(self):
        previous, pools = self.rows, (self.gpu, self.host)
        self.sample()
        if pools != (self.gpu, self.host):
            self.dirty.add("capacity")
        for key, r in self.rows.items():
            old = previous[key]
            if (old.host_locked, old.gpu_locked) != (r.host_locked, r.gpu_locked):
                self.dirty.add("locks")
            for tier in ("gpu", "host"):
                before, after = getattr(old, tier), getattr(r, tier)
                if after < before:
                    self.emit("evict", key=key, tier=tier, before=before, count=before - after,
                              reason="native_pressure", target=None)
                    self.dirty.add(tier + "_loss")
                elif after > before:
                    self.emit("gain", key=key, tier=tier, count=after - before)
                    self.dirty.add(tier + "_gain")
            if old.ready and not r.ready and r.phase == "waiting":
                self.emit("new_miss", key=key, missing=r.pages - r.covered)
                self.ready.discard(key)

    def arrivals(self):
        for k, r in self.rows.items():
            if r.phase != "waiting" or r.due > self.now:
                continue
            if k not in self.arrived:
                self.arrived.add(k)
                self.emit("return", key=k, due=r.due, turn=r.turn)
                self.dirty.add("return")
            if r.ready and k not in self.ready:
                self.ready.add(k)
                self.emit("ready", key=k, due=r.due, turn=r.turn, host=r.host, gpu=r.gpu)

    def replan(self):
        self.version += 1
        s = self.snapshot()
        validate(s)
        start = perf_counter_ns()
        plan = self.policy.decide(s)
        elapsed = perf_counter_ns() - start
        plan.validate(s)
        self.recorder.emit("decision", s.now, s.version, snapshot=s.encode(), plan=plan.encode(),
                           planning_ns=elapsed, reasons=sorted(self.dirty))
        self.plan, self.origin = plan, s.now
        self.gate = min((s.now + d for k, d in plan.delays.items()
                         if d > 0 and k in plan.prefetch), default=None)
        self.dirty.clear()
        self.deferred_layout = None
        self.backend.ranks = {k: i for i, k in enumerate(ordered_keys(self.rows, plan, self.reclaim.mode))}
        self.pins.apply(plan)
        self.sample()
        validate(self.snapshot())

    def eligible(self):
        if self.plan is None:
            raise ValueError("missing plan")
        for k in self.plan.read_order:
            r = self.rows[k]
            if r.ready or r.phase != "waiting":
                continue
            if r.due <= self.now or (k in self.plan.prefetch and k not in self.speculated
                                     and self.origin + self.plan.delays[k] <= self.now):
                yield k

    def issue(self):
        if self.queue.ticket:
            return
        if self.dirty or self.plan is None or self.plan.snapshot_version != self.version:
            raise ValueError("stale_plan")
        skipped = []
        for k in self.eligible():
            r = self.rows[k]
            count = min(self.batch, r.pages - r.host)
            purpose = "demand" if r.due <= self.now else "prefetch"
            if not self.capacity.request(k, r.turn, count, purpose):
                self.emit("defer", key=k, reason="capacity", needed=count, free=self.host.free)
                skipped.append([k, "capacity"])
                continue
            if not self.queue.start(r, count, self.now, self.version):
                self.emit("defer", key=k, reason="allocator_or_anchor")
                if self.dirty:
                    return  # Capacity changed. Replan before considering another key.
                skipped.append([k, "allocator_or_anchor"])
                continue
            if skipped:
                self.emit("deviation", key=k, skipped=skipped, ticket=self.queue.ticket.ticket)
            if r.due > self.now and r.host + count == r.pages:
                self.speculated.add(k)
            self.sample()
            validate(self.snapshot())
            return
        if skipped and all(reason == "capacity" for _, reason in skipped):
            self.deferred_layout = self.capacity.signature()

    def tick(self, now):
        if now < self.now:
            raise ValueError("clock reversal")
        self.now = now
        self.observe()
        self.arrivals()
        ticket = self.queue.ticket
        if self.queue.poll(self.rows, now):
            self.rows[ticket.key] = replace(self.rows[ticket.key], touched=now)
            self.sample()
            self.dirty.add("io_complete")
            self.arrivals()
        if self.gate is not None and now >= self.gate:
            self.dirty.add("gate")
        if any(r.phase == "waiting" for r in self.rows.values()):
            if not self.dirty and self.deferred_layout is not None:
                if self.capacity.signature() == self.deferred_layout:
                    return
                self.dirty.add("physical_layout")
            if self.dirty:
                self.replan()
            self.issue()
        elif self.queue.ticket:
            raise ValueError("orphan ticket")

    def advance(self, now, key, before, phase):
        r = self.rows[key]
        if now < self.now or r.phase != before:
            raise ValueError("invalid lifecycle transition")
        self.now = now
        self.rows[key] = replace(r, phase=phase, touched=now)
        self.dirty.add(phase)
        self.capacity.invalidate()
        return r

    def admit(self, key, now):
        if key not in self.ready or not self.rows[key].ready:
            raise ValueError("premature admission")
        r = self.advance(now, key, "waiting", "active")
        self.ready.remove(key)
        self.pins.drop(key, "admission")
        self.emit("admit", key=key, due=r.due, turn=r.turn)

    def release(self, key, now):
        self.advance(now, key, "active", "releasing")
        self.emit("release", key=key)

    def released(self, key, now):
        self.advance(now, key, "releasing", "idle")
        self.emit("released", key=key)

    def resume_turn(self, key, due, estimate, *, pages=None, now=None):
        r = self.advance(self.now if now is None else now, key, "idle", "waiting")
        row = replace(self.rows[key], due=due, estimate=estimate, turn=r.turn + 1)
        if pages is not None:
            row = self.backend.observe(replace(row, pages=pages))
        self.rows[key] = row
        for keys in (self.ready, self.arrived, self.speculated):
            keys.discard(key)
        self.emit("suspend", key=key, due=due, turn=row.turn, pages=row.pages, covered=row.covered)

    def complete(self):
        self.observe()
        validate(self.snapshot())
        if self.queue.ticket or self.pins.holds or any(r.phase != "idle" for r in self.rows.values()):
            raise RuntimeError("incomplete wave")
        self.emit("complete", requests=len(self.rows), host_free=self.host.free, gpu_free=self.gpu.free)
