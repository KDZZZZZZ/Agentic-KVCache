"""P3a event clock. No wall time or future turn enters a planner snapshot."""
from collections import deque

from unified.core.state import RequestState
from unified.executor.scheduler import Scheduler
from unified.protocols.copilot import PAGE


class HostScheduler(Scheduler):
    def eligible(self):
        # Stable within each class. A read already in the lane is never preempted.
        return sorted(super().eligible(), key=lambda k: self.rows[k].due > self.now)

    def emit(self, kind, **fields):
        if kind == "publish":
            start, end = self.backend.last_io
            fields.update(get_start_us=start, get_end_us=end)
        super().emit(kind, **fields)


def replay_chain(group, backend, method, log, rule, verify):
    """Simulate admission and holding, with real writes, GETs and host occupancy."""
    sessions = {r["key"]: r for r in group["sessions"]}
    initial = deque(sessions)
    rows = [RequestState(k, 1, 0, 0, phase="idle") for k in sessions]
    s = HostScheduler(rows, backend, method, log, group["page_us"], group["batch"], rule)
    hold, limit = group["hold_us"], group["max_running"]
    if min(hold, limit) <= 0:
        raise ValueError("positive holding time and running slots required")
    writing_limit = group["gpu"] // 2  # same bound on new pages as P3b
    active: dict[str, tuple[int, int]] = {}

    def admit(key):
        r, session = s.rows[key], sessions[key]
        current = r.pages if r.turn else 0
        growth = 0 if r.turn == group["turns"] else max(0, session["targets"][r.turn] - current)
        if growth:
            if backend.write_reserved + growth > writing_limit:
                return False
            if not s.capacity.request(key, r.turn, growth, "write"):
                return False
            backend.write_reserved += growth
        if r.turn:
            s.emit("verified", key=key, turn=r.turn, count=verify(key))
            s.admit(key, s.now)
        else:
            s.advance(s.now, key, "idle", "active")
            s.emit("initial_admit", key=key, turn=0)
        active[key] = s.now + hold, growth
        return True

    def finish(key, now):
        _, growth = active.pop(key)
        turn = s.rows[key].turn
        if turn:
            s.release(key, now)
            s.released(key, now)
        else:
            s.advance(now, key, "active", "idle")
            s.emit("initial_done", key=key, turn=0)
        if turn == group["turns"]:
            return
        session = sessions[key]
        pages = session["targets"][turn]
        backend.write_reserved -= growth
        receipt = backend.write_prefix(key, session["inputs"][turn][:pages * PAGE])
        if receipt["count"] != growth:
            raise RuntimeError("write differs from reservation")
        if growth:
            s.emit("host_write", key=key, turn=turn + 1, **receipt)
        elif pages < receipt["start"]:
            s.emit("host_shrink", key=key, turn=turn + 1, count=receipt["start"] - pages)
        s.resume_turn(key, now + session["gaps"][turn], hold, pages=pages, now=now)

    now = 0
    while True:
        for key, (end, _) in tuple(active.items()):
            if end == now:
                finish(key, now)
        s.tick(now)
        before = len(active)
        if before < limit:
            ready = [k for k in sessions if k in s.ready]
            for key in sorted(ready, key=lambda k: s.rows[k].due):
                if len(active) == limit:
                    break
                admit(key)
            while initial and len(active) < limit and admit(initial[0]):
                initial.popleft()
        if len(active) > before:
            continue  # Account for new writes, holds and locks at this instant.
        if not initial and not active and all(r.phase == "idle" for r in s.rows.values()):
            s.complete()
            return
        future = [end for end, _ in active.values()]
        future.extend(r.due for r in s.rows.values() if r.phase == "waiting" and r.due > now)
        future.extend(t for t in (backend.deadline, s.gate) if t is not None and t > now)
        if not future:
            raise RuntimeError(f"host replay stalled at {now}, epoch {s.version}")
        now = min(future)
