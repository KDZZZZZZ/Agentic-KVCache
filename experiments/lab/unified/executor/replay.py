"""Constrained logical clock. FCFS admission among returned ready requests."""
from .eviction import reclaim


def replay(s, turns=1):
    b = s.backend
    gaps = {r.key: r.due for r in s.rows.values()}
    deadlines: dict[str, int] = {}
    now = 0
    for _ in range(1000 * len(s.rows) * turns):
        for k, deadline in tuple(deadlines.items()):
            if deadline == now:
                r = s.rows[k]
                if r.phase == "active":
                    s.release(k, now)
                    deadlines[k] = now + b.release_us
                else:
                    s.released(k, now)
                    del deadlines[k]
                    if r.turn + 1 < turns:
                        s.resume_turn(k, now + gaps[k], r.estimate)
        s.tick(now)
        if all(r.phase == "idle" for r in s.rows.values()):
            s.complete()
            return
        changed = False
        for k in sorted(s.rows, key=lambda key: s.rows[key].due):
            # An earlier load in the same batch can evict this key.
            r = s.rows[k]
            if r.phase != "waiting" or k not in s.ready:
                continue
            need = r.pages - r.gpu - s.gpu.free
            if need > 0:
                ok = reclaim(b, s.rows, b.ranks, "gpu", k, need, now, s.emit)
                if ok is not None:
                    s.sample()
                if not ok:
                    continue
                s.dirty.add("gpu_loss")
            b.load(r)
            s.admit(k, now)
            s.sample()
            deadlines[k] = now + r.estimate
            changed = True
        if changed:
            continue
        times = list(deadlines.values())
        times.extend(r.due for r in s.rows.values() if r.phase == "waiting" and r.due > now)
        if b.deadline is not None:
            times.append(b.deadline)
        if s.gate is not None and s.gate > now:
            times.append(s.gate)
        if not times:
            raise RuntimeError(f"stalled at {now}, epoch {s.version}")
        now = min(times)
    raise RuntimeError("clock failed to converge")
