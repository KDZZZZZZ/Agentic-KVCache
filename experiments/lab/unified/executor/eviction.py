"""Filter by native safety constraints before ranking. Idle contents go first."""
def victims(rows, priority, tier, target, now):
    idle = sorted((r for r in rows.values() if r.phase == "idle"), key=lambda r: (r.touched, r.key))
    for r in [*idle, *(rows[k] for k in priority)]:
        if r.key == target or r.phase not in ("waiting", "idle"):
            continue
        if tier == "host":
            if r.phase == "waiting" and r.due <= now and r.ready:
                continue
            floor = max(r.gpu, r.host_locked)
        else:
            floor = r.gpu_locked
        n = getattr(r, tier) - floor
        if n > 0:
            yield r.key, n


def reclaim(backend, rows, priority, tier, target, need, now, emit):
    candidates = list(victims(rows, priority, tier, target, now))
    if sum(n for _, n in candidates) < need:
        return None  # pool unchanged
    for k, count in candidates:
        n = backend.evict(tier, k, min(need, count))
        if not 0 <= n <= count:
            raise RuntimeError("eviction exceeded legal suffix")
        if not n:
            emit("blocked", key=k, target=target, tier=tier, reason="native_lock_or_dma")
            continue
        emit("evict", key=k, target=target, tier=tier, before=getattr(rows[k], tier),
             count=n, reason="idle" if rows[k].phase == "idle" else "plan")
        need -= n
        if need <= 0:
            return True
    return False
