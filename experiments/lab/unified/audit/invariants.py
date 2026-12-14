"""Owner-independent conservation and lifecycle checks."""
def validate(s):
    if min(s.now, s.version) < 0 or min(s.page_us, s.batch) < 1:
        raise ValueError("invalid clock or page geometry")
    for p in (s.gpu, s.host, s.storage):
        if min(p.free, p.locked, p.reserved, p.write_reserved, p.releasing, p.evictable, p.dma) < 0 or max(
                p.locked + p.evictable, p.releasing, p.dma) > p.resident:
            raise ValueError(f"oversubscribed pool or invalid partition: {p}")
    rows = {r.key: r for r in s.requests}
    if len(rows) != len(s.requests):
        raise ValueError("duplicate key")
    if len(set(s.prefetched)) != len(s.prefetched) or not set(s.prefetched) <= rows.keys():
        raise ValueError("invalid prefetch history")
    if s.host_floors is not None:
        floors = dict(s.host_floors)
        if len(floors) != len(s.host_floors) or any(
                k not in rows or not 0 <= n <= rows[k].host for k, n in s.host_floors):
            raise ValueError("invalid physical host floors")
        if not 0 <= s.spare_pages <= s.host.resident - sum(r.host for r in s.requests):
            raise ValueError("unbacked spare pages")
    for r in rows.values():
        if not (0 <= r.host_locked <= r.host <= r.pages and 0 <= r.gpu_locked <= r.gpu <= r.pages
                and r.pages > 0 and min(r.due, r.turn, r.estimate) >= 0
                and r.phase in ("waiting", "active", "releasing", "idle")):
            raise ValueError("invalid row")
    for tier in ("gpu", "host"):
        if sum(getattr(r, tier) for r in s.requests) > getattr(s, tier).resident:
            raise ValueError("underreported occupancy")
    if len(s.inflight_reads) > 1 or sum(t.count for t in s.inflight_reads) != s.host.reserved:
        raise ValueError("lane allocation mismatch")
    for t in s.inflight_reads:
        r = rows[t.key]
        if t.turn != r.turn or t.count < 1 or t.start != r.host or t.start + t.count > r.pages:
            raise ValueError("stale transfer")
    seen = set()
    for h in s.reservations:
        k = (h.key, h.kind)
        if k in seen or h.kind not in ("retention", "transfer") or h.count <= 0 or h.version > s.version:
            raise ValueError("invalid reservation")
        if h.kind == "retention" and h.count > rows[h.key].host:
            raise ValueError("lost lock")
        seen.add(k)
    if {(h.key, h.version, h.count) for h in s.reservations if h.kind == "transfer"} != {
            (t.key, t.version, t.count) for t in s.inflight_reads}:
        raise ValueError("unowned reservation")
