"""One file I/O worker. Only the scheduler thread mutates pools and the tree."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import monotonic_ns
from .observation import Observation, moving


def fetch(controller, hashes, indices, page):
    start = monotonic_ns() // 1000
    pool = controller.storage_host_pool
    if hasattr(pool, "anchor_entry"):
        pool = pool.anchor_entry.host_pool
    for i, digest in enumerate(hashes):
        data = controller.storage_backend.get(digest, pool.get_dummy_flat_data_page())
        if data is None:
            raise IOError(f"missing HiCacheFile page {i}")
        pool.set_from_flat_data_page(int(indices[i * page]), data)
    return start, monotonic_ns() // 1000


@dataclass
class Slots:
    indices: object
    anchor: int
    hold: object


class Physical(Observation):
    def __init__(self, scheduler, sessions):
        super().__init__(scheduler, sessions)
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.pending = None
        self.last_io = None

    def anchor(self, key, end, split=False):
        if not end:
            return self.tree.root_node
        for a, _, node in self.path(key):
            b = a + len(node.key) // self.page
            cd = node.component_data[0]
            if moving(node) or cd.host_value is None:
                return None
            if b == end:
                return node
            if b > end:
                if not split or cd.host_lock_ref or cd.lock_ref:
                    return None
                head, action = self.tree._split_node(node.key, node, (end - a) * self.page)
                if action:
                    self.cache._apply_cache_actions([action])
                return head
        return None

    def pin(self, key, end):
        node = self.anchor(key, end, True)
        if node is not None:
            return node.id, self.cache.inc_host_lock_ref(node.id).to_dec_params()

    def unpin(self, hold):
        self.cache.dec_host_lock_ref(*hold)

    def reserve(self, t):
        if self.pending:
            raise RuntimeError("duplicate allocation")
        node = self.anchor(t.key, t.start)
        if node is None:
            return None
        indices = self.pool.alloc(t.count * self.page)
        if indices is None:
            return None
        try:
            hold = self.pin(t.key, t.start) if t.start else None
        except BaseException:
            self.pool.free(indices)
            raise
        if t.start and not hold:
            self.pool.free(indices)
            return None
        return Slots(indices, node.id, hold)

    def cancel(self, slots):
        self.pool.free(slots.indices)
        if slots.hold:
            self.unpin(slots.hold)

    def start(self, t, slots, now):
        hashes = self.hashes[t.key][t.start:t.start + t.count]
        if len(hashes) != t.count:
            raise ValueError("bad storage extent")
        future = self.worker.submit(fetch, self.controller, hashes, slots.indices, self.page)
        self.pending = t.ticket, future, hashes, slots

    def done(self, now):
        return self.pending is not None and self.pending[1].done()

    def finish(self, t, live):
        if self.pending is None:
            raise ValueError("no active transfer")
        serial, future, hashes, slots = self.pending
        if serial != t.ticket:
            raise ValueError("wrong transfer")
        self.pending = None
        try:
            self.last_io = future.result()
        except BaseException:
            self.cancel(slots)
            raise
        node = self.anchor(t.key, t.start)
        if not live or node is None or node.id != slots.anchor:
            self.cancel(slots)
            return False
        try:
            key = self.keys[t.key][t.start * self.page:(t.start + t.count) * self.page]
            result = self.tree.insert_host(node.id, key, slots.indices, hashes)
            self.cache._apply_cache_actions(result.cache_actions)
            if result.host_insert_dropped:
                self.pool.free(slots.indices)
                return False
            if result.prefix_len:
                self.pool.free(slots.indices[:result.prefix_len])
            return True
        finally:
            if slots.hold:
                self.unpin(slots.hold)

    def evict(self, tier, key, count):
        if tier != "host":
            raise ValueError("native device heap owns GPU eviction")
        freed = 0
        while freed < count:
            path = list(self.path(key))
            if not path:
                break
            a, b, node = path[-1]
            if (len(node.key) != (b - a) * self.page or moving(node)
                    or node not in self.tree.evictable_host_leaves):
                break
            n = min(count - freed, b - a)
            if n < b - a and self.anchor(key, b - n, True) is None:
                break
            if node not in self.tree.evictable_host_leaves or not self.tree._is_host_leaf(node):
                break
            self.cache._apply_eviction_result(self.tree.evict_host_leaf(node.id))
            freed += n
        return freed

    def host_free(self):
        # The host allocator already charges every outstanding read and DMA.
        return self.pool.available_size() // self.page - self.write_reserved

    def host_layout(self, rows, holds):
        """Find exact removable suffixes without decrementing any native ref."""
        floors, occupied = {}, {}
        for k, r in rows.items():
            path = list(self.path(k))
            for start, end, node in path:
                occupied[node.id] = end - start
            if not r.host:
                continue
            floor, child = r.host, None
            held = holds.get(k)
            anchor = held[1][0] if held else None
            for start, end, node in reversed(path):
                cd = node.component_data[0]
                # The only lock we may release is our own endpoint. A
                # transfer or another native owner can hold the same node.
                if (end != floor or len(node.key) != (end - start) * self.page
                        or not node.evicted or not node.backuped or moving(node)
                        or cd.lock_ref or cd.host_lock_ref > int(node.id == anchor)
                        or len(node.children) != int(child is not None)
                        or (child is not None and child.parent is not node)):
                    break
                floor, child = start, node
            if floor:
                floors[k] = floor
        # Shrinking or branching leaves private obsolete suffixes invisible
        # to the current request snapshot. Do not count the live part twice.
        spares = {}
        for node in sorted(self.tree.evictable_host_leaves, key=lambda n: n.id):
            k = self.names.get(node.key.cache_salt)
            end, floor = len(node.key) // self.page, occupied.get(node.id, 0)
            if (k in rows and len(self.keys[k]) and floor < end and not moving(node)
                    and self.tree._is_host_leaf(node)):
                spares[f"@{node.id}"] = k, node, end, floor
        return floors, spares

    def evict_spare(self, node, count):
        if not self.tree._is_host_leaf(node) or moving(node):
            raise RuntimeError("obsolete branch is no longer reclaimable")
        keep = len(node.key) - count * self.page
        if keep > 0:
            _, action = self.tree._split_node(node.key, node, keep)
            if action:
                self.cache._apply_cache_actions([action])
        if len(node.key) != count * self.page or not self.tree._is_host_leaf(node):
            raise RuntimeError("unexpected obsolete branch extent")
        self.cache._apply_eviction_result(self.tree.evict_host_leaf(node.id))

    def close(self):
        self.worker.shutdown(wait=True)
        if self.pending:
            self.cancel(self.pending[-1])
            self.pending = None
