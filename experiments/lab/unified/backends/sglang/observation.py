"""Batched observation of private MHA prefixes without mutating hit recency."""
from array import array
from dataclasses import replace
from unified.core.state import TierState


def moving(node):
    return node.write_through_pending_id is not None or node.load_back_pending_id is not None


class Observation:
    def __init__(self, scheduler, sessions):
        from sglang.srt.mem_cache.radix_cache import RadixKey
        self.cache = c = scheduler.tree_cache
        self.tree, self.page = c.tree_core, c.page_size
        self.controller = c.cache_controller
        self.pool, self.device = self.controller.mem_pool_host, c.token_to_kv_pool_allocator
        service = scheduler.kv_control_service
        if (self.page != 64 or len(self.tree.components) != 1 or self.tree.is_write_back
                or self.tree.is_host_memory_buffer_only or not hasattr(self.tree, "_split_node")
                or type(self.controller.storage_backend).__name__ != "HiCacheFile"):
            raise RuntimeError("requires Python FULL tree, write-through file cache and 64 tokens/page")
        self.names: dict[str, str] = {}
        self.keys, self.hashes, self.ranks = {}, {}, {}
        self.total = 0
        self.write_reserved = 0
        for r in sessions:
            k, sid = r["key"], r["sid"]
            salt = service.cache_salt(sid) if service and service.namespace_keys else sid
            key = RadixKey(array("q", r["prefix"]), cache_salt=salt)
            if salt in self.names or not salt or len(key) % self.page:
                raise ValueError("expected aligned private keys")
            self.names[salt] = k
            self.set_prefix(k, key)

    def set_prefix(self, name, key):
        from sglang.srt.mem_cache.utils import get_storage_hash_str
        if self.names.get(key.cache_salt) != name or len(key) % self.page:
            raise ValueError("invalid prefix update")
        hashes = get_storage_hash_str(key, page_size=self.page) if len(key) else []
        self.total += len(hashes) - len(self.hashes.get(name, ()))
        self.keys[name], self.hashes[name] = key, hashes

    def transfers_pending(self):
        c = self.cache
        return any((c.ongoing_backup, c.ongoing_write_through, c.ongoing_load_back, c.ongoing_prefetch))

    def durable(self):
        return (not self.transfers_pending()
                and all(self.controller.storage_backend.batch_exists(h) == len(h) for h in self.hashes.values()))

    def prefix(self, name, tokens):
        from sglang.srt.mem_cache.radix_cache import RadixKey
        return RadixKey(array("q", tokens), cache_salt=self.keys[name].cache_salt)

    def path(self, name, pending=None):
        key = self.keys[name] if pending is None else pending
        node, pos = self.tree.root_node, 0
        while pos < len(key):
            node = node.children.get(key.child_key_at(pos, self.page))
            if node is None:
                return
            size = node.key.match_at(key, pos, self.page)
            if pending is not None and size < min(len(node.key), len(key) - pos):
                return  # The new branch has not been inserted yet.
            # A shorter next prompt may end inside the previous compressed segment.
            if not size or size != min(len(node.key), len(key) - pos) or size % self.page:
                raise ValueError("shared or partial segment")
            yield pos // self.page, (pos + size) // self.page, node
            pos += size

    def observe(self, row, dma=None):
        h = g = hl = gl = 0
        for start, end, node in self.path(row.key):
            cd = node.component_data[0]
            if dma is not None:
                dma["host"] += (end - start) * (node.write_through_pending_id is not None)
                dma["gpu"] += (end - start) * (node.load_back_pending_id is not None)
            if start == h and cd.host_value is not None and node.write_through_pending_id is None:
                h = end
                if cd.host_lock_ref or moving(node):
                    hl = h
            if start == g and cd.value is not None and node.load_back_pending_id is None:
                g = end
                if cd.lock_ref or moving(node):
                    gl = g
        return replace(row, host=h, gpu=g, host_locked=hl, gpu_locked=gl)

    def sample(self, rows, ticket):
        dma = dict(host=0, gpu=0)
        rows = tuple(self.observe(r, dma) for r in rows)

        def tier(name, pool, leaves, reserved=0):
            cap = int(pool.size) // self.page
            used = cap - int(pool.available_size()) // self.page - reserved
            legal = sum(len(n.key) // self.page for n in leaves if not moving(n))
            return TierState(cap, used, sum(getattr(r, name + "_locked") for r in rows), legal, reserved,
                             sum(getattr(r, name) for r in rows if r.phase == "releasing"), dma[name],
                             self.write_reserved if name == "host" else 0)

        return (rows, tier("gpu", self.device, self.tree.evictable_device_leaves),
                tier("host", self.pool, self.tree.evictable_host_leaves, ticket.count if ticket else 0),
                TierState(self.total, self.total, 0, 0))

    def priority(self, node, original):
        # SGLang already filtered for legal candidates. Prefer idle contents.
        return self.ranks.get(self.names.get(node.key.cache_salt), -1), original
