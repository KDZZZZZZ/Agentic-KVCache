"""P3a logical read deadlines and synchronous synthetic host write-through."""
from time import monotonic_ns

from .physical import Physical


class HostPhysical(Physical):
    def __init__(self, scheduler, sessions, page_us):
        super().__init__(scheduler, sessions)
        self.page_us = page_us
        self.deadline = None
        self._ready = False
        self.ids, self._owners = {}, {}

    def start(self, t, slots, now):
        if self.pending is not None:
            raise RuntimeError("read already in flight")
        super().start(t, slots, now)
        self.deadline = now + t.count * self.page_us

    def done(self, now):
        if self.deadline is None or now < self.deadline:
            return False
        if self.pending is None:
            raise RuntimeError("missing scheduled read")
        self.pending[1].result(timeout=30)
        self._ready = True
        return True

    def finish(self, t, live):
        if not self._ready:
            raise RuntimeError("read deadline not reached")
        try:
            return super().finish(t, live)
        finally:
            if self.pending is None:
                self.deadline = None
                self._ready = False

    def _marker(self, digest, key, offset):
        # HiCacheFile.set skips existing files, including previously trimmed pages.
        owner = key, offset
        if digest in self.ids:
            if self._owners[digest] != owner:
                raise ValueError("conflicting private page hash")
            return self.ids[digest]
        marker = len(self.ids) + 1
        if marker > 32767:
            raise OverflowError("synthetic int16 page markers exhausted")
        self.ids[digest], self._owners[digest] = marker, owner
        return marker

    def write_prefix(self, key, tokens):
        old, new = self.keys[key], self.prefix(key, tokens)
        common = min(len(old), len(new))
        if len(new) % self.page or old.token_ids[:common] != new.token_ids[:common]:
            raise ValueError("expected aligned prefix extension or truncation")
        start, end = len(old) // self.page, len(new) // self.page
        if end <= start:
            if end < start:
                if self.evict("host", key, start - end) != start - end:
                    raise RuntimeError("failed to trim old host suffix")
                self.set_prefix(key, new)
            return dict(start=start, count=0, write_us=0)

        import torch
        anchor = self.anchor(key, start)
        if anchor is None or self.host_free() < end - start:
            raise RuntimeError("missing host prefix or write capacity")
        pool = self.pool.anchor_entry.host_pool
        store = self.controller.storage_backend
        begin = monotonic_ns()
        indices = self.pool.alloc(len(new) - len(old))
        if indices is None:
            raise RuntimeError("host write allocation failed")
        try:
            self.set_prefix(key, new)
            hashes = self.hashes[key][start:]
            data = pool.get_dummy_flat_data_page()
            for i, digest in enumerate(hashes):
                data.view(torch.int16).fill_(self._marker(digest, key, start + i))
                pool.set_from_flat_data_page(int(indices[i * self.page]), data)
                if not store.set(digest, data):
                    raise OSError("HiCacheFile write failed")
            result = self.tree.insert_host(anchor.id, new[len(old):], indices, hashes)
        except BaseException:
            self.pool.free(indices)
            self.set_prefix(key, old)
            raise
        self.cache._apply_cache_actions(result.cache_actions)
        if result.host_insert_dropped:
            self.pool.free(indices)
            self.set_prefix(key, old)
            raise RuntimeError("host suffix insertion dropped")
        if result.prefix_len:
            self.pool.free(indices[:result.prefix_len])
            raise RuntimeError("unexpected existing host suffix")
        return dict(start=start, count=end - start, write_us=(monotonic_ns() - begin) // 1000)
