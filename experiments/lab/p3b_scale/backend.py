"""Apply lab scheduling decisions through one SGLang/HiCache control channel."""
import asyncio
from functools import lru_cache
import uuid

import engine as lab
import gpu_replay as gpu
import methods
from p3b_scale.triple import TripleAdapter

PRIMARY = ("A", "TripleKV-Oracle", "MDD-Base", "Ours")
ALIASES = {"Native": "A", "TripleKV": "TripleKV-Oracle", "MDD": "MDD-Base"}


@lru_cache(maxsize=16)
def load_plugin(path, digest):
    return lab.plugin(path, digest).decide


def choose(name, jobs, capacity, delta, extension=None):
    if extension is None:
        return methods.decide(name, jobs, capacity, delta)
    return validated(load_plugin(extension, lab.sha(extension)), jobs, capacity, delta)


def validated(decide, jobs, capacity, delta):
    p = decide(tuple(jobs), capacity, delta)
    size = len(jobs)
    if (sorted(p.order) != list(range(size)) or len(p.keep) != size or len(p.delay) != size
            or any(type(k) is not int or not 0 <= k <= j[1] for k, j in zip(p.keep, jobs))
            or any(type(d) is not int or d < 0 for d in p.delay)):
        raise ValueError("Invalid plugin order, keep or delay")
    return p


class Controller(gpu.Controller):
    """Share observation, action validation, retries and cleanup across policies."""

    def __init__(self, engine, policy, delta, batch, emit, extension=None):
        # The archived controller's optional adviser used a separate policy path.
        super().__init__(engine, "A", delta, batch, emit)
        self.name = policy
        self.triple = TripleAdapter(delta, batch) if policy == "TripleKV-Oracle" else None
        self.plugin = load_plugin(extension, lab.sha(extension)) if extension else None

    def arrive(self, sid):
        if self.triple:
            self.triple.arrive(sid, gpu.clock())
        super().arrive(sid)

    async def tick(self):
        for sid, (w, *_) in list(self.claims.items()):
            if self.pending.get(sid) is not w:
                await self.unpin(sid)
        group = list(self.pending.values())
        if not group:
            return
        coverage, caps = await asyncio.gather(
            asyncio.gather(*(self.e.coverage(w.sid, w.ids) for w in group)),
            self.e.request("/v1/kv/capabilities"))
        page = self.e.page
        free = caps["experiment_pool"]["host_free_tokens"] // page
        now = gpu.clock()
        jobs, seen = [], []
        for w, (device, host) in zip(group, coverage):
            if self.pending.get(w.sid) is not w:
                continue
            total = len(w.ids) // page
            if self.triple:
                self.triple.observe(w.sid, device, host, w.due, now, page, pages=total)
            g = gpu.extent(device) // page
            n = total - g
            if n > self.e.capacity:
                raise ValueError("A private prefix exceeds the host pool")
            if n > 0:
                r = max(0, min(n, gpu.extent(device + host) // page - g))
                jobs.append((n, r, max(0, w.due - now), w.use))
                seen.append((w, g, gpu.extent(host) // page))
        self.emit("snapshot", pending=len(self.pending), jobs=len(jobs), free=free,
                  missing=sum(n > r for n, r, _, _ in jobs))
        if self.name == "A" or not jobs:
            return
        if sum(j[1] for j in jobs) > self.e.capacity:
            self.emit("stale_or_shared_snapshot")
            return

        sids = [w.sid for w, _, _ in seen]
        start = gpu.clock()
        projection = self.triple.decide(sids, jobs, free, now) if self.triple else None
        args = (jobs, self.e.capacity, self.delta)
        if self.plugin:
            p = await asyncio.to_thread(validated, self.plugin, *args)
        else:
            p = await asyncio.to_thread(choose, self.name, *args)
        self.emit("plan", policy=self.name, duration_us=gpu.clock() - start, jobs=jobs,
                  session_ids=sids, order=p.order, keep=p.keep, delay=p.delay,
                  projection=projection, free=free)
        # One read lane and one ordered claim lane. Drain both even on errors:
        # a late acquisition must not race the next snapshot or final cleanup.
        results = await asyncio.gather(
            self.prefetch_one(p, projection, seen, jobs, now),
            self.protect_all(p, projection, seen), return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result

    async def protect_all(self, p, projection, seen):
        page = self.e.page
        # The paper policy's stateful FIFO target supersedes its initial layout.
        for j in p.order:
            w, g, host = seen[j]
            if self.pending.get(w.sid) is not w or w.due <= gpu.clock():
                continue
            keep = projection["priority"][j] if projection else p.keep[j]
            if g + keep > host and keep:
                self.emit("pin_unavailable", sid=w.sid, requested=g + keep, continuous=host)
                keep = 0
            end = (g + keep) * page if keep else 0
            await self.protect(w, end, 20 if projection else 0)

    async def prefetch_one(self, p, projection, seen, jobs, now):
        page = self.e.page
        for j in p.order:
            w, g, _ = seen[j]
            n, r, _, _ = jobs[j]
            if self.pending.get(w.sid) is not w or w.due <= gpu.clock() or r == n:
                continue
            if projection:
                target = projection["target"]
                if target is None or j != target[0]:
                    continue
                count = target[1]
            else:
                if now + p.delay[j] > gpu.clock() + 1000:
                    continue
                count = min(n - r, self.batch or n)
            end = (g + r + count) * page
            sig = (end, g, r)
            if sig != w.attempted:
                w.attempted, w.tries = sig, 0
            if w.tries >= 3 or gpu.clock() < w.retry_at:
                continue
            w.tries += 1
            if self.triple:
                self.triple.started(w.sid, gpu.clock())
            ok = await self.e.action("prefetch", w.sid, w.ids[:end])
            if not ok:
                self.errors += 1
            elif self.triple and self.pending.get(w.sid) is w:
                self.triple.done(w.sid, gpu.clock())
            w.retry_at = gpu.clock() + 20_000
            break

    async def protect(self, w, end, priority):
        old = self.claims.get(w.sid)
        if old and (old[1] != end or old[3] != priority):
            if not await self.unpin(w.sid):
                return
        if not end or w.sid in self.claims or self.pending.get(w.sid) is not w or w.due <= gpu.clock():
            return
        claim = uuid.uuid4().hex
        options = {"priority": priority} if priority else {"ttl_seconds": (w.due - gpu.clock() + 50_000) / 1e6}
        ok = await self.e.action("pin", w.sid, w.ids[:end], mode="acquire", claim_id=claim,
                                 revision=1, **options)
        if ok:
            self.claims[w.sid] = (w, end, claim, priority)
            if self.pending.get(w.sid) is not w or w.due <= gpu.clock():
                await self.unpin(w.sid)
        else:
            self.errors += 1
