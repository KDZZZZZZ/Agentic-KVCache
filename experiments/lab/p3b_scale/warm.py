"""Barrier for private write-through files and the first post-barrier decision."""
import asyncio
from typing import Any

from p3b_scale.backend import Controller

CAPS = "/v1/kv/capabilities"


async def ready(engine, group, prepare, emit, *, timeout=90):
    """Check a fresh as-written file pool before sampling stable residency."""
    page = engine.page
    prefixes = {}
    for session in group:
        ids = session["turns"][0]["ids"]
        prefixes[session["sid"]] = ids[:len(ids) // page * page]
    if not prefixes or len(prefixes) != len(group) or prepare is None:
        raise ValueError("Expected distinct private prefixes and a file probe")
    expected = sum(len(ids) // page for ids in prefixes.values())
    pool = (await engine.request(CAPS))["experiment_pool"]
    size = expected * pool["page_bytes"]
    last = None

    async def poll():
        nonlocal last
        while True:
            last = await asyncio.to_thread(prepare)
            if last["mode"] != "as_written":
                raise ValueError("Readiness polling requires an as_written probe")
            if last["files"] == expected and last["logical_bytes"] == size:
                return last
            emit("warm_pending", expected_files=expected, expected_bytes=size, **last)
            await asyncio.sleep(1)

    try:
        prep = await asyncio.wait_for(poll(), timeout)
    except TimeoutError:
        emit("warm_timeout", expected_files=expected, expected_bytes=size, last=last, timeout_s=timeout)
        raise
    samples = await asyncio.gather(*(engine.coverage(sid, ids) for sid, ids in prefixes.items()))
    coverage = {sid: dict(gpu=gpu, host=host) for sid, (gpu, host) in zip(prefixes, samples)}
    free = (await engine.request(CAPS))["experiment_pool"]["host_free_tokens"] // page
    return coverage, free, prep


class PrimedEngine:
    """Project an immutable observation for one tick of the same private wave."""

    def __init__(self, engine, coverage, free):
        self.engine = engine
        self.initial = coverage
        self.free = free

    def __getattr__(self, name):
        return getattr(self.engine, name)

    async def coverage(self, sid, ids):
        if sid not in self.initial:
            return await self.engine.coverage(sid, ids)
        state = self.initial[sid]
        return state["gpu"], state["host"]

    async def request(self, route, *args, **kwargs):
        if route == CAPS and not args and not kwargs:
            return {"experiment_pool": {"host_free_tokens": self.free * self.engine.page}}
        return await self.engine.request(route, *args, **kwargs)


class PrimedController(Controller):
    e: Any

    def __init__(self, *args, initial=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.initial = initial

    async def tick(self):
        if self.initial is None:
            return await super().tick()
        engine = self.e
        self.e = PrimedEngine(engine, *self.initial)
        self.initial = None
        try:
            return await super().tick()
        finally:
            self.e = engine
