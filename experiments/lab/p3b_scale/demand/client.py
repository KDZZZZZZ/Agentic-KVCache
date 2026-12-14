"""Measure the pinned GPU replay with independent inference and control pools."""
from contextvars import ContextVar
import gzip
import json
import os

import aiohttp

import methods  # noqa: F401  # Initialize the archived GPU client import path.
import gpu_replay
from gpu_replay import clock


_transport: ContextVar[dict] = ContextVar("p3b_transport")
IDLE_SECONDS = 1.0  # Retire idle warmup sockets before the server's keep-alive deadline.


def _inference_trace():
    trace = aiohttp.TraceConfig()

    async def start(session, ctx, params):
        ctx.row = _transport.get()
        ctx.row["request_start_us"] = clock()

    async def queued(session, ctx, params):
        ctx.waiting_since = clock()
        if not ctx.row["queue_count"]:
            ctx.row["queued_start_us"] = ctx.waiting_since
        ctx.row["queue_count"] += 1

    async def acquired(session, ctx, params):
        # aiohttp can enter the connector queue more than once before acquiring
        # a slot. Count only actual queued intervals, not the gaps between them.
        now = clock()
        ctx.row["queued_end_us"] = now
        ctx.row["queue_us"] += now - ctx.waiting_since

    def mark(field):
        async def stamp(session, ctx, params):
            ctx.row[field] = clock()
        return stamp

    trace.on_request_start.append(start)
    trace.on_connection_queued_start.append(queued)
    trace.on_connection_queued_end.append(acquired)
    trace.on_connection_create_start.append(mark("create_start_us"))
    trace.on_connection_create_end.append(mark("create_end_us"))
    trace.on_connection_reuseconn.append(mark("reuse_us"))
    # This is the aiohttp header-write callback, not a server arrival timestamp.
    trace.on_request_headers_sent.append(mark("headers_sent_us"))
    return trace


def _control_trace(stats):
    trace = aiohttp.TraceConfig()

    async def start(session, ctx, params):
        stats["requests"] += 1
        ctx.total = 0
        ctx.queued = False

    async def queued(session, ctx, params):
        ctx.waiting_since = clock()
        stats["queued_requests"] += int(not ctx.queued)
        ctx.queued = True
        stats["queue_count"] += 1
        stats["open_queued"] += 1

    async def acquired(session, ctx, params):
        duration = clock() - ctx.waiting_since
        ctx.total += duration
        stats["sum_queue_us"] += duration
        stats["max_queue_us"] = max(stats["max_queue_us"], ctx.total)
        stats["open_queued"] -= 1

    trace.on_request_start.append(start)
    trace.on_connection_queued_start.append(queued)
    trace.on_connection_queued_end.append(acquired)
    return trace


class Engine(gpu_replay.Engine):
    def __init__(self, base, inference, control, emit):
        super().__init__(base, inference, emit)
        # All native operations, discovery, and cancellation flow through
        # request(). Keep the original client's error and retry semantics.
        self._control = gpu_replay.Engine(base, control, emit)

    async def request(self, route, payload=None):
        return await self._control.request(route, payload)

    async def generate(self, sid, ids, length):
        row = dict(queued_start_us=None, queued_end_us=None, create_start_us=None,
                   create_end_us=None, reuse_us=None, queue_us=0, queue_count=0)
        token = _transport.set(row)
        try:
            result = await super().generate(sid, ids, length)
        finally:
            _transport.reset(token)
        # The original function timestamps the launch before calling post()
        # and the streamed tokens before returning. Never move those clocks.
        self.emit("client_transport", rid=result[4]["experiment_rid"], sid=sid, sent_us=result[0], **row)
        return result


async def live(a):
    with gzip.open(a.bundle, "rt") as stream:
        group = json.load(stream)[:a.concurrency]
    a.log.parent.mkdir(parents=True, exist_ok=True)
    with a.log.open("x", buffering=1) as stream:
        def emit(event, **values):
            stream.write(json.dumps(dict(event=event, at_us=clock(), **values)) + "\n")

        emit("arguments", policy=a.policy, delta_us=a.page_us, use_us=a.use_us, batch=a.batch,
             bundle=str(a.bundle), concurrency=len(group))
        inference_limit = a.concurrency + 8
        control_limit = 2 * a.concurrency + 8  # Two tiers queried concurrently per warm prefix.
        emit("client_pools", inference_limit=inference_limit, control_limit=control_limit,
             aiohttp_version=aiohttp.__version__, idle_seconds=IDLE_SECONDS)
        stats = dict(requests=0, queued_requests=0, queue_count=0, sum_queue_us=0, max_queue_us=0, open_queued=0)
        headers = {}
        if os.environ.get("SGLANG_API_KEY"):
            headers["Authorization"] = "Bearer " + os.environ["SGLANG_API_KEY"]
        timeout = aiohttp.ClientTimeout(total=a.timeout)

        def session(limit, trace):
            connector = aiohttp.TCPConnector(limit=limit, keepalive_timeout=IDLE_SECONDS)
            return aiohttp.ClientSession(connector=connector, timeout=timeout,
                                         headers=headers, read_bufsize=2**20, trace_configs=[trace])

        async with session(inference_limit, _inference_trace()) as inference, \
                session(control_limit, _control_trace(stats)) as control:
            engine = Engine(a.url, inference, control, emit)
            try:
                await engine.discover()
                probe = getattr(a, "protocol_probe", None)
                if probe is not None:
                    await probe(engine)
                return await gpu_replay.trial(engine, group, a.policy, a.page_us, a.use_us,
                                              a.batch, emit, getattr(a, "prepare", None))
            finally:
                emit("client_control_summary", **stats)
