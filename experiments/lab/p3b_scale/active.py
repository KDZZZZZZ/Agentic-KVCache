"""One owner snapshot, one read lane and asynchronous native claim batches."""
import asyncio
from dataclasses import dataclass
import uuid

from p3b_scale import backend, warm
from gpu_replay import Wait, clock


def check_snapshot(response, sids):
    seen, busy = response["coverage"], set(response["unavailable"])
    if set(seen) & busy or set(seen) | busy != set(sids):
        raise ValueError("Incomplete or conflicting owner response")
    return seen, busy


async def ready(engine, group, prepare, emit):
    """Register immutable prefix keys and compare both readers before timing."""
    initial, free, prep = await warm.ready(engine, group, prepare, emit)
    for start in range(0, len(group), 64):
        targets = []
        for sess in group[start:start + 64]:
            ids = sess["turns"][0]["ids"]
            targets.append(engine.target(sess["sid"], ids[:len(ids) // engine.page * engine.page]))
        await engine.control("residency_batch", targets=targets)
    response = await engine.control("residency_batch", sids=list(initial))
    observed, busy = check_snapshot(response, initial)
    if busy or response["host_free_tokens"] // engine.page != free:
        raise ValueError("Unstable initial residency")
    for sid, state in initial.items():
        for tier in ("gpu", "host"):
            if sorted(map(tuple, state[tier])) != sorted(map(tuple, observed[sid][tier])):
                raise ValueError(f"Owner and single-session coverage disagree: {sid} {tier}")
    emit("owner_parity", sessions=len(initial), free=free, owner_us=response["owner_us"])
    return initial, free, prep


@dataclass(frozen=True)
class Pin:
    wait: Wait
    end: int
    priority: int
    plan_id: int
    claim_id: str


class Controller(backend.Controller):
    """A fresh plan may supersede queued claims, never a submitted native operation."""

    def __init__(self, engine, policy, delta, batch, emit, extension=None):
        super().__init__(engine, policy, delta, batch, emit, extension)
        self.e = ReadLane(self, engine)
        self.initial = None
        self.plan_id = 0
        self.held: dict[str, Pin] = {}
        self.wanted: dict[str, Pin] = {}
        self.next_pins: dict[str, Pin] = {}
        self.pin_task: asyncio.Task | None = None
        self.revision = 0
        self.hot_key = None

    def settled(self, seen, jobs, busy, projection, free):
        # With all pages present, the return order has zero cost and the
        # right endpoint keeps every page. MDD-Base asks for no pins.
        # TripleKV's time-dependent priorities are recomputed every tick.
        if (self.plugin or self.name not in backend.PRIMARY or busy
                or any(n != hot or not due for n, hot, due, _ in jobs)):
            return None
        priorities = tuple(projection["priority"]) if projection else ()
        return (free, priorities, tuple((w.sid, w.due, g, host) for w, g, host in seen))

    def arrive(self, sid):
        super().arrive(sid)
        if self.wanted.pop(sid, None) is not None or sid in self.held:
            self.schedule_claims()

    async def observe(self):
        group = list(self.pending)
        if self.initial is not None:
            initial, self.initial = self.initial, None
            return (*initial, set())
        start = clock()
        result = await self.e.control("residency_batch", sids=group)
        coverage, busy = check_snapshot(result, group)
        self.emit("owner_snapshot", requested=len(group), unavailable=len(busy),
                  elapsed_us=clock() - start, owner_us=result["owner_us"])
        return coverage, result["host_free_tokens"] // self.e.page, busy

    async def tick(self):
        if not self.pending:
            return
        coverage, free, busy = await self.observe()
        page, now = self.e.page, clock()
        jobs, seen = [], []
        for sid, w in self.pending.items():
            if sid in busy:
                continue
            state = coverage[sid]
            device, host = state["gpu"], state["host"]
            total = len(w.ids) // page
            if self.triple:
                self.triple.observe(sid, device, host, w.due, now, page, pages=total)
            g = backend.gpu.extent(device) // page
            n = total - g
            if n > self.e.capacity:
                raise ValueError("A private prefix exceeds the host pool")
            if n > 0:
                r = max(0, min(n, backend.gpu.extent(device + host) // page - g))
                jobs.append((n, r, max(0, w.due - now), w.use))
                seen.append((w, g, backend.gpu.extent(host) // page))
        self.emit("snapshot", pending=len(self.pending), jobs=len(jobs), free=free, unavailable=len(busy),
                  missing=sum(n > r for n, r, _, _ in jobs))
        if self.name == "A":
            return
        if not jobs:
            self.hot_key = None
            self.publish({}, busy)
            return
        if sum(j[1] for j in jobs) > self.e.capacity:
            raise ValueError("Impossible aggregate hot prefix")
        sids = [w.sid for w, _, _ in seen]
        start = clock()
        projection = self.triple.decide(sids, jobs, free, now) if self.triple else None
        hot_key = self.settled(seen, jobs, busy, projection, free)
        if (hot_key is not None and hot_key == self.hot_key
                and (self.pin_task is None or self.pin_task.done())
                and self.held.keys() == self.wanted.keys()
                and all(self.valid(p) and self.wanted[s].end == p.end and
                        self.wanted[s].priority == p.priority for s, p in self.held.items())):
            if self.pin_task is not None:
                self.pin_task.result()
            self.emit("hot_reuse", plan_id=self.plan_id, jobs=jobs, session_ids=sids,
                      priority=list(hot_key[1]), free=free)
            return
        self.hot_key = None
        fn, key = (backend.validated, self.plugin) if self.plugin else (backend.choose, self.name)
        p = await asyncio.to_thread(fn, key, jobs, self.e.capacity, self.delta)
        self.plan_id += 1
        self.emit("plan", plan_id=self.plan_id, policy=self.name, duration_us=clock() - start, jobs=jobs,
                  session_ids=sids, order=p.order, keep=p.keep, delay=p.delay, projection=projection, free=free)
        self.next_pins = {}
        await super().protect_all(p, projection, seen)
        self.publish(self.next_pins, busy)
        # Reuse the exact same deadline, delay, priority and retry rules as v1.
        # The coroutine starts submitting the read before the claim task is scheduled.
        self.e.starts = {w.sid: g + j[1] for (w, g, _), j in zip(seen, jobs)}
        await super().prefetch_one(p, projection, seen, jobs, now)
        self.hot_key = hot_key

    async def protect(self, w, end, priority):
        if end:
            # HiCache TTL claims exclude eviction even by demand. Priority-only
            # protection instead permits the native demand path to reclaim pages.
            self.next_pins[w.sid] = Pin(w, end, priority or 10, self.plan_id, uuid.uuid4().hex)

    def publish(self, pins, busy):
        # An in-flight copy conveys no new residency information. Never infer
        # an eviction or issue a new claim from an unavailable observation.
        for sid in busy:
            if sid in self.held and sid in self.wanted:
                pins[sid] = self.held[sid]
        self.wanted = pins
        if self.wanted or self.held or self.pin_task is not None:
            self.schedule_claims()

    def schedule_claims(self):
        self.revision += 1
        if self.pin_task is None or self.pin_task.done():
            if self.pin_task is not None:
                self.pin_task.result()
            self.pin_task = asyncio.create_task(self.reconcile())
        return self.pin_task

    def valid(self, pin):
        return self.pending.get(pin.wait.sid) is pin.wait and pin.wait.due > clock()

    async def reconcile(self):
        while True:
            rev = self.revision
            try:
                releases = [p for sid, p in self.held.items() if not self.valid(p)
                            or sid not in self.wanted or self.wanted[sid].end != p.end
                            or self.wanted[sid].priority != p.priority]
                await self.send_pins(releases, "release", rev)
                acquisitions = [p for sid, p in self.wanted.items() if sid not in self.held and self.valid(p)]
                await self.send_pins(acquisitions, "acquire", rev)
            except (backend.gpu.aiohttp.ClientError, TimeoutError, ValueError, KeyError, RuntimeError) as err:
                self.errors += 1
                self.emit("control_error", error=str(err)[:400])
            if rev == self.revision:
                return

    async def send_pins(self, pins, mode, rev):
        # The native registry resolves pin operations synchronously at submit;
        # use a distinct action id for each claim inside the shared envelope.
        acquire = mode == "acquire"
        for i in range(0, len(pins), 32):
            if rev != self.revision:
                return
            batch = [p for p in pins[i:i + 32] if not acquire or self.valid(p)]
            if not batch:
                continue
            msg = uuid.uuid4().hex
            actions = []
            for j, p in enumerate(batch):
                sid = p.wait.sid
                key = str(j)
                opts = dict(mode=mode, revision=1 if acquire else 2, claim_id=p.claim_id,
                            location={"tier": "host"})
                if acquire:
                    opts["priority"] = p.priority
                    self.emit("pin_intent", plan_id=p.plan_id, sid=sid, end_token=p.end,
                              mode=mode, claim_id=p.claim_id)
                self.emit("action_submit", sid=sid, kind="pin", end_token=p.end, details=opts,
                          message_id=f"{msg}.{key}", batch_message_id=msg, action_id=key)
                payload = dict(opts, target=self.e.target(sid, p.wait.ids[:p.end]))
                actions.append(dict(action_id=key, action_version="1.0", action_type="sglang.pin", payload=payload))
            env = dict(protocol_version="0.1", message_id=msg, actions=actions)
            response = await self.e.control("submit", envelope=env)
            results = {r["ref"]["action_id"]: r for r in response["results"]}
            if set(results) != {a["action_id"] for a in actions}:
                raise ValueError("Lost pin outcomes")
            for j, p in enumerate(batch):
                key, sid = str(j), p.wait.sid
                result = results[key]
                update = result["update"]
                if not update["quiescent"]:
                    raise RuntimeError("Unexpected asynchronous native pin")
                self.emit("action_end", sid=sid, kind="pin", message_id=f"{msg}.{key}",
                          batch_message_id=msg, action_id=key, update=update, public=result.get("public_result"))
                if update["status"] != "completed":
                    self.errors += 1
                elif acquire:
                    self.held[sid] = p
                    if not self.valid(p):
                        self.revision += 1
                else:
                    self.held.pop(sid, None)
            await self.e.engine.control("ack", message_id=msg)

    async def close_claims(self):
        if self.pin_task is not None or self.held:
            self.wanted.clear()
            await self.schedule_claims()
        if self.held:
            raise RuntimeError("Native protections not released")

    async def run(self):
        try:
            await super().run()
        finally:
            try:
                await self.close_claims()
            finally:
                await self.e.drain()


class ReadLane:
    """Allow one registry acknowledgement to overlap the next observation."""

    def __init__(self, controller, engine):
        self.controller = controller
        self.engine = engine
        self.starts: dict[str, int] = {}
        self.ack: asyncio.Task | None = None
        self.uncertain = False

    def __getattr__(self, name):
        return getattr(self.engine, name)

    def emit(self, event, **values):
        # Engine.action requests cancellation on timeout, but a cancellation
        # request alone does not establish that its transfer has stopped.
        if event == "control_timeout":
            self.uncertain = True
            self.controller.stop = True
        self.engine.emit(event, **values)

    async def drain(self):
        if self.ack is not None:
            ack, self.ack = self.ack, None
            await ack

    async def control(self, kind, **kwargs):
        if kind != "ack":
            return await self.engine.control(kind, **kwargs)
        # The original Engine.action issues ack only on a quiescent outcome.
        # Never overlap a second read with an unfinished transfer.
        await self.drain()
        self.ack = asyncio.create_task(self.engine.control(kind, **kwargs))

    async def action(self, kind, sid, ids):
        if self.uncertain:
            raise RuntimeError("Cannot submit another read without a terminal outcome")
        start = self.starts[sid]
        self.controller.emit("read_intent", sid=sid, plan_id=self.controller.plan_id,
                             start_page=start, count=len(ids) // self.page - start, end_token=len(ids))
        try:
            ok = await type(self.engine).action(self, kind, sid, ids)
        except Exception:
            self.uncertain = True
            self.controller.stop = True
            self.controller.emit("read_lane_closed", sid=sid)
            raise
        if ok:
            self.controller.changed.set()
        return ok
