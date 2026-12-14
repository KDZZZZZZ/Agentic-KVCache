"""Run the archived CacheWise rule on the shared HiCache single-wave controller."""
from types import SimpleNamespace

from p3b_scale import active
from gpu_paper import Adviser


class CacheWiseAdapter:
    """Keep the original JIT gate, per-suspension read state and latest-reuse victims."""

    def __init__(self, delta, batch):
        self.adviser = Adviser("CacheWise", delta)
        self.batch = batch
        self.due: dict[str, int] = {}
        self.inflight: tuple[str, int] | None = None

    def observe(self, sid, gpu, host, due, now, page, *, pages=None):
        # CacheWise only consumes the measured GPU-exclusive n and hot from
        # active.Controller. Preserve absolute deadlines even for overdue jobs.
        self.due[sid] = due

    def arrive(self, sid, now):
        self.due.pop(sid, None)
        self.adviser.remove(sid, now)
        if self.inflight and self.inflight[0] == sid:
            self.inflight = None

    def started(self, sid, now):
        if sid not in self.due or self.inflight is not None:
            raise ValueError("Unexpected CacheWise read")
        self.inflight = (sid, now)

    def done(self, sid, now):
        if not self.inflight or self.inflight[0] != sid:
            return
        _, start = self.inflight
        self.inflight = None
        key = self.adviser.index[sid]
        # The archived adviser admits subsequent chunks only after success.
        self.adviser.rule.read_started(key, start, self.due[sid])
        self.adviser.rule.read_done(key, now)

    def decide(self, sids, jobs, free, now):
        if (not jobs or len(set(sids)) != len(sids) or len(sids) != len(jobs) or free < 0
                or any(s not in self.due or max(0, self.due[s] - now) != j[2] for s, j in zip(sids, jobs))):
            raise ValueError("Invalid CacheWise snapshot")
        seen = [(SimpleNamespace(sid=s, due=self.due[s]), None, None) for s in sids]
        desired, read = self.adviser.advise(seen, jobs, free, now, self.batch)
        priority = [keep for keep, _ in desired]
        target = None
        dropped = []
        if read is not None:
            j, end = read
            target = [j, end - jobs[j][1]]
            if target[1] > free:
                # Planned victim tails, not proof that HiCache evicted them.
                dropped = [[i, job[1] - priority[i]] for i, job in enumerate(jobs) if job[1] > priority[i]]
        return dict(priority=priority, target=target, dropped=dropped, snapshot_us=now)


class CacheWiseController(active.Controller):
    def __init__(self, engine, policy, delta, batch, emit, extension=None):
        if policy != "CacheWise" or extension is not None:
            raise ValueError("Expected the built-in CacheWise policy")
        super().__init__(engine, policy, delta, batch, emit)
        self.triple = CacheWiseAdapter(delta, batch)

    async def tick(self):
        try:
            await super().tick()
        finally:
            # The shared lane calls done only for successful reads. Failures
            # remain subject to its usual retry budget and timeout handling.
            self.triple.inflight = None

    async def protect(self, w, end, priority):
        await super().protect(w, end, 10)

    def settled(self, seen, jobs, busy, projection, free):
        if busy or any(n != hot or not due for n, hot, due, _ in jobs):
            return None
        return (free, tuple(projection["priority"]), tuple((w.sid, w.due, g, host) for w, g, host in seen))


def verify_projections(client_events, delta, batch):
    """Replay all dynamic decisions in client-log order. Return the plan count."""
    adapter = CacheWiseAdapter(delta, batch)
    checked = 0
    target = None
    for event in client_events:
        kind = event["event"]
        if kind == "tool_wait":
            adapter.due[event["sid"]] = event["due_us"]
        elif kind == "plan":
            sids, jobs, projection = event["session_ids"], event["jobs"], event["projection"]
            now = projection["snapshot_us"]
            if (event["policy"] != "CacheWise" or now > event["at_us"]
                    or adapter.decide(sids, jobs, event["free"], now) != projection):
                raise ValueError("CacheWise projection drift")
            checked += 1
            read = projection["target"]
            target = sids[read[0]] if read else None
        elif kind == "action_submit" and event["kind"] == "pin":
            opts = event["details"]
            if opts["mode"] == "acquire" and opts.get("priority") != 10:
                raise ValueError("CacheWise protection priority drift")
        elif kind == "action_submit" and event["kind"] == "prefetch":
            if event["sid"] != target:
                raise ValueError("CacheWise read target drift")
            adapter.started(target, event["at_us"])
            target = None
        elif kind == "action_end" and event["kind"] == "prefetch":
            if not adapter.inflight or adapter.inflight[0] != event["sid"]:
                raise ValueError("CacheWise read completion drift")
            if event["update"]["status"] == "completed":
                adapter.done(event["sid"], event["at_us"])
            else:
                adapter.inflight = None
    if adapter.inflight or not checked:
        raise ValueError("Incomplete CacheWise replay")
    return checked
