"""Bounded native prefetch hints. HiCache still owns the single physical read lane."""
import asyncio
import uuid

from p3b_scale import backend
from gpu_replay import clock

LIMIT = 4  # Pinned CacheLimits.max_concurrent_storage_reads
TIMEOUT_US = 120_000_000
PENDING = {"received", "queued", "accepted", "running", "cancelling"}


def choose(controller, plan, seen, jobs, now, at):
    """Keep the planner's order among eligible hints with estimated room to finish."""
    selected: list[tuple[int, int, int]] = []
    skipped: list[int] = []
    first = None
    pages = 0
    for j in plan.order:
        w, device, _ = seen[j]
        n, hot, _, _ = jobs[j]
        if (controller.pending.get(w.sid) is not w or w.due <= at or hot == n
                or now + plan.delay[j] > at + 1000 or w.retry_at > at):
            continue
        count = min(n - hot, controller.batch or n)
        end = (device + hot + count) * controller.e.page
        if w.attempted == (end, device, hot) and w.tries >= 3:
            continue
        if any(seen[i][0].sid == w.sid for i, _, _ in selected):
            continue
        if first is None:
            first = (j, end, count)
        if at + (pages + count) * controller.delta > w.due:
            skipped.append(j)
            continue
        selected.append((j, end, count))
        pages += count
        if len(selected) == LIMIT:
            break
    if not selected and first is not None:
        selected.append(first)
        skipped.remove(first[0])
        return selected, skipped, True
    return selected, skipped, False


async def _cancel(engine, refs, done):
    # A cancellation request does not prove quiescence. Do not acknowledge
    # the envelope or resume dispatch after an ambiguous outcome.
    async def cancel(ref):
        await asyncio.wait_for(engine.request("/v1/kv/control", {"kind": "cancel", "ref": ref}), 2)

    await asyncio.gather(*(cancel(ref) for key, ref in refs.items() if key not in done),
                         return_exceptions=True)


async def _submit(controller, msg, actions, waits):
    engine = controller.e.engine
    envelope = dict(protocol_version="0.1", message_id=msg, actions=actions)
    refs: dict = {}
    done: set[str] = set()
    try:
        async with asyncio.timeout(TIMEOUT_US / 1e6):
            response = await engine.control("submit", envelope=envelope)
            while True:
                results = response["results"]
                by_key = {r["ref"]["action_id"]: r for r in results}
                if len(by_key) != len(results) or by_key.keys() != waits.keys():
                    raise ValueError("Missing or duplicate prefetch outcomes")
                for key, result in by_key.items():
                    ref, update = result["ref"], result["update"]
                    if (ref["message_id"] != msg or not ref["operation_id"]
                            or refs.setdefault(key, ref) != ref):
                        raise ValueError("Mismatched prefetch reference")
                    if key in done or not update["quiescent"] or update["status"] in PENDING:
                        continue
                    done.add(key)
                    w = waits[key]
                    controller.emit("action_end", sid=w.sid, kind="prefetch", message_id=f"{msg}.{key}",
                                    batch_message_id=msg, action_id=key, update=update,
                                    public=result.get("public_result"))
                    w.retry_at = clock() + 20_000
                    if update["status"] == "completed":
                        controller.changed.set()
                    else:
                        controller.errors += 1
                if len(done) == len(waits):
                    await engine.control("ack", message_id=msg)
                    return
                await asyncio.sleep(.005)
                response = await engine.control("query", message_id=msg)
    except (Exception, asyncio.CancelledError) as error:
        controller.e.uncertain = controller.stop = True
        event = "control_timeout" if isinstance(error, TimeoutError) else "read_lane_closed"
        controller.emit(event, kind="prefetch", message_id=msg, pending=sorted(waits.keys() - done))
        await _cancel(engine, refs, done)
        raise


async def prefetch_one(self, p, projection, seen, jobs, now):
    """Use in place of backend.Controller.prefetch_one in the instrumented tick."""
    if self.e.uncertain or getattr(self, "_prefetch_window_busy", False):
        raise RuntimeError("Cannot overlap prefetch windows or restart an uncertain read")
    self._prefetch_window_busy = True
    try:
        if projection is not None:
            return await backend.Controller.prefetch_one(self, p, projection, seen, jobs, now)
        at = clock()
        selected, skipped, fallback = choose(self, p, seen, jobs, now, at)
        if not selected:
            return
        msg = uuid.uuid4().hex
        actions, waits = [], {}
        self.emit("window_submit", batch_message_id=msg, plan_id=self.plan_id, size=len(selected),
                  skipped=len(skipped), skipped_indices=skipped, fallback=fallback, limit=LIMIT,
                  reason="estimated_late" if skipped or fallback else "", selected=[j for j, _, _ in selected],
                  page_us=self.delta, decision_us=at)
        for index, (j, end, count) in enumerate(selected):
            w, device, _ = seen[j]
            key = str(index)
            waits[key] = w
            hot = jobs[j][1]
            signature = (end, device, hot)
            if w.attempted != signature:
                w.attempted, w.tries = signature, 0
            w.tries += 1
            details = dict(source={"tier": "storage"}, destination={"tier": "host"},
                           allow_partial=False, timeout_ms=TIMEOUT_US // 1000)
            self.emit("read_intent", sid=w.sid, plan_id=self.plan_id, start_page=device + hot,
                      count=count, end_token=end)
            self.emit("action_submit", sid=w.sid, kind="prefetch", message_id=f"{msg}.{key}",
                      batch_message_id=msg, action_id=key, end_token=end, details=details)
            actions.append(dict(action_id=key, action_version="1.0", action_type="sglang.prefetch",
                                payload=dict(details, target=self.e.engine.target(w.sid, w.ids[:end]))))
        await _submit(self, msg, actions, waits)
    finally:
        self._prefetch_window_busy = False
