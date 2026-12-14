"""Use the unsubmitted tail of an acknowledged plan when a hint slot opens."""
import asyncio
from pathlib import Path
import sys
from unittest.mock import patch
import uuid

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from p3b_scale.demand import flight, window  # noqa: E402

base_design = flight.design
base_submit = flight.submit


def design(key):
    data = base_design(key)
    data["refill"] = flight.install.digest(Path(__file__))
    return data


async def submit(ctl, plan, projection, seen, jobs, now):
    """Never revisit an index. A fresh native lookup validates every prefix.

    Use the prior observation only to nominate a hint. The owner still
    reobserves coverage, ranks all executable reads and allocates on issue.
    A new observation is necessary for any retry or residency change.
    """
    if projection is not None:
        return await base_submit(ctl, plan, projection, seen, jobs, now)
    order = flight.permutation(ctl, plan, seen)
    slot = 0
    for j in order:
        w, gpu, _ = seen[j]
        n, hot, _, _ = jobs[j]
        if n == hot or w.sid in ctl.flights:
            continue
        if len(ctl.flights) == flight.LIMIT:
            await asyncio.wait(ctl.flights.values(), return_when=asyncio.FIRST_COMPLETED)
            await ctl.collect()
        if ctl.e.uncertain:
            raise RuntimeError("Unsettled prefetch")
        if ctl.stop:
            return
        at = window.clock()
        if (ctl.pending.get(w.sid) is not w or at >= w.due or now + plan.delay[j] > at
                or w.retry_at > at):
            continue
        count = min(n - hot, ctl.batch or n)
        end = (gpu + hot + count) * ctl.e.page
        signature = (end, gpu, hot)
        if w.attempted != signature:
            w.attempted, w.tries = signature, 0
        if w.tries >= 3:
            continue
        msg = uuid.uuid4().hex
        details = dict(source={"tier": "storage"}, destination={"tier": "host"},
                       allow_partial=False, timeout_ms=window.TIMEOUT_US // 1000)
        target = ctl.e.engine.target(w.sid, w.ids[:end])
        action = dict(action_id="0", action_version="1.0", action_type="sglang.prefetch",
                      payload=dict(details, target=target))
        at = window.clock()
        if at >= w.due:
            continue
        late = at + count * ctl.delta > w.due
        ctl.emit("window_submit", batch_message_id=msg, plan_id=ctl.plan_id, size=1, limit=flight.LIMIT,
                 slot=slot, full_order=order, skipped=0, skipped_indices=[], fallback=late,
                 reason="estimated_late" if late else "", selected=[j], page_us=ctl.delta, decision_us=at)
        ctl.emit("read_intent", sid=w.sid, plan_id=ctl.plan_id, start_page=gpu + hot, count=count, end_token=end)
        ctl.emit("action_submit", sid=w.sid, kind="prefetch", message_id=msg + ".0",
                 batch_message_id=msg, action_id="0", end_token=end, details=details)
        w.tries += 1
        slot += 1
        task = asyncio.create_task(window._submit(ctl, msg, [action], {"0": w}))
        ctl.flights[w.sid] = task
        task.add_done_callback(lambda _: ctl.changed.set())


def main():
    with patch.object(flight, "design", design), patch.object(flight, "submit", submit):
        flight.main()


if __name__ == "__main__":
    main()
