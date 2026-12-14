"""Opt-in bounded hints on the aligned engine. No change to the physical read lane."""
import asyncio
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
import uuid

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from p3b_scale.demand import aligned, install, process_io, resident, rust_runtime, window  # noqa: E402

LIMIT = window.LIMIT
OUTPUT = HERE.parent / "runs/flight"
OBSERVE = install.HOOK.with_name("p3b_flight_owner.py")
base_build = aligned.build
original_prefetch = window.prefetch_one
original_freeze = resident.scale.freeze
original_measure = resident.monitored


def install_hooks(root):
    shutil.copyfile(HERE / "flight_owner.py", root / OBSERVE)
    hook, owner, life = (root / path for path in (install.HOOK, aligned.OWNER, aligned.LIFETIME))
    install.replace(hook, "    state.in_service = set()", """    if not cache.prefetch_threshold == cache.cache_controller.prefetch_threshold == cache.page_size == 64:
        raise ValueError("Expected one-page storage lookup and transfer")
    state.in_service = set()""")
    install.replace(hook, "global_mode=True,", "global_mode=True, threshold=cache.prefetch_threshold,")
    install.replace(life, "        self.sequence = 0", "        self.salts = {}\n        self.sequence = 0")
    install.replace(life, "    lifetime.queued.add(sid)\n    if state.policy",
                    "    lifetime.salts[req.rid] = sid\n    lifetime.queued.add(sid)\n    if state.policy")
    install.replace(owner, "lifetime, extent):", "lifetime, extent, inactive):")
    install.replace(owner, "or sid in state.in_service):",
                    "or sid in state.in_service or sid in inactive or sid in lifetime.issued):")
    install.replace(owner, "    sids, jobs, offsets, residual = snapshot(state, cache, chosen, now, life, extent)",
                    """    from sglang.srt.mem_cache.p3b_flight_owner import observe
    inactive, leaves = observe(cache, life)
    credit = sum(row[2] for row in leaves)
    sids, jobs, offsets, residual = snapshot(state, cache, chosen, now, life, extent, inactive)""")
    install.replace(owner, "joint.demand_capacity(jobs, free, pool)", "joint.demand_capacity(jobs, free + credit, pool)")
    install.replace(owner, "free=free, pool=pool,", """free=free, pool=pool, retired_leaves=leaves, reclaimable=credit,
               inactive=sorted(inactive),""")


def build():
    base, planner = base_build()
    inputs = dict(parent=install.digest(base / install.META), driver=install.digest(Path(__file__)),
                  observation=install.digest(HERE / "flight_owner.py"))
    dest = base.with_name("agentic-kv-p3b-flight-" + resident.lab.digest(inputs)[:12])
    files = (aligned.OWNER, aligned.LIFETIME, install.HOOK, OBSERVE)
    manifest = json.loads((base / install.META).read_text())
    if not dest.exists():
        with TemporaryDirectory(dir=base.parent, prefix="flight-stage-") as work:
            root = Path(work) / "runtime"
            shutil.copytree(base, root, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            install_hooks(root)
            hashes = {str(p): install.digest(root / p) for p in files}
            data = dict(manifest, flight=dict(inputs=inputs, files=hashes))
            (root / install.META).write_text(json.dumps(data, indent=2) + "\n")
            root.rename(dest)
    saved = json.loads((dest / install.META).read_text())
    submit = saved.pop("flight")
    if (saved != manifest or submit["inputs"] != inputs or install.digest(dest / OBSERVE) != inputs["observation"]
            or submit["files"] != {str(p): install.digest(dest / p) for p in files}
            or install.digest(dest / rust_runtime.LIB) != manifest["rust"]["library"]):
        raise ValueError("Flight runtime drift")
    for src in (base / "python").rglob("*.py"):
        path = src.relative_to(base)
        if path not in files and install.digest(src) != install.digest(dest / path):
            raise ValueError(f"Flight source drift at {path}")
    return dest, planner


def design(key):
    data = process_io.design(key)
    if "--hicache-storage-backend-extra-config" in data["engine_args"]:
        raise ValueError("Unexpected existing storage override")
    data["engine_args"].extend(["--hicache-storage-backend-extra-config", '{"prefetch_threshold":64}'])
    data["flight_limit"] = LIMIT
    return data


class Controller(resident.Resident):
    """Keep a bounded set of independent receipts, each with a single owner."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.flights: dict[str, asyncio.Task] = {}

    async def collect(self, drain=False):
        tasks = [self.flights.pop(sid) for sid, task in list(self.flights.items()) if drain or task.done()]
        if tasks:
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for result in results:
                if isinstance(result, BaseException):
                    raise result

    async def run(self):
        try:
            await super().run()
        finally:
            await self.collect(drain=True)

    async def tick(self):
        await self.collect()
        if not self.e.uncertain and len(self.flights) < LIMIT:
            await super().tick()


def permutation(ctl, plan, seen):
    if ctl.name != "MDD-Base":
        return list(plan.order)
    if not hasattr(ctl, "opening_rank"):
        ctl.opening_rank = {seen[j][0].sid: rank for rank, j in enumerate(plan.order)}
    ranks = ctl.opening_rank
    return sorted(range(len(seen)), key=lambda j: ranks.get(seen[j][0].sid, len(ranks)))


async def submit(ctl, plan, projection, seen, jobs, now):
    if projection is not None:
        return await original_prefetch(ctl, plan, projection, seen, jobs, now)
    if ctl.e.uncertain:
        raise RuntimeError("Read outcome is uncertain")
    order = permutation(ctl, plan, seen)
    slot = 0
    for j in order:
        if len(ctl.flights) == LIMIT:
            break
        w, gpu, _ = seen[j]
        n, hot, _, _ = jobs[j]
        at = window.clock()
        if (w.sid in ctl.flights or ctl.pending.get(w.sid) is not w or w.due <= at or n == hot
                or now + plan.delay[j] > at or w.retry_at > at):
            continue
        count = min(n - hot, ctl.batch or n)
        end = (gpu + hot + count) * ctl.e.page
        signature = (end, gpu, hot)
        if w.attempted != signature:
            w.attempted, w.tries = signature, 0
        if w.tries >= 3:
            continue
        details = dict(source={"tier": "storage"}, destination={"tier": "host"},
                       allow_partial=False, timeout_ms=window.TIMEOUT_US // 1000)
        target = ctl.e.engine.target(w.sid, w.ids[:end])
        action = dict(action_id="0", action_version="1.0", action_type="sglang.prefetch",
                      payload=dict(details, target=target))
        msg = uuid.uuid4().hex
        at = window.clock()
        if at >= w.due:
            continue
        late = at + count * ctl.delta > w.due
        ctl.emit("window_submit", batch_message_id=msg, plan_id=ctl.plan_id, size=1,
                 skipped=0, skipped_indices=[], fallback=late, limit=LIMIT, slot=slot, full_order=order,
                 reason="estimated_late" if late else "", selected=[j], page_us=ctl.delta, decision_us=at)
        ctl.emit("read_intent", sid=w.sid, plan_id=ctl.plan_id, start_page=gpu + hot, count=count, end_token=end)
        ctl.emit("action_submit", sid=w.sid, kind="prefetch", message_id=msg + ".0",
                 batch_message_id=msg, action_id="0", end_token=end, details=details)
        w.tries += 1
        slot += 1
        task = asyncio.create_task(window._submit(ctl, msg, [action], {"0": w}))
        ctl.flights[w.sid] = task
        task.add_done_callback(lambda _: ctl.changed.set())


def freeze(path, data):
    original_freeze(OUTPUT / path.parent.name / path.name, data)


def measure(row, opts, *args):
    opts.output = OUTPUT
    original_measure(row, opts, *args)


def main():
    if "--rust" not in sys.argv:
        sys.argv.insert(1, "--rust")
    with (patch.object(process_io.suite, "attempt", process_io.observe),
          patch.object(resident.extend, "reference", design), patch.object(rust_runtime, "build", build),
          patch.object(resident, "Resident", Controller), patch.object(window, "prefetch_one", submit),
          patch.object(resident.scale, "freeze", freeze), patch.object(resident, "monitored", measure)):
        resident.main()


if __name__ == "__main__":
    main()
