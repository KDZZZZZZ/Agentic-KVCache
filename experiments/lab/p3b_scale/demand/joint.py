"""Carry owner retention through demand issue and retire it on first admission."""
from pathlib import Path

BASE = Path("/var/tmp/agentic-kv-p3b-resident-eec88f1b9750")
BASE_HASH = "fa6593bd116d4fd7254280b646da3cb2d3630e7dd858cd4add26bec75171c208"


class Lifetime:
    """One private wave. Within each tier a smaller rank is served earlier.

    Issued transfers precede competing demand reads, which precede pre-return
    plans. Boundaries are eviction preferences, never physical reservations.
    """

    def __init__(self):
        self.retired: set = set()
        self.queued: set = set()
        self.issued: dict = {}
        self.sequence = 0


def _state(cache):
    state = cache._p3b_demand
    if not hasattr(state, "_lifetime"):
        state._lifetime = Lifetime()
        cache.tree_core._p3b_targets = {}
    return state, state._lifetime, cache.tree_core._p3b_targets


def commit_targets(cache, mapping, now):
    """Reconcile a validated client plan with newer owner-side decisions."""
    state, lifetime, old = _state(cache)
    # A client plan may arrive after its request has already reached the
    # owner. Neither a replacement plan nor its missing rows supersede that
    # demand decision. A retired salt must never be restored by a late RPC.
    keep = {s: item for s, item in old.items()
            if s in lifetime.issued or s in lifetime.queued or item[1] <= now}
    carried = len(keep)
    base = 2 * len(state.registered)
    for sid, (tokens, due, rank) in mapping.items():
        if sid not in keep and sid not in lifetime.retired:
            keep[sid] = (tokens, due, base + rank if state.policy == "Ours" else 0)
    cache.tree_core._p3b_targets = keep
    return carried


def enqueue(cache, req):
    state, lifetime, targets = _state(cache)
    sid = req.cache_salt
    if sid not in state.registered or sid in lifetime.retired:
        return
    lifetime.queued.add(sid)
    if state.policy == "Ours":
        # A very fast return can precede the first owner publication.
        targets.setdefault(sid, (0, 0, 2 * len(state.registered) - 1))


def retire(cache, req):
    state, lifetime, targets = _state(cache)
    sid = req.cache_salt
    if sid not in state.registered or sid in lifetime.retired:
        return
    lifetime.retired.add(sid)
    lifetime.queued.discard(sid)
    lifetime.issued.pop(sid, None)
    last = targets.pop(sid, None)
    state.emit("p3b_retire", rid=req.rid, sid=sid, had_target=last is not None,
               remaining=len(targets), issued_pending=len(lifetime.issued))


def issued(cache, sid, op):
    state, lifetime, targets = _state(cache)
    if state.policy != "Ours" or sid not in state.registered or sid in lifetime.retired:
        return
    if sid not in lifetime.issued:
        lifetime.issued[sid] = lifetime.sequence
        lifetime.sequence += 1
    keep, due, _ = targets.get(sid, (0, 0, 0))
    # Protect only the submitted (possibly shortened) extent. This does not
    # assert residency. The native tree still decides which pages exist.
    end = op.storage_start + op.storage_hit_count
    targets[sid] = max(keep, end), due, lifetime.issued[sid]


def ranked(cache, chosen, sids, jobs, order, keep):
    state, lifetime, targets = _state(cache)
    if state.policy != "Ours":
        return
    if len(keep) != len(jobs) or any(not 0 <= k <= j[1] for k, j in zip(keep, jobs)):
        raise ValueError("Invalid demand retention")
    page = cache.page_size
    for rank, i in enumerate(order):
        sid = sids[i]
        if sid in lifetime.issued or sid in lifetime.retired:
            continue
        lifetime.queued.add(sid)
        # P1 excludes GPU pages. A positive keep is relative to that offset.
        start = chosen[i].storage_start - jobs[i][1] * page
        if start < 0:
            raise ValueError("Negative device extent")
        due = targets.get(sid, (0, 0, 0))[1]
        targets[sid] = (start + keep[i] * page if keep[i] else 0, due, len(state.registered) + rank)


def demand_capacity(jobs, free, pool):
    visible = sum(j[1] for j in jobs) + free
    largest = max(j[0] for j in jobs)
    if free < 0 or visible > pool or largest > pool:
        raise ValueError("Impossible demand pool projection")
    return max(largest, visible)


def build():
    """Install the joint hook on a checked copy, leaving all prior arms intact."""
    from hashlib import sha256
    import json
    import shutil
    from tempfile import TemporaryDirectory
    from p3b_scale.demand import install, owner

    base = owner.build()
    if base != BASE or install.digest(base / install.META) != BASE_HASH:
        raise ValueError("Joint base drift")
    inputs = dict(base=BASE_HASH, joint=install.digest(Path(__file__)))
    stamp = sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:12]
    dest = base.with_name("agentic-kv-p3b-joint-" + stamp)
    manifest = json.loads((base / install.META).read_text())
    hook = install.HOOK.with_name("p3b_joint.py")
    own = install.QUERY.with_name("p3b_owner.py")
    physical = install.HOOK.with_name("p3b_physical.py")
    files = [hook, own, physical, install.SCHED, install.HOOK]
    if not dest.exists():
        with TemporaryDirectory(dir=base.parent, prefix="p3b-joint-stage-") as work:
            root = Path(work) / "runtime"
            shutil.copytree(base, root, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            shutil.copyfile(__file__, root / hook)
            _patch(root, install, own, physical)
            data = dict(manifest, joint=dict(inputs=inputs, files={str(f): install.digest(root / f) for f in files}))
            (root / install.META).write_text(json.dumps(data, indent=2) + "\n")
            root.rename(dest)
    saved = json.loads((dest / install.META).read_text())
    own_data = saved.pop("joint")
    if (saved != manifest or own_data["inputs"] != inputs or set(own_data["files"]) != set(map(str, files))
            or own_data["files"][str(hook)] != inputs["joint"]):
        raise ValueError("Joint manifest drift")
    expected = {**manifest["physical"]["files"], str(install.QUERY): manifest["owner"]["query"], **own_data["files"]}
    if any(install.digest(dest / f) != sha for f, sha in expected.items()):
        raise ValueError("Joint runtime drift")
    return dest


def _patch(root, install, own, physical):
    replace = install.replace
    replace(root / own, "    core._p3b_targets, core._p3b_version = live, plan_id", """    from sglang.srt.mem_cache.p3b_joint import commit_targets
    carried = commit_targets(cache, mapping, now)
    core._p3b_version = plan_id""")
    replace(root / own, "    state.emit(\"p3b_allocation\", **result)", """    result.update(targets=len(core._p3b_targets), carried=carried)
    state.emit("p3b_allocation", **result)""")
    replace(root / physical, """    targets = {sid: info for sid, info in getattr(tree, "_p3b_targets", {}).items()
               if info[1] > start_ns // 1000}""", """    targets = getattr(tree, "_p3b_targets", {})""")
    path = root / install.HOOK
    replace(path, "        cap = int(cc.mem_pool_host.size) // page", """        from sglang.srt.mem_cache import p3b_joint as joint
        pool = int(cc.mem_pool_host.size) // page
        free = int(cc.mem_pool_host.available_size()) // page""")
    replace(path, """        if sum(j[1] for j in jobs) > cap or max(j[0] for j in jobs) > cap:
            raise ValueError("Impossible host projection")""", """        cap = joint.demand_capacity(jobs, free, pool)
        keep = [0] * len(jobs)""")
    replace(path, "            order = list(self.decide(self.policy, jobs, cap, self.delta).order)", """            decision = self.decide(self.policy, jobs, cap, self.delta)
            order = list(decision.order)
            keep = list(decision.keep)""")
    replace(path, "        self.epoch += 1", """        joint.ranked(cache, chosen, sids, jobs, order, keep)
        self.epoch += 1""")
    replace(path, "                  sids=sids, jobs=jobs, capacity=cap, delta=self.delta, order=order,", """                  sids=sids, jobs=jobs, capacity=cap, delta=self.delta, order=order,
                  free=free, pool=pool, keep=keep, ordered_sids=[sids[i] for i in order],""")
    replace(path, "        ids = demand_ids(op)", """        from sglang.srt.mem_cache.p3b_joint import issued
        issued(cache, sid(op), op)
        ids = demand_ids(op)""")
    path = root / install.SCHED
    anchor = "            req._p3b_gate_ready = None"
    replace(path, anchor, anchor + """
            if getattr(self.tree_cache, "_p3b_demand", None) is not None:
                from sglang.srt.mem_cache.p3b_joint import enqueue
                enqueue(self.tree_cache, req)""")
    anchor = """                admit_ns=round(_p3b_req.time_stats.last_forward_entry_time * 1e9),
            )"""
    replace(path, anchor, anchor + """
            if getattr(self.tree_cache, "_p3b_demand", None) is not None:
                from sglang.srt.mem_cache.p3b_joint import retire
                retire(self.tree_cache, _p3b_req)""")
