"""One P1 snapshot for the eligible FULL reads and other known waiting prefixes."""
from time import monotonic_ns


def remember(state, mapping):
    # The first client allocation follows the actual P1 opening permutation.
    if not hasattr(state, "opening"):
        state.opening = list(mapping)
        state.deadlines = {}
    for sid, (_, due, _) in mapping.items():
        if state.deadlines.setdefault(sid, due) != due:
            raise ValueError("Changed deadline in a single-turn wave")


def snapshot(state, cache, chosen, now, lifetime, extent):
    """Read only the registered prefix and current owner state. Never look ahead to a prompt."""
    page = cache.page_size
    by_sid = {op.token_ids.cache_salt: op for op in chosen}
    pending = state.batch._pending(state.executor)
    sids, jobs, offsets, residual = [], [], [], []
    for sid, target in state.registered.items():
        op = by_sid.get(sid)
        if op is None and (sid in lifetime.retired or sid not in state.deadlines
                           or sid in state.in_service):
            continue
        spans = state.batch._coverage(state.executor, target, pending)
        gpu = extent(spans["gpu"]) // page if spans else 0
        covered = extent(spans["gpu"] + spans["host"]) // page if spans else 0
        due = max(0, state.deadlines.get(sid, 0) - now)
        if op is None:
            if spans is None:
                continue
            n = len(target.content.token_ids) // page - gpu
            hot = covered - gpu
            if not n or (not due and n == hot):
                continue  # P1 resumes a ready return immediately.
        else:
            if op.storage_hit_count % page or op.storage_start % page:
                raise ValueError("Unaligned executable read")
            start = op.storage_start // page
            if start and (not spans or covered < start):
                residual.append(op.id)
                hot = 0
            else:
                hot = max(0, start - gpu)
            gpu = start - hot
            n = hot + op.storage_hit_count // page
        if not 0 <= hot <= n:
            raise ValueError("Invalid pending prefix extent")
        jobs.append((n, hot, due, state.use))
        offsets.append(gpu)
        sids.append(sid)
    return sids, jobs, offsets, residual


def order(state, cache, operations, speculative):
    from sglang.srt.mem_cache import p3b_joint as joint
    from sglang.srt.mem_cache.p3b_demand import extent, sid, demand_ids
    from sglang.srt.mem_cache.p3b_global_plan import choose

    operations.sort(key=speculative)
    cc = cache.cache_controller
    for op in operations:
        op.p3b_epoch = 0
    if not hasattr(state, "opening") or not cc.prefetch_buffer.empty():
        return
    start_ns = monotonic_ns()
    _, life, targets = joint._state(cache)
    slots = []
    for i, op in enumerate(operations):
        info = cache.ongoing_prefetch.get(op.handle)
        if (sid(op) in state.registered and sid(op) not in life.retired and info is not None and
                info.operation is op and not op.is_terminated() and op.storage_hit_count > 0):
            slots.append(i)
    if not slots:
        return
    chosen = [operations[i] for i in slots]
    ready = [sid(op) for op in chosen]
    if len(set(ready)) != len(ready):
        state.emit("p3b_rank_skip", reason="repeated_session")
        return
    demand = [not speculative(op) for op in chosen]
    now = start_ns // 1000
    sids, jobs, offsets, residual = snapshot(state, cache, chosen, now, life, extent)
    page = cache.page_size
    free = int(cc.mem_pool_host.available_size()) // page
    pool = int(cc.mem_pool_host.size) // page
    cap = joint.demand_capacity(jobs, free, pool)
    indices = {s: i for i, s in enumerate(sids)}
    initial = state.opening if state.policy == "MDD-Base" else []
    selected, keep, full = choose(state.decide, state.policy, sids, jobs, cap, state.delta, ready, demand, initial)
    if state.policy == "Ours":
        for rank, j in enumerate(full):
            session = sids[j]
            if session in life.issued or session in life.retired:
                continue
            boundary = (offsets[j] + keep[j]) * page if keep[j] else 0
            targets[session] = boundary, state.deadlines.get(session, 0), len(state.registered) + rank
    state.epoch += 1
    state.waiting = {}
    for rank, j in enumerate(selected):
        op = chosen[j]
        operations[slots[rank]] = op
        op.p3b_epoch = state.epoch
        for rid in demand_ids(op):
            state.waiting[rid] = rank
    state.emit("p3b_rank", policy=state.policy, epoch=state.epoch, ids=[op.id for op in chosen],
               sids=ready, jobs=[jobs[indices[s]] for s in ready], capacity=cap, delta=state.delta,
               order=selected, free=free, pool=pool, keep=[keep[indices[s]] for s in ready],
               ordered_sids=[ready[j] for j in selected], residual_only=residual,
               global_plan=dict(sids=sids, jobs=jobs, keep=keep, order=full, demand=demand,
                                initial=initial, snapshot_us=now),
               elapsed_ns=monotonic_ns() - start_ns)
