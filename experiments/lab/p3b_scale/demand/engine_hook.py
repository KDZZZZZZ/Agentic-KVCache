"""Owner-thread selection among uncommitted, storage-confirmed HiCache reads."""
import os
from pathlib import Path
import sys
from time import monotonic_ns


def activate(cache, executor):
    """Registration follows warmup and precedes the common wave clock."""
    if (state := getattr(cache, "_p3b_demand", None)) is not None:
        state.register(executor)
        return
    from sglang.srt.mem_cache.experiment_io import event
    from sglang.srt.mem_cache.unified_cache.control_storage_reads import can_defer_read_staging
    from sglang.srt.managers.kv_control import p3b_batch

    if not can_defer_read_staging(cache, cache.cache_controller):
        raise RuntimeError("Need single-owner FULL cache with deferred staging")
    # Use byte-identical pinned files in the isolated runtime. Resolve imports
    # before timing so the first request does not pay Python/WSL import cost.
    root = Path(__file__).resolve().parent / "p3b_cpu"
    sys.path.insert(0, str(root))
    import policies
    import scheduling_variants
    import page
    import prefix_solver
    import paper_policies
    for module in (policies, scheduling_variants, page, prefix_solver, paper_policies):
        if Path(module.__file__).resolve().parent != root:
            raise RuntimeError("Unexpected planner module " + module.__name__)
    state = Dispatch(os.environ["KV_P3B_POLICY"], int(os.environ["KV_P3B_PAGE_US"]),
                     int(os.environ["KV_P3B_USE_US"]), policies.decide, event, executor, p3b_batch)
    cache._p3b_demand = state
    event("p3b_dispatch_ready", policy=state.policy)


def sid(op):
    return getattr(op.token_ids, "cache_salt", None)


def demand_ids(op):
    joined = getattr(op, "native_demands", None)
    return [op.request_id] if joined is None else sorted(h.rid for h in joined)


def extent(spans):
    end = 0
    for left, right in sorted(spans):
        if left > end:
            break
        end = max(end, right)
    return end


class Dispatch:
    def __init__(self, policy, delta, use, decide, emit, executor, batch):
        if policy not in ("A", "TripleKV-Oracle", "MDD-Base", "Ours") or delta <= 0 or use <= 0:
            raise ValueError("Unsupported demand policy or timing")
        self.policy, self.delta, self.use = policy, delta, use
        self.decide, self.emit = decide, emit
        self.executor, self.batch = executor, batch
        self.epoch = 0
        self.issued: dict[str, int] = {}
        self.waiting: dict[str, int] = {}
        self.register(executor)

    def register(self, executor):
        # Control targets use the original salt. RadixKey carries the model-
        # namespaced salt. Refresh after every chunk, outside the timed wave.
        if executor is not self.executor:
            raise RuntimeError("Demand owner changed")
        transform = getattr(executor, "cache_salt_transform", None)
        targets = executor._p3b_prefixes[1]
        self.registered = {(transform(k) if transform else k): v for k, v in targets.items()}
        if len(self.registered) != len(targets):
            raise ValueError("Ambiguous cache salt")

    def order(self, cache, operations, speculative):
        # The native stable class rule applies to every policy. A hint that
        # acquired a real consumer is demand. Pure hints cannot jump the line.
        operations.sort(key=speculative)
        cc = cache.cache_controller
        registered = self.registered
        indices = []
        for i, op in enumerate(operations):
            op.p3b_epoch = 0
            info = cache.ongoing_prefetch.get(op.handle)
            if (not speculative(op) and sid(op) in registered and info is not None
                    and info.operation is op and not op.is_terminated() and op.storage_hit_count > 0):
                indices.append(i)
        # A committed successor owns the next slot. Do not move it or block
        # native cancellation, retry or parking when there is no read budget.
        if len(indices) < 2 or not cc.prefetch_buffer.empty():
            return
        start_ns = monotonic_ns()
        chosen = [operations[i] for i in indices]
        sids = [sid(op) for op in chosen]
        if len(set(sids)) != len(chosen):
            self.emit("p3b_rank_skip", reason="repeated_session")
            return
        page = cache.page_size
        cap = int(cc.mem_pool_host.size) // page
        pending = self.batch._pending(self.executor) if any(op.storage_start for op in chosen) else set()
        jobs, residual_only = [], []
        for op, session in zip(chosen, sids):
            if op.storage_hit_count % page or op.storage_start % page:
                raise ValueError("Unaligned storage read")
            hot = 0
            if op.storage_start:
                spans = self.batch._coverage(self.executor, registered[session], pending)
                if spans is not None and extent(spans["gpu"] + spans["host"]) >= op.storage_start:
                    hot = max(0, op.storage_start - extent(spans["gpu"])) // page
                else:
                    # Do not present stale residency as available. This pass
                    # ranks only the exact residual I/O for that operation.
                    residual_only.append(op.id)
            jobs.append((hot + op.storage_hit_count // page, hot, 0, self.use))
        if sum(j[1] for j in jobs) > cap or max(j[0] for j in jobs) > cap:
            raise ValueError("Impossible host projection")
        order = list(range(len(jobs)))
        if self.policy in ("Ours", "MDD-Base"):
            order = list(self.decide(self.policy, jobs, cap, self.delta).order)
            if sorted(order) != list(range(len(jobs))):
                raise ValueError("Invalid demand permutation")
        self.epoch += 1
        self.waiting = {}
        for rank, j in enumerate(order):
            op = chosen[j]
            operations[indices[rank]] = op
            op.p3b_epoch = self.epoch
            for rid in demand_ids(op):
                self.waiting[rid] = rank
        self.emit("p3b_rank", policy=self.policy, epoch=self.epoch, ids=[op.id for op in chosen],
                  sids=sids, jobs=jobs, capacity=cap, delta=self.delta, order=order,
                  residual_only=residual_only, elapsed_ns=monotonic_ns() - start_ns)

    def issue(self, cache, op):
        ids = demand_ids(op)
        for rid in ids:
            self.issued.setdefault(rid, len(self.issued))
            self.waiting.pop(rid, None)
        self.emit("p3b_issue", op_id=op.id, rid=op.request_id, sid=sid(op),
                  speculative=not ids, demand_rids=ids, epoch=getattr(op, "p3b_epoch", 0),
                  pages=op.storage_hit_count // cache.page_size)

    def admit(self, queue):
        # Keep hits, unknown requests and all non-competing slots fixed.
        # Native gate checks still decide which entries can actually run.
        if self.policy not in ("MDD-Base", "Ours") or len(queue) < 2:
            return
        items = list(queue)
        slots = [i for i, r in enumerate(items) if r.rid in self.issued or r.rid in self.waiting]
        if len(slots) < 2:
            return

        def key(req):
            if req.rid in self.issued:
                return (0, self.issued[req.rid])
            return (1, self.waiting[req.rid])

        original = [items[i] for i in slots]
        ranked = sorted(original, key=key)
        if all(a is b for a, b in zip(original, ranked)):
            return
        for i, req in zip(slots, ranked):
            items[i] = req
        queue.reorder(items)
        self.emit("p3b_admission_order", policy=self.policy,
                  before=[r.rid for r in original], after=[r.rid for r in ranked])
