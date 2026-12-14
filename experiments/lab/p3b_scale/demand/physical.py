"""Single-owner FULL write-through eviction, activated only after P3b warmup."""
import heapq
from pathlib import Path
from time import monotonic_ns

BASE = Path("/var/tmp/agentic-kv-p3b-demand-390a7352ce14")
META_SHA = "621e8b453c57f10fa2141e2d5f049aa941f30db62d86787e8d411b044cf878e8"


def _eligible(tree, node, ct):
    """Physical preconditions, also for ancestors of tentatively removed leaves."""
    if node is tree.root_node or not node.evicted or not node.backuped:
        return False
    data = node.component_data[ct]
    return (not data.host_lock_ref and not data.lock_ref and data.value is None
            and node.write_through_pending_id is None and node.load_back_pending_id is None
            and not node.write_back_queued and len(data.host_value) == len(node.key))


def _offset(tree, node):
    tokens = 0
    parent = node.parent
    while parent is not tree.root_node:
        tokens += len(parent.key)
        parent = parent.parent
    return tokens


def _plan(tree, ct, count, priorities, strict, targets, rank):
    """Dry-run leaf removals. Only scheduled children can expose an ancestor."""
    page = tree.page_size
    component = tree.components_by_type[ct]
    component._ensure_eviction_strategy()
    heap: list = []
    removed: dict = {}
    victims: dict = {}

    def level_at(node, end):
        target = targets.get(node.key.cache_salt)
        if target is not None:
            keep, _, other = target
            # A planned predecessor may already have fetched its missing
            # tail. Don't discard that progress for a later speculation.
            if rank is not None and other < rank:
                return (2, -other)
            if _offset(tree, node) + end <= keep:
                return (1, -other)
            return (0, 0)
        if priorities:
            values = node.component_data[ct].host_value
            level = priorities.get(int(values[end - page]))
            if level is not None:
                return (1, level)
        return (0, 0)

    def push(node, end):
        if not _eligible(tree, node, ct) or end < page or end % page:
            return
        level = level_at(node, end)
        if strict and level[0]:
            return
        key = (*level, component.session_ref_eviction_strategy(node), node.id)
        heapq.heappush(heap, (key, node, end))

    for node in tree.evictable_host_leaves:
        if tree._is_host_leaf(node):
            push(node, len(node.key))
    while heap and count:
        key, node, end = heapq.heappop(heap)
        start = end - page
        # An accepted claim splits the node at its endpoint. Also handle
        # mixed priority ranges defensively without crossing a retained page.
        while start and end - start < count:
            if (priorities or targets) and level_at(node, start) != key[:2]:
                break
            start -= page
        take = end - start
        prev, kept, earlier = victims.get(node, (0, 0, 0))
        victims[node] = (prev + take, kept + (take if key[0] else 0), earlier + (take if key[0] == 2 else 0))
        count -= take
        if start:
            if count:
                push(node, start)
        else:
            parent = node.parent
            removed[parent] = removed.get(parent, 0) + 1
            if count and parent is not tree.root_node and removed[parent] == len(parent.children):
                push(parent, len(parent.key))
    return victims, count


def _release(cache, ct, node, take):
    tree = cache.tree_core
    if node not in tree.evictable_host_leaves or not tree._is_host_leaf(node) or not _eligible(tree, node, ct):
        raise RuntimeError("Planned FULL leaf no longer evictable")
    cut = len(node.key) - take
    if cut < 0 or cut % tree.page_size or take <= 0:
        raise ValueError("Invalid FULL tail cut")
    if cut:
        _, action = tree._split_node(node.key, node, cut)
        if action is not None:
            cache._apply_cache_action(action)
    # The original node is the suffix. The new parent retains the prefix.
    if not tree._is_host_leaf(node) or len(node.key) != take:
        raise RuntimeError("Invalid split suffix")
    result = tree.evict_host_leaf(node.id)
    cache._apply_eviction_result(result)
    if result.tracker.get(ct, 0) != take:
        raise RuntimeError("Unexpected FULL release")
    return bool(cut)


def evict(cache, ct, num_tokens):
    """All quantities entering this hook are tokens. The audit uses whole pages."""
    start_ns = monotonic_ns()
    state, tree = cache._p3b_demand, cache.tree_core
    if (tree.component_types != (ct,) or tree.is_write_back or cache.tp_world_size != 1
            or cache.host_memory_mode != "cache"):
        raise RuntimeError("Physical dispatch requires single-owner FULL write-through")
    page = tree.page_size
    pool = cache.cache_controller.mem_pool_host
    before = int(pool.available_size())
    op = getattr(cache, "_p3b_allocating", None)
    kind = "other"
    request = num_tokens
    needed = num_tokens
    if op is not None:
        demands = getattr(op, "native_demands", None)
        kind = "prefetch" if demands is not None and not demands else "demand"
        request = op.storage_hit_count
        # Ordinary reads pass the full hit. Joined requests and hints already
        # pass the shortfall. Backups outside this context pass a deficit.
        needed = min(num_tokens, max(0, request - before))
    if min(needed, request) < 0 or needed % page or request % page or before % page:
        raise ValueError("Unaligned FULL eviction")
    priorities = tree.control_state.host_priorities if tree.control_state else {}
    targets = {sid: info for sid, info in getattr(tree, "_p3b_targets", {}).items()
               if info[1] > start_ns // 1000}
    source = getattr(getattr(op, "token_ids", None), "cache_salt", None)
    rank = targets[source][2] if state.policy == "Ours" and source in targets else None
    strict = state.policy == "Ours" and kind == "prefetch" and bool(priorities or targets)
    plan, missing = _plan(tree, ct, needed, priorities, strict, targets, rank)
    denied = bool(strict and missing)
    if denied:
        plan.clear()
        op._p3b_keep_blocked = True
    freed = protected = cuts = predecessors = 0
    victims = []
    for node, (take, claimed, earlier) in plan.items():
        end = _offset(tree, node) + len(node.key)
        sid = node.key.cache_salt
        cuts += _release(cache, ct, node, take)
        freed += take
        protected += claimed
        predecessors += earlier
        victims.append(dict(sid=sid, start_token=end - take, end_token=end, protected_pages=claimed // page,
                            predecessor_pages=earlier // page))
    after = int(pool.available_size())
    if after - before != freed or freed > needed or (strict and protected):
        raise RuntimeError("Physical FULL ledger mismatch")
    state.emit("p3b_host_evict", policy=state.policy, kind=kind, op_id=getattr(op, "id", None),
               sid=source, rank=rank, active_targets=len(targets), predecessor_pages=predecessors // page,
               requested_pages=request // page, shortfall_pages=needed // page,
               free_before=before // page, free_after=after // page, freed_pages=freed // page,
               protected_pages=protected // page, cuts=cuts, denied=denied, strict=strict,
               fallback=bool(protected and kind == "demand"), victims=victims,
               elapsed_ns=monotonic_ns() - start_ns)
    return freed


def build():
    """Copy the immutable demand runtime, then verify both inputs and output."""
    from hashlib import sha256
    import json
    import shutil
    from tempfile import TemporaryDirectory
    from p3b_scale.demand.install import META, RADIX, READS, digest, replace

    if digest(BASE / META) != META_SHA:
        raise ValueError("Physical base runtime drift")
    manifest = json.loads((BASE / META).read_text())
    pinned = dict(manifest["demand"]["files"])
    for name, sha in {
        "unified_cache/unified_tree_core.py": "15db04b460bb2bc1ac184f52b8cfea67a9ccf78321a93ddcff5cb853279df278",
        "unified_cache/components/full.py": "5d3a4c978a39f245ff52f35251c0214d42d09e209d7a87edb489dca4d7df115b",
        "unified_cache/control_protection.py": "ed28f84fcf5a341984d7925381a2fd19faf8602678c25d4d73ddd7fead226998",
        "hybrid_cache/hybrid_cache_controller.py": "d8b04dcaadec77131083429615ca2e82062321dbe82ab6253f25609b829cd7c5",
    }.items():
        pinned[str(RADIX.parent / name)] = sha
    if any(digest(BASE / rel) != sha for rel, sha in pinned.items()):
        raise ValueError("Physical base file drift")
    hook = RADIX.parent / "p3b_physical.py"
    inputs = {"base": META_SHA, "physical.py": digest(Path(__file__))}
    stamp = sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:12]
    dest = BASE.with_name("agentic-kv-p3b-physical-" + stamp)
    if not dest.exists():
        with TemporaryDirectory(dir=BASE.parent, prefix="p3b-host-stage-") as work:
            root = Path(work) / "runtime"
            shutil.copytree(BASE, root, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            shutil.copyfile(__file__, root / hook)
            anchor = "        result = self.tree_core.drive_host_eviction(component_type, num_tokens)"
            replace(root / RADIX, anchor, """        if component_type == BASE_COMPONENT_TYPE and getattr(self, "_p3b_demand", None) is not None:
            from sglang.srt.mem_cache.p3b_physical import evict
            return evict(self, component_type, num_tokens)
""" + anchor)
            anchor = """            allocation = storage_reads.allocate_read_hit(
                self, operation, info, hit_tokens
            )"""
            replace(root / RADIX, anchor, """            previous = getattr(self, "_p3b_allocating", None)
            self._p3b_allocating = operation
            try:
                allocation = storage_reads.allocate_read_hit(self, operation, info, hit_tokens)
            finally:
                self._p3b_allocating = previous""")
            anchor = "            self.cache.evict_host(shortfall)"
            replace(root / READS, anchor, anchor + """
            if getattr(job.operation, "_p3b_keep_blocked", False):
                self._release_query_anchor(job)
                job.failure_status = Status.DEFERRED
                job.failure = ("whole_scope_capacity", "Reserved FULL prefixes prevent speculative allocation")
                return None, needed""")
            output = {**pinned, str(hook): inputs["physical.py"]}
            for rel in (RADIX, READS):
                output[str(rel)] = digest(root / rel)
            manifest["physical"] = dict(inputs=inputs, files=output)
            (root / META).write_text(json.dumps(manifest, indent=2) + "\n")
            root.rename(dest)
    saved = json.loads((dest / META).read_text())
    physical = saved.pop("physical")
    manifest.pop("physical", None)
    if (saved != manifest or physical["inputs"] != inputs or set(physical["files"]) != set(pinned) | {str(hook)}
            or physical["files"][str(hook)] != inputs["physical.py"]
            or any(digest(dest / rel) != sha for rel, sha in physical["files"].items())):
        raise ValueError("Physical runtime drift")
    return dest
