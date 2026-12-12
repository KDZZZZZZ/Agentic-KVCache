"""Read-only HiCache telemetry for the single-rank, write-through calibration run."""
import os
import time

from sglang.srt.mem_cache.experiment_io import event
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.components import BASE_COMPONENT_TYPE as FULL


ENABLED = os.environ.get("KV_P3B_L2_TRACE") == "1"
_matched = {}
_active = {}
_seen = set()
_poll_ns = 0
_row_mode = os.environ.get('KV_P3B_CHECK_ROWS','off')
_last_rows = None


def bind(cache, req):
    if not ENABLED or req.rid in _seen:
        return
    _seen.add(req.rid)
    tree = cache.tree_core
    node_id = req.last_node
    if node_id is None:
        return
    node = tree.node_by_id(node_id)
    nodes = []
    while node is not tree.root_node:
        nodes.append(node)
        node = node.parent
    # At first allocation, last_node terminates the matched prefix after H2D,
    # before any later prompt chunks add new positions to this request.
    _matched[req.rid] = list(reversed(nodes))


def slot_tag(node):
    values = node.component_data[FULL].host_value
    if values is None or not values.numel():
        return None
    return (len(node.key), int(values[0]))


def first_token(cache, req):
    if not ENABLED or req.rid not in _matched:
        return
    initial = _matched.pop(req.rid)
    tree = cache.tree_core
    now = time.monotonic_ns()
    # Earlier prefill chunks may insert further previous-input pages before
    # the first token. Use the same key and read-only walk as the native tree.
    key = RadixKey(req.origin_input_ids,req.extra_key,is_bigram=False,
                   cache_salt=req.cache_salt).page_aligned(cache.page_size)
    segments = []
    remaining = []
    for node,start,matched in tree._walk_span(key,len(key)):
        end = min(len(key),start+matched)
        data = node.component_data[FULL]
        tag = slot_tag(node)
        candidate = node in tree.evictable_host_leaves
        # This experiment fixes write-through and FULL MHA; the native host
        # victim loop uses this set, including the path gated by priorities.
        state = "absent" if tag is None else "eligible" if candidate else "held"
        segments.append([int(node.id), start, end, state, int(data.host_lock_ref),
                         bool(tree._can_reclaim_full_host_duplicate(node))])
        if state == "held":
            remaining.append((node, tag, start, end))
    event("p3b_l2_at_first_token", rid=req.rid, resume_ns=now, segments=segments,
          initial_match_nodes=[int(n.id) for n in initial],walk='current full prompt, read-only')
    if remaining:
        _active[req.rid] = (now, now, remaining)


def observe(tree, rid, now, final=False):
    resume, prior, targets = _active[rid]
    held = []
    changed = []
    for node, tag, start, end in targets:
        data = node.component_data[FULL]
        if len(node.key) != tag[0]:
            result = "changed_node"
        elif data.host_value is None:
            result = "released"
        elif int(data.host_value[0]) != tag[1]:
            result = "replaced_allocation"
        elif node in tree.evictable_host_leaves:
            result = "eligible"
        else:
            held.append((node, tag, start, end))
            continue
        changed.append([int(node.id), start, end, result])
    if changed or final:
        event("p3b_l2_follow", rid=rid, resume_ns=resume, lower_ns=prior, upper_ns=now,
              changed=changed, right_censored=[[a,b] for _,_,a,b in held] if final else [])
    if held and not final:
        _active[rid] = (resume, now, held)
    else:
        del _active[rid]


def poll(cache):
    global _poll_ns
    if not ENABLED or not _active:
        return
    now = time.monotonic_ns()
    if now < _poll_ns:
        return
    _poll_ns = now + 50_000_000
    for rid in tuple(_active):
        observe(cache.tree_core, rid, now)


def release(cache, req, checkpoint):
    if ENABLED and req.rid in _active and not checkpoint and req.finished():
        observe(cache.tree_core, req.rid, time.monotonic_ns(), final=True)


def check_rows(batch):
    global _last_rows
    if _row_mode=='off' or not batch.reqs:
        return
    cpu=batch.req_pool_indices_cpu
    rows=None if cpu is None else cpu.tolist()
    ids=[str(req.rid) for req in batch.reqs]
    extent=batch.req_to_token_pool.req_to_token.shape[0]
    good=(rows is not None and len(rows)==len(ids) and len(set(rows))==len(rows)
          and all(0<=r<extent for r in rows))
    device=None
    if good and _row_mode=='device':
        device=batch.req_pool_indices.detach().cpu().tolist()
        good=(rows==device)
    signature=(tuple(ids),tuple(rows or ()))
    if not good or _last_rows!=signature:
        event('p3b_request_rows',mode=_row_mode,request_ids=ids,host_rows=rows,
              device_rows=device,extent=extent,valid=good)
        _last_rows=signature
    if not good:
        raise RuntimeError(f'Invalid native request-row mapping before forward: {ids=} {rows=} {device=} {extent=}')
