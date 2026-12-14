"""One-wave FULL device ordering. Leave selection eligibility to the native walk."""


def priority(component, node):
    native = component.session_ref_eviction_strategy(node)
    state = getattr(component.cache, "_p3b_demand", None)
    if state is None:
        return native
    retired = getattr(getattr(state, "_lifetime", None), "retired", ())
    live = node.key.cache_salt not in retired
    if component.cache.enable_session_radix_cache:
        has_ref, refs, rank = native
        return has_ref, refs, live, rank
    return live, native


def picked(component, node):
    state = getattr(component.cache, "_p3b_demand", None)
    if state is None:
        return
    retired = getattr(getattr(state, "_lifetime", None), "retired", ())
    sid = node.key.cache_salt
    group = priority(component, node)[:-2]
    # Independent of the heap ordering. Do not count stale or locked leaves.
    bypassed = sid not in retired and any(
        other.key.cache_salt in retired and component.tree_core._is_device_walk_candidate(other)
        and priority(component, other)[:-2] == group for _, other in component._evict_device_heap)
    state.emit("p3b_device_pick", node=node.id, sid=sid, retired=sid in retired, bypassed=bypassed)
