"""Reject only uncommitted, pure native hints for already admitted private waves."""


def discard(cache, operation, info):
    state = getattr(cache, "_p3b_demand", None)
    life = getattr(state, "_lifetime", None)
    demands = getattr(operation, "native_demands", None)
    if state is None or life is None or demands is None or demands:
        return False
    sid = operation.token_ids.cache_salt
    if sid not in life.retired:
        return False
    if (info.operation is not operation or info.host_indices is not None
            or not operation.native_query_done or operation.storage_hit_count <= 0):
        raise ValueError("Expected an uncommitted storage hit")
    operation.p3b_obsolete = True
    cache.revoke_pending_prefetch(operation.handle)
    if not operation.native_quiescent or operation.handle in cache.ongoing_prefetch:
        raise RuntimeError("Retired hint did not drain")
    state.emit("p3b_obsolete", op_id=operation.id, sid=sid,
               pages=operation.storage_hit_count // cache.page_size)
    return True
