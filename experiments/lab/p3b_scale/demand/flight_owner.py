"""Live owner observations for the one-page, bounded-hint protocol."""


def recoverable(tree, retired, eligible, ct):
    """Conservative instantaneous credit. Do not count newly exposed ancestors."""
    result = []
    for node in tree.evictable_host_leaves:
        if (node.key.cache_salt in retired and tree._is_host_leaf(node)
                and eligible(tree, node, ct)):
            pages, remainder = divmod(len(node.key), tree.page_size)
            if remainder or not pages:
                raise ValueError("Unaligned retired host leaf")
            result.append((node.key.cache_salt, int(node.id), pages))
    return result


def observe(cache, life):
    from sglang.srt.mem_cache.p3b_physical import _eligible
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

    # Once admitted or staged the read is no longer an independent job.
    # A queued request may have neither a lookup nor a retry, e.g. after
    # a rate-limit decision. A later reissue re-enters on the next poll.
    outstanding = {info.operation.token_ids.cache_salt for info in cache.ongoing_prefetch.values()
                   if not info.operation.is_terminated()}
    retry = cache.storage_prefetch_retries
    if retry is not None:
        outstanding.update(life.salts[rid] for rid in retry._pending if rid in life.salts)
    inactive = life.queued - outstanding
    leaves = recoverable(cache.tree_core, life.retired, _eligible, ComponentType.FULL)
    return inactive, leaves
