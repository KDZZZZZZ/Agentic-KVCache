"""Use reclaimable retired host pages ahead of live peers in the same eviction class."""
from p3b_scale.demand import install

PHYSICAL = install.HOOK.with_name("p3b_physical.py")


def apply(root):
    path = root / PHYSICAL
    install.replace(path, "def _plan(tree, ct, count, priorities, strict, targets, rank):",
                    "def _plan(tree, ct, count, priorities, strict, targets, rank, retired):")
    install.replace(path, "    def push(node, end):", """    retired_heads = {}
    available = bypass = 0

    def push(node, end, opening=False):
        nonlocal available""")
    install.replace(path, "        key = (*level, component.session_ref_eviction_strategy(node), node.id)",
                    """        live = node.key.cache_salt not in retired
        if not live:
            retired_heads[level] = retired_heads.get(level, 0) + 1
            # Count only immediately eligible, unprotected suffixes. An
            # ancestor exposed later is usable but was not opening credit.
            if opening and not level[0]:
                start = 0
                if priorities or node.key.cache_salt in targets:
                    start = end - page
                    while start and level_at(node, start) == level:
                        start -= page
                available += end - start
        key = (*level, live, component.session_ref_eviction_strategy(node), node.id)""")
    install.replace(path, "            push(node, len(node.key))", "            push(node, len(node.key), opening=True)")
    install.replace(path, "        take = end - start", """        take = end - start
        if node.key.cache_salt in retired:
            retired_heads[key[:2]] -= 1
        elif retired_heads.get(key[:2], 0):
            bypass += take""")
    install.replace(path, "    return victims, count", "    return victims, count, available, bypass")
    install.replace(path, "    plan, missing = _plan(tree, ct, needed, priorities, strict, targets, rank)",
                    """    retired = getattr(getattr(state, "_lifetime", None), "retired", ())
    plan, missing, available, bypass = _plan(tree, ct, needed, priorities, strict, targets, rank, retired)
    retired_freed = 0""")
    install.replace(path, "        freed += take", """        freed += take
        if sid in retired:
            retired_freed += take""")
    install.replace(path, "victims.append(dict(sid=sid, start_token=", "victims.append(dict(sid=sid, retired=sid in retired, start_token=")
    install.replace(path, "               requested_pages=request // page,",
                    """               retired_available_pages=available // page, retired_freed_pages=retired_freed // page,
               retired_bypass_pages=0 if denied else bypass // page,
               requested_pages=request // page,""")
