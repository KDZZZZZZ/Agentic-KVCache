"""Install a per-prefix retention map on the single HiCache owner."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import monotonic_ns


def commit(cache, executor, registered, plan_id, allocation):
    """No mutation until the entire plan has passed validation."""
    state = cache._p3b_demand
    core = cache.tree_core
    now = monotonic_ns() // 1000
    if state.executor is not executor or plan_id <= getattr(core, "_p3b_version", 0):
        raise ValueError("Stale or foreign allocation")
    transform = getattr(executor, "cache_salt_transform", None)
    mapping = {}
    for i, (sid, tokens, due) in enumerate(allocation):
        salt = transform(sid) if transform else sid
        if (sid not in registered or salt in mapping or tokens < 0 or tokens % cache.page_size
                or tokens > len(registered[sid].content.token_ids) or due < 0):
            raise ValueError("Invalid private prefix allocation")
        mapping[salt] = (tokens, due, i if state.policy == "Ours" else 0)
    live = {s: item for s, item in mapping.items() if item[1] > now}
    pages = sum(t[0] for t in live.values()) // cache.page_size
    if pages > cache.cache_controller.mem_pool_host.size // cache.page_size:
        raise ValueError("Oversized allocation")
    core._p3b_targets, core._p3b_version = live, plan_id
    result = dict(plan_id=plan_id, active=len(live), keep_pages=pages, applied_us=now)
    state.emit("p3b_allocation", **result)
    return result


def build():
    from p3b_scale.demand import install, physical
    base = physical.build()
    hook = install.QUERY.with_name("p3b_owner.py")
    inputs = dict(base=install.digest(base / install.META), owner=install.digest(Path(__file__)))
    stamp = sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:12]
    dest = base.with_name("agentic-kv-p3b-resident-" + stamp)
    manifest = json.loads((base / install.META).read_text())
    if not dest.exists():
        with TemporaryDirectory(dir=base.parent, prefix="p3b-owner-") as work:
            root = Path(work) / "runtime"
            shutil.copytree(base, root, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            shutil.copyfile(__file__, root / hook)
            path = root / install.QUERY
            anchor = "    sids: tuple[Identifier, ...] = ()"
            install.replace(path, anchor, anchor + """
    allocation: tuple[tuple[Identifier, int, int], ...] | None = None
    plan_id: int = 0""")
            anchor = "    if bool(command.targets) == bool(command.sids):"
            install.replace(path, anchor, """    if command.allocation is not None:
        from sglang.srt.managers.kv_control.p3b_owner import commit
        owner, registered = executor._p3b_prefixes
        if command.context != owner or command.sids or command.targets:
            raise ControlError("invalid_payload", "Invalid allocation context")
        return commit(service.cache, executor, registered, command.plan_id, command.allocation)
""" + anchor)
            data = dict(manifest, owner=dict(inputs=inputs, query=install.digest(path)))
            (root / install.META).write_text(json.dumps(data, indent=2) + "\n")
            root.rename(dest)
    saved = json.loads((dest / install.META).read_text())
    own = saved.pop("owner")
    if (saved != manifest or own["inputs"] != inputs or install.digest(dest / hook) != inputs["owner"]
            or own["query"] != install.digest(dest / install.QUERY)):
        raise ValueError("Owner runtime drift")
    for rel, sig in manifest["physical"]["files"].items():
        if rel != str(install.QUERY) and install.digest(dest / rel) != sig:
            raise ValueError("Physical source drift")
    return dest
