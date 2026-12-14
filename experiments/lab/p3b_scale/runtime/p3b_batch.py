"""Owner-only residency projection for private, page-aligned FULL prefixes."""
from time import monotonic_ns

from sglang.srt.managers.kv_control.contracts import (
    ControlContext, ControlError, Identifier, TokensTarget, Value, resolve_prefix,
)
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType


class ResidencyBatch(Value, tag="residency_batch", tag_field="kind"):
    context: ControlContext
    targets: tuple[TokensTarget, ...] = ()
    sids: tuple[Identifier, ...] = ()


def _pending(executor):
    # Union of the same in-flight anchor paths as UnifiedCacheExecutor._load_pending.
    core = executor.core
    pending = set()
    for anchor in executor.cache.ongoing_load_back:
        node = core.node_by_id(anchor)
        while node is not None and node is not core.root_node and id(node) not in pending:
            pending.add(id(node))
            node = node.parent
    return pending


def _coverage(executor, target, pending):
    executor._check(target)
    tokens = target.content.token_ids
    if len(tokens) % executor.core.page_size:
        raise ControlError("unsupported", "Expected a page-aligned private prefix")
    compat = executor._compatibility(target.content)
    result = {"gpu": [], "host": []}
    for node, lo, _, matched in executor._walk(tokens, compat):
        if (node.load_back_pending_id is not None or node.write_through_pending_id is not None
                or id(node) in pending):
            return None
        data = node.component_data[ComponentType.FULL]
        for tier, value in (("gpu", data.value), ("host", data.host_value)):
            if value is not None:
                if len(value) != len(node.key):
                    raise ControlError("unsupported", "Unsupported physical span layout")
                result[tier].append((lo, matched))
    return result


def batch_residency(service, command):
    """Called synchronously by KVControlService.execute after context validation."""
    start = monotonic_ns()
    executor = service.control.executor
    if service.tp_size != 1 or not executor.host_control or command.context.binding_id is not None:
        raise ControlError("unsupported", "Batch residency requires independent single-owner HiCache")
    if bool(command.targets) == bool(command.sids):
        raise ControlError("invalid_payload", "Provide exactly one of targets or sids")
    owner, registered = getattr(executor, "_p3b_prefixes", (command.context, {}))
    if owner != command.context:
        raise ControlError("wrong_owner", "Registered wave belongs to a different context")
    if command.targets:
        selected = {}
        for target in command.targets:
            sid = target.cache_salt
            if not sid or sid in selected or target.start_token or target.allow_clip or target.end_token is not None:
                raise ControlError("invalid_payload", "Expected unique salted whole prefixes")
            resolved = resolve_prefix(target, command.context, service.config.limits)
            if len(target.token_ids) > min(256, executor.config.max_result_targets) * executor.core.page_size:
                raise ControlError("capacity", "Private prefix exceeds the original residency budget")
            if sid in registered and resolved != registered[sid]:
                raise ControlError("conflict", "A registered private prefix cannot change")
            selected[sid] = resolved
        merged = registered | selected
        if len(merged) > 1024 or sum(len(t.content.token_ids) for t in merged.values()) > 1024 * 1024:
            raise ControlError("capacity", "Too many private prefixes")
    else:
        if len(set(command.sids)) != len(command.sids):
            raise ControlError("invalid_payload", "Duplicate session")
        if any(sid not in registered for sid in command.sids):
            raise ControlError("missing", "Unknown private prefix")
        selected = {sid: registered[sid] for sid in command.sids}

    # Never cache tree nodes or residency. A cache reset constructs a new executor.
    pending = _pending(executor)
    coverage, unavailable = {}, []
    for sid, target in selected.items():
        spans = _coverage(executor, target, pending)
        if spans is None:
            unavailable.append(sid)
        else:
            coverage[sid] = spans
    free = int(service.cache.cache_controller.mem_pool_host.available_size())
    if command.targets:
        executor._p3b_prefixes = (owner, merged)
    return dict(coverage=coverage, unavailable=unavailable, host_free_tokens=free,
                cache_watermark=service.cache_watermark(), owner_us=(monotonic_ns() - start) // 1000)
